//! Thread-safe reusable [`MatPool`] and RAII [`PooledMat`] guard for zero-allocation pipelines.
//!
//! ## Design Rationale
//!
//! Real-time camera and inference pipelines frequently allocate temporary [`Mat`] frames across
//! pipeline stages or hot-reload resolutions (`480p <-> 720p <-> 1080p`). Rather than relying on
//! an unbounded global allocator cache or a complex slab allocator, [`MatPool`] implements a
//! **bounded best-fit recycling pool**:
//!
//! 1. **Bounded idle buffer count (`max_pooled`)**: limits the number of cached buffers,
//!    not their total bytes. Buffers retain their capacity after resolution spikes until
//!    reused, replaced, or released by `clear()` or dropping the pool.
//! 2. **Best-fit capacity selection (`O(N)` over a small bounded vector)**: on [`MatPool::acquire`],
//!    picks the *smallest* cached `Mat` whose `Vec<u8>::capacity()` already satisfies the request.
//!    This avoids wasting a 1080p buffer on a 224×224 thumbnail while keeping larger buffers ready
//!    for full-resolution frames. If no cached buffer is large enough, the smallest buffer is
//!    reused and grown (preserving larger buffers for future large requests).
//! 3. **Minimal lock contention**: [`MatPool::prewarm`] allocates buffers *before* acquiring the
//!    mutex, and [`MatPool::clear`] drains and deallocates *outside* the mutex lock.
//! 4. **Exception-safe RAII recycling**: [`PooledMat`] wraps the checked-out `Mat` before sizing
//!    so an OOM error returns a previously pooled buffer intact without leaking empty placeholders
//!    into the pool. Call [`PooledMat::into_inner`] to detach a buffer permanently.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

use crate::core::aligned::{validate_alignment, AlignedMat, SIMD_ALIGN};
use crate::core::mat::{validate_mat_params_aligned, ElementType, Mat, TensorLayout};
use crate::error::{Result, RustCvError};

/// Bounded, thread-safe pool of reusable [`Mat`] buffers.
///
/// Checking out a [`PooledMat`] reuses an existing backing `Vec<u8>` whenever capacity suffices
/// (selecting the smallest pooled buffer that fits) and automatically returns the buffer to the
/// pool on [`Drop`], keeping steady-state frame pipelines at zero heap allocations. The pool
/// limits idle buffer count, not total cached bytes; call [`Self::clear`] to release retained
/// capacity after transient large frames.
///
/// **Note on stale bytes:** Like [`Mat::ensure_size`] and [`crate::ScratchBuf`], recycled buffers
/// may retain bytes from previous uses when reused in place without growing. Callers that need
/// zero-initialized pixels should fill the buffer explicitly (`mat.data.fill(0)`).
pub struct MatPool {
    buffers: Mutex<Vec<Mat>>,
    max_pooled: usize,
}

impl MatPool {
    /// Create an empty pool holding up to `max_pooled` recycled [`Mat`] buffers.
    pub fn new(max_pooled: usize) -> Self {
        Self {
            buffers: Mutex::new(Vec::with_capacity(max_pooled.min(64))),
            max_pooled,
        }
    }

    /// Return the configured upper bound on cached buffers.
    pub fn max_pooled(&self) -> usize {
        self.max_pooled
    }

    /// Return the current number of idle buffers sitting in the pool.
    pub fn len(&self) -> usize {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` if the pool currently holds no idle buffers.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop all idle buffers currently cached in the pool (deallocating outside the mutex).
    pub fn clear(&self) {
        let drained = {
            let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        drop(drained);
    }

    /// Pre-allocate `count` `Hwc` buffers (clamped to [`Self::max_pooled`]) so the first
    /// steady-state iterations perform zero heap allocations.
    pub fn prewarm(
        &self,
        count: usize,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
    ) -> Result<()> {
        self.prewarm_with_layout(count, rows, cols, channels, elem_type, TensorLayout::Hwc)
    }

    /// Pre-allocate `count` buffers with an explicit [`TensorLayout`].
    pub fn prewarm_with_layout(
        &self,
        count: usize,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<()> {
        // Always validate dimensions upfront, even if `count == 0` or `max_pooled == 0`.
        let _ = validate_mat_params_aligned(rows, cols, channels, elem_type, layout, 1)?;

        let remaining_slots = self.max_pooled.saturating_sub(self.len());
        let to_create = count.min(remaining_slots);
        if to_create == 0 {
            return Ok(());
        }

        // Allocate outside the mutex so concurrent threads acquiring or returning buffers are
        // never blocked on OS page allocation or zero-initialization.
        let mut created = Vec::new();
        created.try_reserve_exact(to_create).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to reserve {to_create} MatPool prewarm slots"
            ))
        })?;
        for _ in 0..to_create {
            created.push(Mat::try_new_with_layout(
                rows, cols, channels, elem_type, layout,
            )?);
        }

        let mut iter = created.into_iter();
        {
            let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            while guard.len() < self.max_pooled {
                let Some(mat) = iter.next() else {
                    break;
                };
                guard.push(mat);
            }
        }
        // Any excess buffers due to concurrent activity drop here, outside the mutex lock.
        drop(iter);
        Ok(())
    }

    /// Acquire a tightly packed `Hwc` [`PooledMat`] sized for `(rows, cols, channels, elem_type)`.
    pub fn acquire(
        &self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
    ) -> Result<PooledMat<'_>> {
        self.acquire_with_layout(rows, cols, channels, elem_type, TensorLayout::Hwc)
    }

    /// Acquire a tightly packed [`PooledMat`] with an explicit [`TensorLayout`].
    pub fn acquire_with_layout(
        &self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<PooledMat<'_>> {
        self.acquire_aligned(rows, cols, channels, elem_type, layout, 1)
    }

    /// Acquire a row-stride-aligned [`PooledMat`] where each row stride is rounded up to
    /// `row_align` bytes (must be a power of two).
    ///
    /// # Alignment Contract (Row-Stride Only)
    ///
    /// Because [`Mat::data`] is backed by `Vec<u8>` (1-byte allocator `Layout`), this method
    /// guarantees **row-stride (`step`) alignment only**, **not** base-pointer alignment. Callers
    /// requiring guaranteed base-pointer alignment (e.g., [`SIMD_ALIGN`], [`crate::PAGE_ALIGN`],
    /// or `elem_type.byte_size()` on 1-byte-exact allocators) should use [`AlignedMatPool`].
    pub fn acquire_aligned(
        &self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        row_align: usize,
    ) -> Result<PooledMat<'_>> {
        // Validate dimensions and compute required byte size before mutating the pool.
        let (_, needed_bytes) =
            validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;

        let (mat, from_pool) = if self.max_pooled == 0 {
            (Mat::empty(), false)
        } else {
            let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            // Best-fit selection:
            // 1. Prefer the smallest pooled buffer with `capacity >= needed_bytes` (0 reallocs,
            //    minimizes wasted headroom).
            // 2. Otherwise evict the smallest pooled buffer to grow in place, keeping larger
            //    buffers intact for upcoming high-resolution acquisitions.
            let pick_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, m)| m.data.capacity() >= needed_bytes)
                .min_by_key(|(_, m)| m.data.capacity())
                .map(|(i, _)| i)
                .or_else(|| {
                    guard
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, m)| m.data.capacity())
                        .map(|(i, _)| i)
                });

            match pick_idx {
                Some(idx) => (guard.swap_remove(idx), true),
                None => (Mat::empty(), false),
            }
        };

        // Wrap in `PooledMat` BEFORE resizing so that an OOM failure returns a previously pooled
        // buffer intact, while freshly constructed empty placeholders are detached so they never
        // pollute the pool with 0-capacity entries.
        let mut pooled = PooledMat {
            pool: self,
            mat: Some(mat),
        };
        if let Err(err) =
            pooled.ensure_size_aligned(rows, cols, channels, elem_type, layout, row_align)
        {
            if !from_pool {
                let _ = pooled.into_inner();
            }
            return Err(err);
        }
        Ok(pooled)
    }
}

impl fmt::Debug for MatPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatPool")
            .field("idle", &self.len())
            .field("max_pooled", &self.max_pooled)
            .finish()
    }
}

/// RAII handle to a [`Mat`] checked out from a [`MatPool`].
///
/// Automatically returns the backing `Mat` to its pool when dropped unless detached via
/// [`Self::into_inner`].
pub struct PooledMat<'a> {
    pool: &'a MatPool,
    mat: Option<Mat>,
}

impl<'a> PooledMat<'a> {
    /// Detach the inner [`Mat`] from the pool so it will not be recycled on drop.
    pub fn into_inner(mut self) -> Mat {
        self.mat.take().unwrap_or_else(Mat::empty)
    }
}

impl Deref for PooledMat<'_> {
    type Target = Mat;
    fn deref(&self) -> &Self::Target {
        self.mat
            .as_ref()
            .expect("PooledMat always holds a Mat until drop")
    }
}

impl DerefMut for PooledMat<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.mat
            .as_mut()
            .expect("PooledMat always holds a Mat until drop")
    }
}

impl Drop for PooledMat<'_> {
    fn drop(&mut self) {
        if let Some(mat) = self.mat.take() {
            if self.pool.max_pooled == 0 {
                return;
            }
            let mut guard = self.pool.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() < self.pool.max_pooled {
                guard.push(mat);
            }
        }
    }
}

impl fmt::Debug for PooledMat<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PooledMat").field(self.deref()).finish()
    }
}

/// Bounded, thread-safe pool of reusable [`AlignedMat`] buffers backed by [`crate::AlignedBuf`].
///
/// Every acquired [`PooledAlignedMat`] guarantees:
/// - `as_ptr() as usize % base_align == 0`
/// - `as_ptr() as usize % elem_type.byte_size() == 0`
/// - `step() % row_align == 0`
///
/// Recycled [`crate::AlignedBuf`] capacity is reused across acquisitions on [`Drop`] without
/// heap reallocation whenever capacity and alignment already suffice.
/// When the idle cache is full, returning a higher-alignment buffer replaces the entry with
/// the lowest alignment (then smallest capacity), allowing subsequent requests to reuse the
/// upgraded alignment. Higher-alignment buffers also support lower-alignment requests.
///
/// `max_pooled` limits idle buffer count, not total cached bytes. Buffers may retain capacity
/// from larger frames; call [`Self::clear`] to release it.
pub struct AlignedMatPool {
    buffers: Mutex<Vec<AlignedMat>>,
    max_pooled: usize,
    base_align: usize,
}

impl AlignedMatPool {
    /// Create an empty pool holding up to `max_pooled` recycled [`AlignedMat`] buffers with
    /// guaranteed minimum base-pointer alignment `base_align` (must be a power of two `<= isize::MAX`).
    pub fn new(max_pooled: usize, base_align: usize) -> Result<Self> {
        validate_alignment(base_align)?;
        Ok(Self {
            buffers: Mutex::new(Vec::with_capacity(max_pooled.min(64))),
            max_pooled,
            base_align,
        })
    }

    /// Return the configured upper bound on cached buffers.
    pub fn max_pooled(&self) -> usize {
        self.max_pooled
    }

    /// Return the configured base-pointer alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.base_align
    }

    /// Return the current number of idle buffers sitting in the pool.
    pub fn len(&self) -> usize {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` if the pool currently holds no idle buffers.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop all idle buffers currently cached in the pool (deallocating outside the mutex).
    pub fn clear(&self) {
        let drained = {
            let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        drop(drained);
    }

    /// Pre-allocate `count` [`AlignedMat`] buffers (clamped to [`Self::max_pooled`]) so the first
    /// steady-state acquisitions perform zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm(
        &self,
        count: usize,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        row_align: usize,
    ) -> Result<()> {
        let _ = validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;

        let remaining_slots = self.max_pooled.saturating_sub(self.len());
        let to_create = count.min(remaining_slots);
        if to_create == 0 {
            return Ok(());
        }

        let mut created = Vec::new();
        created.try_reserve_exact(to_create).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to reserve {to_create} AlignedMatPool prewarm slots"
            ))
        })?;
        for _ in 0..to_create {
            created.push(AlignedMat::try_new_aligned(
                rows,
                cols,
                channels,
                elem_type,
                layout,
                self.base_align,
                row_align,
            )?);
        }

        let mut iter = created.into_iter();
        {
            let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            while guard.len() < self.max_pooled {
                let Some(mat) = iter.next() else {
                    break;
                };
                guard.push(mat);
            }
        }
        drop(iter);
        Ok(())
    }

    /// Acquire a [`PooledAlignedMat`] whose base pointer is aligned to at least
    /// `self.alignment().max(elem_type.byte_size())` and whose row stride is rounded up to
    /// `row_align` bytes.
    pub fn acquire_aligned(
        &self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        row_align: usize,
    ) -> Result<PooledAlignedMat<'_>> {
        let (_, needed_bytes) =
            validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;
        let needed_align = self.base_align.max(elem_type.byte_size());

        let (mat, from_pool) = if self.max_pooled == 0 {
            (AlignedMat::empty(needed_align)?, false)
        } else {
            let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            let pick_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, m)| {
                    m.alignment() >= needed_align && m.as_buf().capacity() >= needed_bytes
                })
                .min_by_key(|(_, m)| m.as_buf().capacity())
                .map(|(i, _)| i)
                .or_else(|| {
                    guard
                        .iter()
                        .enumerate()
                        .filter(|(_, m)| m.alignment() >= needed_align)
                        .min_by_key(|(_, m)| m.as_buf().capacity())
                        .map(|(i, _)| i)
                });

            match pick_idx {
                Some(idx) => (guard.swap_remove(idx), true),
                None => (AlignedMat::empty(needed_align)?, false),
            }
        };

        let mut pooled = PooledAlignedMat {
            pool: self,
            mat: Some(mat),
        };
        if let Err(err) =
            pooled.try_resize_aligned(rows, cols, channels, elem_type, layout, row_align)
        {
            if !from_pool {
                let _ = pooled.into_inner();
            }
            return Err(err);
        }
        Ok(pooled)
    }

    /// Acquire a [`PooledAlignedMat`] with [`SIMD_ALIGN`] (64-byte) row-stride alignment and at
    /// least `self.alignment().max(elem_type.byte_size())` base-pointer alignment.
    pub fn acquire_simd(
        &self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<PooledAlignedMat<'_>> {
        self.acquire_aligned(rows, cols, channels, elem_type, layout, SIMD_ALIGN)
    }
}

impl fmt::Debug for AlignedMatPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedMatPool")
            .field("idle", &self.len())
            .field("max_pooled", &self.max_pooled)
            .field("base_align", &self.base_align)
            .finish()
    }
}

/// RAII handle to an [`AlignedMat`] checked out from an [`AlignedMatPool`].
///
/// Automatically returns the backing [`AlignedMat`] to its pool when dropped unless detached via
/// [`Self::into_inner`].
pub struct PooledAlignedMat<'a> {
    pool: &'a AlignedMatPool,
    mat: Option<AlignedMat>,
}

impl<'a> PooledAlignedMat<'a> {
    /// Detach the inner [`AlignedMat`] from the pool so it will not be recycled on drop.
    pub fn into_inner(mut self) -> AlignedMat {
        self.mat.take().unwrap_or_else(|| {
            AlignedMat::empty(self.pool.base_align).expect("pool base_align is validated")
        })
    }
}

impl Deref for PooledAlignedMat<'_> {
    type Target = AlignedMat;
    fn deref(&self) -> &Self::Target {
        self.mat
            .as_ref()
            .expect("PooledAlignedMat always holds an AlignedMat until drop")
    }
}

impl DerefMut for PooledAlignedMat<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.mat
            .as_mut()
            .expect("PooledAlignedMat always holds an AlignedMat until drop")
    }
}

impl Drop for PooledAlignedMat<'_> {
    fn drop(&mut self) {
        if let Some(mat) = self.mat.take() {
            if self.pool.max_pooled == 0 {
                return;
            }
            let mut guard = self.pool.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() < self.pool.max_pooled {
                guard.push(mat);
            } else if let Some(idx) = guard
                .iter()
                .enumerate()
                .filter(|(_, cached)| cached.alignment() < mat.alignment())
                .min_by_key(|(_, cached)| (cached.alignment(), cached.as_buf().capacity()))
                .map(|(idx, _)| idx)
            {
                // Keep alignment upgrades even when incompatible idle entries fill the pool.
                // Release the displaced allocation after unlocking the pool.
                let evicted = std::mem::replace(&mut guard[idx], mat);
                drop(guard);
                drop(evicted);
            }
        }
    }
}

impl fmt::Debug for PooledAlignedMat<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PooledAlignedMat")
            .field(self.deref())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::aligned::SIMD_ALIGN;

    #[cfg(all(not(miri), target_pointer_width = "64"))]
    const fn oom_acquire_dims() -> (i32, i32) {
        (1_000_000_000, 1_000_000_000)
    }

    #[cfg(all(not(miri), not(target_pointer_width = "64")))]
    const fn oom_acquire_dims() -> (i32, i32) {
        (32_768, 16_384)
    }

    #[test]
    fn aligned_pool_retains_alignment_upgrades_in_a_single_slot() {
        let pool = AlignedMatPool::new(1, 1).unwrap();
        for elem_type in [ElementType::U8, ElementType::U16, ElementType::F32] {
            let mat = pool
                .acquire_aligned(8, 8, 1, elem_type, TensorLayout::Hwc, 1)
                .unwrap();
            let ptr = mat.as_ptr();
            drop(mat);

            let guard = pool.buffers.lock().unwrap();
            assert_eq!(guard.len(), 1);
            assert_eq!(guard[0].as_ptr(), ptr);
            assert_eq!(guard[0].alignment(), elem_type.byte_size());
        }
    }

    #[test]
    fn aligned_pool_replaces_weakest_alignment_without_downgrading() {
        let pool = AlignedMatPool::new(2, 1).unwrap();
        // Keep all three checked out so each has a distinct guaranteed alignment.
        let low = pool
            .acquire_aligned(8, 8, 1, ElementType::U8, TensorLayout::Hwc, 1)
            .unwrap();
        let mid = pool
            .acquire_aligned(8, 8, 1, ElementType::U16, TensorLayout::Hwc, 1)
            .unwrap();
        let high = pool
            .acquire_aligned(8, 8, 1, ElementType::F32, TensorLayout::Hwc, 1)
            .unwrap();
        let mid_ptr = mid.as_ptr();
        let high_ptr = high.as_ptr();
        drop(mid);
        drop(low);
        drop(high);

        {
            let guard = pool.buffers.lock().unwrap();
            assert_eq!(guard.len(), 2);
            assert!(guard.iter().any(|m| m.as_ptr() == mid_ptr));
            assert!(guard.iter().any(|m| m.as_ptr() == high_ptr));
        }

        // A less-aligned return must not evict either entry from the full pool.
        let mid = pool
            .acquire_aligned(8, 8, 1, ElementType::U16, TensorLayout::Hwc, 1)
            .unwrap();
        let high = pool
            .acquire_aligned(8, 8, 1, ElementType::F32, TensorLayout::Hwc, 1)
            .unwrap();
        let low = pool
            .acquire_aligned(8, 8, 1, ElementType::U8, TensorLayout::Hwc, 1)
            .unwrap();
        drop(high);
        drop(mid);
        drop(low);
        let guard = pool.buffers.lock().unwrap();
        assert_eq!(guard.len(), 2);
        assert!(guard.iter().any(|m| m.as_ptr() == mid_ptr));
        assert!(guard.iter().any(|m| m.as_ptr() == high_ptr));
    }

    #[test]
    fn aligned_pool_alignment_upgrade_preserves_larger_equal_alignment_buffer() {
        let pool = AlignedMatPool::new(2, 1).unwrap();
        let large = pool
            .acquire_aligned(16, 16, 1, ElementType::U8, TensorLayout::Hwc, 1)
            .unwrap();
        let small = pool
            .acquire_aligned(4, 4, 1, ElementType::U8, TensorLayout::Hwc, 1)
            .unwrap();
        let high = pool
            .acquire_aligned(8, 8, 1, ElementType::F32, TensorLayout::Hwc, 1)
            .unwrap();
        let large_ptr = large.as_ptr();
        let high_ptr = high.as_ptr();
        drop(large);
        drop(small);
        drop(high);

        let guard = pool.buffers.lock().unwrap();
        assert_eq!(guard.len(), 2);
        assert!(guard.iter().any(|m| m.as_ptr() == large_ptr));
        assert!(guard.iter().any(|m| m.as_ptr() == high_ptr));
    }

    #[test]
    fn aligned_pool_concurrent_returns_retain_upgrades_within_cap() {
        use std::sync::Barrier;

        for max_pooled in [0, 1, 2] {
            let pool = AlignedMatPool::new(max_pooled, 1).unwrap();
            let barrier = Barrier::new(3);
            std::thread::scope(|scope| {
                for elem_type in [ElementType::U8, ElementType::U16, ElementType::F32] {
                    let pool = &pool;
                    let barrier = &barrier;
                    scope.spawn(move || {
                        let mat = pool
                            .acquire_aligned(8, 8, 1, elem_type, TensorLayout::Hwc, 1)
                            .unwrap();
                        // Hold all buffers until the three distinct alignments are allocated.
                        barrier.wait();
                        drop(mat);
                    });
                }
            });

            let guard = pool.buffers.lock().unwrap();
            assert_eq!(guard.len(), max_pooled);
            if max_pooled > 0 {
                assert!(guard.iter().any(|m| m.alignment() == 4));
            }
            if max_pooled == 2 {
                assert!(guard.iter().any(|m| m.alignment() == 2));
            }
        }
    }

    #[test]
    fn aligned_pool_failed_alignment_upgrade_preserves_cached_buffer() {
        let pool = AlignedMatPool::new(1, 1).unwrap();
        let mat = pool
            .acquire_aligned(8, 8, 1, ElementType::U8, TensorLayout::Hwc, 1)
            .unwrap();
        let ptr = mat.as_ptr();
        drop(mat);

        #[cfg(not(miri))]
        {
            let (rows, cols) = oom_acquire_dims();
            assert!(matches!(
                pool.acquire_aligned(rows, cols, 1, ElementType::F32, TensorLayout::Hwc, 1),
                Err(RustCvError::MemoryLimitExceeded(_))
            ));
        }
        assert!(matches!(
            pool.acquire_aligned(
                i32::MAX,
                i32::MAX,
                4,
                ElementType::F32,
                TensorLayout::Hwc,
                1
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        let guard = pool.buffers.lock().unwrap();
        assert_eq!(guard.len(), 1);
        assert_eq!(guard[0].as_ptr(), ptr);
        assert_eq!(guard[0].alignment(), 1);
    }

    #[test]
    fn mat_pool_recycles_best_fit_respects_cap_and_supports_aligned_and_chw() {
        let pool = MatPool::new(2);
        assert!(pool.is_empty());
        assert_eq!(pool.max_pooled(), 2);

        pool.prewarm(2, 16, 16, 3, ElementType::U8).unwrap();
        assert_eq!(pool.len(), 2);

        let ptr1 = {
            let mut m = pool.acquire(16, 16, 3, ElementType::U8).unwrap();
            assert_eq!(pool.len(), 1);
            assert_eq!((m.rows, m.cols, m.channels), (16, 16, 3));
            m.data[0] = 77;
            m.data.as_ptr()
        };
        assert_eq!(pool.len(), 2);

        // Next acquire reuses one of the pooled allocations without reallocating.
        let m2 = pool.acquire(8, 8, 3, ElementType::U8).unwrap();
        assert_eq!((m2.rows, m2.cols, m2.layout), (8, 8, TensorLayout::Hwc));
        assert!(m2.data.capacity() >= 16 * 16 * 3);
        let _ = ptr1;
        drop(m2);
        assert_eq!(pool.len(), 2);

        // Pool capacity cap: acquiring 3 simultaneous buffers and dropping all 3 keeps only 2.
        let a = pool.acquire(4, 4, 3, ElementType::U8).unwrap();
        let b = pool.acquire(4, 4, 3, ElementType::U8).unwrap();
        let c = pool.acquire(4, 4, 3, ElementType::U8).unwrap();
        assert_eq!(pool.len(), 0);
        drop(a);
        drop(b);
        drop(c);
        assert_eq!(pool.len(), 2);

        // Aligned CHW checkout from pool.
        let aligned = pool
            .acquire_aligned(4, 10, 3, ElementType::F32, TensorLayout::Chw, SIMD_ALIGN)
            .unwrap();
        assert_eq!(aligned.layout, TensorLayout::Chw);
        assert_eq!(aligned.step % SIMD_ALIGN, 0);
        assert_eq!(aligned.step, 64);

        // `into_inner` detaches without returning to pool.
        let before = pool.len();
        let detached = aligned.into_inner();
        assert_eq!(detached.step, 64);
        assert_eq!(pool.len(), before);
    }

    #[test]
    fn mat_pool_selects_smallest_fitting_buffer() {
        let pool = MatPool::new(4);
        let small_ptr = {
            let m = pool.acquire(4, 4, 1, ElementType::U8).unwrap(); // 16 bytes
            m.data.as_ptr()
        };
        let large_ptr = {
            let m = pool.acquire(64, 64, 3, ElementType::U8).unwrap(); // 12288 bytes
            m.data.as_ptr()
        };
        // Wait: `large` reused `small` and grew it; push a second distinct small buffer now.
        let _ = (small_ptr, large_ptr);
        pool.clear();

        // Populate pool with one 32-byte buffer and one 4096-byte buffer simultaneously.
        let small = pool.acquire(4, 8, 1, ElementType::U8).unwrap();
        let large = pool.acquire(64, 64, 1, ElementType::U8).unwrap();
        let small_cap = small.data.capacity();
        let small_p = small.data.as_ptr();
        let large_p = large.data.as_ptr();
        drop(large);
        drop(small);
        assert_eq!(pool.len(), 2);

        // Acquiring 16 bytes must pick the smaller 32-byte buffer rather than the 4096-byte one.
        let picked = pool.acquire(4, 4, 1, ElementType::U8).unwrap();
        assert_eq!(picked.data.as_ptr(), small_p);
        assert_eq!(picked.data.capacity(), small_cap);
        assert_ne!(picked.data.as_ptr(), large_p);
    }

    #[test]
    fn mat_pool_validates_prewarm_handles_zero_cap_and_huge_count_without_panicking() {
        // `max_pooled == 0` still validates invalid prewarm dimensions and never caches on drop.
        let zero_pool = MatPool::new(0);
        assert!(matches!(
            zero_pool.prewarm(0, -1, 4, 3, ElementType::U8),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(zero_pool.prewarm(2, 4, 4, 3, ElementType::U8).is_ok());
        assert_eq!(zero_pool.len(), 0);
        let m = zero_pool.acquire(4, 4, 3, ElementType::U8).unwrap();
        drop(m);
        assert_eq!(zero_pool.len(), 0);

        // Huge `count` + `max_pooled` returns `MemoryLimitExceeded` instead of panicking/aborting.
        let huge = MatPool::new(usize::MAX);
        assert!(matches!(
            huge.prewarm(usize::MAX, 4, 4, 1, ElementType::U8),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));

        // Prewarming an already-full pool does not allocate redundant matrices.
        let full = MatPool::new(2);
        full.prewarm(2, 8, 8, 3, ElementType::U8).unwrap();
        assert_eq!(full.len(), 2);
        full.prewarm(2, 8, 8, 3, ElementType::U8).unwrap();
        assert_eq!(full.len(), 2);

        let empty_pool = MatPool::new(4);
        // Miri aborts with host `resource exhaustion` on multi-exabyte allocation requests
        // instead of returning `TryReserveError`; skip only the OOM allocation calls under Miri.
        #[cfg(not(miri))]
        {
            // An OOM-failing `acquire` on an empty pool must NOT insert a 0-capacity dummy Mat.
            // Request ~3.5 EiB (<= `isize::MAX` on 64-bit) or 2 GiB (`isize::MAX + 1` on 32-bit)
            // so it reaches `try_reserve_exact` without overflowing `usize` and returns
            // `MemoryLimitExceeded`.
            let (oom_rows, oom_cols) = oom_acquire_dims();
            assert!(matches!(
                empty_pool.acquire(oom_rows, oom_cols, 1, ElementType::F32),
                Err(RustCvError::MemoryLimitExceeded(_))
            ));
            assert!(empty_pool.is_empty());
        }

        // Explicit `usize` overflow returns `InvalidDimensions` without polluting the pool.
        assert!(matches!(
            empty_pool.acquire(i32::MAX, i32::MAX, 4, ElementType::F32),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(empty_pool.is_empty());

        // An OOM-failing `acquire` on a populated pool must preserve the popped buffer intact.
        let populated = MatPool::new(4);
        let orig_ptr = {
            let m = populated.acquire(8, 8, 3, ElementType::U8).unwrap();
            m.data.as_ptr()
        };
        assert_eq!(populated.len(), 1);
        #[cfg(not(miri))]
        {
            let (oom_rows, oom_cols) = oom_acquire_dims();
            assert!(matches!(
                populated.acquire(oom_rows, oom_cols, 1, ElementType::F32),
                Err(RustCvError::MemoryLimitExceeded(_))
            ));
            assert_eq!(populated.len(), 1);
        }
        assert!(matches!(
            populated.acquire(i32::MAX, i32::MAX, 4, ElementType::F32),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert_eq!(populated.len(), 1);
        let recovered = populated.acquire(8, 8, 3, ElementType::U8).unwrap();
        assert_eq!(recovered.data.as_ptr(), orig_ptr);
    }
}
