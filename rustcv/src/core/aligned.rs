//! Power-of-two aligned heap byte buffer ([`AlignedBuf`]) for SIMD and DMA workloads.
//!
//! ## Design Rationale
//!
//! Rust's standard `Vec<u8>` only guarantees 1-byte base-pointer alignment. While row-stride
//! padding (`Mat::try_new_aligned`) aligns *relative* offsets between scanlines, aligned SIMD
//! loads/stores (`vld*`, AVX2/AVX-512 aligned ops, cache-line prefetching) and hardware DMA /
//! GPU staging engines also require a guaranteed **base-pointer alignment** (`64 B` or `4096 B`).
//!
//! [`AlignedBuf`] provides a minimal, zero-dependency owned byte buffer with:
//! - **Power-of-two alignment enforcement** (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`, or any
//!   valid allocator power of two up to `isize::MAX`).
//! - **Strict provenance zero-capacity representation**: empty buffers store an aligned dangling
//!   pointer created via `std::ptr::without_provenance_mut(align)` rather than allocating on the
//!   heap, preserving Rust slice validity requirements (`NonNull` + aligned) at zero cost.
//! - **Strong exception safety on growth**: [`AlignedBuf::try_resize`] allocates the new buffer
//!   before copying or deallocating the old buffer, leaving `self` intact if allocation fails.
//! - **Steady-state zero-allocation reuse**: shrinking and growing within `capacity()` never
//!   reallocates and zeroes any newly exposed tail bytes deterministically.

use std::alloc::{alloc, alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use crate::error::{Result, RustCvError};

/// Standard 64-byte alignment matching x86 AVX2/AVX-512, ARM64 NEON, and CPU cache lines.
pub const SIMD_ALIGN: usize = 64;

/// Standard 4 KiB page alignment suitable for hardware DMA / GPU staging buffers.
pub const PAGE_ALIGN: usize = 4096;

/// Owned byte buffer whose base pointer is guaranteed to be aligned to a caller-chosen
/// power-of-two boundary (e.g., [`SIMD_ALIGN`] = 64 bytes or [`PAGE_ALIGN`] = 4096 bytes).
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
    align: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation of plain `u8` bytes, matching `Vec<u8>`.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only allow reading immutable `&[u8]` slices with no interior mutability.
unsafe impl Sync for AlignedBuf {}

fn validate_alignment(align: usize) -> Result<()> {
    if !align.is_power_of_two() || align > isize::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "alignment must be a power of two <= isize::MAX, got {align}"
        )));
    }
    Layout::from_size_align(1, align).map_err(|_| {
        RustCvError::InvalidDimensions(format!("alignment {align} exceeds allocator maximum"))
    })?;
    Ok(())
}

fn dangling_aligned(align: usize) -> NonNull<u8> {
    // `align` is guaranteed non-zero and a power of two by `validate_alignment`.
    // Using `without_provenance_mut` preserves strict provenance for zero-capacity slices.
    NonNull::new(std::ptr::without_provenance_mut(align))
        .expect("power-of-two alignment is always non-zero")
}

fn alloc_aligned_zeroed(cap: usize, align: usize) -> Result<NonNull<u8>> {
    let layout = Layout::from_size_align(cap, align).map_err(|_| {
        RustCvError::MemoryLimitExceeded(format!(
            "aligned buffer size {cap} with align {align} exceeds address space limit"
        ))
    })?;
    if cap == 0 {
        return Ok(dangling_aligned(align));
    }
    // SAFETY: `layout.size() == cap > 0` and `layout.align() == align` is a valid power of two.
    let raw = unsafe { alloc_zeroed(layout) };
    NonNull::new(raw).ok_or_else(|| {
        RustCvError::MemoryLimitExceeded(format!(
            "failed to allocate {cap} bytes aligned to {align} bytes"
        ))
    })
}

impl AlignedBuf {
    /// Create an empty buffer configured with power-of-two `align` bytes.
    pub fn new(align: usize) -> Result<Self> {
        validate_alignment(align)?;
        Ok(Self {
            ptr: dangling_aligned(align),
            len: 0,
            cap: 0,
            align,
        })
    }

    /// Allocate an empty buffer with at least `cap` bytes of `align`-aligned capacity.
    pub fn with_capacity(cap: usize, align: usize) -> Result<Self> {
        validate_alignment(align)?;
        let ptr = alloc_aligned_zeroed(cap, align)?;
        Ok(Self {
            ptr,
            len: 0,
            cap,
            align,
        })
    }

    /// Allocate a zero-initialized buffer of `len` bytes aligned to `align`.
    pub fn zeroed(len: usize, align: usize) -> Result<Self> {
        let mut buf = Self::with_capacity(len, align)?;
        buf.len = len;
        Ok(buf)
    }

    /// Allocate a zero-initialized buffer aligned to [`SIMD_ALIGN`] (64 bytes).
    pub fn simd_zeroed(len: usize) -> Result<Self> {
        Self::zeroed(len, SIMD_ALIGN)
    }

    /// Return the active length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the allocated capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Return the guaranteed base-pointer alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Raw pointer to the aligned buffer start.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Mutable raw pointer to the aligned buffer start.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Borrow the active bytes as a slice.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, aligned to `self.align >= 1`, and points to `self.len`
        // initialized bytes (or `self.len == 0` with an aligned dangling pointer).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mutably borrow the active bytes as a slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.len` initialized bytes
        // starting at `self.ptr` (or `self.len == 0` with an aligned dangling pointer).
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Fallibly resize the buffer to `new_len` bytes, zero-initializing any newly exposed bytes
    /// and reusing existing capacity without reallocation whenever `new_len <= capacity()`.
    pub fn try_resize(&mut self, new_len: usize) -> Result<()> {
        // Fast path: reuse existing allocation when `new_len` fits inside `self.cap`.
        // When growing within capacity, zero-fill `[self.len..new_len]` so callers never observe
        // stale bytes left over from a prior larger logical length.
        if new_len <= self.cap {
            if new_len > self.len {
                // SAFETY: `self.len < new_len <= self.cap`, so `[self.len..new_len]` lies
                // strictly within our owned allocation of `self.cap` bytes.
                unsafe {
                    std::ptr::write_bytes(self.ptr.as_ptr().add(self.len), 0, new_len - self.len);
                }
            }
            self.len = new_len;
            return Ok(());
        }

        // Allocate the new buffer before touching `self` to preserve strong exception safety.
        let new_ptr = alloc_aligned_zeroed(new_len, self.align)?;
        if self.len > 0 {
            // SAFETY: Both `self.ptr` (old) and `new_ptr` (fresh allocation) are valid,
            // non-overlapping allocations of at least `self.len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len);
            }
        }
        let old_ptr = self.ptr;
        let old_cap = self.cap;
        self.ptr = new_ptr;
        self.cap = new_len;
        self.len = new_len;
        if old_cap > 0 {
            let old_layout = Layout::from_size_align(old_cap, self.align)
                .expect("existing allocation layout is always valid");
            // SAFETY: `old_ptr` was allocated by the global allocator with `old_layout`.
            unsafe { dealloc(old_ptr.as_ptr(), old_layout) };
        }
        Ok(())
    }

    /// Reset logical length to `0` while keeping allocated capacity for reuse.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        if self.len == 0 {
            return Self {
                ptr: dangling_aligned(self.align),
                len: 0,
                cap: 0,
                align: self.align,
            };
        }
        let layout = Layout::from_size_align(self.len, self.align)
            .expect("cloned length and alignment are already valid");
        // SAFETY: `layout.size() == self.len > 0` and `self.align` is a valid power of two.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        // SAFETY: `self.ptr` has `self.len` initialized bytes and `ptr` is a fresh non-overlapping
        // allocation of `self.len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), ptr.as_ptr(), self.len);
        }
        Self {
            ptr,
            len: self.len,
            cap: self.len,
            align: self.align,
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Layout::from_size_align(self.cap, self.align)
                .expect("existing allocation layout is always valid");
            // SAFETY: `self.ptr` was allocated by the global allocator with `layout` and is never
            // accessed after `Drop`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("align", &self.align)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RustCvError;

    #[test]
    fn aligned_buf_enforces_power_of_two_alignment_and_zero_init() {
        assert!(matches!(
            AlignedBuf::new(0),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            AlignedBuf::new(48),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            AlignedBuf::new(1usize << (usize::BITS - 1)),
            Err(RustCvError::InvalidDimensions(_))
        ));

        let empty = AlignedBuf::new(SIMD_ALIGN).unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.capacity(), 0);
        assert_eq!(empty.alignment(), SIMD_ALIGN);
        assert_eq!(empty.as_ptr().addr() % SIMD_ALIGN, 0);
        assert!(empty.as_slice().is_empty());

        let simd = AlignedBuf::simd_zeroed(1024).unwrap();
        assert_eq!(simd.len(), 1024);
        assert_eq!(simd.as_ptr().addr() % SIMD_ALIGN, 0);
        assert!(simd.iter().all(|&b| b == 0));

        let page = AlignedBuf::zeroed(128, PAGE_ALIGN).unwrap();
        assert_eq!(page.as_ptr().addr() % PAGE_ALIGN, 0);
        assert_eq!(page.len(), 128);
    }

    #[test]
    fn aligned_buf_resize_reuses_capacity_clones_and_rejects_overflow() {
        let mut buf = AlignedBuf::simd_zeroed(256).unwrap();
        buf.as_mut_slice()[..4].copy_from_slice(&[1, 2, 3, 4]);
        let ptr = buf.as_ptr();

        // Shrinking and growing within capacity performs zero reallocation and zeroes exposed tail.
        buf.try_resize(64).unwrap();
        assert_eq!(buf.as_ptr(), ptr);
        assert_eq!(&buf[..4], &[1, 2, 3, 4]);

        buf.try_resize(128).unwrap();
        assert_eq!(buf.as_ptr(), ptr);
        assert!(buf[64..128].iter().all(|&b| b == 0));

        // Growing past capacity preserves prefix and alignment.
        buf.try_resize(1024).unwrap();
        assert_eq!(buf.as_ptr().addr() % SIMD_ALIGN, 0);
        assert_eq!(&buf[..4], &[1, 2, 3, 4]);
        assert!(buf[128..1024].iter().all(|&b| b == 0));

        // Clone preserves data and alignment.
        let cloned = buf.clone();
        assert_eq!(cloned.as_ptr().addr() % SIMD_ALIGN, 0);
        assert_eq!(cloned.as_slice(), buf.as_slice());

        // Extreme size fails cleanly without corrupting existing buffer.
        assert!(matches!(
            buf.try_resize(usize::MAX),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert_eq!(buf.len(), 1024);
        assert_eq!(&buf[..4], &[1, 2, 3, 4]);
    }
}
