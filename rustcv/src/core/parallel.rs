//! Controllable multi-core parallelism for `rustcv` operators (opt-in `parallel` feature).
//!
//! Real-time robotics and embedded control systems often share a single CPU with motion
//! planning, SLAM, and actuator control loops. Unbounded global thread pools can starve
//! time-critical control threads or add synchronization jitter on small frames.
//!
//! This module provides:
//! - [`ParallelConfig`]: Explicit thread cap (`num_threads`), adaptive pixel-count threshold
//!   (`min_pixels`, defaulting to `640 × 480 = 307_200`), and minimum row-stripe height
//!   (`min_rows_per_chunk`, defaulting to `16`).
//! - [`set_parallel_config`] / [`parallel_config`]: Process-wide runtime configuration backed by
//!   a reusable bounded `rayon::ThreadPool` (zero per-frame heap allocations in steady state, and
//!   automatically shared with `rustcv-camera` YUV decoding when the `camera` feature is enabled).
//! - [`ParallelPool`]: Scoped per-pipeline bounded thread pool so concurrent vision pipelines
//!   can enforce independent CPU budgets via [`ParallelPool::install`].
//!
//! When built without `--features parallel` or on `wasm32`, every API compiles cleanly and
//! executes sequentially with zero overhead.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use std::sync::Arc;
#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
use std::sync::Mutex;
use std::sync::{OnceLock, RwLock};

use crate::error::Result;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use crate::error::RustCvError;

/// Number of `u64` words in each persistent per-worker scratch buffer (`49_152` bytes = 48 KiB,
/// 8-byte aligned). Covers 6 rows of 8192 `u8` bytes (2-row fused 5×5 Gaussian blur) and
/// 5 rows of 4096 `u16` elements (`pyr_down_into`) with zero per-frame stack zero-fill or
/// macOS 16 KiB `__chkstk_darwin` stack probes.
pub(crate) const WORKER_SCRATCH_U64S: usize = (6 * 8192) / 8;

/// Byte size of each persistent per-worker scratch buffer (`49_152` bytes = 48 KiB).
#[allow(dead_code)] // Referenced in parallel unit tests and docs.
pub(crate) const WORKER_SCRATCH_BYTES: usize = WORKER_SCRATCH_U64S * 8;

/// Default minimum pixel count (`640 × 480 = 307_200`) required before operators dispatch row
/// stripes across worker threads.
pub const DEFAULT_MIN_PARALLEL_PIXELS: usize = 640 * 480;

/// Default minimum number of rows per parallel stripe to avoid false sharing and excessive
/// work-stealing overhead.
pub const DEFAULT_MIN_ROWS_PER_CHUNK: usize = 16;

/// Runtime configuration controlling multi-core row-striped execution across `rustcv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelConfig {
    /// Maximum worker threads for parallel execution:
    /// - `0`: Use Rayon's default hardware concurrency (or the enclosing [`ParallelPool`] when
    ///   nested inside an active pool).
    /// - `1`: Force strictly single-threaded execution (disables multi-core dispatch).
    /// - `N >= 2`: Execute inside a dedicated bounded `N`-thread pool.
    pub num_threads: usize,
    /// Minimum frame pixel count (`rows * cols`) before multi-core dispatch activates.
    pub min_pixels: usize,
    /// Minimum rows processed per worker stripe (clamped to at least `1`).
    pub min_rows_per_chunk: usize,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ParallelConfig {
    /// Create a default [`ParallelConfig`] (`num_threads = 0`, `min_pixels = 640 * 480`,
    /// `min_rows_per_chunk = 16`).
    pub const fn new() -> Self {
        Self {
            num_threads: 0,
            min_pixels: DEFAULT_MIN_PARALLEL_PIXELS,
            min_rows_per_chunk: DEFAULT_MIN_ROWS_PER_CHUNK,
        }
    }

    /// Cap the worker thread count (`0` = auto, `1` = single-threaded, `N >= 2` = bounded pool).
    pub const fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = num_threads;
        self
    }

    /// Set the minimum image pixel count (`rows * cols`) required to activate parallel dispatch.
    pub const fn with_min_pixels(mut self, min_pixels: usize) -> Self {
        self.min_pixels = min_pixels;
        self
    }

    /// Set the minimum number of rows per parallel stripe.
    pub const fn with_min_rows_per_chunk(mut self, min_rows_per_chunk: usize) -> Self {
        self.min_rows_per_chunk = min_rows_per_chunk;
        self
    }

    /// Returns `true` if a `(rows, cols)` workload should dispatch across multiple threads under
    /// this configuration and the current build's feature flags.
    #[inline]
    pub const fn should_parallelize(self, rows: usize, cols: usize) -> bool {
        if !parallel_enabled() || self.num_threads == 1 {
            return false;
        }
        let min_chunk = if self.min_rows_per_chunk == 0 {
            1
        } else {
            self.min_rows_per_chunk
        };
        if rows < min_chunk.saturating_mul(2) {
            return false;
        }
        rows.saturating_mul(cols) >= self.min_pixels
    }

    /// Computes the row stripe height for a workload with `total_rows` rows.
    #[inline]
    pub const fn chunk_rows(self, total_rows: usize) -> usize {
        if total_rows == 0 {
            return 1;
        }
        let min_chunk = if self.min_rows_per_chunk == 0 {
            1
        } else {
            self.min_rows_per_chunk
        };
        let target_chunks = if self.num_threads >= 2 {
            self.num_threads.saturating_mul(2)
        } else {
            8
        };
        let balanced = total_rows.div_ceil(target_chunks);
        let raw = if balanced > min_chunk {
            balanced
        } else {
            min_chunk
        };
        if raw > total_rows {
            total_rows
        } else {
            raw
        }
    }

    /// Computes a coarse, uniform row stripe height for a workload with `total_rows` rows,
    /// using an explicit `effective_threads` count (avoiding touching Rayon's global pool when
    /// running on [`InlineWorkPool`]).
    #[inline]
    pub(crate) fn chunk_rows_uniform_for(
        self,
        total_rows: usize,
        effective_threads: usize,
    ) -> usize {
        if total_rows == 0 {
            return 1;
        }
        if self.num_threads == 1 {
            return total_rows;
        }
        let min_chunk = self.min_rows_per_chunk.max(1);
        let target_chunks = if self.num_threads >= 2 {
            self.num_threads
        } else {
            effective_threads.max(1)
        };
        let balanced = total_rows.div_ceil(target_chunks);
        balanced.max(min_chunk).min(total_rows)
    }

    /// Computes a fine-grained row stripe height targeting `~4 * effective_threads` stripes
    /// (clamped to `[min_rows_per_chunk.max(1), total_rows]`) for dynamic load balancing on
    /// heterogeneous P+E CPUs (e.g., Apple Silicon, ARM big.LITTLE, Intel hybrid) and non-uniform
    /// per-row workloads such as affine warping or HSV conversion.
    #[cfg(any(all(feature = "parallel", not(target_arch = "wasm32")), test))]
    #[inline]
    pub(crate) fn chunk_rows_dynamic(self, total_rows: usize, effective_threads: usize) -> usize {
        if total_rows == 0 {
            return 1;
        }
        if self.num_threads == 1 {
            return total_rows;
        }
        let min_chunk = self.min_rows_per_chunk.max(1);
        let target_chunks = effective_threads.max(1).saturating_mul(4);
        let balanced = total_rows.div_ceil(target_chunks);
        balanced.max(min_chunk).min(total_rows)
    }

    /// Computes a coarse, uniform row stripe height for a workload with `total_rows` rows.
    ///
    /// Unlike [`Self::chunk_rows`], which targets `~2 * num_threads` stripes for dynamic load
    /// balancing on variable-cost kernels (such as perspective warping), `chunk_rows_uniform`
    /// partitions rows into `~num_threads` coarse stripes (respecting [`Self::min_rows_per_chunk`]).
    /// This avoids excessive 2× work-stealing over-splitting on short (`< 100 µs`), uniform
    /// memory-bound kernels such as color-space conversions and point-wise transforms.
    ///
    /// - When `total_rows == 0`, returns `1`.
    /// - When `self.num_threads == 1`, returns `total_rows` (a single full-height stripe).
    /// - When `self.num_threads >= 2`, divides `total_rows` across `self.num_threads` stripes
    ///   (`div_ceil`), clamped to `[min_rows_per_chunk.max(1), total_rows]`.
    /// - When `self.num_threads == 0` (auto), uses the active Rayon pool's thread count when
    ///   compiled with `--features parallel` (non-`wasm32`), or `1` when sequential.
    #[inline]
    pub fn chunk_rows_uniform(self, total_rows: usize) -> usize {
        let effective = if self.num_threads >= 2 {
            self.num_threads
        } else {
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            {
                if rayon::current_thread_index().is_some() {
                    rayon::current_num_threads().max(1)
                } else {
                    host_logical_cpus()
                }
            }
            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            {
                1
            }
        };
        self.chunk_rows_uniform_for(total_rows, effective)
    }
}

/// Cached logical CPU count of the host machine (queried once via `available_parallelism`).
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn host_logical_cpus() -> usize {
    static CPUS: OnceLock<usize> = OnceLock::new();
    *CPUS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    })
}

/// Returns `true` when `rustcv` is built with `--features parallel` on a multi-threaded target
/// (always `false` on `wasm32` or without the `parallel` feature).
#[inline]
pub const fn parallel_enabled() -> bool {
    cfg!(all(feature = "parallel", not(target_arch = "wasm32")))
}

#[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
#[inline]
const fn to_decode_parallel_config(
    cfg: ParallelConfig,
) -> rustcv_camera::decode::DecodeParallelConfig {
    rustcv_camera::decode::DecodeParallelConfig {
        num_threads: cfg.num_threads,
        min_pixels: cfg.min_pixels,
        min_rows_per_chunk: cfg.min_rows_per_chunk,
    }
}

thread_local! {
    /// Explicit thread-local override active during [`ParallelPool::install`] or inline worker callbacks.
    static SCOPED_CONFIG: Cell<Option<ParallelConfig>> = const { Cell::new(None) };
    /// Immutable per-worker default installed by [`ParallelPool::new`]'s `start_handler` so
    /// tasks stolen across sibling worker threads inside `install` keep the pool's exact config.
    static WORKER_CONFIG: Cell<Option<ParallelConfig>> = const { Cell::new(None) };
    /// `true` on worker threads owned by a `rustcv` bounded pool (`ParallelPool` or global pool).
    static IN_RUSTCV_POOL: Cell<bool> = const { Cell::new(false) };
    /// `true` while executing inside an [`InlineWorkPool`] worker callback so nested calls
    /// run sequentially inline without blocking on `dispatch_lock`.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    static IN_INLINE_WORKER: Cell<bool> = const { Cell::new(false) };
    /// Scoped [`InlineWorkPool`] active during [`ParallelPool::install`] on the calling thread.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    static SCOPED_INLINE_POOL: RefCell<Option<Arc<inline_pool::InlineWorkPool>>> =
        const { RefCell::new(None) };
    /// Per-worker [`InlineWorkPool`] installed inside `ParallelPool`'s Rayon `start_handler`.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    static WORKER_INLINE_POOL: RefCell<Option<Arc<inline_pool::InlineWorkPool>>> =
        const { RefCell::new(None) };
    /// Reusable 48 KiB fallback scratch buffer for sequential/contended worker-tile paths.
    static FALLBACK_SCRATCH: RefCell<Option<Box<[u64]>>> = const { RefCell::new(None) };
}

/// Pure-Rust, zero-dependency, cross-platform caller-participating adaptive spin-then-park
/// thread pool (`InlineWorkPool`).
///
/// Key properties matching/exceeding native `oneTBB` on short CV kernels (`20–300 µs`):
/// - Spawns strictly `N - 1` persistent OS worker threads (`rustcv-inline-{idx}`); the calling
///   thread executes inline as `worker_id = 0` (`<= N` total concurrent threads, 0 oversubscription).
/// - Adaptive ~2 ms user-space `spin_loop()` keep-alive (`< 1.5 µs` hot wakeup, 0 syscalls in
///   pipelines) before sleeping on a `Condvar` (0% idle CPU).
/// - Pre-allocates `N` disjoint 48 KiB (`u64`-aligned) scratch buffers once at construction
///   (0 steady-state heap allocations, 0 per-frame stack zero-fill, 0 macOS 16 KiB stack probes).
/// - Pure safe-provenance Rust (zero C FFI, 100% Miri-verifiable with `-Zmiri-strict-provenance`).
/// - Deadlock-free concurrent caller & nested-call fallback + `catch_unwind`/`resume_unwind`
///   panic propagation.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub(crate) mod inline_pool {
    use std::any::Any;
    use std::cell::UnsafeCell;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;
    #[cfg(not(miri))]
    use std::time::{Duration, Instant};

    use super::{
        ParallelConfig, ScopedConfigGuard, IN_INLINE_WORKER, IN_RUSTCV_POOL, WORKER_SCRATCH_U64S,
    };

    /// Maximum supported worker count (fits within the 16-bit `active_workers` field in `gen_and_active`).
    const MAX_INLINE_THREADS: usize = 16_384;

    /// User-space spin keep-alive duration before workers park on the `Condvar` (2 ms keeps
    /// multi-stage CV pipelines hot in user space at `< 1.5 µs` wakeup with 0 syscalls, while
    /// idle pools still drop to 0% CPU after 2 ms).
    #[cfg(not(miri))]
    const SPIN_KEEPALIVE_MICROS: u64 = 2_000;

    /// Bit shift separating the 48-bit dispatch generation from the 16-bit `active_workers` count.
    const GEN_SHIFT: u32 = 16;

    /// Mask extracting the `active_workers` count from `gen_and_active`.
    const ACTIVE_MASK: u64 = (1u64 << GEN_SHIFT) - 1;

    /// Packs `(generation, active_workers)` into a single atomic `u64` word.
    #[inline]
    const fn pack_gen_active(generation: u64, active_workers: usize) -> u64 {
        (generation << GEN_SHIFT) | ((active_workers as u64) & ACTIVE_MASK)
    }

    /// Cache-line-aligned wrapper eliminating false sharing between hot pool atomics.
    #[repr(align(64))]
    struct CachePadded<T>(T);

    /// Shared wakeup state packed onto a single cache line so idle spinning workers perform
    /// exactly one L1 cache-line read per iteration to check both new jobs and shutdown.
    #[repr(align(64))]
    struct WakeState {
        gen_and_active: AtomicU64,
        shutdown: AtomicBool,
    }

    /// Type-erased synchronous job descriptor written strictly under `dispatch_lock`.
    #[derive(Clone, Copy)]
    struct JobDescriptor {
        trampoline: unsafe fn(*const (), usize, &mut [u64]),
        ctx: *const (),
    }

    unsafe fn noop_trampoline(_ctx: *const (), _worker_id: usize, _scratch: &mut [u64]) {}

    impl JobDescriptor {
        const fn empty() -> Self {
            Self {
                trampoline: noop_trampoline,
                ctx: ptr::null(),
            }
        }
    }

    struct InlineJobCtx<'a, F> {
        func: &'a F,
        cfg: ParallelConfig,
        panicked: AtomicBool,
        panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    }

    struct InlineWorkerGuard {
        prev: bool,
    }

    impl InlineWorkerGuard {
        #[inline]
        fn enter() -> Self {
            Self {
                prev: IN_INLINE_WORKER.with(|flag| flag.replace(true)),
            }
        }
    }

    impl Drop for InlineWorkerGuard {
        #[inline]
        fn drop(&mut self) {
            let _ = IN_INLINE_WORKER.try_with(|flag| flag.set(self.prev));
        }
    }

    struct InlinePoolInner {
        total_threads: usize,
        dispatch_lock: CachePadded<AtomicBool>,
        wake: WakeState,
        remaining: CachePadded<AtomicUsize>,
        /// Bitmask of parked background workers with `worker_id < 64` (avoids waking inactive
        /// workers on smaller dispatches such as 4-worker `640×480` frames).
        parked_mask: CachePadded<AtomicU64>,
        /// Count of parked background workers with `worker_id >= 64`.
        parked_overflow: CachePadded<AtomicUsize>,
        sleep_mu: Mutex<()>,
        sleep_cv: Condvar,
        job: UnsafeCell<JobDescriptor>,
        scratches: Box<[UnsafeCell<Box<[u64]>>]>,
    }

    // SAFETY:
    // - `job` is written exclusively by the single thread holding `dispatch_lock`, published via
    //   a `SeqCst` store to `wake.gen_and_active`, read only by participating workers (`id < active`)
    //   after an `Acquire` load of `wake.gen_and_active`, and cleared only after `remaining == 0`
    //   (`Acquire`, paired with every worker's `Release` decrement).
    // - Each `scratches[id]` is mutably borrowed exclusively by `worker_id == id` during a single
    //   synchronized job dispatch (`0` for the caller, `1..active` for background workers).
    //   No two threads ever alias the same `scratches[id]`.
    unsafe impl Send for InlinePoolInner {}
    unsafe impl Sync for InlinePoolInner {}

    /// Type-erased trampoline invoking `InlineJobCtx<'_, F>` for `worker_id`.
    ///
    /// # Safety
    ///
    /// `ctx_ptr` must point to a live `InlineJobCtx<'_, F>` on the caller's stack frame that
    /// outlives `DispatchGuard::drop` (which waits for `remaining == 0`). `scratch` must be the
    /// disjoint buffer owned exclusively by `worker_id` for the current dispatch.
    unsafe fn job_trampoline<F>(ctx_ptr: *const (), worker_id: usize, scratch: &mut [u64])
    where
        F: Fn(usize, &mut [u64]) + Sync,
    {
        // SAFETY: `ctx_ptr` stays valid as a shared reference until `remaining` reaches 0.
        let ctx = unsafe { &*ctx_ptr.cast::<InlineJobCtx<'_, F>>() };
        if ctx.panicked.load(Ordering::Relaxed) {
            return;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _worker_guard = InlineWorkerGuard::enter();
            let _cfg_guard = ScopedConfigGuard::enter(ctx.cfg);
            (ctx.func)(worker_id, scratch);
        }));
        if let Err(payload) = result {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let mut slot = ctx.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }));
            ctx.panicked.store(true, Ordering::Release);
        }
    }

    /// Persistent background worker thread loop (`worker_id ∈ 1..total_threads`).
    fn worker_loop(inner: Arc<InlinePoolInner>, worker_id: usize) {
        let _ = IN_RUSTCV_POOL.try_with(|flag| flag.set(true));
        let _ = IN_INLINE_WORKER.try_with(|flag| flag.set(true));

        let mut my_gen = 0u64;
        loop {
            let mut spins = 0u32;
            #[cfg(not(miri))]
            let mut deadline: Option<Instant> = None;
            let mut next_word: Option<u64> = None;

            loop {
                let word = inner.wake.gen_and_active.load(Ordering::Acquire);
                let cur_gen = word >> GEN_SHIFT;
                if cur_gen != my_gen {
                    next_word = Some(word);
                    break;
                }
                if inner.wake.shutdown.load(Ordering::Acquire) {
                    return;
                }
                #[cfg(miri)]
                {
                    spins += 1;
                    if spins >= 4 {
                        break;
                    }
                    std::thread::yield_now();
                }
                #[cfg(not(miri))]
                {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins & 255 == 0 {
                        let now = Instant::now();
                        let dl = *deadline.get_or_insert_with(|| {
                            now + Duration::from_micros(SPIN_KEEPALIVE_MICROS)
                        });
                        if now >= dl {
                            break;
                        }
                    }
                }
            }

            if let Some(word) = next_word {
                let cur_gen = word >> GEN_SHIFT;
                let active = (word & ACTIVE_MASK) as usize;
                my_gen = cur_gen;
                if worker_id < active {
                    // SAFETY: Caller published `job` via `SeqCst` store to `gen_and_active`
                    // before waking us, holds `dispatch_lock` until `remaining == 0`, and assigns
                    // `scratches[worker_id]` exclusively to this `worker_id`.
                    let desc = unsafe { *inner.job.get() };
                    let scratch = unsafe { &mut *inner.scratches[worker_id].get() };
                    unsafe {
                        (desc.trampoline)(desc.ctx, worker_id, scratch);
                    }
                    inner.remaining.0.fetch_sub(1, Ordering::Release);
                }
                continue;
            }

            // Adaptive spin window expired: sleep on Condvar using SeqCst zero-lost-wakeup protocol.
            let mut guard = inner.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
            if worker_id < 64 {
                inner
                    .parked_mask
                    .0
                    .fetch_or(1u64 << worker_id, Ordering::SeqCst);
            } else {
                inner.parked_overflow.0.fetch_add(1, Ordering::SeqCst);
            }
            loop {
                if inner.wake.shutdown.load(Ordering::SeqCst) {
                    break;
                }
                let word = inner.wake.gen_and_active.load(Ordering::SeqCst);
                let cur_gen = word >> GEN_SHIFT;
                if cur_gen != my_gen {
                    let active = (word & ACTIVE_MASK) as usize;
                    if worker_id < active {
                        break;
                    }
                    // Inactive for this dispatch: advance generation and stay parked.
                    my_gen = cur_gen;
                }
                guard = inner
                    .sleep_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if worker_id < 64 {
                inner
                    .parked_mask
                    .0
                    .fetch_and(!(1u64 << worker_id), Ordering::Relaxed);
            } else {
                inner.parked_overflow.0.fetch_sub(1, Ordering::Relaxed);
            }
            drop(guard);
        }
    }

    /// RAII guard waiting for all participating background workers before releasing `job` and
    /// `dispatch_lock`.
    struct DispatchGuard<'a> {
        inner: &'a InlinePoolInner,
    }

    impl Drop for DispatchGuard<'_> {
        #[inline]
        fn drop(&mut self) {
            let mut spins = 0u32;
            while self.inner.remaining.0.load(Ordering::Acquire) != 0 {
                #[cfg(miri)]
                {
                    let _ = &mut spins;
                    std::thread::yield_now();
                }
                #[cfg(not(miri))]
                {
                    if spins < 200_000 {
                        std::hint::spin_loop();
                        spins = spins.wrapping_add(1);
                    } else {
                        spins = spins.wrapping_add(1);
                        if spins & 1023 == 0 {
                            std::thread::yield_now();
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                }
            }
            // SAFETY: All participating workers have decremented `remaining` (`Release`),
            // synchronized with our `Acquire` load above, so no worker references `job` or `ctx`.
            unsafe {
                *self.inner.job.get() = JobDescriptor::empty();
            }
            self.inner.dispatch_lock.0.store(false, Ordering::Release);
        }
    }

    /// Pure-Rust caller-participating thread pool with `total_threads - 1` persistent workers
    /// and `total_threads` pre-allocated 48 KiB scratch buffers.
    pub(crate) struct InlineWorkPool {
        inner: Arc<InlinePoolInner>,
        handles: Vec<JoinHandle<()>>,
    }

    impl InlineWorkPool {
        /// Creates and eagerly initializes an [`InlineWorkPool`] with `num_threads` total
        /// concurrent participants (`1` caller + `num_threads - 1` background workers).
        pub(crate) fn new(num_threads: usize) -> std::io::Result<Self> {
            let total_threads = num_threads.clamp(1, MAX_INLINE_THREADS);
            let scratches: Box<[UnsafeCell<Box<[u64]>>]> = (0..total_threads)
                .map(|_| UnsafeCell::new(vec![0u64; WORKER_SCRATCH_U64S].into_boxed_slice()))
                .collect();
            let inner = Arc::new(InlinePoolInner {
                total_threads,
                dispatch_lock: CachePadded(AtomicBool::new(false)),
                wake: WakeState {
                    gen_and_active: AtomicU64::new(0),
                    shutdown: AtomicBool::new(false),
                },
                remaining: CachePadded(AtomicUsize::new(0)),
                parked_mask: CachePadded(AtomicU64::new(0)),
                parked_overflow: CachePadded(AtomicUsize::new(0)),
                sleep_mu: Mutex::new(()),
                sleep_cv: Condvar::new(),
                job: UnsafeCell::new(JobDescriptor::empty()),
                scratches,
            });

            let mut handles = Vec::with_capacity(total_threads.saturating_sub(1));
            for worker_id in 1..total_threads {
                let inner_bg = Arc::clone(&inner);
                let builder =
                    std::thread::Builder::new().name(format!("rustcv-inline-{worker_id}"));
                match builder.spawn(move || worker_loop(inner_bg, worker_id)) {
                    Ok(h) => handles.push(h),
                    Err(err) => {
                        inner.wake.shutdown.store(true, Ordering::SeqCst);
                        {
                            let _g = inner.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
                            inner.sleep_cv.notify_all();
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                        return Err(err);
                    }
                }
            }

            Ok(Self { inner, handles })
        }

        /// Returns the total thread capacity (including the calling thread).
        #[inline]
        pub(crate) fn num_threads(&self) -> usize {
            self.inner.total_threads
        }

        /// Executes `f(worker_id, scratch_u64)` across `requested_workers.clamp(1, total_threads)`
        /// participants, running `worker_id = 0` inline on the calling thread.
        ///
        /// Nested calls inside an active worker or concurrent callers contending on `dispatch_lock`
        /// fall back cleanly to sequential inline execution using the thread-local fallback scratch
        /// buffer (100% deadlock-free). Any panic on the caller or a background worker is caught and
        /// re-thrown on the calling thread after all participants finish.
        #[inline]
        pub(crate) fn execute<F>(&self, requested_workers: usize, cfg: ParallelConfig, f: F)
        where
            F: Fn(usize, &mut [u64]) + Sync,
        {
            if requested_workers == 0 {
                return;
            }
            let active_workers = requested_workers.min(self.inner.total_threads);
            let nested = IN_INLINE_WORKER.with(std::cell::Cell::get);
            let acquired = !nested
                && self
                    .inner
                    .dispatch_lock
                    .0
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok();

            if !acquired {
                // Contended external caller or nested worker call: run sequentially inline while
                // marking `IN_INLINE_WORKER` so nested calls stay sequential and avoid re-entering
                // `FALLBACK_SCRATCH`.
                let _worker_guard = InlineWorkerGuard::enter();
                let _cfg_guard = ScopedConfigGuard::enter(cfg);
                super::with_fallback_scratch_u64(|scratch| f(0, scratch));
                return;
            }

            if active_workers <= 1 {
                // Fast single-worker path reusing `scratches[0]` with zero wakeups.
                struct LockRelease<'a>(&'a AtomicBool);
                impl Drop for LockRelease<'_> {
                    #[inline]
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _release = LockRelease(&self.inner.dispatch_lock.0);
                let _worker_guard = InlineWorkerGuard::enter();
                let _cfg_guard = ScopedConfigGuard::enter(cfg);
                // SAFETY: Caller holds `dispatch_lock`, so `scratches[0]` is uniquely borrowed.
                let scratch = unsafe { &mut *self.inner.scratches[0].get() };
                f(0, scratch);
                return;
            }

            let ctx = InlineJobCtx {
                func: &f,
                cfg,
                panicked: AtomicBool::new(false),
                panic_payload: Mutex::new(None),
            };
            let ctx_ptr = (&ctx as *const InlineJobCtx<'_, F>).cast::<()>();
            let next_gen = (self.inner.wake.gen_and_active.load(Ordering::Relaxed) >> GEN_SHIFT)
                .wrapping_add(1);

            // SAFETY: Caller holds `dispatch_lock` and `remaining` is 0 from the prior dispatch.
            unsafe {
                *self.inner.job.get() = JobDescriptor {
                    trampoline: job_trampoline::<F>,
                    ctx: ctx_ptr,
                };
            }
            self.inner
                .remaining
                .0
                .store(active_workers - 1, Ordering::Relaxed);
            self.inner
                .wake
                .gen_and_active
                .store(pack_gen_active(next_gen, active_workers), Ordering::SeqCst);

            // Zero-syscall hot path: only lock & notify if a *participating* background worker
            // (`1..active_workers`) is actually parked, avoiding waking idle E-core workers on
            // smaller dispatches.
            let needed_mask = if active_workers >= 64 {
                !1u64
            } else {
                ((1u64 << active_workers) - 1) & !1u64
            };
            let need_wake = (self.inner.parked_mask.0.load(Ordering::SeqCst) & needed_mask) != 0
                || (active_workers > 64 && self.inner.parked_overflow.0.load(Ordering::SeqCst) > 0);
            if need_wake {
                let _g = self
                    .inner
                    .sleep_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.inner.sleep_cv.notify_all();
            }

            let guard = DispatchGuard { inner: &self.inner };

            // Caller participates immediately inline as `worker_id = 0` on the hot P-core.
            // SAFETY: Caller holds `dispatch_lock` and is the unique owner of `scratches[0]`.
            let scratch0 = unsafe { &mut *self.inner.scratches[0].get() };
            unsafe {
                job_trampoline::<F>(ctx_ptr, 0, scratch0);
            }

            // Wait for all background workers and release `dispatch_lock` BEFORE reading `ctx`.
            drop(guard);

            if ctx.panicked.load(Ordering::Acquire) {
                let payload = ctx
                    .panic_payload
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(p) = payload {
                    resume_unwind(p);
                }
            }
        }
    }

    impl Drop for InlineWorkPool {
        fn drop(&mut self) {
            self.inner.wake.shutdown.store(true, Ordering::SeqCst);
            {
                let _g = self
                    .inner
                    .sleep_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.inner.sleep_cv.notify_all();
            }
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }
}

/// Invokes `f` with a reusable 48 KiB `u64`-aligned scratch buffer on sequential/contended paths.
///
/// Steady-state calls incur 0 heap allocations. Nested re-entrant calls on the same thread fall
/// back cleanly to a temporary local allocation.
#[inline]
fn with_fallback_scratch_u64<R, F: FnOnce(&mut [u64]) -> R>(f: F) -> R {
    FALLBACK_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let buf =
                guard.get_or_insert_with(|| vec![0u64; WORKER_SCRATCH_U64S].into_boxed_slice());
            return f(buf);
        }
        let mut temp = vec![0u64; WORKER_SCRATCH_U64S];
        f(&mut temp)
    })
}

/// Lazily initialized global [`InlineWorkPool`] sized to `host_logical_cpus()` for
/// `num_threads == 0` auto dispatches.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn global_inline_pool() -> &'static inline_pool::InlineWorkPool {
    static GLOBAL_INLINE: OnceLock<inline_pool::InlineWorkPool> = OnceLock::new();
    GLOBAL_INLINE.get_or_init(|| {
        inline_pool::InlineWorkPool::new(host_logical_cpus()).unwrap_or_else(|_| {
            inline_pool::InlineWorkPool::new(1).expect("1-thread InlineWorkPool cannot fail")
        })
    })
}

/// Scales worker concurrency with frame work (`~1 worker per 76_800 px`, min `2`) when
/// `num_threads == 0` so short `640×480` kernels stay on 4 P-cores without waking slower E-cores,
/// while `1280×720+` frames utilize all logical cores.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn auto_workers_for_work(work_pixels: usize, pool_threads: usize, max_tasks: usize) -> usize {
    if max_tasks == 0 {
        return 0;
    }
    let scaled = (work_pixels / 76_800).max(2);
    scaled.min(pool_threads.max(1)).min(max_tasks)
}

/// Crate-private raw mutable byte pointer wrapper for strictly disjoint parallel stripe writes.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
impl SendMutPtr {
    #[inline]
    fn as_ptr(self) -> *mut u8 {
        self.0
    }
}

// SAFETY: `SendMutPtr` is only constructed inside `core::parallel` immediately before a
// synchronous parallel dispatch (`InlineWorkPool::execute`) where every worker mutates strictly
// disjoint byte ranges proven by monotonic chunk indices or `AtomicUsize::fetch_add(1)`. The
// backing slice stays exclusively borrowed for the full call.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
unsafe impl Send for SendMutPtr {}
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
unsafe impl Sync for SendMutPtr {}

struct ScopedConfigGuard {
    prev: Option<ParallelConfig>,
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    prev_decode: Option<rustcv_camera::decode::DecodeParallelConfig>,
}

impl ScopedConfigGuard {
    fn enter(cfg: ParallelConfig) -> Self {
        let prev = SCOPED_CONFIG.with(|cell| cell.replace(Some(cfg)));
        #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
        let prev_decode =
            rustcv_camera::decode::enter_scoped_decode_config(to_decode_parallel_config(cfg));
        Self {
            prev,
            #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
            prev_decode,
        }
    }
}

impl Drop for ScopedConfigGuard {
    fn drop(&mut self) {
        let _ = SCOPED_CONFIG.try_with(|cell| cell.set(self.prev));
        #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
        rustcv_camera::decode::restore_scoped_decode_config(self.prev_decode);
    }
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
struct ScopedInlinePoolRestoreOnDrop {
    active: bool,
    prev: Option<Arc<inline_pool::InlineWorkPool>>,
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
impl ScopedInlinePoolRestoreOnDrop {
    #[inline]
    fn enter(pool: Option<Arc<inline_pool::InlineWorkPool>>) -> Self {
        if let Some(p) = pool {
            let prev = SCOPED_INLINE_POOL.with(|cell| cell.borrow_mut().replace(p));
            Self { active: true, prev }
        } else {
            Self {
                active: false,
                prev: None,
            }
        }
    }
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
impl Drop for ScopedInlinePoolRestoreOnDrop {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            let _ = SCOPED_INLINE_POOL.try_with(|cell| {
                *cell.borrow_mut() = self.prev.take();
            });
        }
    }
}

struct GlobalParallelState {
    config: ParallelConfig,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pool: Option<Arc<rayon::ThreadPool>>,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    inline_pool: Option<Arc<inline_pool::InlineWorkPool>>,
}

/// Lock-free seqlock mirror of the process-wide [`ParallelConfig`].
///
/// # Synchronization & Memory Ordering Protocol
///
/// Every writer holds [`global_state_lock`]'s exclusive write guard, guaranteeing strict
/// single-writer mutual exclusion while updating these atomics:
///
/// 1. The writer advances `GLOBAL_CONFIG_SEQ` from even (`2k`) to odd (`2k + 1`) with
///    `Ordering::Relaxed` and issues `fence(Ordering::Release)` before storing the three
///    `AtomicUsize` fields (`Ordering::Relaxed`).
/// 2. Once all three field stores complete, the writer publishes `2k + 2` with
///    `Ordering::Release`.
///
/// Readers take an untorn snapshot without acquiring `GLOBAL_STATE`'s `RwLock`:
///
/// 1. Load `seq1 = GLOBAL_CONFIG_SEQ.load(Ordering::Acquire)` and spin while odd. This
///    synchronizes-with the writer's final `Ordering::Release` store of `2k`, preventing
///    stale pre-`2k` field values from being read.
/// 2. Load `num_threads`, `min_pixels`, and `min_rows_per_chunk` with `Ordering::Relaxed`
///    (all accesses are atomic, so concurrent writes are data-race-free under the Rust/C++11
///    memory model and Miri).
/// 3. Issue `fence(Ordering::Acquire)` and re-read `seq2 = GLOBAL_CONFIG_SEQ.load(Ordering::Relaxed)`.
///    If any field load read a value written after a concurrent writer's `fence(Ordering::Release)`,
///    that release fence synchronizes-with this acquire fence, guaranteeing `seq2` observes the
///    odd (or later) sequence number and forces a retry.
/// 4. When `seq1 == seq2`, the returned [`ParallelConfig`] is a consistent, untorn snapshot.
static GLOBAL_CONFIG_SEQ: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_MIN_PIXELS: AtomicUsize = AtomicUsize::new(DEFAULT_MIN_PARALLEL_PIXELS);
static GLOBAL_MIN_ROWS_PER_CHUNK: AtomicUsize = AtomicUsize::new(DEFAULT_MIN_ROWS_PER_CHUNK);

/// Publishes `config` to the lock-free global mirror.
///
/// Caller MUST hold `global_state_lock().write()` so at most one writer updates
/// `GLOBAL_CONFIG_SEQ` at any time.
#[inline]
fn publish_global_config_lock_free(config: ParallelConfig) {
    let seq = GLOBAL_CONFIG_SEQ.load(Ordering::Relaxed);
    debug_assert_eq!(seq & 1, 0, "seqlock sequence must be even before write");
    GLOBAL_CONFIG_SEQ.store(seq.wrapping_add(1), Ordering::Relaxed);
    fence(Ordering::Release);
    GLOBAL_NUM_THREADS.store(config.num_threads, Ordering::Relaxed);
    GLOBAL_MIN_PIXELS.store(config.min_pixels, Ordering::Relaxed);
    GLOBAL_MIN_ROWS_PER_CHUNK.store(config.min_rows_per_chunk, Ordering::Relaxed);
    GLOBAL_CONFIG_SEQ.store(seq.wrapping_add(2), Ordering::Release);
}

/// Reads an untorn snapshot of the process-wide [`ParallelConfig`] without locking `GLOBAL_STATE`.
#[inline]
fn load_global_config_lock_free() -> ParallelConfig {
    loop {
        let seq1 = GLOBAL_CONFIG_SEQ.load(Ordering::Acquire);
        if seq1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let num_threads = GLOBAL_NUM_THREADS.load(Ordering::Relaxed);
        let min_pixels = GLOBAL_MIN_PIXELS.load(Ordering::Relaxed);
        let min_rows_per_chunk = GLOBAL_MIN_ROWS_PER_CHUNK.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let seq2 = GLOBAL_CONFIG_SEQ.load(Ordering::Relaxed);
        if seq1 == seq2 {
            return ParallelConfig {
                num_threads,
                min_pixels,
                min_rows_per_chunk,
            };
        }
        std::hint::spin_loop();
    }
}

static GLOBAL_STATE: OnceLock<RwLock<GlobalParallelState>> = OnceLock::new();

fn global_state_lock() -> &'static RwLock<GlobalParallelState> {
    GLOBAL_STATE.get_or_init(|| {
        RwLock::new(GlobalParallelState {
            config: ParallelConfig::new(),
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            pool: None,
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            inline_pool: None,
        })
    })
}

#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
fn config_update_lock() -> &'static Mutex<()> {
    static LOCK: Mutex<()> = Mutex::new(());
    &LOCK
}

#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
fn set_parallel_config_non_parallel_with<F>(config: ParallelConfig, sync_decode: F) -> Result<()>
where
    F: FnOnce(ParallelConfig) -> Result<()>,
{
    let _update_guard = config_update_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // Synchronize decode configuration outside `global_state_lock()` so concurrent readers
    // never block on thread-pool creation/teardown and errors leave `GLOBAL_STATE` untouched.
    sync_decode(config)?;
    let mut write = global_state_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    write.config = config;
    publish_global_config_lock_free(config);
    Ok(())
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn build_inline_pool(num_threads: usize) -> Result<Arc<inline_pool::InlineWorkPool>> {
    inline_pool::InlineWorkPool::new(num_threads)
        .map(Arc::new)
        .map_err(|err| {
            RustCvError::Io(std::io::Error::other(format!(
                "failed to create rustcv inline work pool ({num_threads} threads): {err}"
            )))
        })
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn build_rayon_pool(
    num_threads: usize,
    worker_config: Option<ParallelConfig>,
    worker_inline_pool: Option<Arc<inline_pool::InlineWorkPool>>,
) -> Result<Arc<rayon::ThreadPool>> {
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    let decode_worker_cfg = worker_config.map(to_decode_parallel_config);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|idx| format!("rustcv-worker-{idx}"))
        .start_handler(move |_| {
            let _ = IN_RUSTCV_POOL.try_with(|flag| flag.set(true));
            if let Some(cfg) = worker_config {
                let _ = WORKER_CONFIG.try_with(|cell| cell.set(Some(cfg)));
            }
            if let Some(ref inline_p) = worker_inline_pool {
                let _ = WORKER_INLINE_POOL.try_with(|cell| {
                    *cell.borrow_mut() = Some(Arc::clone(inline_p));
                });
            }
            #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
            rustcv_camera::decode::set_worker_decode_config(decode_worker_cfg, true);
        })
        .build()
        .map(Arc::new)
        .map_err(|err| {
            RustCvError::Io(std::io::Error::other(format!(
                "failed to create rustcv thread pool ({num_threads} threads): {err}"
            )))
        })?;

    // Prime every worker thread so OS thread boot, `start_handler`, and `crossbeam_epoch` TLS
    // registration (`Stealer::steal()` / `Injector::steal()`) complete non-blockingly before
    // returning, guaranteeing 0 steady-state heap allocations from the very first frame without
    // violating Rayon's sleep/wake protocol.
    pool.broadcast(|_| {});
    let actual_threads = pool.current_num_threads();
    if actual_threads >= 2 {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        pool.install(|| (0..actual_threads * 4).into_par_iter().for_each(|_| {}));
    }

    Ok(pool)
}

/// Returns the active [`ParallelConfig`] (respecting any enclosing [`ParallelPool::install`]
/// scope or worker thread default, otherwise reading the process-wide configuration via the
/// lock-free atomic mirror).
#[inline]
pub fn parallel_config() -> ParallelConfig {
    if let Some(scoped) = SCOPED_CONFIG.with(Cell::get) {
        return scoped;
    }
    if let Some(worker) = WORKER_CONFIG.with(Cell::get) {
        return worker;
    }
    load_global_config_lock_free()
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn set_parallel_config_with_builder<F>(config: ParallelConfig, mut build_pool: F) -> Result<()>
where
    F: FnMut(usize) -> Result<Arc<rayon::ThreadPool>>,
{
    let lock = global_state_lock();
    let mut built_pool: Option<Arc<rayon::ThreadPool>> = None;
    let mut built_inline: Option<Arc<inline_pool::InlineWorkPool>> = None;

    let (old_pool, old_inline, old_decode_pool) = loop {
        if config.num_threads >= 2 && (built_pool.is_none() || built_inline.is_none()) {
            let already_matches = {
                let read = lock.read().unwrap_or_else(|e| e.into_inner());
                read.pool.is_some()
                    && read.inline_pool.is_some()
                    && read.config.num_threads == config.num_threads
            };
            if !already_matches {
                // Construct any new pools outside the write lock so failures leave global
                // state and the lock-free mirror completely untouched.
                if built_pool.is_none() {
                    built_pool = Some(build_pool(config.num_threads)?);
                }
                if built_inline.is_none() {
                    built_inline = Some(build_inline_pool(config.num_threads)?);
                }
            }
        }

        let mut write = lock.write().unwrap_or_else(|e| e.into_inner());
        if config.num_threads >= 2 {
            if write.pool.is_some()
                && write.inline_pool.is_some()
                && write.config.num_threads == config.num_threads
            {
                write.config = config;
                publish_global_config_lock_free(config);
                #[cfg(feature = "camera")]
                let old_dec = rustcv_camera::decode::sync_decode_parallel_pool(
                    to_decode_parallel_config(config),
                    write.pool.as_ref().map(Arc::clone),
                );
                #[cfg(not(feature = "camera"))]
                let old_dec: Option<Arc<rayon::ThreadPool>> = None;
                // Drop any speculatively built duplicate pools outside the write lock.
                break (built_pool, built_inline, old_dec);
            }
            if let (Some(pool), Some(inline_p)) = (built_pool.take(), built_inline.take()) {
                #[cfg(feature = "camera")]
                let old_dec = rustcv_camera::decode::sync_decode_parallel_pool(
                    to_decode_parallel_config(config),
                    Some(Arc::clone(&pool)),
                );
                #[cfg(not(feature = "camera"))]
                let old_dec: Option<Arc<rayon::ThreadPool>> = None;
                let replaced = write.pool.replace(pool);
                let replaced_inline = write.inline_pool.replace(inline_p);
                write.config = config;
                publish_global_config_lock_free(config);
                break (replaced, replaced_inline, old_dec);
            }
            // Another thread replaced/removed the matching pool between read and write lock;
            // drop the write lock and construct the pool outside the lock.
            drop(write);
            continue;
        }

        let replaced = write.pool.take();
        let replaced_inline = write.inline_pool.take();
        write.config = config;
        publish_global_config_lock_free(config);
        #[cfg(feature = "camera")]
        let old_dec = rustcv_camera::decode::sync_decode_parallel_pool(
            to_decode_parallel_config(config),
            None,
        );
        #[cfg(not(feature = "camera"))]
        let old_dec: Option<Arc<rayon::ThreadPool>> = None;
        break (replaced, replaced_inline, old_dec);
    };

    // Drop any replaced or unused pools strictly outside all locks.
    drop(old_decode_pool);
    drop(old_inline);
    drop(old_pool);
    Ok(())
}

/// Updates the active process-wide [`ParallelConfig`], creating or releasing the bounded worker
/// pool when `num_threads >= 2` and synchronizing `rustcv-camera` YUV decode parallelism.
///
/// Strong exception safety: if OS thread pool creation fails, the previous configuration,
/// lock-free mirror, and worker pool remain active unchanged.
///
/// # Errors
///
/// Returns [`crate::error::RustCvError::Io`] if the OS rejects creating the requested worker
/// threads under `--features parallel`.
pub fn set_parallel_config(config: ParallelConfig) -> Result<()> {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        set_parallel_config_with_builder(config, |n| build_rayon_pool(n, None, None))?;
    }

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    {
        set_parallel_config_non_parallel_with(config, |cfg| {
            #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
            {
                rustcv_camera::decode::set_decode_parallel_config(to_decode_parallel_config(cfg))?;
            }
            #[cfg(not(all(feature = "camera", not(target_arch = "wasm32"))))]
            let _ = cfg;
            Ok(())
        })?;
    }

    Ok(())
}

/// Scoped, reusable bounded worker pool for isolating a specific vision pipeline's CPU budget.
///
/// Constructing a [`ParallelPool`] once at startup and calling [`Self::install`] on each frame
/// incurs **zero steady-state heap allocations** and guarantees that parallel operators (and
/// `rustcv-camera` YUV decoders) inside `op` respect this pool's thread count and threshold
/// without mutating process-wide settings.
///
/// # Nesting and External Rayon Pools
///
/// - Calling [`ParallelPool::install`] with `num_threads >= 2` executes inside that pool's
///   dedicated workers (even when nested inside another pool or an external Rayon pool), and
///   every worker thread inherits this pool's [`ParallelConfig`] so stolen `rayon::join` /
///   `par_iter` tasks stay governed by the same policy.
/// - Calling [`ParallelPool::install`] with `num_threads == 1` executes directly on the caller
///   thread and forces strictly sequential execution for all `rustcv` operators and camera decode.
/// - Calling [`ParallelPool::install`] with `num_threads == 0` runs on the caller thread with the
///   pool's `min_pixels` / `min_rows_per_chunk` thresholds: if called outside any `ParallelPool`
///   it dispatches via the global `InlineWorkPool` (ignoring any process-wide
///   `set_parallel_config` thread cap); if nested inside an enclosing `ParallelPool`, it remains
///   within the enclosing pool to avoid oversubscribing threads.
pub struct ParallelPool {
    config: ParallelConfig,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pool: Option<Arc<rayon::ThreadPool>>,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    inline_pool: Option<Arc<inline_pool::InlineWorkPool>>,
}

impl std::fmt::Debug for ParallelPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParallelPool")
            .field("config", &self.config)
            .finish()
    }
}

impl ParallelPool {
    /// Construct a new [`ParallelPool`] governed by `config`.
    ///
    /// When `config.num_threads >= 2` under `--features parallel`, worker threads and persistent
    /// 48 KiB per-worker scratch buffers are spawned and primed once before returning so
    /// steady-state [`Self::install`] calls perform 0 heap allocations from frame 1.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::RustCvError::Io`] if thread pool creation fails under
    /// `--features parallel`.
    pub fn new(config: ParallelConfig) -> Result<Self> {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        let (pool, inline_pool) = if config.num_threads >= 2 {
            let inline_p = build_inline_pool(config.num_threads)?;
            let rayon_p = build_rayon_pool(
                config.num_threads,
                Some(config),
                Some(Arc::clone(&inline_p)),
            )?;
            (Some(rayon_p), Some(inline_p))
        } else {
            (None, None)
        };

        Ok(Self {
            config,
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            pool,
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            inline_pool,
        })
    }

    /// Return the [`ParallelConfig`] bound to this pool.
    pub const fn config(&self) -> ParallelConfig {
        self.config
    }

    /// Execute `op` inside this pool's bounded worker threads (or directly on the caller thread
    /// when `num_threads <= 1`, `wasm32`, or compiled without `parallel`).
    pub fn install<R, F>(&self, op: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        if let Some(ref pool) = self.pool {
            let cfg = self.config;
            let inline_p = self.inline_pool.as_ref().map(Arc::clone);
            return pool.install(move || {
                let _inline_guard = ScopedInlinePoolRestoreOnDrop::enter(inline_p);
                let _guard = ScopedConfigGuard::enter(cfg);
                op()
            });
        }

        let _guard = ScopedConfigGuard::enter(self.config);
        op()
    }
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
enum DispatchPlan {
    /// Execute sequentially on the caller thread.
    Sequential,
    /// Execute on the global caller-participating [`InlineWorkPool`] (`num_threads == 0`).
    InlineGlobal(ParallelConfig),
    /// Execute on a bounded caller-participating [`InlineWorkPool`] (`num_threads >= 2`).
    InlineBounded(ParallelConfig, Arc<inline_pool::InlineWorkPool>),
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn scoped_or_worker_inline_pool() -> Option<Arc<inline_pool::InlineWorkPool>> {
    SCOPED_INLINE_POOL
        .with(|cell| cell.borrow().as_ref().map(Arc::clone))
        .or_else(|| WORKER_INLINE_POOL.with(|cell| cell.borrow().as_ref().map(Arc::clone)))
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn resolve_parallel_dispatch_with_work(active_rows: usize, work_pixels: usize) -> DispatchPlan {
    if IN_INLINE_WORKER.with(Cell::get) {
        return DispatchPlan::Sequential;
    }

    let should_run = |cfg: ParallelConfig| -> bool {
        if !parallel_enabled() || cfg.num_threads == 1 {
            return false;
        }
        let min_chunk = cfg.min_rows_per_chunk.max(1);
        active_rows >= min_chunk.saturating_mul(2) && work_pixels >= cfg.min_pixels
    };

    let scoped = SCOPED_CONFIG.with(Cell::get);
    let worker = WORKER_CONFIG.with(Cell::get);
    if let Some(cfg) = scoped.or(worker) {
        if !should_run(cfg) {
            return DispatchPlan::Sequential;
        }
        if let Some(inline_p) = scoped_or_worker_inline_pool() {
            return DispatchPlan::InlineBounded(cfg, inline_p);
        }
        if cfg.num_threads == 0 {
            return DispatchPlan::InlineGlobal(cfg);
        }
        // Defensive fallback: never leak a `num_threads >= 2` override onto the global pool.
        return DispatchPlan::Sequential;
    }

    // Lock-free fast path for global config: avoids `RwLock::read()` and `Arc::clone()` for
    // below-threshold frames, single-threaded mode (`num_threads == 1`), and `num_threads == 0`
    // auto mode.
    let cfg = load_global_config_lock_free();
    if !should_run(cfg) {
        return DispatchPlan::Sequential;
    }
    if cfg.num_threads == 0 {
        return DispatchPlan::InlineGlobal(cfg);
    }

    // Slow path: `num_threads >= 2` on a non-scoped caller thread; snapshot `(config, inline_pool)`
    // atomically under the read lock so concurrent `set_parallel_config` calls cannot tear them.
    let guard = global_state_lock()
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let locked_cfg = guard.config;
    if !should_run(locked_cfg) {
        return DispatchPlan::Sequential;
    }
    if locked_cfg.num_threads == 0 {
        return DispatchPlan::InlineGlobal(locked_cfg);
    }
    match guard.inline_pool.as_ref().map(Arc::clone) {
        Some(inline_p) => DispatchPlan::InlineBounded(locked_cfg, inline_p),
        None => DispatchPlan::Sequential,
    }
}

/// Resolves the parallel dispatch plan for `(active_rows, cols)` using the lock-free TLS and
/// global seqlock fast paths.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn resolve_parallel_dispatch(active_rows: usize, cols: usize) -> DispatchPlan {
    resolve_parallel_dispatch_with_work(active_rows, active_rows.saturating_mul(cols))
}

/// Resolves the parallel dispatch plan for a tile-grid workload `(num_tiles, total_work_pixels)`
/// using the same lock-free TLS and global seqlock fast paths as [`resolve_parallel_dispatch`],
/// gating on `num_tiles >= 2` and `total_work_pixels >= cfg.min_pixels` (rather than
/// `min_rows_per_chunk * 2`, since tile grids like `4×4` or `8×8` have few tiles with large
/// per-tile pixel work).
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[inline]
fn resolve_parallel_dispatch_for_tiles(num_tiles: usize, total_work_pixels: usize) -> DispatchPlan {
    if IN_INLINE_WORKER.with(Cell::get) {
        return DispatchPlan::Sequential;
    }

    let should_run = |cfg: ParallelConfig| -> bool {
        parallel_enabled()
            && cfg.num_threads != 1
            && num_tiles >= 2
            && total_work_pixels >= cfg.min_pixels
    };

    let scoped = SCOPED_CONFIG.with(Cell::get);
    let worker = WORKER_CONFIG.with(Cell::get);
    if let Some(cfg) = scoped.or(worker) {
        if !should_run(cfg) {
            return DispatchPlan::Sequential;
        }
        if let Some(inline_p) = scoped_or_worker_inline_pool() {
            return DispatchPlan::InlineBounded(cfg, inline_p);
        }
        if cfg.num_threads == 0 {
            return DispatchPlan::InlineGlobal(cfg);
        }
        return DispatchPlan::Sequential;
    }

    let cfg = load_global_config_lock_free();
    if !should_run(cfg) {
        return DispatchPlan::Sequential;
    }
    if cfg.num_threads == 0 {
        return DispatchPlan::InlineGlobal(cfg);
    }

    let guard = global_state_lock()
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let locked_cfg = guard.config;
    if !should_run(locked_cfg) {
        return DispatchPlan::Sequential;
    }
    if locked_cfg.num_threads == 0 {
        return DispatchPlan::InlineGlobal(locked_cfg);
    }
    match guard.inline_pool.as_ref().map(Arc::clone) {
        Some(inline_p) => DispatchPlan::InlineBounded(locked_cfg, inline_p),
        None => DispatchPlan::Sequential,
    }
}

/// Converts a `u64`-aligned persistent scratch buffer into a mutable byte slice covering the
/// full buffer (`buf.len() * 8` bytes).
#[inline]
fn scratch_u64_as_bytes_mut(buf: &mut [u64]) -> &mut [u8] {
    let byte_len = std::mem::size_of_val(buf);
    // SAFETY: `u8` has alignment 1 <= `align_of::<u64>()`, every bit pattern of initialized `u64`
    // is a valid initialized `u8`, and `size_of_val(buf) <= isize::MAX`.
    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), byte_len) }
}

/// Converts a `u64`-aligned persistent scratch buffer into a mutable `u16` slice covering the
/// full buffer (`buf.len() * 4` elements).
#[inline]
fn scratch_u64_as_u16_mut(buf: &mut [u64]) -> &mut [u16] {
    let u16_len = buf.len() * (core::mem::size_of::<u64>() / core::mem::size_of::<u16>());
    // SAFETY: `u16` has alignment 2 <= `align_of::<u64>()`, every bit pattern of initialized `u64`
    // is a valid initialized `u16`, and `u16_len * 2 <= isize::MAX` (bounded by `buf`'s valid slice).
    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u16>(), u16_len) }
}

/// Chunking strategy for row-striped parallel execution.
#[derive(Clone, Copy)]
enum RowChunkMode {
    /// Default `chunk_rows` (~2× threads).
    Balanced,
    /// Coarse `chunk_rows_uniform` (~1× threads) for short uniform memory-bound kernels.
    Uniform,
    /// Fine-grained `chunk_rows_dynamic` (~4× threads) for P+E load balancing and non-uniform
    /// per-row compute kernels (e.g., `warp_affine`, `cvt_bgr_to_hsv`).
    Dynamic,
}

#[inline]
fn for_each_row_chunk_mut_impl<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    work_pixels: usize,
    row_stride: usize,
    mode: RowChunkMode,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    if rows == 0 || row_stride == 0 {
        return;
    }
    let Some(total_bytes) = rows.checked_mul(row_stride) else {
        return;
    };
    let active_rows = dst.len().min(total_bytes) / row_stride;
    if active_rows == 0 {
        return;
    }
    let active = &mut dst[..active_rows * row_stride];

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let compute_chunk_rows = |cfg: ParallelConfig, effective_threads: usize| -> usize {
            match mode {
                RowChunkMode::Balanced => cfg.chunk_rows(active_rows).max(1),
                RowChunkMode::Uniform => cfg
                    .chunk_rows_uniform_for(active_rows, effective_threads)
                    .max(1),
                RowChunkMode::Dynamic => cfg
                    .chunk_rows_dynamic(active_rows, effective_threads)
                    .max(1),
            }
        };

        let mut dispatch_inline = |pool: &inline_pool::InlineWorkPool, cfg: ParallelConfig| {
            let effective_threads = if cfg.num_threads >= 2 {
                cfg.num_threads.min(pool.num_threads())
            } else {
                pool.num_threads()
            };
            let (num_workers, chunk_rows) = match mode {
                RowChunkMode::Dynamic => {
                    let cr = compute_chunk_rows(cfg, effective_threads);
                    let nc = active_rows.div_ceil(cr);
                    (effective_threads.min(nc), cr)
                }
                RowChunkMode::Balanced => {
                    let cr = compute_chunk_rows(cfg, effective_threads);
                    let nc = active_rows.div_ceil(cr);
                    (effective_threads.min(nc), cr)
                }
                RowChunkMode::Uniform => {
                    if cfg.num_threads >= 2 {
                        let cr = compute_chunk_rows(cfg, effective_threads);
                        let nc = active_rows.div_ceil(cr);
                        (effective_threads.min(nc), cr)
                    } else {
                        let nw =
                            auto_workers_for_work(work_pixels, pool.num_threads(), active_rows);
                        // For > 4 workers (e.g., 720p on P+E CPUs), target 2x chunks so fast
                        // P-cores absorb E-core tail latency; for <= 4 P-cores, keep 1 chunk/core.
                        let target_chunks = if nw > 4 { nw.saturating_mul(2) } else { nw }.max(1);
                        let min_chunk = cfg.min_rows_per_chunk.max(1);
                        let cr = active_rows
                            .div_ceil(target_chunks)
                            .max(min_chunk)
                            .min(active_rows)
                            .max(1);
                        let nc = active_rows.div_ceil(cr);
                        (nw.min(nc), cr)
                    }
                }
            };
            let num_chunks = active_rows.div_ceil(chunk_rows);
            let next_chunk = AtomicUsize::new(0);
            let base = SendMutPtr(active.as_mut_ptr());
            pool.execute(num_workers, cfg, |_, _| loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= num_chunks {
                    break;
                }
                let r_start = chunk_idx * chunk_rows;
                let r_end = r_start.saturating_add(chunk_rows).min(active_rows);
                let byte_start = r_start * row_stride;
                let byte_len = (r_end - r_start) * row_stride;
                // SAFETY: `next_chunk.fetch_add(1, Ordering::Relaxed)` assigns each
                // `chunk_idx ∈ 0..num_chunks` to at most one worker, partitioning
                // `[0, active_rows)` into strictly disjoint row intervals within `active.len()`.
                // `InlineWorkPool::execute` joins synchronously before `active` is accessed again.
                let chunk = unsafe {
                    std::slice::from_raw_parts_mut(base.as_ptr().add(byte_start), byte_len)
                };
                row_fn(r_start, chunk);
            });
        };

        let _ = cols;
        match resolve_parallel_dispatch_with_work(active_rows, work_pixels) {
            DispatchPlan::Sequential => {}
            DispatchPlan::InlineGlobal(cfg) => {
                dispatch_inline(global_inline_pool(), cfg);
                return;
            }
            DispatchPlan::InlineBounded(cfg, pool) => {
                dispatch_inline(&pool, cfg);
                return;
            }
        }
    }

    let _ = (cols, work_pixels, mode);
    row_fn(0, active);
}

/// Executes `row_fn(row_start, chunk_bytes)` across disjoint row stripes covering `rows` rows of
/// `row_stride` bytes each inside `dst`, using load-balanced (`~2 * num_threads`) chunking.
///
/// Automatically falls back to zero-overhead sequential execution when the frame is below
/// [`ParallelConfig::min_pixels`], `num_threads == 1`, or the `parallel` feature is disabled.
#[inline]
pub(crate) fn for_each_row_chunk_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    row_stride: usize,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    for_each_row_chunk_mut_impl(
        dst,
        rows,
        cols,
        rows.saturating_mul(cols),
        row_stride,
        RowChunkMode::Balanced,
        row_fn,
    );
}

/// Executes `row_fn(row_start, chunk_bytes)` across disjoint fine-grained row stripes
/// (`~4 * effective_threads` stripes via [`ParallelConfig::chunk_rows_dynamic`]) covering `rows`
/// rows of `row_stride` bytes each inside `dst`.
///
/// Preferred for compute-bound or spatially non-uniform kernels (such as affine warping and
/// HSV conversion) on heterogeneous P+E CPUs so fast P-cores pull more stripes than E-cores.
#[inline]
pub(crate) fn for_each_dynamic_row_stripe_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    row_stride: usize,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    for_each_row_chunk_mut_impl(
        dst,
        rows,
        cols,
        rows.saturating_mul(cols),
        row_stride,
        RowChunkMode::Dynamic,
        row_fn,
    );
}

/// Executes `row_fn(row_start, chunk_bytes)` across disjoint coarse uniform row stripes
/// (`~num_threads` stripes via [`ParallelConfig::chunk_rows_uniform`]) covering `rows` rows of
/// `row_stride` bytes each inside `dst`.
///
/// Preferred over [`for_each_row_chunk_mut`] for short (`< 100 µs`), uniform memory-bound
/// kernels (such as color-space conversions) to avoid 2× work-stealing overhead while preserving
/// zero steady-state heap allocations and `0 LSB` parallel parity.
#[inline]
#[allow(dead_code)] // Consumed by Wave 1 Stage 1b+ memory-bound imgproc kernels.
pub(crate) fn for_each_uniform_row_stripe_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    row_stride: usize,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    for_each_row_chunk_mut_impl(
        dst,
        rows,
        cols,
        rows.saturating_mul(cols),
        row_stride,
        RowChunkMode::Uniform,
        row_fn,
    );
}

/// Executes `row_fn(row_start, chunk_bytes)` across disjoint coarse uniform row stripes, gating
/// parallel activation on an explicit `work_pixels` estimate (used by 2× downsampling kernels
/// like `pyr_down_into`, where source pixel work is 4× `dst_rows * dst_cols`).
#[inline]
pub(crate) fn for_each_uniform_row_stripe_with_work_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    work_pixels: usize,
    row_stride: usize,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    for_each_row_chunk_mut_impl(
        dst,
        rows,
        cols,
        work_pixels,
        row_stride,
        RowChunkMode::Uniform,
        row_fn,
    );
}

/// Shared atomic cursor handing strictly disjoint `(row_start, chunk_bytes)` tiles to a
/// persistent worker closure inside [`for_each_worker_dynamic_row_tiles_with_u8_scratch_mut`]
/// or [`for_each_worker_dynamic_row_tiles_with_u16_scratch_mut`].
///
/// Workers initialize per-thread scratch state (such as L1 sliding-window ring buffers for
/// Gaussian blur or image pyramids) **once** outside the `while let Some((r_start, chunk)) =
/// claimer.next_tile()` loop, enabling fine-grained P+E dynamic load balancing without
/// multiplying stack initialization or halo setup overhead per tile.
pub(crate) struct RowTileClaimer<'a> {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    base: SendMutPtr,
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    base: *mut u8,
    active_rows: usize,
    row_stride: usize,
    tile_rows: usize,
    num_tiles: usize,
    next_tile: &'a AtomicUsize,
    _marker: PhantomData<&'a mut [u8]>,
}

impl<'a> RowTileClaimer<'a> {
    #[inline]
    fn new(
        base: *mut u8,
        active_rows: usize,
        row_stride: usize,
        tile_rows: usize,
        num_tiles: usize,
        next_tile: &'a AtomicUsize,
    ) -> Self {
        Self {
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            base: SendMutPtr(base),
            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            base,
            active_rows,
            row_stride,
            tile_rows,
            num_tiles,
            next_tile,
            _marker: PhantomData,
        }
    }

    /// Claims the next disjoint `(row_start, chunk_bytes)` tile from the shared atomic cursor,
    /// returning `None` once all rows in `[0, active_rows)` have been distributed.
    #[inline]
    pub(crate) fn next_tile(&mut self) -> Option<(usize, &'a mut [u8])> {
        let tile_idx = self.next_tile.fetch_add(1, Ordering::Relaxed);
        if tile_idx >= self.num_tiles {
            return None;
        }
        let r_start = tile_idx * self.tile_rows;
        let r_end = r_start.saturating_add(self.tile_rows).min(self.active_rows);
        let byte_start = r_start * self.row_stride;
        let byte_len = (r_end - r_start) * self.row_stride;
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        let ptr = self.base.0;
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        let ptr = self.base;
        // SAFETY:
        // - `next_tile.fetch_add(1, Ordering::Relaxed)` assigns each `tile_idx ∈ 0..num_tiles`
        //   to at most one invocation across all workers, so yielded byte slices are strictly
        //   disjoint and never alias.
        // - `active_rows * row_stride <= dst.len()` was verified before constructing the claimer,
        //   and `r_start < r_end <= active_rows`, so `byte_start + byte_len <= dst.len()`.
        // - The backing buffer stays exclusively borrowed for `'a`, which strictly outlives the
        //   synchronous parallel dispatch barrier.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(byte_start), byte_len) };
        Some((r_start, slice))
    }
}

/// Core driver for persistent-worker dynamic row-tile execution exposing each worker's
/// pre-allocated 48 KiB `u64`-aligned scratch buffer.
#[inline]
#[allow(clippy::too_many_arguments)]
fn for_each_worker_dynamic_row_tiles_with_scratch_u64_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    work_pixels: usize,
    row_stride: usize,
    tile_rows: usize,
    worker_fn: F,
) where
    F: Fn(RowTileClaimer<'_>, &mut [u64]) + Sync,
{
    if rows == 0 || row_stride == 0 {
        return;
    }
    let Some(total_bytes) = rows.checked_mul(row_stride) else {
        return;
    };
    let active_rows = dst.len().min(total_bytes) / row_stride;
    if active_rows == 0 {
        return;
    }
    let active = &mut dst[..active_rows * row_stride];

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let effective_tile_rows = tile_rows.max(1).min(active_rows);
        let num_tiles = active_rows.div_ceil(effective_tile_rows);
        let _ = cols;

        let mut dispatch_inline = |pool: &inline_pool::InlineWorkPool, cfg: ParallelConfig| {
            let num_workers = if cfg.num_threads >= 2 {
                cfg.num_threads.min(pool.num_threads()).min(num_tiles)
            } else {
                pool.num_threads().min(num_tiles)
            };
            let next_tile = AtomicUsize::new(0);
            let base = SendMutPtr(active.as_mut_ptr());
            pool.execute(num_workers, cfg, |_, scratch| {
                let claimer = RowTileClaimer::new(
                    base.as_ptr(),
                    active_rows,
                    row_stride,
                    effective_tile_rows,
                    num_tiles,
                    &next_tile,
                );
                worker_fn(claimer, scratch);
            });
        };

        match resolve_parallel_dispatch_with_work(active_rows, work_pixels) {
            DispatchPlan::Sequential => {}
            DispatchPlan::InlineGlobal(cfg) => {
                dispatch_inline(global_inline_pool(), cfg);
                return;
            }
            DispatchPlan::InlineBounded(cfg, pool) => {
                dispatch_inline(&pool, cfg);
                return;
            }
        }
    }

    let _ = (cols, work_pixels, tile_rows);
    let next_tile = AtomicUsize::new(0);
    let claimer = RowTileClaimer::new(
        active.as_mut_ptr(),
        active_rows,
        row_stride,
        active_rows,
        1,
        &next_tile,
    );
    with_fallback_scratch_u64(|scratch| worker_fn(claimer, scratch));
}

/// Spawns at most `effective_threads` persistent workers that dynamically claim row tiles of
/// height `tile_rows` from a shared `AtomicUsize` cursor.
///
/// In sequential mode, invokes `worker_fn` once with a single full-frame tile (`tile_rows =
/// active_rows`), avoiding extra ring-buffer priming or halo recomputation.
#[cfg(test)]
#[inline]
pub(crate) fn for_each_worker_dynamic_row_tiles_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    work_pixels: usize,
    row_stride: usize,
    tile_rows: usize,
    worker_fn: F,
) where
    F: Fn(RowTileClaimer<'_>) + Sync,
{
    for_each_worker_dynamic_row_tiles_with_scratch_u64_mut(
        dst,
        rows,
        cols,
        work_pixels,
        row_stride,
        tile_rows,
        |claimer, _| worker_fn(claimer),
    );
}

/// Persistent-worker dynamic row-tile dispatcher providing each worker a safe, pre-allocated
/// [`WORKER_SCRATCH_BYTES`]-byte (`48 KiB`) `&mut [u8]` ring buffer (zero `unsafe` in callers,
/// zero per-frame stack zero-fill or macOS 16 KiB stack probes).
#[inline]
pub(crate) fn for_each_worker_dynamic_row_tiles_with_u8_scratch_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    work_pixels: usize,
    row_stride: usize,
    tile_rows: usize,
    worker_fn: F,
) where
    F: Fn(RowTileClaimer<'_>, &mut [u8]) + Sync,
{
    for_each_worker_dynamic_row_tiles_with_scratch_u64_mut(
        dst,
        rows,
        cols,
        work_pixels,
        row_stride,
        tile_rows,
        |claimer, scratch_u64| worker_fn(claimer, scratch_u64_as_bytes_mut(scratch_u64)),
    );
}

/// Persistent-worker dynamic row-tile dispatcher providing each worker a safe, pre-allocated
/// `48 KiB` (`24_576` elements) `&mut [u16]` ring buffer (zero `unsafe` in callers, zero
/// per-frame stack zero-fill or macOS 16 KiB stack probes).
#[inline]
pub(crate) fn for_each_worker_dynamic_row_tiles_with_u16_scratch_mut<F>(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    work_pixels: usize,
    row_stride: usize,
    tile_rows: usize,
    worker_fn: F,
) where
    F: Fn(RowTileClaimer<'_>, &mut [u16]) + Sync,
{
    for_each_worker_dynamic_row_tiles_with_scratch_u64_mut(
        dst,
        rows,
        cols,
        work_pixels,
        row_stride,
        tile_rows,
        |claimer, scratch_u64| worker_fn(claimer, scratch_u64_as_u16_mut(scratch_u64)),
    );
}

/// Executes `range_fn(row_start, row_end)` across disjoint coarse uniform row ranges covering
/// `0..rows` (`~num_threads` stripes via [`ParallelConfig::chunk_rows_uniform`]) with zero
/// steady-state heap allocations.
///
/// Designed for read-only parallel reductions (such as stripe-local 4-bank histogram
/// accumulation merged into stack-resident atomics) where there is no mutable output slice.
#[inline]
#[allow(dead_code)] // Used by parallel reductions (hist / filter) when `--features parallel` is active.
pub(crate) fn for_each_uniform_row_range<F>(rows: usize, cols: usize, range_fn: F)
where
    F: Fn(usize, usize) + Sync,
{
    if rows == 0 {
        return;
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let dispatch_inline = |pool: &inline_pool::InlineWorkPool, cfg: ParallelConfig| {
            let effective_threads = if cfg.num_threads >= 2 {
                cfg.num_threads.min(pool.num_threads())
            } else {
                pool.num_threads()
            };
            let chunk_rows = cfg.chunk_rows_uniform_for(rows, effective_threads).max(1);
            let num_chunks = rows.div_ceil(chunk_rows);
            let num_workers = effective_threads.min(num_chunks);
            let next_chunk = AtomicUsize::new(0);
            pool.execute(num_workers, cfg, |_, _| loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= num_chunks {
                    break;
                }
                let start = chunk_idx * chunk_rows;
                let end = start.saturating_add(chunk_rows).min(rows);
                range_fn(start, end);
            });
        };

        match resolve_parallel_dispatch(rows, cols) {
            DispatchPlan::Sequential => {}
            DispatchPlan::InlineGlobal(cfg) => {
                dispatch_inline(global_inline_pool(), cfg);
                return;
            }
            DispatchPlan::InlineBounded(cfg, pool) => {
                dispatch_inline(&pool, cfg);
                return;
            }
        }
    }

    let _ = cols;
    range_fn(0, rows);
}

/// Executes `row_fn(row_start, chunk_a, chunk_b)` across disjoint coarse uniform row stripes
/// covering `rows` rows of `stride_a` bytes in `dst_a` and `stride_b` bytes in `dst_b` with
/// zero steady-state heap allocations.
///
/// Used by multi-output kernels such as Canny Stage 2 (`buf_mag: u16` and `dir_buf: u8`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_uniform_row_stripe_pair_mut<F>(
    dst_a: &mut [u8],
    stride_a: usize,
    dst_b: &mut [u8],
    stride_b: usize,
    rows: usize,
    cols: usize,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8], &mut [u8]) + Sync,
{
    if rows == 0 || stride_a == 0 || stride_b == 0 {
        return;
    }
    let Some(total_a) = rows.checked_mul(stride_a) else {
        return;
    };
    let Some(total_b) = rows.checked_mul(stride_b) else {
        return;
    };
    let active_rows =
        (dst_a.len().min(total_a) / stride_a).min(dst_b.len().min(total_b) / stride_b);
    if active_rows == 0 {
        return;
    }
    let active_a = &mut dst_a[..active_rows * stride_a];
    let active_b = &mut dst_b[..active_rows * stride_b];

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let mut dispatch_inline = |pool: &inline_pool::InlineWorkPool, cfg: ParallelConfig| {
            let effective_threads = if cfg.num_threads >= 2 {
                cfg.num_threads.min(pool.num_threads())
            } else {
                pool.num_threads()
            };
            let chunk_rows = cfg
                .chunk_rows_uniform_for(active_rows, effective_threads)
                .max(1);
            let num_chunks = active_rows.div_ceil(chunk_rows);
            let num_workers = effective_threads.min(num_chunks);
            let next_chunk = AtomicUsize::new(0);
            let ptr_a = SendMutPtr(active_a.as_mut_ptr());
            let ptr_b = SendMutPtr(active_b.as_mut_ptr());
            pool.execute(num_workers, cfg, |_, _| loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= num_chunks {
                    break;
                }
                let r_start = chunk_idx * chunk_rows;
                let r_end = r_start.saturating_add(chunk_rows).min(active_rows);
                let count = r_end - r_start;
                // SAFETY: `next_chunk.fetch_add(1, Ordering::Relaxed)` partitions `[0, active_rows)`
                // into strictly disjoint intervals across both `active_a` and `active_b`.
                let (ca, cb) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(
                            ptr_a.as_ptr().add(r_start * stride_a),
                            count * stride_a,
                        ),
                        std::slice::from_raw_parts_mut(
                            ptr_b.as_ptr().add(r_start * stride_b),
                            count * stride_b,
                        ),
                    )
                };
                row_fn(r_start, ca, cb);
            });
        };

        match resolve_parallel_dispatch(active_rows, cols) {
            DispatchPlan::Sequential => {}
            DispatchPlan::InlineGlobal(cfg) => {
                dispatch_inline(global_inline_pool(), cfg);
                return;
            }
            DispatchPlan::InlineBounded(cfg, pool) => {
                dispatch_inline(&pool, cfg);
                return;
            }
        }
    }

    let _ = cols;
    row_fn(0, active_a, active_b);
}

/// Executes `tile_fn(tile_start, chunk_bytes)` across disjoint coarse tile chunks covering
/// `num_tiles` fixed-size tiles of `tile_bytes` bytes each inside `dst`, gating parallel
/// dispatch on `total_work_pixels >= min_pixels` and `num_tiles >= 2` with zero steady-state
/// heap allocations.
#[inline]
pub(crate) fn for_each_tile_chunk_mut<F>(
    dst: &mut [u8],
    num_tiles: usize,
    tile_bytes: usize,
    total_work_pixels: usize,
    tile_fn: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    if num_tiles == 0 || tile_bytes == 0 {
        return;
    }
    let Some(total_bytes) = num_tiles.checked_mul(tile_bytes) else {
        return;
    };
    let active_tiles = dst.len().min(total_bytes) / tile_bytes;
    if active_tiles == 0 {
        return;
    }
    let active = &mut dst[..active_tiles * tile_bytes];

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let mut dispatch_inline = |pool: &inline_pool::InlineWorkPool, cfg: ParallelConfig| {
            let effective_threads = if cfg.num_threads >= 2 {
                cfg.num_threads.min(pool.num_threads())
            } else {
                pool.num_threads()
            };
            let chunk_tiles = active_tiles.div_ceil(effective_threads).max(1);
            let num_chunks = active_tiles.div_ceil(chunk_tiles);
            let num_workers = effective_threads.min(num_chunks);
            let next_chunk = AtomicUsize::new(0);
            let base = SendMutPtr(active.as_mut_ptr());
            pool.execute(num_workers, cfg, |_, _| loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= num_chunks {
                    break;
                }
                let t_start = chunk_idx * chunk_tiles;
                let t_end = t_start.saturating_add(chunk_tiles).min(active_tiles);
                let byte_start = t_start * tile_bytes;
                let byte_len = (t_end - t_start) * tile_bytes;
                // SAFETY: `next_chunk.fetch_add(1, Ordering::Relaxed)` partitions
                // `[0, active_tiles)` into strictly disjoint tile ranges within `active.len()`.
                let chunk = unsafe {
                    std::slice::from_raw_parts_mut(base.as_ptr().add(byte_start), byte_len)
                };
                tile_fn(t_start, chunk);
            });
        };

        match resolve_parallel_dispatch_for_tiles(active_tiles, total_work_pixels) {
            DispatchPlan::Sequential => {}
            DispatchPlan::InlineGlobal(cfg) => {
                dispatch_inline(global_inline_pool(), cfg);
                return;
            }
            DispatchPlan::InlineBounded(cfg, pool) => {
                dispatch_inline(&pool, cfg);
                return;
            }
        }
    }

    let _ = total_work_pixels;
    tile_fn(0, active);
}

/// Executes `row_fn(row_start, p0_chunk, p1_chunk, p2_chunk)` across disjoint row stripes
/// covering `rows` rows of `row_stride` bytes each across three planar (`CHW`) buffers.
///
/// Mirrors [`for_each_row_chunk_mut`] with identical [`ParallelConfig`] / [`ParallelPool`]
/// routing and zero steady-state heap allocations.
#[inline]
pub(crate) fn for_each_planar3_row_chunk_mut<F>(
    p0: &mut [u8],
    p1: &mut [u8],
    p2: &mut [u8],
    rows: usize,
    cols: usize,
    row_stride: usize,
    row_fn: F,
) where
    F: Fn(usize, &mut [u8], &mut [u8], &mut [u8]) + Sync,
{
    if rows == 0 || row_stride == 0 {
        return;
    }
    let Some(total_bytes) = rows.checked_mul(row_stride) else {
        return;
    };
    let min_len = p0.len().min(p1.len()).min(p2.len()).min(total_bytes);
    let active_rows = min_len / row_stride;
    if active_rows == 0 {
        return;
    }
    let active_bytes = active_rows * row_stride;
    let a0 = &mut p0[..active_bytes];
    let a1 = &mut p1[..active_bytes];
    let a2 = &mut p2[..active_bytes];

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let mut dispatch_inline = |pool: &inline_pool::InlineWorkPool, cfg: ParallelConfig| {
            let effective_threads = if cfg.num_threads >= 2 {
                cfg.num_threads.min(pool.num_threads())
            } else {
                pool.num_threads()
            };
            let chunk_rows = cfg
                .chunk_rows_dynamic(active_rows, effective_threads)
                .max(1);
            let num_chunks = active_rows.div_ceil(chunk_rows);
            let num_workers = effective_threads.min(num_chunks);
            let next_chunk = AtomicUsize::new(0);
            let ptr_0 = SendMutPtr(a0.as_mut_ptr());
            let ptr_1 = SendMutPtr(a1.as_mut_ptr());
            let ptr_2 = SendMutPtr(a2.as_mut_ptr());
            pool.execute(num_workers, cfg, |_, _| loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= num_chunks {
                    break;
                }
                let r_start = chunk_idx * chunk_rows;
                let r_end = r_start.saturating_add(chunk_rows).min(active_rows);
                let byte_start = r_start * row_stride;
                let byte_len = (r_end - r_start) * row_stride;
                // SAFETY: `next_chunk.fetch_add(1, Ordering::Relaxed)` partitions `[0, active_rows)`
                // into strictly disjoint row ranges across all three independent planes.
                let (c0, c1, c2) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(ptr_0.as_ptr().add(byte_start), byte_len),
                        std::slice::from_raw_parts_mut(ptr_1.as_ptr().add(byte_start), byte_len),
                        std::slice::from_raw_parts_mut(ptr_2.as_ptr().add(byte_start), byte_len),
                    )
                };
                row_fn(r_start, c0, c1, c2);
            });
        };

        match resolve_parallel_dispatch(active_rows, cols) {
            DispatchPlan::Sequential => {}
            DispatchPlan::InlineGlobal(cfg) => {
                dispatch_inline(global_inline_pool(), cfg);
                return;
            }
            DispatchPlan::InlineBounded(cfg, pool) => {
                dispatch_inline(&pool, cfg);
                return;
            }
        }
    }

    let _ = cols;
    row_fn(0, a0, a1, a2);
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    // Serialize tests that touch process-wide `set_parallel_config`.
    static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct GlobalConfigRestore(ParallelConfig);
    impl Drop for GlobalConfigRestore {
        fn drop(&mut self) {
            let _ = set_parallel_config(self.0);
        }
    }

    #[test]
    fn parallel_config_thresholds_and_chunk_sizing_work_cleanly() {
        let def = ParallelConfig::default();
        assert_eq!(def.num_threads, 0);
        assert_eq!(def.min_pixels, 640 * 480);
        assert_eq!(def.min_rows_per_chunk, 16);

        let custom = ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(10_000)
            .with_min_rows_per_chunk(8);
        assert_eq!(custom.num_threads, 4);
        assert_eq!(custom.min_pixels, 10_000);
        assert_eq!(custom.min_rows_per_chunk, 8);

        // Single-threaded config never parallelizes
        let single = custom.with_num_threads(1);
        assert!(!single.should_parallelize(1080, 1920));

        // Too few pixels or too few rows stay single-threaded
        assert!(!custom.should_parallelize(64, 64));
        assert!(!custom.should_parallelize(10, 2000)); // rows < 2 * min_rows_per_chunk

        // Large enough frame matches build-time parallel capability
        assert_eq!(custom.should_parallelize(200, 200), parallel_enabled());
        assert!(custom.chunk_rows(200) >= 8);
        assert_eq!(custom.chunk_rows(0), 1);

        // Zero min_rows_per_chunk never divides by zero
        let zero_chunk = custom.with_min_rows_per_chunk(0);
        assert!(zero_chunk.chunk_rows(100) >= 1);
    }

    #[test]
    fn for_each_row_chunk_mut_covers_every_row_exactly_once_and_respects_pool() {
        let _test_lock = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = GlobalConfigRestore(parallel_config());

        let cfg = ParallelConfig::new()
            .with_num_threads(2)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(5);
        set_parallel_config(cfg).unwrap();
        assert_eq!(parallel_config(), cfg);

        #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
        {
            let dec = rustcv_camera::decode::decode_parallel_config();
            assert_eq!(dec.num_threads, 2);
            assert_eq!(dec.min_pixels, 1);
            assert_eq!(dec.min_rows_per_chunk, 5);
        }

        // Odd non-multiple-of-chunk row count (67 rows x 13 bytes)
        let rows = 67usize;
        let cols = 13usize;
        let mut buf = vec![0u8; rows * cols];
        for_each_row_chunk_mut(&mut buf, rows, cols, cols, |r_start, chunk| {
            for (local_r, row) in chunk.chunks_exact_mut(cols).enumerate() {
                let r = r_start + local_r;
                for (c, b) in row.iter_mut().enumerate() {
                    *b = ((r * 7 + c * 3) & 0xFF) as u8;
                }
            }
        });
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(buf[r * cols + c], ((r * 7 + c * 3) & 0xFF) as u8);
            }
        }

        // Distinct `num_threads` override: global = 1, scoped pool = 3
        set_parallel_config(ParallelConfig::new().with_num_threads(1)).unwrap();
        assert_eq!(parallel_config().num_threads, 1);

        let pool3 = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(3)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(4),
        )
        .unwrap();
        let sum = pool3.install(|| {
            assert_eq!(parallel_config().num_threads, 3);
            #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
            assert_eq!(
                rustcv_camera::decode::decode_parallel_config().num_threads,
                3
            );

            // Nested single-threaded override inside multi-threaded pool
            let single_pool = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();
            single_pool.install(|| {
                assert_eq!(parallel_config().num_threads, 1);
                assert!(!parallel_config().should_parallelize(1080, 1920));
                #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
                assert_eq!(
                    rustcv_camera::decode::decode_parallel_config().num_threads,
                    1
                );
            });
            // Restored after nested install
            assert_eq!(parallel_config().num_threads, 3);

            let mut local = vec![0u8; 40 * 16];
            for_each_row_chunk_mut(&mut local, 40, 16, 16, |r_start, chunk| {
                let (rows_mut, _) = chunk.as_chunks_mut::<16>();
                for (local_r, row) in rows_mut.iter_mut().enumerate() {
                    row.fill((r_start + local_r) as u8);
                }
            });
            local.iter().map(|&v| u64::from(v)).sum::<u64>()
        });
        let expected_sum: u64 = (0..40u64).map(|r| r * 16).sum();
        assert_eq!(sum, expected_sum);
        // Restored back to global config = 1
        assert_eq!(parallel_config().num_threads, 1);

        // Unwind safety: panic inside `ParallelPool::install` restores previous TLS config
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool3.install(|| {
                assert_eq!(parallel_config().num_threads, 3);
                panic!("intentional unwind check");
            });
        }));
        assert!(unwind_res.is_err());
        assert_eq!(parallel_config().num_threads, 1);
        #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
        assert_eq!(
            rustcv_camera::decode::decode_parallel_config().num_threads,
            1
        );

        // Sibling worker inheritance: tasks stolen via `rayon::join` keep `ParallelPool`'s config
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            use rayon::prelude::*;
            pool3.install(|| {
                (0..64).into_par_iter().for_each(|_| {
                    assert_eq!(parallel_config().num_threads, 3);
                    assert_eq!(parallel_config().min_pixels, 1);
                    #[cfg(feature = "camera")]
                    assert_eq!(
                        rustcv_camera::decode::decode_parallel_config().num_threads,
                        3
                    );
                });
            });
        }

        // Edge cases: 0 rows / 0 stride never panic
        let mut empty = Vec::new();
        for_each_row_chunk_mut(&mut empty, 0, 10, 10, |_, _| panic!("must not execute"));
        for_each_row_chunk_mut(&mut empty, 10, 0, 0, |_, _| panic!("must not execute"));

        // Direct planar3 edge cases: odd rows, unequal plane lengths, and 0 rows/stride
        let mut p0 = vec![0u8; 37 * 8];
        let mut p1 = vec![0u8; 37 * 8];
        let mut p2 = vec![0u8; 29 * 8]; // shorter plane clamps active_rows to 29
        pool3.install(|| {
            for_each_planar3_row_chunk_mut(
                &mut p0,
                &mut p1,
                &mut p2,
                37,
                8,
                8,
                |r_start, c0, c1, c2| {
                    let stripe_h = c0.len() / 8;
                    assert_eq!(c1.len(), c0.len());
                    assert_eq!(c2.len(), c0.len());
                    for local_r in 0..stripe_h {
                        let r = (r_start + local_r) as u8;
                        let off = local_r * 8;
                        c0[off..off + 8].fill(r);
                        c1[off..off + 8].fill(r.wrapping_add(1));
                        c2[off..off + 8].fill(r.wrapping_add(2));
                    }
                },
            );
        });
        for r in 0..29usize {
            assert!(p0[r * 8..(r + 1) * 8].iter().all(|&v| v == r as u8));
            assert!(p1[r * 8..(r + 1) * 8]
                .iter()
                .all(|&v| v == (r as u8).wrapping_add(1)));
            assert!(p2[r * 8..(r + 1) * 8]
                .iter()
                .all(|&v| v == (r as u8).wrapping_add(2)));
        }
        assert!(p0[29 * 8..].iter().all(|&v| v == 0));
        let (mut e0, mut e1, mut e2) = (Vec::new(), Vec::new(), Vec::new());
        for_each_planar3_row_chunk_mut(&mut e0, &mut e1, &mut e2, 0, 8, 8, |_, _, _, _| {
            panic!("must not execute")
        });
        for_each_planar3_row_chunk_mut(&mut e0, &mut e1, &mut e2, 8, 8, 0, |_, _, _, _| {
            panic!("must not execute")
        });
    }

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    #[test]
    fn set_parallel_config_non_parallel_does_not_hold_global_state_write_lock_during_sync() {
        use std::sync::{mpsc, Arc, Barrier};
        use std::time::Duration;

        let _test_lock = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = GlobalConfigRestore(ParallelConfig::default());

        let initial_cfg = ParallelConfig::new()
            .with_num_threads(2)
            .with_min_pixels(12_345)
            .with_min_rows_per_chunk(7);
        set_parallel_config(initial_cfg).unwrap();
        assert_eq!(parallel_config(), initial_cfg);

        let next_cfg = ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(54_321)
            .with_min_rows_per_chunk(11);

        let mut observed_arg = None;
        set_parallel_config_non_parallel_with(next_cfg, |cfg| {
            observed_arg = Some(cfg);

            // Direct reader on the calling thread must not deadlock on GLOBAL_STATE.write().
            assert_eq!(parallel_config(), initial_cfg);

            // Concurrent reader thread synchronized via barrier + 2s recv_timeout watchdog.
            let barrier = Arc::new(Barrier::new(2));
            let barrier_bg = Arc::clone(&barrier);
            let (tx, rx) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                barrier_bg.wait();
                let cfg_read = parallel_config();
                let _ = tx.send(cfg_read);
            });

            barrier.wait();
            let bg_cfg = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("background parallel_config() reader blocked while sync_decode ran");
            assert_eq!(bg_cfg, initial_cfg);
            handle.join().expect("background reader thread panicked");

            // Prior config remains visible until sync_decode returns Ok(()).
            assert_eq!(parallel_config(), initial_cfg);
            Ok(())
        })
        .unwrap();

        assert_eq!(observed_arg, Some(next_cfg));
        assert_eq!(parallel_config(), next_cfg);

        // Strong exception safety: Err from sync_decode preserves prior parallel_config().
        let err_cfg = ParallelConfig::new()
            .with_num_threads(8)
            .with_min_pixels(99_999)
            .with_min_rows_per_chunk(3);
        let err = set_parallel_config_non_parallel_with(err_cfg, |_| {
            Err(crate::error::RustCvError::Io(std::io::Error::other(
                "simulated decode sync failure",
            )))
        })
        .expect_err("expected sync_decode error to propagate");
        assert!(matches!(err, crate::error::RustCvError::Io(_)));
        assert_eq!(parallel_config(), next_cfg);

        set_parallel_config(ParallelConfig::default()).unwrap();
        assert_eq!(parallel_config(), ParallelConfig::default());
    }

    #[test]
    fn lock_free_global_mirror_tracks_updates_rollbacks_and_scoped_overrides() {
        let _test_lock = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = GlobalConfigRestore(parallel_config());

        for &(threads, min_px, min_rows) in &[
            (0usize, DEFAULT_MIN_PARALLEL_PIXELS, 16usize),
            (1, 1024, 8),
            (2, 65_536, 12),
            (4, 131_072, 24),
            (0, 4096, 4),
        ] {
            let cfg = ParallelConfig::new()
                .with_num_threads(threads)
                .with_min_pixels(min_px)
                .with_min_rows_per_chunk(min_rows);
            set_parallel_config(cfg).unwrap();
            assert_eq!(parallel_config(), cfg);
            assert_eq!(
                load_global_config_lock_free(),
                cfg,
                "lock-free mirror diverged after set_parallel_config({cfg:?})"
            );
        }

        // Scoped `ParallelPool::install` overrides `parallel_config()` on the current thread
        // without mutating the lock-free process-wide mirror.
        let global_cfg = ParallelConfig::new()
            .with_num_threads(2)
            .with_min_pixels(8192)
            .with_min_rows_per_chunk(10);
        set_parallel_config(global_cfg).unwrap();
        let scoped_cfg = ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(6);
        let pool = ParallelPool::new(scoped_cfg).unwrap();
        pool.install(|| {
            assert_eq!(parallel_config(), scoped_cfg);
            assert_eq!(load_global_config_lock_free(), global_cfg);
        });
        assert_eq!(parallel_config(), global_cfg);
        assert_eq!(load_global_config_lock_free(), global_cfg);

        // Error rollback: a failing config update leaves both `parallel_config()` and the
        // lock-free mirror untouched.
        let failing_cfg = ParallelConfig::new()
            .with_num_threads(3)
            .with_min_pixels(999)
            .with_min_rows_per_chunk(3);
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        let err = set_parallel_config_with_builder(failing_cfg, |_| {
            Err(RustCvError::Io(std::io::Error::other(
                "simulated pool build failure",
            )))
        })
        .expect_err("expected failing builder to propagate error");
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        let err = set_parallel_config_non_parallel_with(failing_cfg, |_| {
            Err(crate::error::RustCvError::Io(std::io::Error::other(
                "simulated decode sync failure",
            )))
        })
        .expect_err("expected failing sync_decode to propagate error");
        assert!(matches!(err, crate::error::RustCvError::Io(_)));
        assert_eq!(parallel_config(), global_cfg);
        assert_eq!(load_global_config_lock_free(), global_cfg);
    }

    #[test]
    fn uniform_stripe_chunking_avoids_over_splitting_and_covers_all_rows() {
        let _test_lock = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = GlobalConfigRestore(parallel_config());

        let cfg4 = ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(16);

        // 1080 rows across 4 threads: uniform produces 270-row stripes (4 stripes),
        // avoiding `chunk_rows`'s 2x over-split (135-row stripes, 8 stripes).
        assert_eq!(cfg4.chunk_rows(1080), 135);
        assert_eq!(cfg4.chunk_rows_uniform(1080), 270);

        // Respects `min_rows_per_chunk` when `total_rows / num_threads < min_rows_per_chunk`.
        assert_eq!(cfg4.chunk_rows_uniform(48), 16);
        assert_eq!(cfg4.chunk_rows_uniform(10), 10);
        assert_eq!(cfg4.chunk_rows_uniform(0), 1);

        // Single-threaded returns a single full-height stripe.
        let cfg1 = cfg4.with_num_threads(1);
        assert_eq!(cfg1.chunk_rows_uniform(1080), 1080);

        // Zero `min_rows_per_chunk` clamps to 1 without dividing by zero.
        let cfg_zero_min = cfg4.with_min_rows_per_chunk(0);
        assert_eq!(cfg_zero_min.chunk_rows_uniform(3), 1);

        // Verify `for_each_uniform_row_stripe_mut` partitions into ~num_threads coarse stripes
        // and covers every row exactly once on odd dimensions.
        let pool4 = ParallelPool::new(cfg4).unwrap();
        let rows = 131usize;
        let stride = 19usize;
        let mut buf = vec![0u8; rows * stride];
        let stripe_count = std::sync::atomic::AtomicUsize::new(0);
        pool4.install(|| {
            for_each_uniform_row_stripe_mut(&mut buf, rows, stride, stride, |r_start, chunk| {
                stripe_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for (local_r, row) in chunk.chunks_exact_mut(stride).enumerate() {
                    let r = r_start + local_r;
                    for (c, b) in row.iter_mut().enumerate() {
                        *b = ((r * 11 + c * 5) & 0xFF) as u8;
                    }
                }
            });
        });
        for r in 0..rows {
            for c in 0..stride {
                assert_eq!(buf[r * stride + c], ((r * 11 + c * 5) & 0xFF) as u8);
            }
        }
        let observed_stripes = stripe_count.load(std::sync::atomic::Ordering::Relaxed);
        if parallel_enabled() {
            // 131 rows / 4 threads => chunk_rows_uniform = 33 => 4 stripes (33, 33, 33, 32).
            assert_eq!(observed_stripes, 4);
        } else {
            assert_eq!(observed_stripes, 1);
        }

        // Edge cases: 0 rows / 0 stride must not invoke callback.
        let mut empty = Vec::new();
        for_each_uniform_row_stripe_mut(&mut empty, 0, 16, 16, |_, _| panic!("must not execute"));
        for_each_uniform_row_stripe_mut(&mut empty, 16, 16, 0, |_, _| panic!("must not execute"));
    }

    #[test]
    fn lock_free_mirror_never_exposes_torn_snapshots_under_concurrent_updates() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let _test_lock = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = GlobalConfigRestore(parallel_config());

        let cfg_a = ParallelConfig::new()
            .with_num_threads(0)
            .with_min_pixels(11_111)
            .with_min_rows_per_chunk(7);
        let cfg_b = ParallelConfig::new()
            .with_num_threads(1)
            .with_min_pixels(22_222)
            .with_min_rows_per_chunk(19);
        set_parallel_config(cfg_a).unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let done_reader = Arc::clone(&done);
        let reader = std::thread::spawn(move || {
            while !done_reader.load(Ordering::Acquire) {
                let snap = load_global_config_lock_free();
                assert!(
                    snap == cfg_a || snap == cfg_b,
                    "observed torn lock-free snapshot: {snap:?}"
                );
            }
        });

        for i in 0..64 {
            let next = if i % 2 == 0 { cfg_b } else { cfg_a };
            set_parallel_config(next).unwrap();
        }
        done.store(true, Ordering::Release);
        reader.join().expect("reader thread panicked");
    }

    #[test]
    fn uniform_row_stripe_pair_and_tile_chunk_cover_all_elements_exactly() {
        let rows = 97usize;
        let cols = 53usize;
        let stride_a = cols * 2;
        let stride_b = cols;
        let mut buf_a = vec![0u8; rows * stride_a];
        let mut buf_b = vec![0u8; rows * stride_b];

        let pool = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(4)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(5),
        )
        .unwrap();

        pool.install(|| {
            for_each_uniform_row_stripe_pair_mut(
                &mut buf_a,
                stride_a,
                &mut buf_b,
                stride_b,
                rows,
                cols,
                |r_start, ca, cb| {
                    assert_eq!(ca.len() / stride_a, cb.len() / stride_b);
                    for (local_r, (ra, rb)) in ca
                        .chunks_exact_mut(stride_a)
                        .zip(cb.chunks_exact_mut(stride_b))
                        .enumerate()
                    {
                        let r = r_start + local_r;
                        for c in 0..cols {
                            let v = ((r * 31 + c * 7) & 0xFFFF) as u16;
                            ra[c * 2..c * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                            rb[c] = (r ^ c) as u8;
                        }
                    }
                },
            );
        });

        for r in 0..rows {
            for c in 0..cols {
                let exp_a = ((r * 31 + c * 7) & 0xFFFF) as u16;
                let got_a = u16::from_ne_bytes(
                    buf_a[r * stride_a + c * 2..r * stride_a + c * 2 + 2]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(got_a, exp_a);
                assert_eq!(buf_b[r * stride_b + c], (r ^ c) as u8);
            }
        }

        // Tile chunk helper must cover all 64 tiles even when `min_rows_per_chunk` is larger
        // than tile count (`num_tiles = 16`, `min_rows_per_chunk = 16`!).
        let tile_pool = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(4)
                .with_min_pixels(100)
                .with_min_rows_per_chunk(16),
        )
        .unwrap();
        let mut tiles = vec![0u8; 16 * 256];
        tile_pool.install(|| {
            for_each_tile_chunk_mut(&mut tiles, 16, 256, 65_536, |t_start, chunk| {
                let (tile_chunks, _) = chunk.as_chunks_mut::<256>();
                for (local_t, tile) in tile_chunks.iter_mut().enumerate() {
                    let tid = (t_start + local_t) as u8;
                    for (i, slot) in tile.iter_mut().enumerate() {
                        *slot = tid.wrapping_add(i as u8);
                    }
                }
            });
        });
        for tid in 0..16usize {
            for i in 0..256usize {
                assert_eq!(tiles[tid * 256 + i], (tid as u8).wrapping_add(i as u8));
            }
        }

        // Edge cases: empty slices / 0 tiles must not panic or run callback.
        let mut empty_a = Vec::new();
        let mut empty_b = Vec::new();
        for_each_uniform_row_stripe_pair_mut(&mut empty_a, 2, &mut empty_b, 1, 0, 16, |_, _, _| {
            panic!("must not execute")
        });
        for_each_tile_chunk_mut(&mut empty_a, 0, 256, 65_536, |_, _| {
            panic!("must not execute")
        });
    }

    #[test]
    fn uniform_row_stripe_with_work_gates_on_work_pixels() {
        let rows = 64usize;
        let cols = 40usize; // rows * cols = 2560 < min_pixels (10_000)
        let mut buf = vec![0u8; rows * cols];

        let pool = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(4)
                .with_min_pixels(10_000)
                .with_min_rows_per_chunk(8),
        )
        .unwrap();

        let stripes_when_low = AtomicUsize::new(0);
        pool.install(|| {
            for_each_uniform_row_stripe_with_work_mut(
                &mut buf,
                rows,
                cols,
                rows * cols, // 2_560 < 10_000 -> sequential
                cols,
                |r_start, chunk| {
                    stripes_when_low.fetch_add(1, Ordering::Relaxed);
                    for (local_r, row) in chunk.chunks_exact_mut(cols).enumerate() {
                        row.fill(((r_start + local_r) & 0xFF) as u8);
                    }
                },
            );
        });
        assert_eq!(stripes_when_low.load(Ordering::Relaxed), 1);

        let stripes_when_high = AtomicUsize::new(0);
        buf.fill(0);
        pool.install(|| {
            for_each_uniform_row_stripe_with_work_mut(
                &mut buf,
                rows,
                cols,
                rows * cols * 4, // 10_240 >= 10_000 -> parallel (4 stripes)
                cols,
                |r_start, chunk| {
                    stripes_when_high.fetch_add(1, Ordering::Relaxed);
                    for (local_r, row) in chunk.chunks_exact_mut(cols).enumerate() {
                        row.fill(((r_start + local_r) & 0xFF) as u8);
                    }
                },
            );
        });
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        assert_eq!(stripes_when_high.load(Ordering::Relaxed), 4);
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        assert_eq!(stripes_when_high.load(Ordering::Relaxed), 1);

        for r in 0..rows {
            assert!(buf[r * cols..(r + 1) * cols].iter().all(|&b| b == r as u8));
        }
    }

    #[test]
    fn inline_pool_and_dynamic_stripes_cover_all_rows_and_propagate_panics_safely() {
        let _test_lock = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = GlobalConfigRestore(parallel_config());

        let auto_cfg = ParallelConfig::new()
            .with_num_threads(0)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(4);
        set_parallel_config(auto_cfg).unwrap();

        // Exercise every dispatch helper under auto (`InlineWorkPool`) across odd/prime row counts.
        for &rows in &[13usize, 67, 131, 720] {
            let cols = 17usize;
            let stride = cols;

            // 1. Dynamic row stripes
            let mut dyn_buf = vec![0u8; rows * stride];
            let seen_rows: Vec<AtomicUsize> = (0..rows).map(|_| AtomicUsize::new(0)).collect();
            for_each_dynamic_row_stripe_mut(&mut dyn_buf, rows, cols, stride, |r_start, chunk| {
                assert_eq!(parallel_config(), auto_cfg);
                for (local_r, row) in chunk.chunks_exact_mut(stride).enumerate() {
                    let r = r_start + local_r;
                    seen_rows[r].fetch_add(1, Ordering::Relaxed);
                    row.fill(((r * 13) & 0xFF) as u8);
                }
            });
            for (r, slot) in seen_rows.iter().enumerate() {
                assert_eq!(
                    slot.load(Ordering::Relaxed),
                    1,
                    "row {r} visited wrong count for rows={rows}"
                );
                assert!(dyn_buf[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == ((r * 13) & 0xFF) as u8));
            }

            // 2. Uniform row stripes
            let mut uni_buf = vec![0u8; rows * stride];
            for_each_uniform_row_stripe_mut(&mut uni_buf, rows, cols, stride, |r_start, chunk| {
                for (local_r, row) in chunk.chunks_exact_mut(stride).enumerate() {
                    row.fill((((r_start + local_r) * 7) & 0xFF) as u8);
                }
            });
            for r in 0..rows {
                assert!(uni_buf[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == ((r * 7) & 0xFF) as u8));
            }

            // 3. Uniform row range reduction
            let total_rows_seen = AtomicUsize::new(0);
            for_each_uniform_row_range(rows, cols, |start, end| {
                total_rows_seen.fetch_add(end - start, Ordering::Relaxed);
            });
            assert_eq!(total_rows_seen.load(Ordering::Relaxed), rows);

            // 4. Worker-persistent dynamic row-tile claimer
            let mut tile_buf = vec![0u8; rows * stride];
            let tile_seen: Vec<AtomicUsize> = (0..rows).map(|_| AtomicUsize::new(0)).collect();
            for_each_worker_dynamic_row_tiles_mut(
                &mut tile_buf,
                rows,
                cols,
                rows * cols,
                stride,
                16,
                |mut claimer| {
                    assert_eq!(parallel_config(), auto_cfg);
                    while let Some((r_start, chunk)) = claimer.next_tile() {
                        for (local_r, row) in chunk.chunks_exact_mut(stride).enumerate() {
                            let r = r_start + local_r;
                            tile_seen[r].fetch_add(1, Ordering::Relaxed);
                            row.fill(((r * 19 + 3) & 0xFF) as u8);
                        }
                    }
                },
            );
            for (r, slot) in tile_seen.iter().enumerate() {
                assert_eq!(
                    slot.load(Ordering::Relaxed),
                    1,
                    "tile row {r} visited wrong count for rows={rows}"
                );
                assert!(tile_buf[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == ((r * 19 + 3) & 0xFF) as u8));
            }

            // 5. Uniform stripe pair
            let mut pair_a = vec![0u8; rows * cols * 2];
            let mut pair_b = vec![0u8; rows * cols];
            for_each_uniform_row_stripe_pair_mut(
                &mut pair_a,
                cols * 2,
                &mut pair_b,
                cols,
                rows,
                cols,
                |r_start, ca, cb| {
                    for (local_r, (ra, rb)) in ca
                        .chunks_exact_mut(cols * 2)
                        .zip(cb.chunks_exact_mut(cols))
                        .enumerate()
                    {
                        let r = (r_start + local_r) as u8;
                        ra.fill(r);
                        rb.fill(r.wrapping_add(1));
                    }
                },
            );
            for r in 0..rows {
                assert!(pair_a[r * cols * 2..(r + 1) * cols * 2]
                    .iter()
                    .all(|&b| b == r as u8));
                assert!(pair_b[r * cols..(r + 1) * cols]
                    .iter()
                    .all(|&b| b == (r as u8).wrapping_add(1)));
            }

            // 6. Planar3 row chunks
            let mut p0 = vec![0u8; rows * stride];
            let mut p1 = vec![0u8; rows * stride];
            let mut p2 = vec![0u8; rows * stride];
            for_each_planar3_row_chunk_mut(
                &mut p0,
                &mut p1,
                &mut p2,
                rows,
                cols,
                stride,
                |r_start, c0, c1, c2| {
                    let h = c0.len() / stride;
                    for lr in 0..h {
                        let v = (r_start + lr) as u8;
                        c0[lr * stride..(lr + 1) * stride].fill(v);
                        c1[lr * stride..(lr + 1) * stride].fill(v.wrapping_add(2));
                        c2[lr * stride..(lr + 1) * stride].fill(v.wrapping_add(4));
                    }
                },
            );
            for r in 0..rows {
                assert!(p0[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == r as u8));
                assert!(p1[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == (r as u8).wrapping_add(2)));
                assert!(p2[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == (r as u8).wrapping_add(4)));
            }
        }

        // 7. Tile chunk helper under auto (`InlineWorkPool`).
        let mut tiles = vec![0u8; 16 * 32];
        for_each_tile_chunk_mut(&mut tiles, 16, 32, 4096, |t_start, chunk| {
            for (lt, tile) in chunk.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                tile.fill((t_start + lt) as u8);
            }
        });
        for tid in 0..16usize {
            assert!(tiles[tid * 32..(tid + 1) * 32]
                .iter()
                .all(|&b| b == tid as u8));
        }

        // 8. Panic propagation across `InlineWorkPool` and TLS restoration.
        let mut panic_buf = vec![0u8; 128 * 16];
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for_each_dynamic_row_stripe_mut(&mut panic_buf, 128, 16, 16, |r_start, _| {
                if !parallel_enabled() || r_start >= 32 {
                    panic!("inline stripe panic marker");
                }
            });
        }));
        let payload = err.expect_err("expected panic to propagate out of dispatch");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("inline stripe panic marker"),
            "unexpected panic payload: {msg}"
        );
        assert_eq!(parallel_config(), auto_cfg);

        // Subsequent worker-tile dispatch succeeds cleanly after caught panic.
        let err2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for_each_worker_dynamic_row_tiles_mut(
                &mut panic_buf,
                128,
                16,
                128 * 16,
                16,
                16,
                |mut claimer| {
                    while let Some((r_start, _)) = claimer.next_tile() {
                        if !parallel_enabled() || r_start == 64 {
                            panic!("inline worker tile panic marker");
                        }
                    }
                },
            );
        }));
        let payload2 = err2.expect_err("expected worker tile panic to propagate");
        let msg2 = payload2
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload2.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(msg2.contains("inline worker tile panic marker"));
        assert_eq!(parallel_config(), auto_cfg);

        // Subsequent normal call works with zero stale panic state.
        panic_buf.fill(0);
        for_each_dynamic_row_stripe_mut(&mut panic_buf, 128, 16, 16, |_, chunk| chunk.fill(0x5A));
        assert!(panic_buf.iter().all(|&b| b == 0x5A));

        // 9. Bounded `ParallelPool(3)` stays isolated on its bounded pool (never escapes to global pool).
        let pool3 = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(3)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(4),
        )
        .unwrap();
        pool3.install(|| {
            let mut local = vec![0u8; 64 * 16];
            for_each_worker_dynamic_row_tiles_mut(
                &mut local,
                64,
                16,
                64 * 16,
                16,
                8,
                |mut claimer| {
                    assert_eq!(parallel_config().num_threads, 3);
                    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
                    assert!(IN_RUSTCV_POOL.with(Cell::get));
                    while let Some((r_start, chunk)) = claimer.next_tile() {
                        for (lr, row) in chunk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                            row.fill((r_start + lr) as u8);
                        }
                    }
                },
            );
            for r in 0..64usize {
                assert!(local[r * 16..(r + 1) * 16].iter().all(|&b| b == r as u8));
            }
        });

        // 10. Nested dispatch inside a callback stays sequential and never deadlocks.
        let mut nested = vec![0u8; 64 * 16];
        for_each_dynamic_row_stripe_mut(&mut nested, 64, 16, 16, |r_start, chunk| {
            let inner_rows = chunk.len() / 16;
            for_each_dynamic_row_stripe_mut(chunk, inner_rows, 16, 16, |inner_start, inner| {
                for (lr, row) in inner.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    row.fill((r_start + inner_start + lr) as u8);
                }
            });
        });
        for r in 0..64usize {
            assert!(nested[r * 16..(r + 1) * 16].iter().all(|&b| b == r as u8));
        }

        // 11. `num_threads == 1` executes sequentially as a single tile.
        set_parallel_config(auto_cfg.with_num_threads(1)).unwrap();
        let mut seq_buf = vec![0u8; 64 * 16];
        let seq_tiles = AtomicUsize::new(0);
        for_each_worker_dynamic_row_tiles_mut(
            &mut seq_buf,
            64,
            16,
            64 * 16,
            16,
            8,
            |mut claimer| {
                while let Some((r_start, chunk)) = claimer.next_tile() {
                    assert_eq!(r_start, 0);
                    assert_eq!(chunk.len(), 64 * 16);
                    seq_tiles.fetch_add(1, Ordering::Relaxed);
                    chunk.fill(0x3C);
                }
            },
        );
        assert_eq!(seq_tiles.load(Ordering::Relaxed), 1);
        assert!(seq_buf.iter().all(|&b| b == 0x3C));

        // 12. `chunk_rows_dynamic` targets `4 * effective_threads` and handles edge cases.
        assert_eq!(auto_cfg.chunk_rows_dynamic(0, 10), 1);
        assert_eq!(
            auto_cfg.with_num_threads(1).chunk_rows_dynamic(720, 10),
            720
        );
        let dyn_cfg = ParallelConfig::new()
            .with_num_threads(0)
            .with_min_rows_per_chunk(16);
        assert_eq!(dyn_cfg.chunk_rows_dynamic(720, 10), 18);
        assert_eq!(dyn_cfg.chunk_rows_dynamic(480, 10), 16);
        assert_eq!(dyn_cfg.chunk_rows_dynamic(10, 10), 10);
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    #[test]
    fn inline_work_pool_scratches_nesting_contention_and_drop_are_sound() {
        use std::sync::Arc;

        let pool = Arc::new(inline_pool::InlineWorkPool::new(4).unwrap());
        assert_eq!(pool.num_threads(), 4);
        let cfg = ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(4);

        // 1. Disjoint worker IDs and exclusive 48 KiB scratch slices across consecutive runs.
        let seen_workers: [AtomicUsize; 4] = core::array::from_fn(|_| AtomicUsize::new(0));
        for round in 0..8usize {
            pool.execute(4, cfg, |wid, scratch| {
                assert!(wid < 4);
                assert_eq!(scratch.len(), WORKER_SCRATCH_U64S);
                seen_workers[wid].fetch_add(1, Ordering::Relaxed);
                // Verify each worker's scratch retains its prior-round value (no reinit/aliasing).
                if round > 0 {
                    assert_eq!(scratch[0], (wid as u64) * 1000 + (round as u64 - 1));
                }
                scratch[0] = (wid as u64) * 1000 + (round as u64);
                scratch[WORKER_SCRATCH_U64S - 1] = wid as u64 ^ 0xA5A5;

                // Nested execute inside a worker stays strictly sequential inline (0 deadlock).
                let nested_calls = AtomicUsize::new(0);
                pool.execute(4, cfg, |nested_wid, nested_scratch| {
                    assert_eq!(nested_wid, 0);
                    assert_eq!(nested_scratch.len(), WORKER_SCRATCH_U64S);
                    nested_calls.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(nested_calls.load(Ordering::Relaxed), 1);
            });
        }
        assert!(seen_workers.iter().all(|s| s.load(Ordering::Relaxed) == 8));

        // 2. Partial active worker count (only workers 0..2 run, leaving 2..4 inactive safely).
        let active_mask = AtomicUsize::new(0);
        pool.execute(2, cfg, |wid, _| {
            active_mask.fetch_or(1 << wid, Ordering::Relaxed);
        });
        assert_eq!(active_mask.load(Ordering::Relaxed), 0b0011);

        // 3. Panic on worker 0 and on background worker both propagate cleanly without poisoning.
        let p0 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute(4, cfg, |wid, _| {
                if wid == 0 {
                    panic!("worker 0 panic");
                }
            });
        }));
        assert!(p0.is_err());

        let p2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute(4, cfg, |wid, _| {
                if wid == 2 {
                    panic!("worker 2 panic");
                }
            });
        }));
        assert!(p2.is_err());

        // Pool remains fully usable after caught panics.
        let ok_count = AtomicUsize::new(0);
        pool.execute(4, cfg, |_, _| {
            ok_count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok_count.load(Ordering::Relaxed), 4);

        // 4. Concurrent external callers contend cleanly without deadlock (extra caller runs inline).
        let completed = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..4usize {
            let p = Arc::clone(&pool);
            let done = Arc::clone(&completed);
            threads.push(std::thread::spawn(move || {
                for _ in 0..16usize {
                    let local_sum = AtomicUsize::new(0);
                    p.execute(4, cfg, |_, scratch| {
                        scratch[1] = scratch[1].wrapping_add(1);
                        local_sum.fetch_add(1, Ordering::Relaxed);
                    });
                    assert!(local_sum.load(Ordering::Relaxed) >= 1);
                }
                done.fetch_add(1, Ordering::Relaxed);
            }));
        }
        for h in threads {
            h.join().unwrap();
        }
        assert_eq!(completed.load(Ordering::Relaxed), 4);

        // 5. Typed u8/u16 scratch tile dispatchers pass exact aligned lengths and cover all rows.
        let mut buf_u8 = vec![0u8; 67 * 16];
        for_each_worker_dynamic_row_tiles_with_u8_scratch_mut(
            &mut buf_u8,
            67,
            16,
            67 * 16,
            16,
            8,
            |mut claimer, scratch| {
                assert_eq!(scratch.len(), WORKER_SCRATCH_BYTES);
                while let Some((r_start, chunk)) = claimer.next_tile() {
                    for (lr, row) in chunk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        scratch[0] = (r_start + lr) as u8;
                        row.fill(scratch[0]);
                    }
                }
            },
        );
        for r in 0..67usize {
            assert!(buf_u8[r * 16..(r + 1) * 16].iter().all(|&b| b == r as u8));
        }

        let mut buf_u16 = vec![0u8; 67 * 16];
        for_each_worker_dynamic_row_tiles_with_u16_scratch_mut(
            &mut buf_u16,
            67,
            16,
            67 * 16,
            16,
            8,
            |mut claimer, scratch| {
                assert_eq!(scratch.len(), WORKER_SCRATCH_U64S * 4);
                while let Some((r_start, chunk)) = claimer.next_tile() {
                    for (lr, row) in chunk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        scratch[0] = (r_start + lr) as u16;
                        row.fill(scratch[0] as u8);
                    }
                }
            },
        );
        for r in 0..67usize {
            assert!(buf_u16[r * 16..(r + 1) * 16].iter().all(|&b| b == r as u8));
        }

        // 6. Clean Drop joins every background thread with zero leak/hang.
        drop(pool);
    }
}
