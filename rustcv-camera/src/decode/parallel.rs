//! Controllable multi-core row-striped parallelism for camera frame decoding.

use std::cell::Cell;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use std::sync::Arc;
use std::sync::{OnceLock, RwLock};

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use crate::error::CameraError;
use crate::error::Result;

/// Default minimum pixel count (`640 × 480 = 307_200`) before large-frame YUV decoding
/// dispatches row stripes across worker threads under `--features parallel`.
pub const DEFAULT_DECODE_MIN_PARALLEL_PIXELS: usize = 640 * 480;

/// Default minimum number of rows per parallel decode stripe.
pub const DEFAULT_DECODE_MIN_ROWS_PER_CHUNK: usize = 16;

/// Runtime configuration controlling multi-core row-striped YUV (`YUYV`/`NV12`) decoding in
/// `rustcv-camera`. Pure-Rust MJPEG (`zune-jpeg`) always runs on the calling thread with
/// automatic SIMD dispatch and direct `YCbCr -> BGR` output, never initializing Rayon's global pool.
///
/// When used through the top-level `rustcv` crate, `rustcv::set_parallel_config` and
/// `rustcv::ParallelPool::install` automatically synchronize this configuration and share the
/// exact same bounded worker pool (zero duplicate OS threads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeParallelConfig {
    /// Maximum worker threads:
    /// - `0`: Use Rayon's default hardware concurrency for YUV. MJPEG stays on the caller.
    /// - `1`: Force strictly single-threaded decoding (never touches Rayon).
    /// - `N >= 2`: Execute inside a bounded `N`-thread pool.
    pub num_threads: usize,
    /// Minimum frame pixel count (`width * height`) required for parallel decode dispatch.
    pub min_pixels: usize,
    /// Minimum rows processed per worker stripe (clamped to at least `1`).
    pub min_rows_per_chunk: usize,
}

impl Default for DecodeParallelConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeParallelConfig {
    /// Create a default [`DecodeParallelConfig`] (`num_threads = 0`, `min_pixels = 640 * 480`,
    /// `min_rows_per_chunk = 16`).
    pub const fn new() -> Self {
        Self {
            num_threads: 0,
            min_pixels: DEFAULT_DECODE_MIN_PARALLEL_PIXELS,
            min_rows_per_chunk: DEFAULT_DECODE_MIN_ROWS_PER_CHUNK,
        }
    }

    /// Cap the worker thread count (`0` = auto, `1` = single-threaded, `N >= 2` = bounded pool).
    pub const fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = num_threads;
        self
    }

    /// Set the minimum image pixel count (`width * height`) required for parallel decode dispatch.
    pub const fn with_min_pixels(mut self, min_pixels: usize) -> Self {
        self.min_pixels = min_pixels;
        self
    }

    /// Set the minimum number of rows per parallel decode stripe.
    pub const fn with_min_rows_per_chunk(mut self, min_rows_per_chunk: usize) -> Self {
        self.min_rows_per_chunk = min_rows_per_chunk;
        self
    }

    /// Returns `true` if a `(rows, cols)` decode workload should dispatch across worker threads.
    #[inline]
    pub const fn should_parallelize(self, rows: usize, cols: usize) -> bool {
        if !cfg!(all(feature = "parallel", not(target_arch = "wasm32"))) || self.num_threads == 1 {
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

    /// Computes the row stripe height for a decode workload with `total_rows` rows.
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
}

thread_local! {
    static SCOPED_DECODE_CONFIG: Cell<Option<DecodeParallelConfig>> = const { Cell::new(None) };
    static WORKER_DECODE_CONFIG: Cell<Option<DecodeParallelConfig>> = const { Cell::new(None) };
    static IN_DECODE_POOL: Cell<bool> = const { Cell::new(false) };
    #[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
    static IN_GCD_DECODE: Cell<bool> = const { Cell::new(false) };
}

/// Cached logical CPU count for macOS GCD chunk sizing without initializing Rayon's global pool.
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
#[inline]
fn host_logical_cpus() -> usize {
    static CPUS: OnceLock<usize> = OnceLock::new();
    *CPUS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    })
}

/// Zero-dependency macOS `libSystem` GCD bridge (`dispatch_apply_f`) for camera YUV decoding.
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
mod gcd {
    use std::any::Any;
    use std::ffi::c_void;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::sync::Mutex;

    use super::{
        enter_scoped_decode_config, restore_scoped_decode_config, DecodeParallelConfig,
        IN_GCD_DECODE,
    };

    const QOS_CLASS_USER_INTERACTIVE: isize = 0x21;

    extern "C" {
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
        fn dispatch_apply_f(
            iterations: usize,
            queue: *mut c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void, usize),
        );
    }

    #[inline]
    fn high_qos_queue() -> *mut c_void {
        static QUEUE: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
        let cached = QUEUE.load(Ordering::Acquire);
        if !cached.is_null() {
            return cached;
        }
        // SAFETY: `dispatch_get_global_queue` returns a process-lifetime global queue object.
        let q = unsafe { dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) };
        if !q.is_null() {
            QUEUE.store(q, Ordering::Release);
        }
        q
    }

    struct DecodeGcdGuard {
        prev_in_gcd: bool,
        prev_cfg: Option<DecodeParallelConfig>,
    }

    impl DecodeGcdGuard {
        #[inline]
        fn enter(cfg: DecodeParallelConfig) -> Self {
            Self {
                prev_in_gcd: IN_GCD_DECODE.with(|flag| flag.replace(true)),
                prev_cfg: enter_scoped_decode_config(cfg),
            }
        }
    }

    impl Drop for DecodeGcdGuard {
        #[inline]
        fn drop(&mut self) {
            restore_scoped_decode_config(self.prev_cfg);
            let _ = IN_GCD_DECODE.try_with(|flag| flag.set(self.prev_in_gcd));
        }
    }

    struct GcdContext<'a, F> {
        func: &'a F,
        cfg: DecodeParallelConfig,
        panicked: AtomicBool,
        panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    }

    /// # Safety
    ///
    /// `ctx_ptr` points to a stack-resident `GcdContext<'_, F>` that strictly outlives the
    /// synchronous `dispatch_apply_f` call. Panics are caught and never cross the C ABI boundary.
    unsafe extern "C" fn trampoline<F>(ctx_ptr: *mut c_void, idx: usize)
    where
        F: Fn(usize) + Sync,
    {
        // SAFETY: `dispatch_apply_sync` blocks until all workers return.
        let ctx = unsafe { &*ctx_ptr.cast::<GcdContext<'_, F>>() };
        if ctx.panicked.load(Ordering::Relaxed) {
            return;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _guard = DecodeGcdGuard::enter(ctx.cfg);
            (ctx.func)(idx);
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

    #[inline]
    pub(super) fn dispatch_apply_sync<F>(iterations: usize, cfg: DecodeParallelConfig, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if iterations == 0 {
            return;
        }
        if iterations == 1 {
            let _guard = DecodeGcdGuard::enter(cfg);
            f(0);
            return;
        }
        let ctx = GcdContext {
            func: &f,
            cfg,
            panicked: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
        };
        let ctx_ptr = (&ctx as *const GcdContext<'_, F>)
            .cast_mut()
            .cast::<c_void>();
        // SAFETY: `high_qos_queue()` global queue (or `NULL`), synchronous call, `F: Sync`, panics caught.
        unsafe {
            dispatch_apply_f(iterations, high_qos_queue(), ctx_ptr, trampoline::<F>);
        }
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

#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
impl SendMutPtr {
    #[inline]
    fn as_ptr(self) -> *mut u8 {
        self.0
    }
}

// SAFETY: Used exclusively inside `dispatch_apply_sync` over strictly disjoint row ranges.
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
unsafe impl Send for SendMutPtr {}
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
unsafe impl Sync for SendMutPtr {}

struct GlobalDecodeParallelState {
    config: DecodeParallelConfig,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pool: Option<Arc<rayon::ThreadPool>>,
}

static GLOBAL_DECODE_PARALLEL: OnceLock<RwLock<GlobalDecodeParallelState>> = OnceLock::new();

fn global_decode_state() -> &'static RwLock<GlobalDecodeParallelState> {
    GLOBAL_DECODE_PARALLEL.get_or_init(|| {
        RwLock::new(GlobalDecodeParallelState {
            config: DecodeParallelConfig::new(),
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            pool: None,
        })
    })
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn build_decode_rayon_pool(num_threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|idx| format!("rustcv-decode-{idx}"))
        .start_handler(|_| {
            IN_DECODE_POOL.with(|flag| flag.set(true));
        })
        .build()
        .map(Arc::new)
        .map_err(|err| {
            CameraError::Io(std::io::Error::other(format!(
                "failed to create decode thread pool ({num_threads} threads): {err}"
            )))
        })?;
    pool.broadcast(|_| {});
    let actual_threads = pool.current_num_threads();
    if actual_threads >= 2 {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        pool.install(|| (0..actual_threads * 4).into_par_iter().for_each(|_| {}));
    }
    Ok(pool)
}

/// Returns the active [`DecodeParallelConfig`] (respecting scoped/worker overrides before the
/// process-wide setting).
#[inline]
pub fn decode_parallel_config() -> DecodeParallelConfig {
    if let Some(scoped) = SCOPED_DECODE_CONFIG.with(Cell::get) {
        return scoped;
    }
    if let Some(worker) = WORKER_DECODE_CONFIG.with(Cell::get) {
        return worker;
    }
    global_decode_state()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .config
}

/// Updates the process-wide [`DecodeParallelConfig`], creating or releasing the bounded worker
/// pool when `num_threads >= 2`.
pub fn set_decode_parallel_config(config: DecodeParallelConfig) -> Result<()> {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let lock = global_decode_state();
        let mut built_pool: Option<Arc<rayon::ThreadPool>> = None;

        let old_pool = loop {
            if config.num_threads >= 2 && built_pool.is_none() {
                let already_matches = {
                    let read = lock.read().unwrap_or_else(|e| e.into_inner());
                    read.pool.is_some() && read.config.num_threads == config.num_threads
                };
                if !already_matches {
                    built_pool = Some(build_decode_rayon_pool(config.num_threads)?);
                }
            }

            let mut write = lock.write().unwrap_or_else(|e| e.into_inner());
            if config.num_threads >= 2 {
                if write.pool.is_some() && write.config.num_threads == config.num_threads {
                    write.config = config;
                    break built_pool;
                }
                if let Some(pool) = built_pool.take() {
                    let replaced = write.pool.replace(pool);
                    write.config = config;
                    break replaced;
                }
                drop(write);
                continue;
            }

            let replaced = write.pool.take();
            write.config = config;
            break replaced;
        };
        drop(old_pool);
    }

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    {
        let mut write = global_decode_state()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        write.config = config;
    }

    Ok(())
}

/// Synchronize `rustcv-camera`'s decode parallel policy and shared bounded pool from `rustcv`.
///
/// Returns any previously installed pool so the caller can drop it outside all locks.
#[doc(hidden)]
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub fn sync_decode_parallel_pool(
    config: DecodeParallelConfig,
    pool: Option<Arc<rayon::ThreadPool>>,
) -> Option<Arc<rayon::ThreadPool>> {
    let mut write = global_decode_state()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    write.config = config;
    std::mem::replace(&mut write.pool, pool)
}

/// Enter a thread-local scoped decode parallel override, returning the previous override.
#[doc(hidden)]
pub fn enter_scoped_decode_config(config: DecodeParallelConfig) -> Option<DecodeParallelConfig> {
    SCOPED_DECODE_CONFIG.with(|cell| cell.replace(Some(config)))
}

/// Restore a previous thread-local scoped decode parallel override (TLS-teardown safe).
#[doc(hidden)]
pub fn restore_scoped_decode_config(prev: Option<DecodeParallelConfig>) {
    let _ = SCOPED_DECODE_CONFIG.try_with(|cell| cell.set(prev));
}

/// Configure per-worker decode parallel defaults inside a bounded worker pool `start_handler`.
#[doc(hidden)]
pub fn set_worker_decode_config(config: Option<DecodeParallelConfig>, in_pool: bool) {
    let _ = WORKER_DECODE_CONFIG.try_with(|cell| cell.set(config));
    let _ = IN_DECODE_POOL.try_with(|flag| flag.set(in_pool));
}

/// Marks the calling thread as executing inside a macOS `dispatch_apply_f` callback so nested
/// `rustcv-camera` decode calls stay sequential rather than issuing nested GCD dispatches.
#[doc(hidden)]
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
pub fn enter_gcd_decode() -> bool {
    IN_GCD_DECODE
        .try_with(|flag| flag.replace(true))
        .unwrap_or(false)
}

/// Restores the previous nested GCD decode guard state (TLS-teardown safe).
#[doc(hidden)]
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
pub fn restore_gcd_decode(prev: bool) {
    let _ = IN_GCD_DECODE.try_with(|flag| flag.set(prev));
}

#[inline]
pub(super) fn for_each_decode_row_chunk_mut<F>(dst: &mut [u8], rows: usize, cols: usize, row_fn: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let Some(row_stride) = cols.checked_mul(3) else {
        return;
    };
    if rows == 0 || row_stride == 0 {
        return;
    }
    let Some(total_bytes) = rows.checked_mul(row_stride) else {
        return;
    };
    if dst.len() < total_bytes {
        return;
    }
    let active = &mut dst[..total_bytes];

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        #[cfg(all(target_os = "macos", not(miri)))]
        if IN_GCD_DECODE.with(Cell::get) {
            row_fn(0, active);
            return;
        }

        let scoped = SCOPED_DECODE_CONFIG.with(Cell::get);
        let worker = WORKER_DECODE_CONFIG.with(Cell::get);
        let has_override = scoped.is_some() || worker.is_some();
        let (cfg, custom_pool) = if let Some(override_cfg) = scoped.or(worker) {
            (override_cfg, None)
        } else {
            let guard = global_decode_state()
                .read()
                .unwrap_or_else(|e| e.into_inner());
            #[cfg(all(target_os = "macos", not(miri)))]
            let skip_pool_clone = !IN_DECODE_POOL.with(Cell::get)
                && rayon::current_thread_index().is_none()
                && guard.config.num_threads >= host_logical_cpus();
            #[cfg(not(all(target_os = "macos", not(miri))))]
            let skip_pool_clone = false;
            let pool = if guard.config.num_threads >= 2 && !skip_pool_clone {
                guard.pool.as_ref().map(Arc::clone)
            } else {
                None
            };
            (guard.config, pool)
        };

        if cfg.should_parallelize(rows, cols) {
            #[cfg(all(target_os = "macos", not(miri)))]
            {
                let can_gcd = !IN_DECODE_POOL.with(Cell::get)
                    && rayon::current_thread_index().is_none()
                    && (cfg.num_threads == 0
                        || (!has_override && cfg.num_threads >= host_logical_cpus()));
                if can_gcd {
                    let min_chunk = cfg.min_rows_per_chunk.max(1);
                    let target_chunks = host_logical_cpus().max(1).saturating_mul(4);
                    let chunk_rows = rows.div_ceil(target_chunks).max(min_chunk).min(rows).max(1);
                    let num_chunks = rows.div_ceil(chunk_rows);
                    let base = SendMutPtr(active.as_mut_ptr());
                    gcd::dispatch_apply_sync(num_chunks, cfg, |chunk_idx| {
                        let r_start = chunk_idx * chunk_rows;
                        let r_end = r_start.saturating_add(chunk_rows).min(rows);
                        let byte_start = r_start * row_stride;
                        let byte_len = (r_end - r_start) * row_stride;
                        // SAFETY: `chunk_idx ∈ 0..num_chunks` partitions `[0, rows)` into
                        // strictly disjoint byte intervals within `active.len()`.
                        let chunk = unsafe {
                            std::slice::from_raw_parts_mut(base.as_ptr().add(byte_start), byte_len)
                        };
                        row_fn(r_start, chunk);
                    });
                    return;
                }
            }
            let _ = has_override;

            let chunk_rows = cfg.chunk_rows(rows).max(1);
            if let Some(chunk_bytes) = chunk_rows.checked_mul(row_stride) {
                use rayon::prelude::*;

                let run_par = |slice: &mut [u8]| {
                    slice
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            row_fn(chunk_idx * chunk_rows, chunk);
                        });
                };

                if IN_DECODE_POOL.with(Cell::get) {
                    run_par(active);
                    return;
                }

                if cfg.num_threads >= 2 {
                    if let Some(pool) = custom_pool {
                        pool.install(|| run_par(active));
                        return;
                    }
                    // Defensive fallback: never leak to Rayon's unbounded global pool if no
                    // bounded pool is attached for `num_threads >= 2`.
                    row_fn(0, active);
                    return;
                }

                // `num_threads == 0`: use Rayon's default pool (or enclosing Rayon pool).
                run_par(active);
                return;
            }
        }
    }

    row_fn(0, active);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn decode_parallel_auto_covers_all_rows_and_propagates_panics() {
        struct DecodeConfigRestore(DecodeParallelConfig);
        impl Drop for DecodeConfigRestore {
            fn drop(&mut self) {
                let _ = set_decode_parallel_config(self.0);
            }
        }

        let _restore = DecodeConfigRestore(decode_parallel_config());
        let cfg = DecodeParallelConfig::new()
            .with_num_threads(0)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(4);
        set_decode_parallel_config(cfg).unwrap();

        let rows = 97usize;
        let cols = 19usize;
        let stride = cols * 3;
        let mut buf = vec![0u8; rows * stride];
        let seen: Vec<AtomicUsize> = (0..rows).map(|_| AtomicUsize::new(0)).collect();
        for_each_decode_row_chunk_mut(&mut buf, rows, cols, |r_start, chunk| {
            assert_eq!(decode_parallel_config(), cfg);
            for (lr, row) in chunk.chunks_exact_mut(stride).enumerate() {
                let r = r_start + lr;
                seen[r].fetch_add(1, Ordering::Relaxed);
                row.fill((r & 0xFF) as u8);
            }
        });
        for (r, count) in seen.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1);
            assert!(buf[r * stride..(r + 1) * stride]
                .iter()
                .all(|&b| b == (r & 0xFF) as u8));
        }

        // Nested decode inside a callback must remain sequential and cover all rows cleanly.
        let mut nested = vec![0u8; rows * stride];
        for_each_decode_row_chunk_mut(&mut nested, rows, cols, |r_start, chunk| {
            let inner_rows = chunk.len() / stride;
            for_each_decode_row_chunk_mut(chunk, inner_rows, cols, |inner_start, inner| {
                for (lr, row) in inner.chunks_exact_mut(stride).enumerate() {
                    row.fill(((r_start + inner_start + lr) & 0xFF) as u8);
                }
            });
        });
        for r in 0..rows {
            assert!(nested[r * stride..(r + 1) * stride]
                .iter()
                .all(|&b| b == (r & 0xFF) as u8));
        }

        // Inside an external Rayon pool with `num_threads >= host_logical_cpus()`, decode must
        // keep using the bounded pool instead of falling back to single-threaded or GCD.
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            let host_cpus = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(2)
                .max(2);
            let bounded_cfg = DecodeParallelConfig::new()
                .with_num_threads(host_cpus)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(4);
            set_decode_parallel_config(bounded_cfg).unwrap();
            let ext_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let mut ext_buf = vec![0u8; rows * stride];
            let chunk_calls = AtomicUsize::new(0);
            ext_pool.install(|| {
                for_each_decode_row_chunk_mut(&mut ext_buf, rows, cols, |r_start, chunk| {
                    chunk_calls.fetch_add(1, Ordering::Relaxed);
                    for (lr, row) in chunk.chunks_exact_mut(stride).enumerate() {
                        row.fill(((r_start + lr) & 0xFF) as u8);
                    }
                });
            });
            assert!(
                chunk_calls.load(Ordering::Relaxed) >= 2,
                "external Rayon call unexpectedly degraded to single-threaded"
            );
            for r in 0..rows {
                assert!(ext_buf[r * stride..(r + 1) * stride]
                    .iter()
                    .all(|&b| b == (r & 0xFF) as u8));
            }
            set_decode_parallel_config(cfg).unwrap();
        }

        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for_each_decode_row_chunk_mut(&mut buf, rows, cols, |r_start, _| {
                if !cfg!(all(feature = "parallel", not(target_arch = "wasm32"))) || r_start >= 32 {
                    panic!("decode gcd panic marker");
                }
            });
        }));
        let payload = panic_res.expect_err("expected panic to propagate from decode dispatch");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(msg.contains("decode gcd panic marker"));
        assert_eq!(decode_parallel_config(), cfg);
    }
}
