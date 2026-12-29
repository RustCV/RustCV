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

use std::cell::Cell;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use std::sync::Arc;
#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
use std::sync::Mutex;
use std::sync::{OnceLock, RwLock};

use crate::error::Result;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use crate::error::RustCvError;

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
    /// Explicit thread-local override active during [`ParallelPool::install`].
    static SCOPED_CONFIG: Cell<Option<ParallelConfig>> = const { Cell::new(None) };
    /// Immutable per-worker default installed by [`ParallelPool::new`]'s `start_handler` so
    /// tasks stolen across sibling worker threads inside `install` keep the pool's exact config.
    static WORKER_CONFIG: Cell<Option<ParallelConfig>> = const { Cell::new(None) };
    /// `true` on worker threads owned by a `rustcv` bounded pool (`ParallelPool` or global pool).
    static IN_RUSTCV_POOL: Cell<bool> = const { Cell::new(false) };
}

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

struct GlobalParallelState {
    config: ParallelConfig,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pool: Option<Arc<rayon::ThreadPool>>,
}

static GLOBAL_STATE: OnceLock<RwLock<GlobalParallelState>> = OnceLock::new();

fn global_state_lock() -> &'static RwLock<GlobalParallelState> {
    GLOBAL_STATE.get_or_init(|| {
        RwLock::new(GlobalParallelState {
            config: ParallelConfig::new(),
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            pool: None,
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
    Ok(())
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn build_rayon_pool(
    num_threads: usize,
    worker_config: Option<ParallelConfig>,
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
/// scope or worker thread default, otherwise returning the process-wide configuration).
#[inline]
pub fn parallel_config() -> ParallelConfig {
    if let Some(scoped) = SCOPED_CONFIG.with(Cell::get) {
        return scoped;
    }
    if let Some(worker) = WORKER_CONFIG.with(Cell::get) {
        return worker;
    }
    global_state_lock()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .config
}

/// Updates the active process-wide [`ParallelConfig`], creating or releasing the bounded worker
/// pool when `num_threads >= 2` and synchronizing `rustcv-camera` YUV decode parallelism.
///
/// Strong exception safety: if OS thread pool creation fails, the previous configuration and
/// worker pool remain active unchanged.
///
/// # Errors
///
/// Returns [`crate::error::RustCvError::Io`] if the OS rejects creating the requested worker
/// threads under `--features parallel`.
pub fn set_parallel_config(config: ParallelConfig) -> Result<()> {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        let lock = global_state_lock();
        let mut built_pool: Option<Arc<rayon::ThreadPool>> = None;

        let (old_pool, old_decode_pool) = loop {
            if config.num_threads >= 2 && built_pool.is_none() {
                let already_matches = {
                    let read = lock.read().unwrap_or_else(|e| e.into_inner());
                    read.pool.is_some() && read.config.num_threads == config.num_threads
                };
                if !already_matches {
                    // Construct any new pool outside the write lock so failures leave global
                    // state completely untouched.
                    built_pool = Some(build_rayon_pool(config.num_threads, None)?);
                }
            }

            let mut write = lock.write().unwrap_or_else(|e| e.into_inner());
            if config.num_threads >= 2 {
                if write.pool.is_some() && write.config.num_threads == config.num_threads {
                    write.config = config;
                    #[cfg(feature = "camera")]
                    let old_dec = rustcv_camera::decode::sync_decode_parallel_pool(
                        to_decode_parallel_config(config),
                        write.pool.as_ref().map(Arc::clone),
                    );
                    #[cfg(not(feature = "camera"))]
                    let old_dec: Option<Arc<rayon::ThreadPool>> = None;
                    // Drop any speculatively built duplicate pool outside the write lock.
                    break (built_pool, old_dec);
                }
                if let Some(pool) = built_pool.take() {
                    #[cfg(feature = "camera")]
                    let old_dec = rustcv_camera::decode::sync_decode_parallel_pool(
                        to_decode_parallel_config(config),
                        Some(Arc::clone(&pool)),
                    );
                    #[cfg(not(feature = "camera"))]
                    let old_dec: Option<Arc<rayon::ThreadPool>> = None;
                    let replaced = write.pool.replace(pool);
                    write.config = config;
                    break (replaced, old_dec);
                }
                // Another thread replaced/removed the matching pool between read and write lock;
                // drop the write lock and construct the pool outside the lock.
                drop(write);
                continue;
            }

            let replaced = write.pool.take();
            write.config = config;
            #[cfg(feature = "camera")]
            let old_dec = rustcv_camera::decode::sync_decode_parallel_pool(
                to_decode_parallel_config(config),
                None,
            );
            #[cfg(not(feature = "camera"))]
            let old_dec: Option<Arc<rayon::ThreadPool>> = None;
            break (replaced, old_dec);
        };

        // Drop any replaced or unused pools strictly outside all locks.
        drop(old_decode_pool);
        drop(old_pool);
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
///   pool's `min_pixels` / `min_rows_per_chunk` thresholds: if called outside any Rayon pool it
///   uses Rayon's default pool (ignoring any process-wide `set_parallel_config` thread cap); if
///   nested inside an enclosing `ParallelPool`, it remains within the enclosing pool to avoid
///   oversubscribing threads.
pub struct ParallelPool {
    config: ParallelConfig,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pool: Option<Arc<rayon::ThreadPool>>,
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
    /// When `config.num_threads >= 2` under `--features parallel`, worker threads are spawned
    /// and primed once before returning so steady-state [`Self::install`] calls perform 0 heap
    /// allocations from frame 1.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::RustCvError::Io`] if thread pool creation fails under
    /// `--features parallel`.
    pub fn new(config: ParallelConfig) -> Result<Self> {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        let pool = if config.num_threads >= 2 {
            Some(build_rayon_pool(config.num_threads, Some(config))?)
        } else {
            None
        };

        Ok(Self {
            config,
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            pool,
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
            return pool.install(move || {
                let _guard = ScopedConfigGuard::enter(cfg);
                op()
            });
        }

        let _guard = ScopedConfigGuard::enter(self.config);
        op()
    }
}

/// Executes `row_fn(row_start, chunk_bytes)` across disjoint row stripes covering `rows` rows of
/// `row_stride` bytes each inside `dst`.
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
        // Snapshot the effective `(config, pool)` atomically so concurrent `set_parallel_config`
        // updates can never tear fields or leak a `num_threads >= 2` call onto Rayon's global pool.
        let scoped = SCOPED_CONFIG.with(Cell::get);
        let worker = WORKER_CONFIG.with(Cell::get);
        let (cfg, custom_pool) = if let Some(override_cfg) = scoped.or(worker) {
            (override_cfg, None)
        } else {
            let guard = global_state_lock()
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let pool = if guard.config.num_threads >= 2 {
                guard.pool.as_ref().map(Arc::clone)
            } else {
                None
            };
            (guard.config, pool)
        };

        if cfg.should_parallelize(active_rows, cols) {
            let chunk_rows = cfg.chunk_rows(active_rows).max(1);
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

                // Stay inside an active `rustcv` worker pool instead of hopping across pools.
                if IN_RUSTCV_POOL.with(Cell::get) {
                    run_par(active);
                    return;
                }

                if cfg.num_threads >= 2 {
                    if let Some(pool) = custom_pool {
                        pool.install(|| run_par(active));
                        return;
                    }
                    // Defensive fallback: never leak onto Rayon's unbounded global pool.
                    row_fn(0, active);
                    return;
                }

                // `num_threads == 0`: dispatch via Rayon's default pool (or enclosing Rayon pool).
                run_par(active);
                return;
            }
        }
    }

    let _ = cols;
    row_fn(0, active);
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
        let scoped = SCOPED_CONFIG.with(Cell::get);
        let worker = WORKER_CONFIG.with(Cell::get);
        let (cfg, custom_pool) = if let Some(override_cfg) = scoped.or(worker) {
            (override_cfg, None)
        } else {
            let guard = global_state_lock()
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let pool = if guard.config.num_threads >= 2 {
                guard.pool.as_ref().map(Arc::clone)
            } else {
                None
            };
            (guard.config, pool)
        };

        if cfg.should_parallelize(active_rows, cols) {
            let chunk_rows = cfg.chunk_rows(active_rows).max(1);
            if let Some(chunk_bytes) = chunk_rows.checked_mul(row_stride) {
                use rayon::prelude::*;

                let run_par = |s0: &mut [u8], s1: &mut [u8], s2: &mut [u8]| {
                    s0.par_chunks_mut(chunk_bytes)
                        .zip(s1.par_chunks_mut(chunk_bytes))
                        .zip(s2.par_chunks_mut(chunk_bytes))
                        .enumerate()
                        .for_each(|(chunk_idx, ((c0, c1), c2))| {
                            row_fn(chunk_idx * chunk_rows, c0, c1, c2);
                        });
                };

                if IN_RUSTCV_POOL.with(Cell::get) {
                    run_par(a0, a1, a2);
                    return;
                }

                if cfg.num_threads >= 2 {
                    if let Some(pool) = custom_pool {
                        pool.install(|| run_par(a0, a1, a2));
                        return;
                    }
                    row_fn(0, a0, a1, a2);
                    return;
                }

                run_par(a0, a1, a2);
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
}
