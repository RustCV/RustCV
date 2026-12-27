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
//!   a reusable bounded `rayon::ThreadPool` (zero per-frame heap allocations in steady state).
//! - [`ParallelPool`]: Scoped per-pipeline bounded thread pool so concurrent vision pipelines
//!   can enforce independent CPU budgets via [`ParallelPool::install`].
//!
//! When built without `--features parallel` or on `wasm32`, every API compiles cleanly and
//! executes sequentially with zero overhead.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use std::sync::{Arc, OnceLock, RwLock};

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
    /// - `0`: Use Rayon's default hardware concurrency.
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

// Lock-free global config mirror for zero-overhead threshold checks on every frame.
static GLOBAL_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_MIN_PIXELS: AtomicUsize = AtomicUsize::new(DEFAULT_MIN_PARALLEL_PIXELS);
static GLOBAL_MIN_ROWS_PER_CHUNK: AtomicUsize = AtomicUsize::new(DEFAULT_MIN_ROWS_PER_CHUNK);

thread_local! {
    /// Per-thread override active inside [`ParallelPool::install`].
    static SCOPED_CONFIG: Cell<Option<ParallelConfig>> = const { Cell::new(None) };
}

struct ScopedConfigGuard {
    prev: Option<ParallelConfig>,
}

impl ScopedConfigGuard {
    fn enter(cfg: ParallelConfig) -> Self {
        let prev = SCOPED_CONFIG.with(|cell| cell.replace(Some(cfg)));
        Self { prev }
    }
}

impl Drop for ScopedConfigGuard {
    fn drop(&mut self) {
        SCOPED_CONFIG.with(|cell| cell.set(self.prev));
    }
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
struct BoundedPoolEntry {
    num_threads: usize,
    pool: Arc<rayon::ThreadPool>,
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
static GLOBAL_POOL: OnceLock<RwLock<Option<BoundedPoolEntry>>> = OnceLock::new();

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn global_pool_lock() -> &'static RwLock<Option<BoundedPoolEntry>> {
    GLOBAL_POOL.get_or_init(|| RwLock::new(None))
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
fn build_rayon_pool(num_threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|idx| format!("rustcv-worker-{idx}"))
        .build()
        .map(Arc::new)
        .map_err(|err| {
            RustCvError::Io(std::io::Error::other(format!(
                "failed to create rustcv thread pool ({num_threads} threads): {err}"
            )))
        })
}

/// Returns the active [`ParallelConfig`] (respecting any enclosing [`ParallelPool::install`]
/// scope, otherwise returning the process-wide configuration).
#[inline]
pub fn parallel_config() -> ParallelConfig {
    if let Some(scoped) = SCOPED_CONFIG.with(Cell::get) {
        return scoped;
    }
    ParallelConfig {
        num_threads: GLOBAL_NUM_THREADS.load(Ordering::Relaxed),
        min_pixels: GLOBAL_MIN_PIXELS.load(Ordering::Relaxed),
        min_rows_per_chunk: GLOBAL_MIN_ROWS_PER_CHUNK.load(Ordering::Relaxed),
    }
}

/// Updates the active process-wide [`ParallelConfig`], creating or releasing the bounded worker
/// pool when `num_threads >= 2`.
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
        let lock = global_pool_lock();
        let mut built_entry: Option<BoundedPoolEntry> = None;

        let old_entry = loop {
            if config.num_threads >= 2 && built_entry.is_none() {
                let already_matches = {
                    let read = lock.read().unwrap_or_else(|e| e.into_inner());
                    matches!(
                        read.as_ref(),
                        Some(entry) if entry.num_threads == config.num_threads
                    )
                };
                if !already_matches {
                    // Construct any new pool outside the write lock so failures leave global state untouched.
                    built_entry = Some(BoundedPoolEntry {
                        num_threads: config.num_threads,
                        pool: build_rayon_pool(config.num_threads)?,
                    });
                }
            }

            let mut write = lock.write().unwrap_or_else(|e| e.into_inner());
            if config.num_threads >= 2 {
                if matches!(
                    write.as_ref(),
                    Some(entry) if entry.num_threads == config.num_threads
                ) {
                    GLOBAL_NUM_THREADS.store(config.num_threads, Ordering::Relaxed);
                    GLOBAL_MIN_PIXELS.store(config.min_pixels, Ordering::Relaxed);
                    GLOBAL_MIN_ROWS_PER_CHUNK.store(config.min_rows_per_chunk, Ordering::Relaxed);
                    // Drop any speculatively built duplicate pool outside the lock.
                    break built_entry;
                }
                if let Some(entry) = built_entry.take() {
                    let replaced = write.replace(entry);
                    GLOBAL_NUM_THREADS.store(config.num_threads, Ordering::Relaxed);
                    GLOBAL_MIN_PIXELS.store(config.min_pixels, Ordering::Relaxed);
                    GLOBAL_MIN_ROWS_PER_CHUNK.store(config.min_rows_per_chunk, Ordering::Relaxed);
                    break replaced;
                }
                // Another thread replaced/removed the matching pool between read and write lock;
                // drop the write lock and construct the pool outside the lock.
                drop(write);
                continue;
            }

            let replaced = write.take();
            GLOBAL_NUM_THREADS.store(config.num_threads, Ordering::Relaxed);
            GLOBAL_MIN_PIXELS.store(config.min_pixels, Ordering::Relaxed);
            GLOBAL_MIN_ROWS_PER_CHUNK.store(config.min_rows_per_chunk, Ordering::Relaxed);
            break replaced;
        };
        // Drop any replaced or unused pool strictly outside the write lock.
        drop(old_entry);
    }

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    {
        GLOBAL_NUM_THREADS.store(config.num_threads, Ordering::Relaxed);
        GLOBAL_MIN_PIXELS.store(config.min_pixels, Ordering::Relaxed);
        GLOBAL_MIN_ROWS_PER_CHUNK.store(config.min_rows_per_chunk, Ordering::Relaxed);
    }

    Ok(())
}

/// Scoped, reusable bounded worker pool for isolating a specific vision pipeline's CPU budget.
///
/// Constructing a [`ParallelPool`] once at startup and calling [`Self::install`] on each frame
/// incurs **zero steady-state heap allocations** and guarantees that parallel operators inside
/// `op` respect this pool's thread count and threshold without mutating process-wide settings.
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
    /// # Errors
    ///
    /// Returns [`crate::error::RustCvError::Io`] if thread pool creation fails under
    /// `--features parallel`.
    pub fn new(config: ParallelConfig) -> Result<Self> {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        let pool = if config.num_threads >= 2 {
            Some(build_rayon_pool(config.num_threads)?)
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
    /// when `num_threads == 1`, `wasm32`, or compiled without `parallel`).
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
        let cfg = parallel_config();
        if cfg.should_parallelize(active_rows, cols) {
            let chunk_rows = cfg.chunk_rows(active_rows).max(1);
            if let Some(chunk_bytes) = chunk_rows.checked_mul(row_stride) {
                use rayon::prelude::*;

                let row_fn = &row_fn;
                let mut run = move || {
                    active.par_chunks_mut(chunk_bytes).enumerate().for_each(
                        |(chunk_idx, chunk)| {
                            row_fn(chunk_idx * chunk_rows, chunk);
                        },
                    );
                };

                // If we are already executing inside a Rayon pool (e.g. `ParallelPool::install`),
                // stay inside that pool instead of hopping across pools.
                if rayon::current_thread_index().is_some() {
                    run();
                    return;
                }

                // Clone `Arc<ThreadPool>` (0 heap allocations) and release the read lock before
                // running the parallel workload. Only consult the global bounded pool when
                // `cfg.num_threads >= 2` so a scoped `ParallelPool` with `num_threads == 0`
                // uses Rayon's default pool rather than a stale process-wide cap.
                let custom_pool = if cfg.num_threads >= 2 {
                    let guard = global_pool_lock().read().unwrap_or_else(|e| e.into_inner());
                    guard.as_ref().map(|entry| Arc::clone(&entry.pool))
                } else {
                    None
                };

                if let Some(pool) = custom_pool {
                    pool.install(run);
                } else {
                    run();
                }
                return;
            }
        }
    }

    let _ = cols;
    row_fn(0, active);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let prev = parallel_config();
        let cfg = ParallelConfig::new()
            .with_num_threads(2)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(5);
        set_parallel_config(cfg).unwrap();
        assert_eq!(parallel_config(), cfg);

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

        // Scoped ParallelPool execution (both multi-threaded and single-threaded override)
        let pool = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(2)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(4),
        )
        .unwrap();
        let sum = pool.install(|| {
            assert_eq!(parallel_config().num_threads, 2);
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

        let single_pool = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();
        single_pool.install(|| {
            assert_eq!(parallel_config().num_threads, 1);
            assert!(!parallel_config().should_parallelize(1080, 1920));
        });

        // Edge cases: 0 rows / 0 stride never panic
        let mut empty = Vec::new();
        for_each_row_chunk_mut(&mut empty, 0, 10, 10, |_, _| panic!("must not execute"));
        for_each_row_chunk_mut(&mut empty, 10, 0, 0, |_, _| panic!("must not execute"));

        // Restore default config cleanly
        set_parallel_config(prev).unwrap();
    }
}
