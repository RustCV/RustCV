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
}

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
        let scoped = SCOPED_DECODE_CONFIG.with(Cell::get);
        let worker = WORKER_DECODE_CONFIG.with(Cell::get);
        let (cfg, custom_pool) = if let Some(override_cfg) = scoped.or(worker) {
            (override_cfg, None)
        } else {
            let guard = global_decode_state()
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let pool = if guard.config.num_threads >= 2 {
                guard.pool.as_ref().map(Arc::clone)
            } else {
                None
            };
            (guard.config, pool)
        };

        if cfg.should_parallelize(rows, cols) {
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
