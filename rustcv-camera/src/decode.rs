//! Colorimetry-aware pixel format decoding and conversion.
//!
//! Converts raw camera frames (`MJPEG`, `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`) to packed
//! `BGR24` [`Mat`] buffers with:
//! - Full row-stride awareness and checked buffer bounds validation (zero stale pixels on error).
//! - Explicit [`FrameDecodeLimits`] enforcement before allocation.
//! - Automatic ISO/IEC 10918-1 Annex K Huffman table (DHT) injection for UVC MJPEG cameras
//!   that omit standard Huffman tables.
//! - Colorimetry-aware YUV→BGR matrices supporting `BT.601` / `BT.709` and `Limited` / `Full`
//!   quantization ranges, propagating output colorimetry onto [`Mat`].

use std::borrow::Cow;
use std::cell::Cell;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use std::sync::Arc;
use std::sync::{OnceLock, RwLock};

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};
use crate::frame::Frame;
use crate::hal::{ColorRange, ColorSpace};
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;
use crate::simd::{nv12_row_to_bgr, yuyv_row_to_bgr, YuvCoeffs};

// ─── Controllable Decode Parallelism ────────────────────────────────────────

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
fn for_each_decode_row_chunk_mut<F>(dst: &mut [u8], rows: usize, cols: usize, row_fn: F)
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

/// Decode a [`Frame`] into a packed BGR24 [`Mat`] using default [`FrameDecodeLimits`].
pub fn decode_frame(
    frame: &Frame<'_>,
    mat: &mut Mat,
    #[cfg(feature = "turbojpeg")] decompressor: Option<&mut turbojpeg::Decompressor>,
    #[cfg(not(feature = "turbojpeg"))] decompressor: Option<()>,
) -> Result<()> {
    decode_frame_with_limits(frame, mat, FrameDecodeLimits::default(), decompressor)
}

/// Decode a [`Frame`] into a packed BGR24 [`Mat`] while enforcing [`FrameDecodeLimits`].
///
/// Validates source dimensions, decode limits, stride, and buffer bounds before mutating `mat`
/// so rejected or truncated frames leave `mat` completely intact.
pub fn decode_frame_with_limits(
    frame: &Frame<'_>,
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    #[cfg(feature = "turbojpeg")] decompressor: Option<&mut turbojpeg::Decompressor>,
    #[cfg(not(feature = "turbojpeg"))] _decompressor: Option<()>,
) -> Result<()> {
    #[cfg(feature = "turbojpeg")]
    {
        decode_frame_with_limits_inner(frame, mat, limits, decompressor, None)
    }
    #[cfg(not(feature = "turbojpeg"))]
    {
        decode_frame_with_limits_inner(frame, mat, limits, None, None)
    }
}

/// Crate-internal variant allowing callers (such as [`crate::Camera::read_decoded`]) to supply a
/// reusable staging buffer so even ephemeral [`Mat::from_buf`] wrappers avoid per-frame MJPEG
/// staging allocations in steady state.
pub(crate) fn decode_frame_with_limits_scratch(
    frame: &Frame<'_>,
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    #[cfg(feature = "turbojpeg")] decompressor: Option<&mut turbojpeg::Decompressor>,
    #[cfg(not(feature = "turbojpeg"))] decompressor: Option<()>,
    scratch: Option<&mut Vec<u8>>,
) -> Result<()> {
    decode_frame_with_limits_inner(frame, mat, limits, decompressor, scratch)
}

fn decode_frame_with_limits_inner(
    frame: &Frame<'_>,
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    #[cfg(feature = "turbojpeg")] decompressor: Option<&mut turbojpeg::Decompressor>,
    #[cfg(not(feature = "turbojpeg"))] _decompressor: Option<()>,
    scratch: Option<&mut Vec<u8>>,
) -> Result<()> {
    let w = frame.width();
    let h = frame.height();
    let stride = frame.stride();
    let space = frame.color_space();
    let range = frame.color_range();

    match frame.pixel_format() {
        PixelFormat::Mjpeg => {
            if frame.data().is_empty() {
                return Err(CameraError::DecodeError("empty MJPEG frame".to_string()));
            }
            let max_raw_bytes = limits.max_output_bytes.saturating_add(64 * 1024);
            if frame.data().len() > max_raw_bytes {
                return Err(CameraError::DecodeError(format!(
                    "MJPEG payload size ({} bytes) exceeds limit ({max_raw_bytes} bytes)",
                    frame.data().len()
                )));
            }
            let repaired = ensure_mjpeg_huffman_tables_with_limits(frame.data(), Some(limits));
            #[cfg(feature = "turbojpeg")]
            decode_mjpeg(&repaired, mat, limits, decompressor, scratch)?;
            #[cfg(not(feature = "turbojpeg"))]
            decode_mjpeg(&repaired, mat, limits, scratch)?;
            // Both JPEG backends decode JFIF YCbCr into full-range sRGB/BGR.
            mat.set_colorimetry(ColorSpace::Srgb, ColorRange::Full);
        }
        PixelFormat::Yuyv => {
            let (width, height) = validate_dims_and_limits(w, h, limits)?;
            if width < 2 || !width.is_multiple_of(2) {
                return Err(CameraError::DecodeError(format!(
                    "YUYV requires even width >= 2, got {}x{}",
                    w, h
                )));
            }
            validate_strided_source(frame.data().len(), width, height, 2, stride, "YUYV")?;
            mat.try_resize(h, w, 3)?;
            let coeffs = YuvCoeffs::from_colorimetry(space, range);
            yuyv_to_bgr_strided_coeffs(frame.data(), mat.data_mut(), width, height, stride, coeffs);
            mat.set_colorimetry(ColorSpace::Srgb, ColorRange::Full);
        }
        PixelFormat::Nv12 => {
            let (width, height) = validate_dims_and_limits(w, h, limits)?;
            validate_nv12_source(frame.data().len(), width, height, stride)?;
            mat.try_resize(h, w, 3)?;
            let coeffs = YuvCoeffs::from_colorimetry(space, range);
            nv12_to_bgr_strided_coeffs(frame.data(), mat.data_mut(), width, height, stride, coeffs);
            mat.set_colorimetry(ColorSpace::Srgb, ColorRange::Full);
        }
        PixelFormat::Bgr24 => {
            let (width, height) = validate_dims_and_limits(w, h, limits)?;
            validate_strided_source(frame.data().len(), width, height, 3, stride, "BGR24")?;
            mat.try_resize(h, w, 3)?;
            copy_bgr24_strided(frame.data(), mat.data_mut(), width, height, stride);
            mat.set_colorimetry(
                if space == ColorSpace::Unknown {
                    ColorSpace::Srgb
                } else {
                    space
                },
                if range == ColorRange::Unknown {
                    ColorRange::Full
                } else {
                    range
                },
            );
        }
        PixelFormat::Rgb24 => {
            let (width, height) = validate_dims_and_limits(w, h, limits)?;
            validate_strided_source(frame.data().len(), width, height, 3, stride, "RGB24")?;
            mat.try_resize(h, w, 3)?;
            rgb_to_bgr_strided(frame.data(), mat.data_mut(), width, height, stride);
            mat.set_colorimetry(
                if space == ColorSpace::Unknown {
                    ColorSpace::Srgb
                } else {
                    space
                },
                if range == ColorRange::Unknown {
                    ColorRange::Full
                } else {
                    range
                },
            );
        }
        PixelFormat::Bgra32 => {
            let (width, height) = validate_dims_and_limits(w, h, limits)?;
            validate_strided_source(frame.data().len(), width, height, 4, stride, "BGRA32")?;
            mat.try_resize(h, w, 3)?;
            bgra32_to_bgr_strided(frame.data(), mat.data_mut(), width, height, stride);
            mat.set_colorimetry(
                if space == ColorSpace::Unknown {
                    ColorSpace::Srgb
                } else {
                    space
                },
                if range == ColorRange::Unknown {
                    ColorRange::Full
                } else {
                    range
                },
            );
        }
        other => {
            return Err(CameraError::DecodeError(format!(
                "unsupported pixel format for decode: {:?}",
                other
            )));
        }
    }

    Ok(())
}

fn validate_dims_and_limits(w: u32, h: u32, limits: FrameDecodeLimits) -> Result<(usize, usize)> {
    if w == 0 || h == 0 {
        return Err(CameraError::DecodeError(format!(
            "invalid zero frame dimensions: {}x{}",
            w, h
        )));
    }
    if w > limits.max_width || h > limits.max_height {
        return Err(CameraError::DecodeError(format!(
            "frame dimensions {}x{} exceed decode limit {}x{}",
            w, h, limits.max_width, limits.max_height
        )));
    }
    let out_bytes = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            CameraError::DecodeError(format!("output buffer size overflow for {}x{}", w, h))
        })?;
    if out_bytes > limits.max_output_bytes {
        return Err(CameraError::DecodeError(format!(
            "decoded BGR24 size ({out_bytes} bytes) exceeds limit ({} bytes)",
            limits.max_output_bytes
        )));
    }
    Ok((w as usize, h as usize))
}

fn validate_strided_source(
    src_len: usize,
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
    stride: usize,
    format_name: &str,
) -> Result<()> {
    let packed_row = width.checked_mul(bytes_per_pixel).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "{format_name} row byte width overflow for {}x{}",
            width, height
        ))
    })?;
    let src_stride = if stride == 0 {
        packed_row
    } else if stride < packed_row {
        return Err(CameraError::DecodeError(format!(
            "{format_name} stride ({stride}) is smaller than packed row width ({packed_row})"
        )));
    } else {
        stride
    };
    let min_src = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(packed_row))
        .ok_or_else(|| {
            CameraError::DecodeError(format!(
                "{format_name} source buffer size overflow for {}x{}",
                width, height
            ))
        })?;
    if src_len < min_src {
        return Err(CameraError::DecodeError(format!(
            "{format_name} frame buffer too small: got {src_len} bytes, need at least {min_src}"
        )));
    }
    Ok(())
}

fn validate_nv12_source(src_len: usize, width: usize, height: usize, stride: usize) -> Result<()> {
    let uv_row_bytes = width.div_ceil(2).checked_mul(2).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "NV12 UV row width overflow for {}x{}",
            width, height
        ))
    })?;
    let src_stride = if stride == 0 {
        if !width.is_multiple_of(2) {
            return Err(CameraError::DecodeError(format!(
                "NV12 requires even width (or explicit stride >= {uv_row_bytes}), got odd width {width}"
            )));
        }
        width
    } else if stride < uv_row_bytes {
        return Err(CameraError::DecodeError(format!(
            "NV12 stride ({stride}) is smaller than required UV row width ({uv_row_bytes})"
        )));
    } else {
        stride
    };
    let y_plane_size = src_stride.checked_mul(height).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "NV12 Y-plane size overflow for {}x{}",
            width, height
        ))
    })?;
    let uv_height = height.div_ceil(2);
    let min_src = (uv_height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(uv_row_bytes))
        .and_then(|v| v.checked_add(y_plane_size))
        .ok_or_else(|| {
            CameraError::DecodeError(format!(
                "NV12 source buffer size overflow for {}x{}",
                width, height
            ))
        })?;
    if src_len < min_src {
        return Err(CameraError::DecodeError(format!(
            "NV12 frame buffer too small: got {src_len} bytes, need at least {min_src}"
        )));
    }
    Ok(())
}

// ─── MJPEG Annex K DHT Repair ───────────────────────────────────────────────

/// Standard ISO/IEC 10918-1 Annex K baseline Huffman table segment (DC luma, AC luma,
/// DC chroma, AC chroma) injected into non-compliant UVC MJPEG frames that omit `0xFFC4` (DHT).
#[rustfmt::skip]
const MJPEG_ANNEX_K_DHT: [u8; 420] = [
    0xFF, 0xC4, 0x01, 0xA2,
    // Table 0: Luminance DC (class=0, id=0)
    0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
    // Table 1: Chrominance DC (class=0, id=1)
    0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
    // Table 2: Luminance AC (class=1, id=0)
    0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D,
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
    // Table 3: Chrominance AC (class=1, id=1)
    0x11, 0x00, 0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77,
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

/// Ensure an MJPEG byte stream contains a `DHT` (`0xFF 0xC4`) segment before `SOS` (`0xFF 0xDA`).
///
/// Returns `Cow::Borrowed(src)` with zero allocation for compliant JPEGs; only allocates and
/// inserts the standard Annex K Huffman table immediately before `SOS` when a valid SOI JPEG omits `DHT`.
pub fn ensure_mjpeg_huffman_tables(src: &[u8]) -> Cow<'_, [u8]> {
    ensure_mjpeg_huffman_tables_with_limits(src, None)
}

/// Internal helper for [`ensure_mjpeg_huffman_tables`] that validates `SOF` presence,
/// optional [`FrameDecodeLimits`] dimension/output ceilings, and trailing `EOI` framing
/// before allocating a repaired copy. Malformed or oversized payloads return
/// `Cow::Borrowed(src)` with zero allocation so downstream decoding rejects them cleanly.
fn ensure_mjpeg_huffman_tables_with_limits(
    src: &[u8],
    limits: Option<FrameDecodeLimits>,
) -> Cow<'_, [u8]> {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return Cow::Borrowed(src);
    }

    let mut pos = 2usize;
    let mut has_dht = false;
    let mut sof_dims: Option<(u32, u32)> = None;
    let mut sos_offset = None;

    while pos + 1 < src.len() {
        // Advance past fill bytes `0xFF`.
        if src[pos] != 0xFF {
            return Cow::Borrowed(src);
        }
        let marker_start = pos;
        while pos < src.len() && src[pos] == 0xFF {
            pos += 1;
        }
        if pos >= src.len() {
            break;
        }
        let marker = src[pos];
        pos += 1;

        match marker {
            // Standalone markers with no length payload.
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            // EOI
            0xD9 => break,
            // DHT: Huffman table already present — no repair needed.
            0xC4 => {
                has_dht = true;
                break;
            }
            // SOS: Start of Scan — inject Annex K DHT right before this marker if missing.
            0xDA => {
                sos_offset = Some(marker_start);
                break;
            }
            // SOF0..=SOF3, SOF5..=SOF7, SOF9..=SOF11, SOF13..=SOF15: capture frame dimensions.
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                if pos + 2 > src.len() {
                    break;
                }
                let seg_len = u16::from_be_bytes([src[pos], src[pos + 1]]) as usize;
                if seg_len < 7 || pos + seg_len > src.len() {
                    break;
                }
                let h = u32::from(u16::from_be_bytes([src[pos + 3], src[pos + 4]]));
                let w = u32::from(u16::from_be_bytes([src[pos + 5], src[pos + 6]]));
                if w > 0 && h > 0 && sof_dims.is_none() {
                    sof_dims = Some((w, h));
                }
                pos += seg_len;
            }
            // Variable-length marker segment.
            _ => {
                if pos + 2 > src.len() {
                    break;
                }
                let seg_len = u16::from_be_bytes([src[pos], src[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > src.len() {
                    break;
                }
                pos += seg_len;
            }
        }
    }

    if has_dht {
        return Cow::Borrowed(src);
    }

    let Some(sos) = sos_offset else {
        return Cow::Borrowed(src);
    };
    if let Some(lim) = limits {
        let Some((w, h)) = sof_dims else {
            return Cow::Borrowed(src);
        };
        if validate_dims_and_limits(w, h, lim).is_err() {
            return Cow::Borrowed(src);
        }
    }
    if !has_eoi_after_sos(src) {
        return Cow::Borrowed(src);
    }

    let Some(needed) = src.len().checked_add(MJPEG_ANNEX_K_DHT.len()) else {
        return Cow::Borrowed(src);
    };
    let mut repaired = Vec::new();
    if repaired.try_reserve_exact(needed).is_err() {
        return Cow::Borrowed(src);
    }
    repaired.extend_from_slice(&src[..sos]);
    repaired.extend_from_slice(&MJPEG_ANNEX_K_DHT);
    repaired.extend_from_slice(&src[sos..]);
    Cow::Owned(repaired)
}

// ─── MJPEG decode ───────────────────────────────────────────────────────────

/// Maximum progressive/multi-scan SOS segments allowed by the TurboJPEG path to prevent
/// scan-flood DoS and mirror `zune-jpeg` strictness.
#[cfg(feature = "turbojpeg")]
const MAX_TURBOJPEG_SCANS: usize = 64;

/// Validate JPEG framing (`SOI`, bounded `SOS` scans, `0xFF 0x00` stuffing, `RST0..=RST7`,
/// and `EOI`) before invoking `libjpeg-turbo`, which otherwise emits non-fatal warnings and
/// produces partial output on truncated scans or unbounded progressive streams.
/// Trailing UVC DMA padding or ring-buffer bytes after `EOI` are ignored.
#[cfg(feature = "turbojpeg")]
fn validate_jpeg_stream_for_turbojpeg(src: &[u8]) -> Result<()> {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return Err(CameraError::DecodeError(
            "invalid JPEG stream: missing SOI marker".into(),
        ));
    }

    let mut pos = 2usize;
    let mut sos_count = 0usize;
    let mut pending_marker: Option<u8> = None;

    loop {
        let marker = if let Some(m) = pending_marker.take() {
            m
        } else {
            if pos >= src.len() || src[pos] != 0xFF {
                return Err(CameraError::DecodeError(
                    "invalid JPEG stream: expected marker prefix 0xFF".into(),
                ));
            }
            while pos < src.len() && src[pos] == 0xFF {
                pos += 1;
            }
            if pos >= src.len() {
                return Err(CameraError::DecodeError(
                    "truncated JPEG stream: trailing 0xFF marker prefix".into(),
                ));
            }
            let m = src[pos];
            pos += 1;
            m
        };

        match marker {
            // EOI: stream complete; ignore trailing UVC/DMA padding after EOI.
            0xD9 => {
                if sos_count == 0 {
                    return Err(CameraError::DecodeError(
                        "invalid JPEG stream: missing SOS scan".into(),
                    ));
                }
                return Ok(());
            }
            // Standalone markers without a length payload (TEM, RST0..=RST7).
            0x01 | 0xD0..=0xD7 => continue,
            // Stuffed byte or unexpected SOI outside offset 0.
            0x00 | 0xD8 => {
                return Err(CameraError::DecodeError(format!(
                    "invalid JPEG marker 0xFF{marker:02X} outside entropy scan"
                )));
            }
            // SOS: Start of Scan header followed by entropy-coded data.
            0xDA => {
                if pos + 2 > src.len() {
                    return Err(CameraError::DecodeError(
                        "truncated JPEG SOS marker segment".into(),
                    ));
                }
                let seg_len = u16::from_be_bytes([src[pos], src[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > src.len() {
                    return Err(CameraError::DecodeError(
                        "invalid JPEG SOS marker segment length".into(),
                    ));
                }
                pos += seg_len;

                sos_count += 1;
                if sos_count > MAX_TURBOJPEG_SCANS {
                    return Err(CameraError::DecodeError(format!(
                        "JPEG scan count exceeds maximum limit ({MAX_TURBOJPEG_SCANS})"
                    )));
                }

                // Scan entropy-coded data until the next non-stuffed, non-RST marker.
                while let Some(rel) = src[pos..].iter().position(|&b| b == 0xFF) {
                    pos += rel;
                    if pos + 1 >= src.len() {
                        return Err(CameraError::DecodeError(
                            "truncated JPEG stream: trailing 0xFF in scan data".into(),
                        ));
                    }
                    if src[pos + 1] == 0x00 {
                        // Byte-stuffed 0xFF inside entropy-coded data.
                        pos += 2;
                        continue;
                    }
                    while pos < src.len() && src[pos] == 0xFF {
                        pos += 1;
                    }
                    if pos >= src.len() {
                        return Err(CameraError::DecodeError(
                            "truncated JPEG stream: trailing 0xFF fill in scan data".into(),
                        ));
                    }
                    let next_marker = src[pos];
                    pos += 1;
                    if (0xD0..=0xD7).contains(&next_marker) {
                        // Restart marker inside entropy scan; scan continues.
                        continue;
                    }
                    pending_marker = Some(next_marker);
                    break;
                }
                if pending_marker.is_none() {
                    return Err(CameraError::DecodeError(
                        "truncated JPEG stream: missing EOI marker".into(),
                    ));
                }
            }
            // Variable-length marker segment.
            _ => {
                if pos + 2 > src.len() {
                    return Err(CameraError::DecodeError(
                        "truncated JPEG marker segment".into(),
                    ));
                }
                let seg_len = u16::from_be_bytes([src[pos], src[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > src.len() {
                    return Err(CameraError::DecodeError(
                        "invalid JPEG marker segment length".into(),
                    ));
                }
                pos += seg_len;
            }
        }
    }
}

/// Convert Adobe-inverted CMYK (`[C, M, Y, K]` from `libjpeg-turbo`) to packed BGR24 (`[B, G, R]`).
#[cfg(feature = "turbojpeg")]
fn cmyk_to_bgr(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        let k = u16::from(s[3]);
        d[0] = ((u16::from(s[2]) * k + 127) / 255) as u8;
        d[1] = ((u16::from(s[1]) * k + 127) / 255) as u8;
        d[2] = ((u16::from(s[0]) * k + 127) / 255) as u8;
    }
}

/// Decode MJPEG data to BGR using TurboJPEG (SIMD-accelerated).
///
/// Decompresses into a reusable staging buffer before touching `mat` so truncated/corrupt scans
/// or OOM errors leave `mat` (pixels, dimensions, channels, and backing capacity) completely
/// intact, and converts CMYK/YCCK JPEGs via `TJPixelFormat::CMYK` -> BGR24.
#[cfg(feature = "turbojpeg")]
fn decode_mjpeg(
    src: &[u8],
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    decompressor: Option<&mut turbojpeg::Decompressor>,
    scratch_opt: Option<&mut Vec<u8>>,
) -> Result<()> {
    use turbojpeg::{
        Colorspace as TJColorspace, Decompressor, Image, PixelFormat as TJPixelFormat,
    };

    validate_jpeg_stream_for_turbojpeg(src)?;

    if !has_eoi_after_sos(src) {
        return Err(CameraError::DecodeError(
            "JPEG stream missing EOI marker after SOS scan header".to_string(),
        ));
    }

    let mut owned_decompressor;
    let dec = match decompressor {
        Some(d) => d,
        None => {
            owned_decompressor = Decompressor::new()
                .map_err(|e| CameraError::DecodeError(format!("turbojpeg init: {}", e)))?;
            &mut owned_decompressor
        }
    };

    let header = dec
        .read_header(src)
        .map_err(|e| CameraError::DecodeError(format!("JPEG header: {}", e)))?;

    let w = u32::try_from(header.width).map_err(|_| {
        CameraError::DecodeError(format!("JPEG width exceeds u32::MAX: {}", header.width))
    })?;
    let h = u32::try_from(header.height).map_err(|_| {
        CameraError::DecodeError(format!("JPEG height exceeds u32::MAX: {}", header.height))
    })?;
    let (width, height) = validate_dims_and_limits(w, h, limits)?;

    let is_cmyk = matches!(header.colorspace, TJColorspace::CMYK | TJColorspace::YCCK);
    let (scratch_pitch, scratch_len) =
        validate_turbojpeg_working_set(src, width, height, is_cmyk, limits)?;
    let tj_format = if is_cmyk {
        TJPixelFormat::CMYK
    } else {
        TJPixelFormat::BGR
    };

    if let Some(scratch) = scratch_opt {
        let mut stage = ScratchStageGuard::new(scratch);
        try_resize_vec(&mut stage.buf, scratch_len)?;
        let image = Image {
            pixels: &mut stage.buf[..scratch_len],
            width: header.width,
            pitch: scratch_pitch,
            height: header.height,
            format: tj_format,
        };
        dec.decompress(src, image)
            .map_err(|e| CameraError::DecodeError(format!("JPEG decompress: {}", e)))?;
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if is_cmyk {
            cmyk_to_bgr(&scratch[..scratch_len], mat.data_mut());
        } else {
            mat.data_mut().copy_from_slice(&scratch[..scratch_len]);
        }
    } else {
        let mut stage = ScratchStageGuard::new(&mut mat.scratch);
        try_resize_vec(&mut stage.buf, scratch_len)?;
        let image = Image {
            pixels: &mut stage.buf[..scratch_len],
            width: header.width,
            pitch: scratch_pitch,
            height: header.height,
            format: tj_format,
        };
        dec.decompress(src, image)
            .map_err(|e| CameraError::DecodeError(format!("JPEG decompress: {}", e)))?;
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if is_cmyk {
            cmyk_to_bgr(&mat.scratch[..scratch_len], &mut mat.data);
        } else {
            mat.data.copy_from_slice(&mat.scratch[..scratch_len]);
        }
    }

    Ok(())
}

/// Lightweight O(N_input) pre-check verifying that `src` contains a valid `SOS` (`0xFF 0xDA`)
/// header followed by at least one scan byte and an `EOI` (`0xFF 0xD9`) marker.
///
/// Walking markers up to `SOS` prevents an `EOI` inside an embedded APP1/EXIF thumbnail
/// from satisfying the check, and rejects truncated header-only frames before allocating a
/// large `W × H × 3` staging buffer.
fn has_eoi_after_sos(src: &[u8]) -> bool {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return false;
    }
    let mut i = 2usize;
    while i < src.len() {
        if src[i] != 0xFF {
            return false;
        }
        while i < src.len() && src[i] == 0xFF {
            i += 1;
        }
        if i >= src.len() {
            return false;
        }
        let marker = src[i];
        i += 1;

        match marker {
            // Stuffed zero byte, TEM, RST0..RST7, SOI have no length payload.
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            // EOI before SOS means no scan data exists.
            0xD9 => return false,
            _ => {
                if i + 2 > src.len() {
                    return false;
                }
                let seg_len = u16::from_be_bytes([src[i], src[i + 1]]) as usize;
                if seg_len < 2 || i + seg_len > src.len() {
                    return false;
                }
                i += seg_len;
                if marker == 0xDA {
                    // Require at least 1 scan byte before the EOI marker (`0xFF 0xD9`).
                    return src[i..]
                        .windows(2)
                        .position(|w| w == [0xFF, 0xD9])
                        .is_some_and(|pos| pos > 0);
                }
            }
        }
    }
    false
}

fn try_resize_vec(buf: &mut Vec<u8>, needed: usize) -> Result<()> {
    if needed > isize::MAX as usize {
        return Err(CameraError::DecodeError(format!(
            "JPEG staging buffer size {needed} exceeds address space limit"
        )));
    }
    if needed > buf.capacity() {
        let additional = needed - buf.len();
        buf.try_reserve_exact(additional).map_err(|_| {
            CameraError::DecodeError(format!(
                "failed to allocate {needed} bytes for JPEG staging buffer"
            ))
        })?;
    }
    if buf.len() != needed {
        buf.resize(needed, 0);
    }
    Ok(())
}

/// RAII staging guard for a reusable MJPEG scratch buffer (`Camera::mjpeg_scratch` or `Mat::scratch`).
///
/// Records the slot's prior capacity before decoding:
/// - If decoding succeeds and [`Self::commit`] is called, the buffer (including any growth) is
///   restored to `slot` for zero-allocation steady-state reuse.
/// - If decoding fails or unwinds without `commit()`, any capacity grown specifically for the
///   rejected frame is discarded (`Vec::new()` when `prev_cap == 0`, or `shrink_to(prev_cap)`
///   when pre-warmed) so a single corrupt frame cannot permanently pin up to `max_output_bytes`.
struct ScratchStageGuard<'a> {
    slot: &'a mut Vec<u8>,
    buf: Vec<u8>,
    prev_cap: usize,
    committed: bool,
}

impl<'a> ScratchStageGuard<'a> {
    fn new(slot: &'a mut Vec<u8>) -> Self {
        let buf = std::mem::take(slot);
        let prev_cap = buf.capacity();
        Self {
            slot,
            buf,
            prev_cap,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for ScratchStageGuard<'_> {
    fn drop(&mut self) {
        if self.committed || self.buf.capacity() <= self.prev_cap {
            *self.slot = std::mem::take(&mut self.buf);
        } else if self.prev_cap == 0 {
            *self.slot = Vec::new();
        } else {
            self.buf.clear();
            self.buf.shrink_to(self.prev_cap);
            *self.slot = std::mem::take(&mut self.buf);
        }
    }
}

/// Parsed JPEG `SOF` + first `SOS` metadata used for pre-decode working-set accounting.
struct JpegScanHeaderInfo {
    #[cfg_attr(not(feature = "turbojpeg"), allow(dead_code))]
    sof_marker: u8,
    sampling: Vec<(usize, usize)>,
    #[cfg_attr(not(feature = "turbojpeg"), allow(dead_code))]
    first_sos_components: Option<u8>,
}

/// Extract `SOF` marker, per-component `(h_samp, v_samp)` factors, and first `SOS` component
/// count (`Ns`) from `src`.
///
/// Shared by both `zune-jpeg` and `turbojpeg` working-set checks so progressive (`SOF2`) and
/// multi-scan baseline (`Ns < num_components`) DCT buffers are bounded before decompression.
fn parse_jpeg_scan_header_info(src: &[u8]) -> Option<JpegScanHeaderInfo> {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    let mut sof_marker = None;
    let mut sampling: Option<Vec<(usize, usize)>> = None;
    let mut first_sos_components = None;

    while i < src.len() {
        if src[i] != 0xFF {
            break;
        }
        while i < src.len() && src[i] == 0xFF {
            i += 1;
        }
        if i >= src.len() {
            break;
        }
        let marker = src[i];
        i += 1;
        match marker {
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            0xD9 => break,
            _ => {
                if i + 2 > src.len() {
                    break;
                }
                let seg_len = u16::from_be_bytes([src[i], src[i + 1]]) as usize;
                if seg_len < 2 || i + seg_len > src.len() {
                    break;
                }
                let payload = &src[i + 2..i + seg_len];
                i += seg_len;
                let is_sof =
                    (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
                if is_sof && sampling.is_none() {
                    if payload.len() < 6 {
                        return None;
                    }
                    let ncomp = payload[5] as usize;
                    if ncomp == 0 || payload.len() < 6 + ncomp * 3 {
                        return None;
                    }
                    let mut factors = Vec::with_capacity(ncomp);
                    for c in 0..ncomp {
                        let hv = payload[6 + c * 3 + 1];
                        let hs = usize::from(hv >> 4);
                        let vs = usize::from(hv & 0x0F);
                        if hs == 0 || vs == 0 {
                            return None;
                        }
                        factors.push((hs, vs));
                    }
                    sof_marker = Some(marker);
                    sampling = Some(factors);
                } else if marker == 0xDA {
                    if !payload.is_empty() {
                        first_sos_components = Some(payload[0]);
                    }
                    break;
                }
            }
        }
    }

    Some(JpegScanHeaderInfo {
        sof_marker: sof_marker?,
        sampling: sampling?,
        first_sos_components,
    })
}

/// Validate `turbojpeg` staging-buffer and progressive/multi-scan `libjpeg-turbo` `JBLOCK`
/// (`i16[64]` = 128 B/block) working-set limits before allocating `scratch` or calling
/// `Decompressor::decompress()`.
///
/// Note: `turbojpeg 1.4.0`'s safe `Decompressor` wrapper does not expose `tj3Set`
/// (`TJPARAM_MAXMEMORY`/`TJPARAM_MAXPIXELS`) without breaking the public
/// `Option<&mut turbojpeg::Decompressor>` API, so this pre-decode check enforces exact
/// CMYK 4-bpp staging and MCU-rounded progressive/multi-scan coefficient caps upfront.
#[cfg(any(feature = "turbojpeg", test))]
fn validate_turbojpeg_working_set(
    src: &[u8],
    width: usize,
    height: usize,
    is_cmyk: bool,
    limits: FrameDecodeLimits,
) -> Result<(usize, usize)> {
    let bpp = if is_cmyk { 4usize } else { 3usize };
    let scratch_pitch = width.checked_mul(bpp).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "JPEG staging row stride overflow for {width}x{height} ({bpp} bpp)"
        ))
    })?;
    let scratch_len = height.checked_mul(scratch_pitch).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "JPEG staging buffer size overflow for {width}x{height} ({bpp} bpp)"
        ))
    })?;
    if scratch_len > isize::MAX as usize {
        return Err(CameraError::DecodeError(format!(
            "JPEG staging buffer size {scratch_len} exceeds address space limit for {width}x{height}"
        )));
    }
    if scratch_len > limits.max_output_bytes {
        return Err(CameraError::DecodeError(format!(
            "JPEG staging buffer size ({scratch_len} bytes, {bpp} bpp) exceeds limit ({} bytes)",
            limits.max_output_bytes
        )));
    }

    if let Some(scan_info) = parse_jpeg_scan_header_info(src) {
        let is_progressive = matches!(scan_info.sof_marker, 0xC2 | 0xC6 | 0xCA | 0xCE);
        let is_multi_scan = !is_progressive
            && scan_info
                .first_sos_components
                .is_some_and(|ns| usize::from(ns) < scan_info.sampling.len());
        if is_progressive || is_multi_scan {
            let max_h = scan_info
                .sampling
                .iter()
                .map(|&(hs, _)| hs)
                .max()
                .unwrap_or(1)
                .max(1);
            let max_v = scan_info
                .sampling
                .iter()
                .map(|&(_, vs)| vs)
                .max()
                .unwrap_or(1)
                .max(1);
            let mcu_w = max_h.checked_mul(8).ok_or_else(|| {
                CameraError::DecodeError(format!("JPEG MCU width overflow for {width}x{height}"))
            })?;
            let mcu_h = max_v.checked_mul(8).ok_or_else(|| {
                CameraError::DecodeError(format!("JPEG MCU height overflow for {width}x{height}"))
            })?;
            let mcu_cols = width.div_ceil(mcu_w);
            let mcu_rows = height.div_ceil(mcu_h);

            // `libjpeg-turbo` allocates virtual `JBLOCK` (`short[64]` = 128 B/block) arrays.
            let bytes_per_jblock = 64 * std::mem::size_of::<i16>();
            let mut coeff_bytes = 0usize;
            for &(hs, vs) in &scan_info.sampling {
                let comp_blocks = mcu_cols
                    .checked_mul(hs)
                    .and_then(|v| v.checked_mul(mcu_rows))
                    .and_then(|v| v.checked_mul(vs))
                    .ok_or_else(|| {
                        CameraError::DecodeError(format!(
                            "JPEG JBLOCK count overflow for {width}x{height}"
                        ))
                    })?;
                let plane_bytes = comp_blocks.checked_mul(bytes_per_jblock).ok_or_else(|| {
                    CameraError::DecodeError(format!(
                        "JPEG JBLOCK plane size overflow for {width}x{height}"
                    ))
                })?;
                coeff_bytes = coeff_bytes.checked_add(plane_bytes).ok_or_else(|| {
                    CameraError::DecodeError(format!(
                        "JPEG JBLOCK working-set overflow for {width}x{height}"
                    ))
                })?;
            }

            let total_working_set = scratch_len.checked_add(coeff_bytes).ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "turbojpeg working-set size overflow for {width}x{height}"
                ))
            })?;
            if total_working_set > limits.max_output_bytes {
                return Err(CameraError::DecodeError(format!(
                    "turbojpeg progressive/multi-scan working set ({total_working_set} bytes: \
                     {scratch_len} staging + {coeff_bytes} JBLOCK coefficients) exceeds limit ({} bytes)",
                    limits.max_output_bytes
                )));
            }
        }
    }

    Ok((scratch_pitch, scratch_len))
}

/// Extract `(h_samp, v_samp)` per component from the first JPEG `SOF` marker in `src`.
///
/// Used to compute exact MCU-rounded DCT coefficient working sets for progressive and
/// multi-scan baseline JPEGs before `zune-jpeg` allocates its internal coefficient planes.
#[cfg(not(feature = "turbojpeg"))]
fn parse_jpeg_sof_sampling(src: &[u8]) -> Option<Vec<(usize, usize)>> {
    parse_jpeg_scan_header_info(src).map(|info| info.sampling)
}

/// Compute `zune-jpeg`'s buffered DCT coefficient working-set size in bytes for progressive
/// or multi-scan baseline JPEGs, accounting for:
/// - MCU rounding (`mcu_cols * h_samp * 8` × `mcu_rows * v_samp * 8` per component),
/// - `i16` coefficients (128 B/block) + `nonzero: Vec<u64>` mask (8 B/block) = 136 B/block
///   for progressive (`SOF2`) scans, and
/// - `i32` coefficients (256 B/block) for multi-scan baseline/sequential (`SOF0`/`SOF1`) scans.
#[cfg(not(feature = "turbojpeg"))]
fn estimate_zune_coeff_working_set_bytes(
    width: usize,
    height: usize,
    sampling: &[(usize, usize)],
    is_progressive: bool,
) -> Result<usize> {
    let max_h = sampling.iter().map(|&(hs, _)| hs).max().unwrap_or(1).max(1);
    let max_v = sampling.iter().map(|&(_, vs)| vs).max().unwrap_or(1).max(1);
    let mcu_w = max_h.checked_mul(8).ok_or_else(|| {
        CameraError::DecodeError(format!("JPEG MCU width overflow for {width}x{height}"))
    })?;
    let mcu_h = max_v.checked_mul(8).ok_or_else(|| {
        CameraError::DecodeError(format!("JPEG MCU height overflow for {width}x{height}"))
    })?;
    let mcu_cols = width.div_ceil(mcu_w);
    let mcu_rows = height.div_ceil(mcu_h);

    // Progressive: `Vec<i16>` (64 * 2 B) + `nonzero: Vec<u64>` (8 B per 8x8 block) = 136 B/block.
    // Multi-scan baseline: `Vec<i32>` (64 * 4 B) = 256 B/block.
    let bytes_per_block: usize = if is_progressive {
        64 * std::mem::size_of::<i16>() + std::mem::size_of::<u64>()
    } else {
        64 * std::mem::size_of::<i32>()
    };

    let mut total = 0usize;
    for &(hs, vs) in sampling {
        let comp_blocks = mcu_cols
            .checked_mul(hs)
            .and_then(|v| v.checked_mul(mcu_rows))
            .and_then(|v| v.checked_mul(vs))
            .ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "JPEG MCU block count overflow for {width}x{height}"
                ))
            })?;
        let plane_bytes = comp_blocks.checked_mul(bytes_per_block).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "JPEG coefficient plane size overflow for {width}x{height}"
            ))
        })?;
        total = total.checked_add(plane_bytes).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "JPEG coefficient working-set overflow for {width}x{height}"
            ))
        })?;
    }
    Ok(total)
}

/// Decode on the calling thread, including when it belongs to a bounded RustCV pool.
/// Decodes into a reusable staging buffer via `JpegDecoder::decode_into` so steady-state
/// frames perform zero large heap allocations and truncated/corrupt scans leave `mat` untouched.
#[cfg(not(feature = "turbojpeg"))]
fn decode_mjpeg(
    src: &[u8],
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    scratch_opt: Option<&mut Vec<u8>>,
) -> Result<()> {
    use zune_jpeg::zune_core::{
        bytestream::ZCursor, colorspace::ColorSpace as JpegColorSpace, options::DecoderOptions,
    };
    use zune_jpeg::JpegDecoder;

    if !has_eoi_after_sos(src) {
        return Err(CameraError::DecodeError(
            "JPEG stream missing EOI marker after SOS scan header".to_string(),
        ));
    }

    // Start with RGB (supported for YCbCr, grayscale, RGB, and CMYK/YCCK inputs alike),
    // then upgrade YCbCr inputs to direct SIMD BGR output after parsing the header.
    let options = DecoderOptions::default()
        .set_num_threads(1)
        .set_max_width(limits.max_width as usize)
        .set_max_height(limits.max_height as usize)
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(JpegColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(src), options);
    decoder
        .decode_headers()
        .map_err(|e| CameraError::DecodeError(format!("JPEG header: {e}")))?;
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| CameraError::DecodeError("missing JPEG image info".into()))?;

    // JPEG stores both dimensions in 16-bit SOF fields.
    let (w, h) = (width as u32, height as u32);
    validate_dims_and_limits(w, h, limits)?;
    // validate_dims_and_limits checked the packed three-channel size for overflow.
    let expected = width * height * 3;

    // Progressive (SOF2) and multi-scan baseline JPEGs buffer full-image DCT coefficient planes
    // inside `zune-jpeg` in addition to the output buffer:
    // - Progressive: `i16` coefficients (128 B/block) + `nonzero: Vec<u64>` mask (8 B/block).
    // - Multi-scan baseline: `i32` coefficients (256 B/block).
    // Enforce the MCU-rounded working set against `limits.max_output_bytes` before decoding.
    let info = decoder
        .info()
        .ok_or_else(|| CameraError::DecodeError("missing JPEG image info".into()))?;
    let is_progressive = info.sof.is_progressive();
    let buffers_coeffs = decoder.buffers_all_coefficients().unwrap_or(false) || is_progressive;
    if buffers_coeffs {
        let mcu_coeff_bytes = if let Some(sampling) = parse_jpeg_sof_sampling(src) {
            estimate_zune_coeff_working_set_bytes(width, height, &sampling, is_progressive)?
        } else {
            0
        };
        let layout_coeff_bytes = {
            let raw = decoder.raw_output();
            let layout = raw.layout().ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "JPEG coefficient layout overflow for {width}x{height}"
                ))
            })?;
            let comp_count = raw
                .num_components()
                .unwrap_or(usize::from(info.components))
                .min(layout.len());
            let mut total_coeff_bytes = 0usize;
            for plane in &layout[..comp_count] {
                let plane_bytes = if is_progressive {
                    let coeffs = plane
                        .byte_size
                        .checked_mul(std::mem::size_of::<i16>())
                        .ok_or_else(|| {
                            CameraError::DecodeError(format!(
                                "JPEG coefficient plane size overflow for {width}x{height}"
                            ))
                        })?;
                    let mask = plane
                        .byte_size
                        .div_ceil(64)
                        .checked_mul(std::mem::size_of::<u64>())
                        .ok_or_else(|| {
                            CameraError::DecodeError(format!(
                                "JPEG nonzero mask size overflow for {width}x{height}"
                            ))
                        })?;
                    coeffs.checked_add(mask).ok_or_else(|| {
                        CameraError::DecodeError(format!(
                            "JPEG progressive plane size overflow for {width}x{height}"
                        ))
                    })?
                } else {
                    plane
                        .byte_size
                        .checked_mul(std::mem::size_of::<i32>())
                        .ok_or_else(|| {
                            CameraError::DecodeError(format!(
                                "JPEG multi-scan plane size overflow for {width}x{height}"
                            ))
                        })?
                };
                total_coeff_bytes =
                    total_coeff_bytes.checked_add(plane_bytes).ok_or_else(|| {
                        CameraError::DecodeError(format!(
                            "JPEG coefficient working-set overflow for {width}x{height}"
                        ))
                    })?;
            }
            total_coeff_bytes
        };
        let coeff_bytes = mcu_coeff_bytes.max(layout_coeff_bytes);
        let total_working_set = expected.checked_add(coeff_bytes).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "JPEG working-set size overflow for {width}x{height}"
            ))
        })?;
        if total_working_set > limits.max_output_bytes {
            return Err(CameraError::DecodeError(format!(
                "progressive/multi-scan JPEG working set ({total_working_set} bytes: \
                 {expected} output + {coeff_bytes} coefficients) exceeds limit ({} bytes)",
                limits.max_output_bytes
            )));
        }
    }

    let direct_bgr = decoder.input_colorspace() == Some(JpegColorSpace::YCbCr);
    if direct_bgr {
        decoder.set_options(options.jpeg_set_out_colorspace(JpegColorSpace::BGR));
    }
    if decoder.output_buffer_size() != Some(expected) {
        return Err(CameraError::DecodeError(format!(
            "unexpected JPEG output buffer size {:?}, expected {expected}",
            decoder.output_buffer_size()
        )));
    }

    // Decode into a reusable staging buffer before mutating `mat` so a truncated/corrupt scan
    // leaves the previous frame (pixels, dimensions, and backing capacity) completely intact,
    // and any scratch growth triggered solely for a rejected frame is reclaimed on drop.
    // Drop `decoder` immediately after `decode_into` so buffered progressive/multi-scan DCT
    // planes are freed before `mat.try_resize` allocates or copies.
    if let Some(scratch) = scratch_opt {
        let mut stage = ScratchStageGuard::new(scratch);
        try_resize_vec(&mut stage.buf, expected)?;
        decoder
            .decode_into(&mut stage.buf[..expected])
            .map_err(|e| CameraError::DecodeError(format!("JPEG decode: {e}")))?;
        drop(decoder);
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if direct_bgr {
            mat.data.copy_from_slice(&scratch[..expected]);
        } else {
            rgb_to_bgr(&scratch[..expected], &mut mat.data);
        }
    } else {
        let mut stage = ScratchStageGuard::new(&mut mat.scratch);
        try_resize_vec(&mut stage.buf, expected)?;
        decoder
            .decode_into(&mut stage.buf[..expected])
            .map_err(|e| CameraError::DecodeError(format!("JPEG decode: {e}")))?;
        drop(decoder);
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if direct_bgr {
            mat.data.copy_from_slice(&mat.scratch[..expected]);
        } else {
            rgb_to_bgr(&mat.scratch[..expected], &mut mat.data);
        }
    }
    Ok(())
}

// ─── YUYV → BGR ─────────────────────────────────────────────────────────────

/// Convert tightly packed YUYV (YUV 4:2:2) data to BGR24 using BT.601 limited-range integer math.
///
/// `width` must be even (`width >= 2` and `width % 2 == 0`); odd widths, `width < 2`, or
/// `height == 0` return early without modifying `dst`.
pub fn yuyv_to_bgr(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    yuyv_to_bgr_strided(src, dst, width, height, 0);
}

/// Stride-aware YUYV (YUV 4:2:2) to packed BGR24 conversion (BT.601 limited range).
///
/// A zero stride means packed rows (`2 * width` bytes). A shorter nonzero stride,
/// an odd width, or a zero dimension leaves `dst` unchanged.
pub fn yuyv_to_bgr_strided(src: &[u8], dst: &mut [u8], width: usize, height: usize, stride: usize) {
    yuyv_to_bgr_strided_coeffs(
        src,
        dst,
        width,
        height,
        stride,
        YuvCoeffs::from_colorimetry(ColorSpace::Bt601, ColorRange::Limited),
    );
}

fn yuyv_to_bgr_strided_coeffs(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
    c: YuvCoeffs,
) {
    if height == 0 || width < 2 || !width.is_multiple_of(2) {
        return;
    }
    let Some(packed_row_bytes) = width.checked_mul(2) else {
        return;
    };
    let src_stride = if stride == 0 {
        packed_row_bytes
    } else {
        stride
    };
    if src_stride < packed_row_bytes {
        return;
    }
    let Some(dst_row_bytes) = width.checked_mul(3) else {
        return;
    };
    let pairs_per_row = width / 2;

    let Some(min_src) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(pairs_per_row * 4))
    else {
        return;
    };
    let Some(min_dst) = height.checked_mul(dst_row_bytes) else {
        return;
    };
    if src.len() < min_src || dst.len() < min_dst {
        return;
    }

    for_each_decode_row_chunk_mut(&mut dst[..min_dst], height, width, |y_start, dst_chunk| {
        for (local_y, dst_row) in dst_chunk.chunks_exact_mut(dst_row_bytes).enumerate() {
            let y = y_start + local_y;
            let src_row = &src[y * src_stride..y * src_stride + pairs_per_row * 4];
            yuyv_row_to_bgr(src_row, dst_row, pairs_per_row, c);
        }
    });
}

// ─── NV12 → BGR ─────────────────────────────────────────────────────────────

/// Convert tightly packed NV12 (YUV 4:2:0 semi-planar) data to BGR24 (BT.601 limited range).
///
/// Odd widths leave `dst` unchanged. Use [`nv12_to_bgr_strided`] for padded rows.
pub fn nv12_to_bgr(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    nv12_to_bgr_strided(src, dst, width, height, 0);
}

/// Stride-aware NV12 (YUV 4:2:0 semi-planar) to packed BGR24 conversion (BT.601 limited range).
///
/// A zero stride means `width` bytes per row in both planes. If the stride cannot fit
/// complete UV pairs, `dst` is unchanged. Odd widths require at least `width + 1` bytes.
pub fn nv12_to_bgr_strided(src: &[u8], dst: &mut [u8], width: usize, height: usize, stride: usize) {
    nv12_to_bgr_strided_coeffs(
        src,
        dst,
        width,
        height,
        stride,
        YuvCoeffs::from_colorimetry(ColorSpace::Bt601, ColorRange::Limited),
    );
}

fn nv12_to_bgr_strided_coeffs(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
    c: YuvCoeffs,
) {
    if height == 0 || width == 0 {
        return;
    }
    let Some(uv_row_bytes) = width.div_ceil(2).checked_mul(2) else {
        return;
    };
    let src_stride = if stride == 0 { width } else { stride };
    if src_stride < uv_row_bytes {
        return;
    }
    let Some(y_plane_size) = src_stride.checked_mul(height) else {
        return;
    };
    let uv_height = height.div_ceil(2);
    let Some(min_src) = (uv_height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(uv_row_bytes))
        .and_then(|v| v.checked_add(y_plane_size))
    else {
        return;
    };
    let Some(dst_row_bytes) = width.checked_mul(3) else {
        return;
    };
    let Some(min_dst) = height.checked_mul(dst_row_bytes) else {
        return;
    };
    if src.len() < min_src || dst.len() < min_dst {
        return;
    }

    let uv_plane = &src[y_plane_size..];

    for_each_decode_row_chunk_mut(&mut dst[..min_dst], height, width, |y_start, dst_chunk| {
        for (local_y, dst_row) in dst_chunk.chunks_exact_mut(dst_row_bytes).enumerate() {
            let y = y_start + local_y;
            let y_row = &src[y * src_stride..y * src_stride + width];
            let uv_off = (y / 2) * src_stride;
            let uv_row = &uv_plane[uv_off..uv_off + uv_row_bytes];
            nv12_row_to_bgr(y_row, uv_row, dst_row, width, c);
        }
    });
}

// ─── BGRA32 → BGR24 ─────────────────────────────────────────────────────────

/// Drop the alpha channel from tightly packed BGRA32 to produce BGR24.
pub fn bgra32_to_bgr(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
}

/// Stride-aware BGRA32 to packed BGR24 conversion.
///
/// A zero stride means packed rows (`4 * width` bytes). A shorter nonzero stride
/// leaves `dst` unchanged.
pub fn bgra32_to_bgr_strided(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
) {
    if height == 0 || width == 0 {
        return;
    }
    let Some(packed_row) = width.checked_mul(4) else {
        return;
    };
    let src_stride = if stride == 0 { packed_row } else { stride };
    if src_stride < packed_row {
        return;
    }
    let Some(dst_row_bytes) = width.checked_mul(3) else {
        return;
    };
    let Some(min_src) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(packed_row))
    else {
        return;
    };
    let Some(min_dst) = height.checked_mul(dst_row_bytes) else {
        return;
    };
    if src.len() < min_src || dst.len() < min_dst {
        return;
    }

    if src_stride == packed_row {
        bgra32_to_bgr(&src[..height * packed_row], &mut dst[..min_dst]);
    } else {
        for y in 0..height {
            let s_row = &src[y * src_stride..y * src_stride + packed_row];
            let d_row = &mut dst[y * dst_row_bytes..(y + 1) * dst_row_bytes];
            bgra32_to_bgr(s_row, d_row);
        }
    }
}

// ─── RGB24 / BGR24 ──────────────────────────────────────────────────────────

/// Swap R and B channels: tightly packed RGB24 → BGR24.
pub fn rgb_to_bgr(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
}

fn rgb_to_bgr_strided(src: &[u8], dst: &mut [u8], width: usize, height: usize, stride: usize) {
    if height == 0 || width == 0 {
        return;
    }
    let Some(packed_row) = width.checked_mul(3) else {
        return;
    };
    let src_stride = stride.max(packed_row);
    let Some(min_src) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(packed_row))
    else {
        return;
    };
    let Some(min_dst) = height.checked_mul(packed_row) else {
        return;
    };
    if src.len() < min_src || dst.len() < min_dst {
        return;
    }

    if src_stride == packed_row {
        rgb_to_bgr(&src[..min_dst], &mut dst[..min_dst]);
    } else {
        for y in 0..height {
            let s_row = &src[y * src_stride..y * src_stride + packed_row];
            let d_row = &mut dst[y * packed_row..(y + 1) * packed_row];
            rgb_to_bgr(s_row, d_row);
        }
    }
}

fn copy_bgr24_strided(src: &[u8], dst: &mut [u8], width: usize, height: usize, stride: usize) {
    if height == 0 || width == 0 {
        return;
    }
    let Some(packed_row) = width.checked_mul(3) else {
        return;
    };
    let src_stride = stride.max(packed_row);
    let Some(min_src) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(packed_row))
    else {
        return;
    };
    let Some(min_dst) = height.checked_mul(packed_row) else {
        return;
    };
    if src.len() < min_src || dst.len() < min_dst {
        return;
    }

    if src_stride == packed_row {
        dst[..min_dst].copy_from_slice(&src[..min_dst]);
    } else {
        for y in 0..height {
            let s_row = &src[y * src_stride..y * src_stride + packed_row];
            let d_row = &mut dst[y * packed_row..(y + 1) * packed_row];
            d_row.copy_from_slice(s_row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuyv_to_bgr_basic() {
        let yuyv = [235u8, 128, 235, 128];
        let mut bgr = [0u8; 6];
        yuyv_to_bgr(&yuyv, &mut bgr, 2, 1);

        for i in 0..2 {
            assert!(bgr[i * 3] > 240);
            assert!(bgr[i * 3 + 1] > 240);
            assert!(bgr[i * 3 + 2] > 240);
        }
    }

    #[test]
    fn yuyv_colorimetry_full_vs_limited_and_bt709_differ_accurately() {
        // Y=16, U=128, V=128 maps to black (0) in Limited range, but dark gray (16) in Full range.
        let yuyv = [16u8, 128, 16, 128];
        let mut mat_limited = Mat::new();
        let mut mat_full = Mat::new();

        Frame::from_slice(&yuyv, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
            .with_colorimetry(ColorSpace::Bt601, ColorRange::Limited)
            .decode_into(&mut mat_limited)
            .unwrap();
        Frame::from_slice(&yuyv, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
            .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
            .decode_into(&mut mat_full)
            .unwrap();

        assert_eq!(mat_limited.data()[0], 0);
        assert_eq!(mat_full.data()[0], 16);

        // Chroma shift between BT.601 and BT.709 for saturated red (Y=128, U=128, V=220).
        let chroma = [128u8, 128, 128, 220];
        let mut mat_601 = Mat::new();
        let mut mat_709 = Mat::new();
        Frame::from_slice(&chroma, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
            .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
            .decode_into(&mut mat_601)
            .unwrap();
        Frame::from_slice(&chroma, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
            .with_colorimetry(ColorSpace::Bt709, ColorRange::Full)
            .decode_into(&mut mat_709)
            .unwrap();
        assert_ne!(mat_601.data(), mat_709.data());
    }

    #[test]
    fn mjpeg_missing_dht_repair_injects_annex_k_before_sos() {
        // Minimal mock SOI + APP0 + SOS without DHT.
        let raw = [
            0xFF, 0xD8, // SOI
            0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0 (len=4)
            0xFF, 0xDA, 0x00, 0x02, // SOS
            0x00, 0xFF, 0xD9, // scan data + EOI
        ];
        let repaired = ensure_mjpeg_huffman_tables(&raw);
        assert!(matches!(repaired, Cow::Owned(_)));
        assert_eq!(repaired.len(), raw.len() + MJPEG_ANNEX_K_DHT.len());
        // DHT marker injected right at offset 8 (immediately before SOS).
        assert_eq!(&repaired[8..10], &[0xFF, 0xC4]);
        assert_eq!(
            &repaired[8 + MJPEG_ANNEX_K_DHT.len()..10 + MJPEG_ANNEX_K_DHT.len()],
            &[0xFF, 0xDA]
        );

        // Re-running on the repaired JPEG is a zero-copy borrow because DHT is now present.
        let second = ensure_mjpeg_huffman_tables(&repaired);
        assert!(matches!(second, Cow::Borrowed(_)));
    }

    #[test]
    fn mjpeg_grayscale_without_dht_checks_header_limits_and_preserves_mat_on_error() {
        // One 8x8 grayscale block with unit quantization and no Huffman tables.
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
        jpeg.extend([1; 64]);
        jpeg.extend([
            0xff, 0xc0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, // SOF0
            0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0,    // SOS
            0x2b, // DC difference 0, end of block, padding
            0xff, 0xd9, // EOI
        ]);
        // Deliberately smaller driver dimensions. The JPEG header determines the output.
        let frame = Frame::from_slice(&jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0);
        let mut mat = frame.decode_bgr().unwrap();
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));
        assert_eq!(mat.data(), &[128; 8 * 8 * 3]);
        assert_eq!(mat.color_space(), ColorSpace::Srgb);
        assert_eq!(mat.color_range(), ColorRange::Full);

        mat.data_mut().fill(42);
        for limits in [
            FrameDecodeLimits::default().with_max_dimensions(7, 8),
            FrameDecodeLimits::default().with_max_output_bytes(8 * 8 * 3 - 1),
        ] {
            assert!(matches!(
                frame.decode_into_with_limits(&mut mat, limits),
                Err(CameraError::DecodeError(_))
            ));
        }
        let truncated =
            Frame::from_slice(&jpeg[..jpeg.len() - 3], 8, 8, 0, PixelFormat::Mjpeg, 0, 0);
        assert!(matches!(
            truncated.decode_into(&mut mat),
            Err(CameraError::DecodeError(_))
        ));
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));
        assert_eq!(mat.data(), &[42; 8 * 8 * 3]);
    }

    fn build_solid_jpeg(
        width: u16,
        height: u16,
        comp_ids: &[u8],
        comp_values: &[u8],
        include_dht: bool,
        extra_ff_before_sos: bool,
    ) -> Vec<u8> {
        assert_eq!(comp_ids.len(), comp_values.len());
        let n = comp_ids.len();

        // Canonical Annex K DC table 0 codes (categories 0..=11) and AC table 0 EOB (0x00).
        const DC0_CODES: [(u16, u8); 12] = [
            (0b00, 2),
            (0b010, 3),
            (0b011, 3),
            (0b100, 3),
            (0b101, 3),
            (0b110, 3),
            (0b1110, 4),
            (0b11110, 5),
            (0b111110, 6),
            (0b1111110, 7),
            (0b11111110, 8),
            (0b111111110, 9),
        ];
        const AC0_EOB: (u16, u8) = (0b1010, 4);

        struct BitWriter {
            out: Vec<u8>,
            acc: u32,
            bits: u8,
        }
        impl BitWriter {
            fn push(&mut self, val: u16, len: u8) {
                self.acc = (self.acc << len) | (val as u32 & ((1u32 << len) - 1));
                self.bits += len;
                while self.bits >= 8 {
                    self.bits -= 8;
                    let byte = ((self.acc >> self.bits) & 0xFF) as u8;
                    self.out.push(byte);
                    if byte == 0xFF {
                        self.out.push(0x00);
                    }
                }
            }
            fn flush(mut self) -> Vec<u8> {
                if self.bits > 0 {
                    let pad = 8 - self.bits;
                    self.push((1u16 << pad) - 1, pad);
                }
                self.out
            }
            fn encode_dc_diff(&mut self, diff: i32) {
                if diff == 0 {
                    self.push(DC0_CODES[0].0, DC0_CODES[0].1);
                    return;
                }
                let abs = diff.unsigned_abs();
                let cat = (32 - abs.leading_zeros()) as usize;
                self.push(DC0_CODES[cat].0, DC0_CODES[cat].1);
                let bits = if diff > 0 {
                    diff as u16
                } else {
                    (diff + (1 << cat) - 1) as u16
                };
                self.push(bits, cat as u8);
            }
        }

        let mut jpeg = Vec::new();
        // SOI + DQT (unit quantization table 0)
        jpeg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00]);
        jpeg.extend_from_slice(&[1u8; 64]);

        // SOF0
        let sof_len = (8 + 3 * n) as u16;
        jpeg.extend_from_slice(&[0xFF, 0xC0]);
        jpeg.extend_from_slice(&sof_len.to_be_bytes());
        jpeg.push(8); // precision
        jpeg.extend_from_slice(&height.to_be_bytes());
        jpeg.extend_from_slice(&width.to_be_bytes());
        jpeg.push(n as u8);
        for &id in comp_ids {
            jpeg.extend_from_slice(&[id, 0x11, 0x00]); // 1x1 sampling, quant table 0
        }

        if include_dht {
            jpeg.extend_from_slice(&MJPEG_ANNEX_K_DHT);
        }
        if extra_ff_before_sos {
            jpeg.extend_from_slice(&[0xFF, 0xFF]);
        }

        // SOS (all components use DC table 0 and AC table 0)
        let sos_len = (6 + 2 * n) as u16;
        jpeg.extend_from_slice(&[0xFF, 0xDA]);
        jpeg.extend_from_slice(&sos_len.to_be_bytes());
        jpeg.push(n as u8);
        for &id in comp_ids {
            jpeg.extend_from_slice(&[id, 0x00]);
        }
        jpeg.extend_from_slice(&[0x00, 63, 0x00]);

        let mcu_cols = (width as usize).div_ceil(8);
        let mcu_rows = (height as usize).div_ceil(8);
        let mut bw = BitWriter {
            out: Vec::new(),
            acc: 0,
            bits: 0,
        };
        let mut prev_dc = vec![0i32; n];
        for _ in 0..(mcu_cols * mcu_rows) {
            for (c, &val) in comp_values.iter().enumerate() {
                let target_dc = (val as i32 - 128) * 8;
                let diff = target_dc - prev_dc[c];
                prev_dc[c] = target_dc;
                bw.encode_dc_diff(diff);
                bw.push(AC0_EOB.0, AC0_EOB.1);
            }
        }
        jpeg.extend_from_slice(&bw.flush());
        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI
        jpeg
    }

    #[cfg(not(feature = "turbojpeg"))]
    fn reference_rgb_to_bgr(jpeg: &[u8]) -> Vec<u8> {
        use zune_jpeg::zune_core::{
            bytestream::ZCursor, colorspace::ColorSpace as JpegColorSpace, options::DecoderOptions,
        };
        use zune_jpeg::JpegDecoder;

        let repaired = ensure_mjpeg_huffman_tables(jpeg);
        let opts = DecoderOptions::default()
            .set_num_threads(1)
            .set_strict_mode(true)
            .jpeg_set_out_colorspace(JpegColorSpace::RGB);
        let mut dec = JpegDecoder::new_with_options(ZCursor::new(&repaired), opts);
        dec.decode_headers().unwrap();
        let rgb = dec.decode().unwrap();
        let mut bgr = vec![0u8; rgb.len()];
        rgb_to_bgr(&rgb, &mut bgr);
        bgr
    }

    #[test]
    #[cfg(not(feature = "turbojpeg"))]
    fn mjpeg_ycbcr_direct_bgr_channel_order_odd_dims_and_missing_dht() {
        // Pure red in JFIF YCbCr: Y=76, Cb=85, Cr=255 -> BGR should have low B/G and high R.
        let red_jpeg = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
        let red_mat = Frame::from_slice(&red_jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(
            (red_mat.cols(), red_mat.rows(), red_mat.channels()),
            (8, 8, 3)
        );
        assert_eq!(red_mat.color_space(), ColorSpace::Srgb);
        assert_eq!(red_mat.color_range(), ColorRange::Full);
        for px in red_mat.data().as_chunks::<3>().0 {
            assert!(px[0] < 20, "expected low B for red, got {:?}", px);
            assert!(px[1] < 20, "expected low G for red, got {:?}", px);
            assert!(px[2] > 235, "expected high R for red, got {:?}", px);
        }
        assert_eq!(red_mat.data(), reference_rgb_to_bgr(&red_jpeg));

        // Pure blue in JFIF YCbCr: Y=29, Cb=255, Cr=107 -> BGR should have high B and low G/R.
        let blue_jpeg = build_solid_jpeg(17, 13, &[1, 2, 3], &[29, 255, 107], true, false);
        let blue_mat = Frame::from_slice(&blue_jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(
            (blue_mat.cols(), blue_mat.rows(), blue_mat.channels()),
            (17, 13, 3)
        );
        for px in blue_mat.data().as_chunks::<3>().0 {
            assert!(px[0] > 235, "expected high B for blue, got {:?}", px);
            assert!(px[1] < 20, "expected low G for blue, got {:?}", px);
            assert!(px[2] < 20, "expected low R for blue, got {:?}", px);
        }
        assert_eq!(blue_mat.data(), reference_rgb_to_bgr(&blue_jpeg));

        // Missing-DHT YCbCr frame repairs via Annex K and matches the with-DHT decode exactly.
        let no_dht = build_solid_jpeg(17, 13, &[1, 2, 3], &[29, 255, 107], false, false);
        let repaired_mat = Frame::from_slice(&no_dht, 17, 13, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(repaired_mat.data(), blue_mat.data());

        // Real repository 1280x752 YCbCr photo matches reference RGB -> BGR bit-for-bit.
        let real_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/images/1280x720.jpg");
        if let Ok(real_jpeg) = std::fs::read(&real_path) {
            let real_mat = Frame::from_slice(&real_jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
                .decode_bgr()
                .unwrap();
            assert_eq!(real_mat.data(), reference_rgb_to_bgr(&real_jpeg));
        }
    }

    #[test]
    #[cfg(not(feature = "turbojpeg"))]
    fn mjpeg_non_ycbcr_fallback_supports_rgb_luma_and_cmyk() {
        // RGB JPEG (component IDs 'R', 'G', 'B') must take the RGB -> BGR fallback and swap R/B.
        let rgb_jpeg = build_solid_jpeg(8, 8, b"RGB", &[240, 120, 16], true, false);
        let rgb_mat = Frame::from_slice(&rgb_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(
            (rgb_mat.cols(), rgb_mat.rows(), rgb_mat.channels()),
            (8, 8, 3)
        );
        assert_eq!(rgb_mat.data(), reference_rgb_to_bgr(&rgb_jpeg));
        for px in rgb_mat.data().as_chunks::<3>().0 {
            assert_eq!(px, &[16, 120, 240]);
        }

        // Luma JPEG with DHT present.
        let luma_jpeg = build_solid_jpeg(8, 8, &[1], &[200], true, false);
        let luma_mat = Frame::from_slice(&luma_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(luma_mat.data(), &[200u8; 8 * 8 * 3]);

        // CMYK 4-component JPEG must fall back cleanly to RGB -> BGR without unsupported-colorspace errors.
        let cmyk_jpeg = build_solid_jpeg(8, 8, &[1, 2, 3, 4], &[200, 100, 50, 255], true, false);
        let cmyk_mat = Frame::from_slice(&cmyk_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(
            (cmyk_mat.cols(), cmyk_mat.rows(), cmyk_mat.channels()),
            (8, 8, 3)
        );
        assert_eq!(cmyk_mat.data(), reference_rgb_to_bgr(&cmyk_jpeg));
    }

    #[test]
    fn mjpeg_uvc_trailing_padding_and_marker_fill_bytes_succeed() {
        let base = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255], true, false);
        let expected = Frame::from_slice(&base, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();

        // Trailing 0x00 DMA buffer padding (1B, 64B, 4096B).
        for pad_len in [1usize, 64, 4096] {
            let mut padded = base.clone();
            padded.extend(std::iter::repeat_n(0x00u8, pad_len));
            let mat = Frame::from_slice(&padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
                .decode_bgr()
                .unwrap();
            assert_eq!(mat.data(), expected.data(), "0x00 pad_len={pad_len}");
        }

        // Trailing 0xFF padding after EOI.
        let mut ff_padded = base.clone();
        ff_padded.extend_from_slice(&[0xFFu8; 64]);
        let ff_mat = Frame::from_slice(&ff_padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(ff_mat.data(), expected.data());

        // Arbitrary trailing garbage from an uncleared ring buffer after EOI.
        let mut garbage_padded = base.clone();
        garbage_padded.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0xFF, 0xD8]);
        let garbage_mat = Frame::from_slice(&garbage_padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(garbage_mat.data(), expected.data());

        // Extra 0xFF fill bytes before SOS marker (permitted by JPEG spec, common in HW encoders).
        let with_ff_fill = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255], true, true);
        let fill_mat = Frame::from_slice(&with_ff_fill, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(fill_mat.data(), expected.data());
    }

    #[test]
    fn mjpeg_ycbcr_errors_and_limits_preserve_existing_mat() {
        let valid = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255], true, false);

        // Sentinel Mat that must remain completely untouched across every error case.
        let mut mat = Mat::new();
        mat.try_resize(4, 4, 3).unwrap();
        mat.data_mut().fill(42);
        mat.set_colorimetry(ColorSpace::Bt709, ColorRange::Limited);
        let assert_sentinel_intact = |m: &Mat, label: &str| {
            assert_eq!(
                (m.rows(), m.cols(), m.channels(), m.step()),
                (4, 4, 3, 12),
                "{label}: dimensions mutated"
            );
            assert_eq!(m.data(), &[42u8; 4 * 4 * 3], "{label}: pixels mutated");
            assert_eq!(m.color_space(), ColorSpace::Bt709, "{label}: color_space");
            assert_eq!(m.color_range(), ColorRange::Limited, "{label}: color_range");
        };

        // Empty, non-JPEG garbage, PNG magic, SOI-only.
        let bad_inputs: [(&str, Vec<u8>); 4] = [
            ("empty", vec![]),
            ("zero_garbage", vec![0x00; 32]),
            (
                "png_header",
                vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
            ),
            ("soi_only", vec![0xFF, 0xD8]),
        ];
        for (label, bytes) in &bad_inputs {
            let err =
                Frame::from_slice(bytes, 16, 8, 0, PixelFormat::Mjpeg, 0, 0).decode_into(&mut mat);
            assert!(matches!(err, Err(CameraError::DecodeError(_))), "{label}");
            assert_sentinel_intact(&mat, label);
        }

        // Missing trailing EOI, missing EOI + 0x00 padding, and truncated scans.
        let no_eoi = valid[..valid.len() - 2].to_vec();
        let mut no_eoi_padded = no_eoi.clone();
        no_eoi_padded.extend_from_slice(&[0x00; 64]);
        let trunc_3 = valid[..valid.len() - 3].to_vec();
        let trunc_half = valid[..valid.len() / 2].to_vec();
        let sos_pos = valid
            .windows(2)
            .position(|w| w == [0xFF, 0xDA])
            .expect("SOS marker");
        let header_only = valid[..sos_pos].to_vec();
        let zero_height = build_solid_jpeg(16, 0, &[1, 2, 3], &[76, 85, 255], true, false);
        let zero_width = build_solid_jpeg(0, 8, &[1, 2, 3], &[76, 85, 255], true, false);

        for (label, bytes) in [
            ("missing_eoi", no_eoi),
            ("missing_eoi_padded", no_eoi_padded),
            ("trunc_3", trunc_3),
            ("trunc_half", trunc_half),
            ("header_only", header_only),
            ("zero_height_sof", zero_height),
            ("zero_width_sof", zero_width),
        ] {
            let err =
                Frame::from_slice(&bytes, 16, 8, 0, PixelFormat::Mjpeg, 0, 0).decode_into(&mut mat);
            assert!(matches!(err, Err(CameraError::DecodeError(_))), "{label}");
            assert_sentinel_intact(&mat, label);
        }

        // FrameDecodeLimits rejections on YCbCr direct path.
        for (label, limits) in [
            (
                "max_width",
                FrameDecodeLimits::default().with_max_dimensions(15, 8),
            ),
            (
                "max_height",
                FrameDecodeLimits::default().with_max_dimensions(16, 7),
            ),
            (
                "max_output_bytes",
                FrameDecodeLimits::default().with_max_output_bytes(16 * 8 * 3 - 1),
            ),
        ] {
            let err = Frame::from_slice(&valid, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
                .decode_into_with_limits(&mut mat, limits);
            assert!(matches!(err, Err(CameraError::DecodeError(_))), "{label}");
            assert_sentinel_intact(&mat, label);
        }
    }

    #[test]
    fn mat_clone_skips_mjpeg_scratch_after_bgr_reuse() {
        let jpeg = build_solid_jpeg(128, 128, &[1, 2, 3], &[76, 85, 255], true, false);
        let mut mat = Frame::from_slice(&jpeg, 128, 128, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        let pixels = [42; 16 * 4 * 3];
        Frame::from_slice(&pixels, 16, 4, 0, PixelFormat::Bgr24, 1, 0)
            .with_colorimetry(ColorSpace::Bt709, ColorRange::Limited)
            .decode_into(&mut mat)
            .unwrap();

        let mut copy = mat.clone();
        assert!(!mat.scratch.is_empty());
        assert_eq!(copy.scratch.capacity(), 0);
        assert_eq!(copy.data(), pixels);
        assert_eq!((copy.cols(), copy.rows()), (16, 4));
        assert_eq!((copy.channels(), copy.step()), (3, 48));
        assert_eq!(copy.color_space(), ColorSpace::Bt709);
        assert_eq!(copy.color_range(), ColorRange::Limited);

        copy.data_mut()[0] = 17;
        assert_eq!(mat.data()[0], 42);
    }

    #[test]
    fn mjpeg_decode_into_cross_size_and_cross_format_reuse() {
        let ycbcr_small = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
        let ycbcr_large = build_solid_jpeg(16, 8, &[1, 2, 3], &[29, 255, 107], true, false);
        let luma = build_solid_jpeg(8, 8, &[1], &[180], true, false);
        let yuyv = [16u8, 128, 16, 128].repeat(4 * 4 / 2);

        let mut mat = Mat::new();

        // 1. Small YCbCr -> 2. Larger YCbCr -> 3. Non-YCbCr Luma -> 4. YUYV.
        Frame::from_slice(&ycbcr_small, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into(&mut mat)
            .unwrap();
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));

        Frame::from_slice(&ycbcr_large, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into(&mut mat)
            .unwrap();
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (16, 8, 3));

        Frame::from_slice(&luma, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into(&mut mat)
            .unwrap();
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));
        assert_eq!(mat.data(), &[180u8; 8 * 8 * 3]);

        Frame::from_slice(&yuyv, 4, 4, 0, PixelFormat::Yuyv, 0, 0)
            .decode_into(&mut mat)
            .unwrap();
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (4, 4, 3));
        let yuyv_snapshot = mat.data().to_vec();

        // 5. Truncated YCbCr MJPEG must fail and preserve the previous YUYV frame intact.
        let truncated = &ycbcr_large[..ycbcr_large.len() - 3];
        let err =
            Frame::from_slice(truncated, 16, 8, 0, PixelFormat::Mjpeg, 0, 0).decode_into(&mut mat);
        assert!(matches!(err, Err(CameraError::DecodeError(_))));
        assert_eq!((mat.cols(), mat.rows(), mat.channels()), (4, 4, 3));
        assert_eq!(mat.data(), yuyv_snapshot.as_slice());
    }

    #[test]
    fn decode_limits_reject_oversized_frames_before_mutating_mat() {
        let raw = [1u8; 4 * 4 * 3];
        let frame = Frame::from_slice(&raw, 4, 4, 0, PixelFormat::Bgr24, 0, 0);
        let mut mat = Mat::new();
        let tight = FrameDecodeLimits::default().with_max_dimensions(2, 2);
        let err = frame.decode_into_with_limits(&mut mat, tight).unwrap_err();
        assert!(matches!(err, CameraError::DecodeError(_)));
        assert!(mat.is_empty());
    }

    #[test]
    fn yuyv_to_bgr_black() {
        let yuyv = [16u8, 128, 16, 128];
        let mut bgr = [0u8; 6];
        yuyv_to_bgr(&yuyv, &mut bgr, 2, 1);

        for &val in &bgr {
            assert!(val < 10, "expected near-zero, got {}", val);
        }
    }

    #[test]
    fn yuyv_to_bgr_with_stride_padding() {
        let src = [
            235, 128, 235, 128, 0xFF, 0x00, 0xAA, 0x55, 16, 128, 16, 128, 0xDE, 0xAD, 0xBE, 0xEF,
        ];
        let mut bgr = [0u8; 12];
        yuyv_to_bgr_strided(&src, &mut bgr, 2, 2, 8);

        for &v in &bgr[0..6] {
            assert!(v > 240, "row0 expected white, got {}", v);
        }
        for &v in &bgr[6..12] {
            assert!(v < 10, "row1 expected black, got {}", v);
        }
    }

    #[test]
    fn nv12_to_bgr_white_and_black_with_stride() {
        let src = [
            235, 235, 0x99, 0x99, 16, 16, 0x88, 0x88, 128, 128, 0x77, 0x77,
        ];
        let mut bgr = [0u8; 12];
        nv12_to_bgr_strided(&src, &mut bgr, 2, 2, 4);

        for &v in &bgr[0..6] {
            assert!(v > 240, "row0 expected white, got {}", v);
        }
        for &v in &bgr[6..12] {
            assert!(v < 10, "row1 expected black, got {}", v);
        }
    }

    #[test]
    fn bgra32_to_bgr_with_stride() {
        let src = [
            10, 20, 30, 255, 40, 50, 60, 255, 0xFF, 0xFF, 0xFF, 0xFF, 70, 80, 90, 255, 100, 110,
            120, 255, 0xEE, 0xEE, 0xEE, 0xEE,
        ];
        let mut dst = [0u8; 12];
        bgra32_to_bgr_strided(&src, &mut dst, 2, 2, 12);
        assert_eq!(dst, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
    }

    #[test]
    fn standalone_converters_reject_short_strides_without_writing() {
        // Supply enough bytes for packed rows so only the stride is invalid.
        let src = [128; 32];
        let mut dst = [0xA5; 24];

        yuyv_to_bgr_strided(&src, &mut dst, 4, 2, 7);
        assert_eq!(dst, [0xA5; 24]);
        nv12_to_bgr_strided(&src, &mut dst, 4, 2, 3);
        assert_eq!(dst, [0xA5; 24]);
        bgra32_to_bgr_strided(&src, &mut dst, 4, 2, 15);
        assert_eq!(dst, [0xA5; 24]);
    }

    #[test]
    fn odd_width_nv12_requires_an_explicit_stride_that_fits_uv_pairs() {
        let src = [235, 235, 235, 0, 16, 16, 16, 0, 128, 128, 128, 128];
        let mut dst = [0xA5; 18];

        nv12_to_bgr(&src, &mut dst, 3, 2);
        assert_eq!(dst, [0xA5; 18]);
        nv12_to_bgr_strided(&src, &mut dst, 3, 2, 3);
        assert_eq!(dst, [0xA5; 18]);

        nv12_to_bgr_strided(&src, &mut dst, 3, 2, 4);
        assert_eq!(&dst[..9], &[255; 9]);
        assert_eq!(&dst[9..], &[0; 9]);
    }

    #[test]
    fn rgb_to_bgr_swap() {
        let rgb = [255u8, 0, 0, 0, 255, 0];
        let mut bgr = [0u8; 6];
        rgb_to_bgr(&rgb, &mut bgr);
        assert_eq!(bgr, [0, 0, 255, 0, 255, 0]);
    }

    #[test]
    fn decode_frame_bgr24_strided_via_frame_api() {
        let raw = [
            1, 2, 3, 4, 5, 6, 0xAA, 0xBB, 7, 8, 9, 10, 11, 12, 0xCC, 0xDD,
        ];
        let frame = Frame::from_slice(&raw, 2, 2, 8, PixelFormat::Bgr24, 1, 1000);
        let mut mat = Mat::new();
        frame.decode_into(&mut mat).unwrap();
        assert_eq!(mat.cols(), 2);
        assert_eq!(mat.rows(), 2);
        assert_eq!(mat.data(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn decode_frame_rejects_truncated_corrupt_and_extreme_frames_without_corrupting_mat() {
        let valid_raw = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let valid_frame = Frame::from_slice(&valid_raw, 2, 2, 0, PixelFormat::Bgr24, 0, 0);
        let mut mat = Mat::new();
        valid_frame.decode_into(&mut mat).unwrap();
        let expected_data = mat.data().to_vec();

        let truncated_cases = [
            Frame::from_slice(&[0u8; 4], 4, 2, 0, PixelFormat::Yuyv, 1, 0),
            Frame::from_slice(&[0u8; 4], 4, 4, 0, PixelFormat::Nv12, 2, 0),
            Frame::from_slice(&[0u8; 5], 2, 2, 0, PixelFormat::Bgr24, 3, 0),
            Frame::from_slice(&[0u8; 5], 2, 2, 0, PixelFormat::Rgb24, 4, 0),
            Frame::from_slice(&[0u8; 8], 2, 2, 0, PixelFormat::Bgra32, 5, 0),
            Frame::from_slice(&[0u8; 64], 4, 2, 4, PixelFormat::Bgr24, 6, 0),
            Frame::from_slice(&[0u8; 64], 3, 4, 0, PixelFormat::Nv12, 6, 0),
            Frame::from_slice(&[0u8; 64], 3, 4, 3, PixelFormat::Nv12, 6, 0),
            Frame::from_slice(&[0u8; 16], 0, 4, 0, PixelFormat::Bgr24, 7, 0),
            Frame::from_slice(&[], 4, 4, 0, PixelFormat::Mjpeg, 8, 0),
            Frame::from_slice(&[0xFF, 0x00, 0x12, 0x34], 4, 4, 0, PixelFormat::Mjpeg, 9, 0),
            Frame::from_slice(&[0u8; 16], u32::MAX, u32::MAX, 0, PixelFormat::Bgr24, 10, 0),
        ];

        for frame in &truncated_cases {
            let err = frame.decode_into(&mut mat);
            assert!(
                matches!(err, Err(CameraError::DecodeError(_))),
                "expected DecodeError for {:?} {}x{}, got {:?}",
                frame.pixel_format(),
                frame.width(),
                frame.height(),
                err
            );
            assert_eq!(mat.cols(), 2);
            assert_eq!(mat.rows(), 2);
            assert_eq!(mat.channels(), 3);
            assert_eq!(mat.step(), 6);
            assert_eq!(mat.data(), expected_data.as_slice());
        }
    }

    #[test]
    fn large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact() {
        // 640x480 exercises the parallel row-stripe path under `--features parallel`
        // as well as SIMD + strided padding across all rows.
        let width = 640usize;
        let height = 480usize;
        let coeffs = YuvCoeffs::from_colorimetry(ColorSpace::Bt709, ColorRange::Limited);

        // Strided YUYV (packed = 1280, stride = 1312)
        let yuyv_stride = width * 2 + 32;
        let mut yuyv = vec![0xA5u8; height * yuyv_stride];
        for y in 0..height {
            for x in 0..(width * 2) {
                yuyv[y * yuyv_stride + x] = ((y * 13 + x * 7 + 19) & 0xFF) as u8;
            }
        }
        let mut mat_yuyv = Mat::new();
        Frame::from_slice(
            &yuyv,
            width as u32,
            height as u32,
            yuyv_stride,
            PixelFormat::Yuyv,
            0,
            0,
        )
        .with_colorimetry(ColorSpace::Bt709, ColorRange::Limited)
        .decode_into(&mut mat_yuyv)
        .unwrap();

        let mut exp_row = vec![0u8; width * 3];
        for y in 0..height {
            crate::simd::yuyv_row_to_bgr_scalar(
                &yuyv[y * yuyv_stride..y * yuyv_stride + width * 2],
                &mut exp_row,
                width / 2,
                coeffs,
            );
            let got_row = &mat_yuyv.data()[y * width * 3..(y + 1) * width * 3];
            assert_eq!(got_row, exp_row.as_slice(), "YUYV 640x480 row {y} mismatch");
        }

        // Strided NV12 (width = 640, stride = 672)
        let nv12_stride = width + 32;
        let mut nv12 = vec![0xA5u8; (height + height / 2) * nv12_stride];
        for y in 0..height {
            for x in 0..width {
                nv12[y * nv12_stride + x] = ((y * 17 + x * 5 + 3) & 0xFF) as u8;
            }
        }
        let uv_base = height * nv12_stride;
        for y in 0..(height / 2) {
            for x in 0..width {
                nv12[uv_base + y * nv12_stride + x] = ((y * 23 + x * 11 + 41) & 0xFF) as u8;
            }
        }
        let mut mat_nv12 = Mat::new();
        Frame::from_slice(
            &nv12,
            width as u32,
            height as u32,
            nv12_stride,
            PixelFormat::Nv12,
            1,
            0,
        )
        .with_colorimetry(ColorSpace::Bt709, ColorRange::Limited)
        .decode_into(&mut mat_nv12)
        .unwrap();

        for y in 0..height {
            crate::simd::nv12_row_to_bgr_scalar(
                &nv12[y * nv12_stride..y * nv12_stride + width],
                &nv12[uv_base + (y / 2) * nv12_stride..uv_base + (y / 2) * nv12_stride + width],
                &mut exp_row,
                width,
                coeffs,
            );
            let got_row = &mat_nv12.data()[y * width * 3..(y + 1) * width * 3];
            assert_eq!(got_row, exp_row.as_slice(), "NV12 640x480 row {y} mismatch");
        }
    }

    #[test]
    fn odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy() {
        struct DecodePolicyReset(DecodeParallelConfig);
        impl Drop for DecodePolicyReset {
            fn drop(&mut self) {
                let _ = set_decode_parallel_config(self.0);
            }
        }
        let _guard = DecodePolicyReset(decode_parallel_config());
        let coeffs = YuvCoeffs::from_colorimetry(ColorSpace::Bt601, ColorRange::Full);

        // 1. Odd height (1000x313 => 313_000 px >= 640x480) with odd chunk_rows = 19 so
        //    NV12 UV rows are shared across stripe boundaries and a remainder chunk exists.
        let width = 1000usize;
        let height = 313usize;
        let nv12_stride = width + 24;
        let uv_height = height.div_ceil(2);
        let mut nv12 = vec![0x5Au8; (height + uv_height) * nv12_stride];
        for y in 0..height {
            for x in 0..width {
                nv12[y * nv12_stride + x] = ((y * 19 + x * 7 + 11) & 0xFF) as u8;
            }
        }
        let uv_base = height * nv12_stride;
        for y in 0..uv_height {
            for x in 0..width {
                nv12[uv_base + y * nv12_stride + x] = ((y * 29 + x * 13 + 37) & 0xFF) as u8;
            }
        }

        for num_threads in [1usize, 2] {
            set_decode_parallel_config(
                DecodeParallelConfig::new()
                    .with_num_threads(num_threads)
                    .with_min_pixels(1)
                    .with_min_rows_per_chunk(19),
            )
            .unwrap();
            let mut mat = Mat::new();
            Frame::from_slice(
                &nv12,
                width as u32,
                height as u32,
                nv12_stride,
                PixelFormat::Nv12,
                0,
                0,
            )
            .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
            .decode_into(&mut mat)
            .unwrap();

            let mut exp_row = vec![0u8; width * 3];
            for y in 0..height {
                crate::simd::nv12_row_to_bgr_scalar(
                    &nv12[y * nv12_stride..y * nv12_stride + width],
                    &nv12[uv_base + (y / 2) * nv12_stride..uv_base + (y / 2) * nv12_stride + width],
                    &mut exp_row,
                    width,
                    coeffs,
                );
                assert_eq!(
                    &mat.data()[y * width * 3..(y + 1) * width * 3],
                    exp_row.as_slice(),
                    "NV12 1000x313 (threads={num_threads}) row {y} mismatch"
                );
            }
        }

        // 2. Odd-width strided NV12 (641x481, stride = 672 >= uv_row_bytes=642)
        let odd_w = 641usize;
        let odd_h = 481usize;
        let uv_row_bytes = odd_w.div_ceil(2) * 2;
        let odd_stride = uv_row_bytes + 30;
        let odd_uv_h = odd_h.div_ceil(2);
        let mut odd_nv12 = vec![0x3Cu8; (odd_h + odd_uv_h) * odd_stride];
        for y in 0..odd_h {
            for x in 0..odd_w {
                odd_nv12[y * odd_stride + x] = ((y * 31 + x * 3 + 5) & 0xFF) as u8;
            }
        }
        let odd_uv_base = odd_h * odd_stride;
        for y in 0..odd_uv_h {
            for x in 0..uv_row_bytes {
                odd_nv12[odd_uv_base + y * odd_stride + x] = ((y * 17 + x * 9 + 61) & 0xFF) as u8;
            }
        }
        set_decode_parallel_config(
            DecodeParallelConfig::new()
                .with_num_threads(2)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(17),
        )
        .unwrap();
        let mut odd_mat = Mat::new();
        Frame::from_slice(
            &odd_nv12,
            odd_w as u32,
            odd_h as u32,
            odd_stride,
            PixelFormat::Nv12,
            0,
            0,
        )
        .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
        .decode_into(&mut odd_mat)
        .unwrap();

        let mut odd_exp = vec![0u8; odd_w * 3];
        for y in 0..odd_h {
            crate::simd::nv12_row_to_bgr_scalar(
                &odd_nv12[y * odd_stride..y * odd_stride + odd_w],
                &odd_nv12[odd_uv_base + (y / 2) * odd_stride
                    ..odd_uv_base + (y / 2) * odd_stride + uv_row_bytes],
                &mut odd_exp,
                odd_w,
                coeffs,
            );
            assert_eq!(
                &odd_mat.data()[y * odd_w * 3..(y + 1) * odd_w * 3],
                odd_exp.as_slice(),
                "NV12 641x481 row {y} mismatch"
            );
        }
    }

    #[test]
    fn yuyv_to_bgr_rejects_odd_width_atomically_without_stale_tail() {
        const SENTINEL: u8 = 0xA5;

        for (width, height) in [(1usize, 1usize), (3, 2), (5, 2)] {
            let packed_src = vec![235u8, 128, 235, 128]
                .into_iter()
                .cycle()
                .take(width * 2 * height)
                .collect::<Vec<_>>();
            let mut dst = vec![SENTINEL; width * height * 3];
            yuyv_to_bgr(&packed_src, &mut dst, width, height);
            assert!(
                dst.iter().all(|&b| b == SENTINEL),
                "yuyv_to_bgr mutated dst for odd width {width}x{height}"
            );

            let stride = width * 2 + 8;
            let strided_src = vec![235u8, 128, 235, 128]
                .into_iter()
                .cycle()
                .take(stride * height)
                .collect::<Vec<_>>();
            let mut strided_dst = vec![SENTINEL; width * height * 3];
            yuyv_to_bgr_strided(&strided_src, &mut strided_dst, width, height, stride);
            assert!(
                strided_dst.iter().all(|&b| b == SENTINEL),
                "yuyv_to_bgr_strided mutated dst for odd width {width}x{height}"
            );
        }

        // Even-width parity (2 and 4, packed and strided) converts all pixels cleanly.
        for width in [2usize, 4] {
            let height = 2usize;
            let packed_src = [235u8, 128, 235, 128].repeat((width / 2) * height);
            let mut packed_dst = vec![SENTINEL; width * height * 3];
            yuyv_to_bgr(&packed_src, &mut packed_dst, width, height);
            assert!(
                packed_dst.iter().all(|&b| b > 240),
                "packed even width {width} did not convert all pixels"
            );

            let stride = width * 2 + 6;
            let mut strided_src = vec![0x11u8; stride * height];
            for y in 0..height {
                for chunk in strided_src[y * stride..y * stride + width * 2]
                    .as_chunks_mut::<4>()
                    .0
                {
                    chunk.copy_from_slice(&[235, 128, 235, 128]);
                }
            }
            let mut strided_dst = vec![SENTINEL; width * height * 3];
            yuyv_to_bgr_strided(&strided_src, &mut strided_dst, width, height, stride);
            assert_eq!(strided_dst, packed_dst);
        }
    }

    #[test]
    fn ensure_mjpeg_huffman_tables_preserves_compliant_and_invalid_inputs_borrowed() {
        let with_dht = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
        assert!(matches!(
            ensure_mjpeg_huffman_tables(&with_dht),
            Cow::Borrowed(_)
        ));

        let without_dht = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], false, false);
        assert!(matches!(
            ensure_mjpeg_huffman_tables(&without_dht),
            Cow::Owned(_)
        ));

        for invalid in [
            &[][..],
            &[0xFF, 0xD8][..],
            &[0xFF, 0xD8, 0xFF][..],
            &[0x00, 0x01, 0x02, 0x03][..],
            &[0xFF, 0xD8, 0x00, 0xFF, 0xDA][..],
            &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10][..],
        ] {
            let res = ensure_mjpeg_huffman_tables(invalid);
            assert!(matches!(res, Cow::Borrowed(_)));
            assert_eq!(res.as_ref(), invalid);
        }
    }

    #[test]
    fn has_eoi_after_sos_accepts_valid_and_rejects_truncated_or_exif_only_eoi() {
        let valid = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
        assert!(has_eoi_after_sos(&valid));

        // Valid with trailing DMA 0x00 / 0xFF padding after EOI.
        let mut padded = valid.clone();
        padded.extend_from_slice(&[0x00; 64]);
        assert!(has_eoi_after_sos(&padded));

        // Missing EOI after SOS -> rejected before scratch allocation.
        assert!(!has_eoi_after_sos(&valid[..valid.len() - 2]));

        // Empty scan immediately followed by EOI (0 scan bytes) -> rejected.
        let sos_pos = valid
            .windows(2)
            .position(|w| w == [0xFF, 0xDA])
            .expect("SOS");
        let sos_len = u16::from_be_bytes([valid[sos_pos + 2], valid[sos_pos + 3]]) as usize;
        let mut empty_scan = valid[..sos_pos + 2 + sos_len].to_vec();
        empty_scan.extend_from_slice(&[0xFF, 0xD9]);
        assert!(!has_eoi_after_sos(&empty_scan));

        // Embedded EOI inside APP1 EXIF before SOS, with truncated scan after SOS -> rejected.
        let mut exif_eoi_no_scan_eoi = vec![0xFF, 0xD8];
        exif_eoi_no_scan_eoi.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD8, 0xFF, 0xD9]);
        exif_eoi_no_scan_eoi.extend_from_slice(&valid[2..valid.len() - 2]);
        assert!(!has_eoi_after_sos(&exif_eoi_no_scan_eoi));
    }

    #[test]
    fn scratch_stage_guard_reclaims_uncommitted_growth_and_preserves_prewarmed_capacity() {
        // 1. Fresh slot (prev_cap == 0) grown then dropped uncommitted -> capacity released to 0.
        let mut fresh = Vec::new();
        {
            let mut stage = ScratchStageGuard::new(&mut fresh);
            try_resize_vec(&mut stage.buf, 1024 * 1024).unwrap();
            assert!(stage.buf.capacity() >= 1024 * 1024);
        }
        assert_eq!(fresh.capacity(), 0);
        assert!(fresh.is_empty());

        // 2. Pre-warmed slot grown for a rejected frame -> shrunk back to <= prev_cap.
        let mut warmed = Vec::with_capacity(4096);
        let prev_cap = warmed.capacity();
        {
            let mut stage = ScratchStageGuard::new(&mut warmed);
            try_resize_vec(&mut stage.buf, 1024 * 1024).unwrap();
        }
        assert!(warmed.capacity() <= prev_cap);

        // 3. Pre-warmed slot NOT grown (needed <= prev_cap) -> pointer & capacity preserved.
        let mut steady = vec![0u8; 4096];
        let steady_ptr = steady.as_ptr();
        let steady_cap = steady.capacity();
        {
            let mut stage = ScratchStageGuard::new(&mut steady);
            try_resize_vec(&mut stage.buf, 2048).unwrap();
        }
        assert_eq!(steady.as_ptr(), steady_ptr);
        assert_eq!(steady.capacity(), steady_cap);

        // 4. Committed growth -> retained in slot for steady-state reuse.
        let mut committed_slot = Vec::new();
        {
            let mut stage = ScratchStageGuard::new(&mut committed_slot);
            try_resize_vec(&mut stage.buf, 8192).unwrap();
            stage.commit();
        }
        assert!(committed_slot.capacity() >= 8192);
    }

    #[test]
    #[cfg(not(feature = "turbojpeg"))]
    fn decode_mjpeg_corrupt_large_header_does_not_pin_scratch_on_mat() {
        // Construct a tiny ~150-byte corrupt JPEG declaring 2048x2048 (12 MiB) WITH a fake EOI
        // so it passes `has_eoi_after_sos` and exercises `ScratchStageGuard` rollback.
        let mut stub = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
        stub.extend_from_slice(&[1u8; 64]);
        // SOF0: 2048x2048, 3 components (YCbCr 4:4:4)
        stub.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 17, 8, 0x08, 0x00, 0x08, 0x00, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        ]);
        stub.extend_from_slice(&MJPEG_ANNEX_K_DHT);
        stub.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,    // SOS
            0x00, // 1 bogus scan byte
            0xFF, 0xD9, // fake EOI
        ]);

        // Case A: fresh Mat -> scratch capacity must be 0 after error.
        let mut fresh_mat = Mat::new();
        let frame = Frame::from_slice(&stub, 2048, 2048, 0, PixelFormat::Mjpeg, 0, 0);
        assert!(matches!(
            frame.decode_into(&mut fresh_mat),
            Err(CameraError::DecodeError(_))
        ));
        assert_eq!(fresh_mat.scratch.capacity(), 0);
        assert!(fresh_mat.is_empty());

        // Case B: pre-warmed 8x8 Mat -> scratch capacity must not stay pinned at 12 MiB.
        let small = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
        let mut warmed_mat = Mat::new();
        Frame::from_slice(&small, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into(&mut warmed_mat)
            .unwrap();
        let warmed_cap = warmed_mat.scratch.capacity();
        assert!(matches!(
            frame.decode_into(&mut warmed_mat),
            Err(CameraError::DecodeError(_))
        ));
        assert!(
            warmed_mat.scratch.capacity() <= warmed_cap,
            "corrupt large-header frame permanently inflated scratch from {warmed_cap} to {}",
            warmed_mat.scratch.capacity()
        );
        assert_eq!((warmed_mat.cols(), warmed_mat.rows()), (8, 8));
    }

    #[test]
    #[cfg(not(feature = "turbojpeg"))]
    fn zune_working_set_accounts_for_i32_multiscan_nonzero_mask_and_mcu_rounding() {
        // 1. MCU rounding for odd-dimension high-sampling 17x13 (4x4 Y, 1x1 Cb/Cr):
        //    mcu_w = 32, mcu_h = 32 -> mcu_cols = 1, mcu_rows = 1 -> 16 + 1 + 1 = 18 blocks.
        let mcu_prog =
            estimate_zune_coeff_working_set_bytes(17, 13, &[(4, 4), (1, 1), (1, 1)], true).unwrap();
        assert_eq!(mcu_prog, 18 * (64 * 2 + 8));
        let mcu_ms =
            estimate_zune_coeff_working_set_bytes(17, 13, &[(4, 4), (1, 1), (1, 1)], false)
                .unwrap();
        assert_eq!(mcu_ms, 18 * (64 * 4));

        // 2. Multi-scan baseline SOF0 (ns=1 < 3) for 64x64 4:4:4:
        //    output = 12,288 B; old i16 estimate = 24,576 B (total 36,864 B);
        //    actual i32 working set = 49,152 B (total 61,440 B).
        //    A limit of 45,000 B (> 36,864 B, < 61,440 B) must reject it.
        let mut multiscan = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
        multiscan.extend_from_slice(&[1u8; 64]);
        multiscan.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 17, 8, 0x00, 64, 0x00, 64, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        ]);
        multiscan.extend_from_slice(&MJPEG_ANNEX_K_DHT);
        multiscan.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0, // SOS with ns=1 (< 3 components)
            0x00, 0xFF, 0xD9,
        ]);
        let mut mat = Mat::new();
        let ms_limits = FrameDecodeLimits::default().with_max_output_bytes(45_000);
        let err = Frame::from_slice(&multiscan, 64, 64, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into_with_limits(&mut mat, ms_limits)
            .unwrap_err();
        assert!(
            matches!(err, CameraError::DecodeError(ref msg) if msg.contains("working set")),
            "expected working-set rejection for i32 multi-scan SOF0, got {err:?}"
        );

        // 3. Progressive SOF2 for 64x64 4:4:4:
        //    output = 12,288 B; i16 coeffs = 24,576 B; nonzero u64 mask = 192 * 8 = 1,536 B;
        //    total = 38,400 B. A limit of 37,500 B (> 36,864 B without mask, < 38,400 B) must reject.
        let mut prog = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
        prog.extend_from_slice(&[1u8; 64]);
        prog.extend_from_slice(&[
            0xFF, 0xC2, 0x00, 17, 8, 0x00, 64, 0x00, 64, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        ]);
        prog.extend_from_slice(&MJPEG_ANNEX_K_DHT);
        prog.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 0, 0, // Progressive DC SOS
            0x00, 0xFF, 0xD9,
        ]);
        let prog_limits = FrameDecodeLimits::default().with_max_output_bytes(37_500);
        let err = Frame::from_slice(&prog, 64, 64, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into_with_limits(&mut mat, prog_limits)
            .unwrap_err();
        assert!(
            matches!(err, CameraError::DecodeError(ref msg) if msg.contains("working set")),
            "expected working-set rejection including nonzero u64 mask, got {err:?}"
        );
    }

    #[test]
    fn turbojpeg_working_set_enforces_cmyk_staging_and_progressive_multiscan_jblocks() {
        // 1. Baseline 64x64 CMYK (4 bpp = 16,384 B): limit of 12,288 B (64*64*3) must reject!
        let mut baseline_cmyk = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 20, 8, 0x00, 64, 0x00, 64, 4];
        for id in 1..=4u8 {
            baseline_cmyk.extend_from_slice(&[id, 0x11, 0]);
        }
        baseline_cmyk.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 14, 4, 1, 0, 2, 0, 3, 0, 4, 0, 0, 63, 0, 0x00, 0xFF, 0xD9,
        ]);
        let bgr_exact = FrameDecodeLimits::default().with_max_output_bytes(64 * 64 * 3);
        assert!(matches!(
            validate_turbojpeg_working_set(&baseline_cmyk, 64, 64, true, bgr_exact),
            Err(CameraError::DecodeError(_))
        ));
        // Exact 4-bpp limit succeeds for single-scan baseline CMYK.
        let cmyk_exact = FrameDecodeLimits::default().with_max_output_bytes(64 * 64 * 4);
        assert_eq!(
            validate_turbojpeg_working_set(&baseline_cmyk, 64, 64, true, cmyk_exact).unwrap(),
            (64 * 4, 64 * 64 * 4)
        );

        // 2. Progressive SOF2 64x64 CMYK: staging = 16,384 B + JBLOCK = 4 * 64 * 128 = 32,768 B
        //    -> total = 49,152 B. Limit of 40,000 B must reject; 49,152 B must pass.
        let mut prog_cmyk = baseline_cmyk.clone();
        prog_cmyk[3] = 0xC2; // SOF2
        let under_prog = FrameDecodeLimits::default().with_max_output_bytes(40_000);
        assert!(matches!(
            validate_turbojpeg_working_set(&prog_cmyk, 64, 64, true, under_prog),
            Err(CameraError::DecodeError(ref msg)) if msg.contains("working set")
        ));
        let exact_prog = FrameDecodeLimits::default().with_max_output_bytes(49_152);
        assert_eq!(
            validate_turbojpeg_working_set(&prog_cmyk, 64, 64, true, exact_prog).unwrap(),
            (64 * 4, 16_384)
        );

        // 3. Multi-scan baseline SOF0 64x64 YCbCr (ns=1 < 3):
        //    staging = 12,288 B + JBLOCK = 3 * 64 * 128 = 24,576 B -> total = 36,864 B.
        let mut multiscan_ycbcr = vec![
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 17, 8, 0x00, 64, 0x00, 64, 3, 1, 0x11, 0, 2, 0x11, 0, 3,
            0x11, 0,
        ];
        multiscan_ycbcr
            .extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0, 0, 63, 0, 0x00, 0xFF, 0xD9]);
        let under_ms = FrameDecodeLimits::default().with_max_output_bytes(30_000);
        assert!(matches!(
            validate_turbojpeg_working_set(&multiscan_ycbcr, 64, 64, false, under_ms),
            Err(CameraError::DecodeError(ref msg)) if msg.contains("working set")
        ));
        let exact_ms = FrameDecodeLimits::default().with_max_output_bytes(36_864);
        assert_eq!(
            validate_turbojpeg_working_set(&multiscan_ycbcr, 64, 64, false, exact_ms).unwrap(),
            (64 * 3, 12_288)
        );
    }
}
