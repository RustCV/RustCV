//! Image resizing and aspect-ratio-preserving letterboxing operators
//! ([`resize`], [`resize_into`], [`letterbox`], [`letterbox_into`]).
//!
//! All operators support 8-bit ([`ElementType::U8`]) matrices with 1, 3, or 4 channels,
//! arbitrary padded source row strides (`src.step`), and zero-allocation steady-state execution
//! when reusing a destination [`Mat`].
//!
//! ## Coordinate Mapping Convention
//!
//! Both [`Interpolation::Nearest`] and [`Interpolation::Bilinear`] follow symmetric pixel-center
//! alignment so images neither shift nor drift under repeated resizes or horizontal flips:
//!
//! - **Bilinear**: `sx = (dx + 0.5) * (src_w / dst_w) - 0.5`, clamped to `[0, src_w - 1]`.
//! - **Nearest**: `sx = floor((dx + 0.5) * (src_w / dst_w))`, clamped to `[0, src_w - 1]`.
//!
//! ## Zero-Allocation Architecture & Fixed-Point Arithmetic
//!
//! Rather than heap-allocating per-column index and weight lookup tables (`Vec`), both kernels
//! process the destination image in bounded 2D stack tiles (`X_TILE = 128`, `Y_TILE = 256`).
//! Horizontal indices and Q12 fixed-point weights are computed once per tile strip on the stack
//! (~2.3 KiB), guaranteeing zero heap allocations once `dst` has sufficient capacity while
//! keeping active memory within L1/L2 cache even for 4K/8K frames.
//!
//! Bilinear blending uses unsigned 32-bit Q12 fixed-point weights (`scale = 4096`) accumulated
//! at full Q24 precision before final half-LSB rounding, which cannot overflow `u32` and stays
//! within `<= 0.0623` LSB of an exact `f64` computation (`max_abs_diff <= 1` for all inputs).
//!
//! For [`letterbox_into`], padding margins are filled directly in `dst` and the scaled source is
//! resampled straight into the active interior sub-rectangle without any intermediate [`Mat`].
//! For 4-channel images, `pad_color` fills channels `[v0, v1, v2, 255]` (opaque alpha).

use crate::core::mat::{ElementType, Mat};
use crate::core::types::{Rect, Scalar};
use crate::error::{Result, RustCvError};

/// Fixed-point fractional precision bits for bilinear weights (`Q12`, scale = 4096).
///
/// ## Overflow & Error Proof (`u32`)
///
/// For 8-bit pixel components (`v ∈ [0, 255]`) and weights `wx, wy ∈ [0, 4096]`:
/// - Horizontal blend: `top = v00 * (4096 - wx) + v01 * wx <= 255 * 4096 = 1_044_480`.
/// - Vertical blend (full Q24 precision, avoiding double rounding):
///   `sum = top * (4096 - wy) + bot * wy <= 255 * 4096 * 4096 = 4_278_190_080`.
/// - Adding half-LSB rounding bias (`1 << 23 = 8_388_608`):
///   `sum + 8_388_608 <= 4_286_578_688 < u32::MAX (4_294_967_295)`.
/// - Shifting right by `24` yields a value strictly in `0..=255`, preserving uniform images
///   bit-exactly (`v00 = v01 = v10 = v11 = c => c`) with worst-case pre-rounding deviation
///   `<= 510 / 8192 ≈ 0.0623` LSB vs exact `f64` arithmetic.
const COEF_BITS: u32 = 12;
const COEF_SCALE: u32 = 1 << COEF_BITS;

/// Horizontal stack-tile width in pixels (128 pixels ≈ 2.3 KiB of stack LUT storage).
const X_TILE: usize = 128;

/// Vertical band height in pixels to keep active tile working sets cache- and TLB-resident
/// even on very large (4K/8K) destination canvases.
const Y_TILE: i32 = 256;

/// Resampling interpolation method for resizing and geometric warping operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Nearest-neighbor resampling using pixel-center rounding (`INTER_NEAREST_EXACT` semantics).
    Nearest,
    /// Bilinear interpolation across the 2×2 source neighborhood (`INTER_LINEAR` semantics).
    #[default]
    Bilinear,
}

/// Geometry metadata produced by [`letterbox`] and [`letterbox_into`].
///
/// Records the uniform scale factor and padding offsets applied when fitting a source image into
/// a fixed target canvas (such as `640x640` YOLO or VLA model inputs), enabling exact inverse
/// coordinate mapping from model outputs back into the original source frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    /// Uniform isotropic scale factor `min(dst_w / src_w, dst_h / src_h)`.
    pub scale: f64,
    /// Left horizontal padding offset in pixels within the destination canvas.
    pub pad_x: i32,
    /// Top vertical padding offset in pixels within the destination canvas.
    pub pad_y: i32,
    /// Width in pixels of the scaled active image region inside the destination canvas.
    pub resized_width: i32,
    /// Height in pixels of the scaled active image region inside the destination canvas.
    pub resized_height: i32,
    /// Original source image width in pixels.
    pub src_width: i32,
    /// Original source image height in pixels.
    pub src_height: i32,
}

impl LetterboxInfo {
    /// Map a point `(x, y)` from letterboxed destination coordinates back to source image space,
    /// clamping to `[0, src_width]` and `[0, src_height]`.
    ///
    /// Uses the actual applied per-axis scale ratios `resized_width / src_width` and
    /// `resized_height / src_height` so inverse coordinates remain exact even when rounding or
    /// minimum-1px clamping introduces slight anisotropy (e.g., letterboxing `25×13` into `1×1`).
    ///
    /// Returns `(0.0, 0.0)` safely if `self.scale` or any dimension is non-positive/non-finite,
    /// and replaces `NaN` input coordinates with `0.0`.
    pub fn map_point_to_src(&self, x: f64, y: f64) -> (f64, f64) {
        if self.scale <= 0.0
            || !self.scale.is_finite()
            || self.resized_width <= 0
            || self.resized_height <= 0
            || self.src_width <= 0
            || self.src_height <= 0
        {
            return (0.0, 0.0);
        }
        let max_x = f64::from(self.src_width);
        let max_y = f64::from(self.src_height);
        let scale_x = f64::from(self.resized_width) / max_x;
        let scale_y = f64::from(self.resized_height) / max_y;

        let raw_x = (x - f64::from(self.pad_x)) / scale_x;
        let raw_y = (y - f64::from(self.pad_y)) / scale_y;

        let sx = if raw_x.is_nan() {
            0.0
        } else {
            raw_x.clamp(0.0, max_x)
        };
        let sy = if raw_y.is_nan() {
            0.0
        } else {
            raw_y.clamp(0.0, max_y)
        };
        (sx, sy)
    }

    /// Map a bounding box [`Rect`] from letterboxed destination coordinates back to clamped
    /// source image coordinates.
    ///
    /// Both the top-left corner `(rect.x, rect.y)` and bottom-right corner
    /// `(rect.x + rect.width, rect.y + rect.height)` are mapped via
    /// [`Self::map_point_to_src`], rounded to the nearest integer, clamped to
    /// `[0, src_width]` / `[0, src_height]`, and converted into a rectangle with non-negative
    /// width and height.
    pub fn map_rect_to_src(&self, rect: Rect) -> Rect {
        let max_w = self.src_width.max(0);
        let max_h = self.src_height.max(0);

        // Compute corner sums in `f64` (exact for all `i32` sums) to prevent `i32` overflow.
        let (x1_f, y1_f) = self.map_point_to_src(f64::from(rect.x), f64::from(rect.y));
        let (x2_f, y2_f) = self.map_point_to_src(
            f64::from(rect.x) + f64::from(rect.width),
            f64::from(rect.y) + f64::from(rect.height),
        );

        let x1 = (x1_f.round() as i32).clamp(0, max_w);
        let y1 = (y1_f.round() as i32).clamp(0, max_h);
        let x2 = (x2_f.round() as i32).clamp(0, max_w);
        let y2 = (y2_f.round() as i32).clamp(0, max_h);

        Rect::new(x1, y1, (x2 - x1).max(0), (y2 - y1).max(0))
    }
}

/// Resize `src` to `dst_width × dst_height`, returning a newly allocated tightly packed [`Mat`].
///
/// For steady-state frame pipelines, prefer [`resize_into`] to reuse an existing destination buffer
/// with zero heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty or `dst_width <= 0 || dst_height <= 0`
/// ([`RustCvError::InvalidDimensions`]), if `src.elem_type != ElementType::U8`
/// ([`RustCvError::UnsupportedFormat`]), if `src.channels` is not `1`, `3`, or `4`
/// ([`RustCvError::UnsupportedChannels`]), or if `src`'s backing buffer is truncated.
pub fn resize(
    src: &Mat,
    dst_width: i32,
    dst_height: i32,
    interpolation: Interpolation,
) -> Result<Mat> {
    let mut dst = Mat::empty();
    resize_into(src, &mut dst, dst_width, dst_height, interpolation)?;
    Ok(dst)
}

/// Resize `src` into `dst` at `dst_width × dst_height`, reusing `dst`'s backing allocation when
/// capacity suffices.
///
/// Performs zero heap allocations once `dst.data.capacity()` covers the target tightly packed
/// footprint (`dst_height * dst_width * src.channels`). Input validation runs completely before
/// `dst` is modified, preserving strong exception safety on errors.
///
/// # Errors
///
/// Returns an error if `src` is empty or target dimensions are non-positive
/// ([`RustCvError::InvalidDimensions`]), if `src` is not `U8` ([`RustCvError::UnsupportedFormat`]),
/// if `src.channels` is unsupported ([`RustCvError::UnsupportedChannels`]), or if allocation fails.
pub fn resize_into(
    src: &Mat,
    dst: &mut Mat,
    dst_width: i32,
    dst_height: i32,
    interpolation: Interpolation,
) -> Result<()> {
    validate_resize_inputs(src, dst_width, dst_height, "resize")?;

    dst.ensure_size(dst_height, dst_width, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    resize_region_into(src, dst, 0, 0, dst_width, dst_height, interpolation);
    Ok(())
}

/// Resize `src` with preserved aspect ratio centered inside a `dst_width × dst_height` canvas
/// filled with `pad_color`, returning the new [`Mat`] and its [`LetterboxInfo`].
///
/// # Errors
///
/// Returns the same validation and allocation errors as [`letterbox_into`].
pub fn letterbox(
    src: &Mat,
    dst_width: i32,
    dst_height: i32,
    pad_color: Scalar,
    interpolation: Interpolation,
) -> Result<(Mat, LetterboxInfo)> {
    let mut dst = Mat::empty();
    let info = letterbox_into(
        src,
        &mut dst,
        dst_width,
        dst_height,
        pad_color,
        interpolation,
    )?;
    Ok((dst, info))
}

/// Compute isotropic letterbox geometry for fitting `src_w × src_h` inside `dst_w × dst_h`.
pub(crate) fn compute_letterbox_info(
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
) -> LetterboxInfo {
    let scale_x = f64::from(dst_w) / f64::from(src_w);
    let scale_y = f64::from(dst_h) / f64::from(src_h);
    let scale = scale_x.min(scale_y);

    let resized_width = (f64::from(src_w) * scale)
        .round()
        .clamp(1.0, f64::from(dst_w)) as i32;
    let resized_height = (f64::from(src_h) * scale)
        .round()
        .clamp(1.0, f64::from(dst_h)) as i32;

    let pad_x = (dst_w - resized_width) / 2;
    let pad_y = (dst_h - resized_height) / 2;

    LetterboxInfo {
        scale,
        pad_x,
        pad_y,
        resized_width,
        resized_height,
        src_width: src_w,
        src_height: src_h,
    }
}

/// Resize `src` with preserved aspect ratio into `dst` (`dst_width × dst_height`), filling unused
/// margins with `pad_color` and returning [`LetterboxInfo`] for inverse coordinate mapping.
///
/// Reuses `dst`'s backing buffer with zero heap allocations once warmed to target capacity.
/// Padding borders and the centered scaled image region are written as disjoint partitions directly
/// into `dst` so every pixel is touched once without any intermediate buffer. For 4-channel
/// images, `pad_color` fills channels as `[v0, v1, v2, 255]` (opaque alpha).
///
/// # Errors
///
/// Returns an error if `src` is empty or target dimensions are non-positive
/// ([`RustCvError::InvalidDimensions`]), if `src` is not `U8` ([`RustCvError::UnsupportedFormat`]),
/// if `src.channels` is unsupported ([`RustCvError::UnsupportedChannels`]), or if allocation fails.
pub fn letterbox_into(
    src: &Mat,
    dst: &mut Mat,
    dst_width: i32,
    dst_height: i32,
    pad_color: Scalar,
    interpolation: Interpolation,
) -> Result<LetterboxInfo> {
    validate_resize_inputs(src, dst_width, dst_height, "letterbox")?;

    dst.ensure_size(dst_height, dst_width, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let info = compute_letterbox_info(src.cols, src.rows, dst_width, dst_height);
    let resized_width = info.resized_width;
    let resized_height = info.resized_height;
    let pad_x = info.pad_x;
    let pad_y = info.pad_y;
    let active_y_end = pad_y + resized_height;

    let ch = src.channels;
    let ch_usize = usize::from(ch);

    // Fill only the four disjoint border bands so the active interior is never written twice.
    // Note: when `(dst_width - resized_width)` or `(dst_height - resized_height)` is odd,
    // the right/bottom band is 1 pixel wider than `pad_x`/`pad_y`; computing spans from
    // `active_y_end` and `pad_x + resized_width` covers every trailing pixel cleanly.
    for r in 0..pad_y {
        fill_pixel_span(dst.row_bytes_mut(r), ch, pad_color);
    }
    for r in active_y_end..dst_height {
        fill_pixel_span(dst.row_bytes_mut(r), ch, pad_color);
    }

    let left_bytes = (pad_x as usize) * ch_usize;
    let right_start_bytes = ((pad_x + resized_width) as usize) * ch_usize;
    let row_bytes = (dst_width as usize) * ch_usize;
    if left_bytes > 0 || right_start_bytes < row_bytes {
        for r in pad_y..active_y_end {
            let row = dst.row_bytes_mut(r);
            if left_bytes > 0 {
                fill_pixel_span(&mut row[..left_bytes], ch, pad_color);
            }
            if right_start_bytes < row_bytes {
                fill_pixel_span(&mut row[right_start_bytes..row_bytes], ch, pad_color);
            }
        }
    }

    // Resample `src` directly into the active destination rectangle without an intermediate `Mat`.
    resize_region_into(
        src,
        dst,
        pad_x,
        pad_y,
        resized_width,
        resized_height,
        interpolation,
    );

    Ok(info)
}

/// Validates source matrix layout, element type, channels, target dimensions, and final-row
/// backing buffer bounds prior to mutating the destination buffer.
fn validate_resize_inputs(src: &Mat, dst_width: i32, dst_height: i32, op_name: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "source Mat is empty".to_string(),
        ));
    }
    if dst_width <= 0 || dst_height <= 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op_name} target dimensions must be positive: {dst_width}x{dst_height}"
        )));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op_name} requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if !matches!(src.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: src.channels,
        });
    }
    // Verify the final row lies inside `src.data` before any mutation of `dst`.
    let _ = src.try_row_bytes(src.rows - 1)?;
    Ok(())
}

/// Fills a tightly interleaved `U8` byte slice with a constant `Scalar` pixel value.
///
/// Uses compile-time chunk sizes (`as_chunks_mut`) for 3- and 4-channel spans so the compiler
/// lowers fills to word/SIMD stores. For 4-channel images, alpha (channel 3) is set to `255`.
#[inline]
fn fill_pixel_span(span: &mut [u8], channels: u8, color: Scalar) {
    match channels {
        1 => span.fill(color.v0),
        3 => {
            let (pixels, _) = span.as_chunks_mut::<3>();
            pixels.fill([color.v0, color.v1, color.v2]);
        }
        4 => {
            let (pixels, _) = span.as_chunks_mut::<4>();
            pixels.fill([color.v0, color.v1, color.v2, 255]);
        }
        _ => unreachable!("channels already validated as 1, 3, or 4"),
    }
}

/// Resamples validated `U8` source `src` directly into the sub-rectangle
/// `[dst_y0..dst_y0 + region_h, dst_x0..dst_x0 + region_w]` of pre-sized `dst`.
fn resize_region_into(
    src: &Mat,
    dst: &mut Mat,
    dst_x0: i32,
    dst_y0: i32,
    region_w: i32,
    region_h: i32,
    interpolation: Interpolation,
) {
    // Exact identity fast path: under pixel-center alignment, `scale_x == 1.0` and `scale_y == 1.0`
    // map every pixel `(dx, dy)` identically to `(dx, dy)` with zero fractional weight for both
    // Nearest and Bilinear interpolation.
    if src.cols == region_w && src.rows == region_h {
        let ch = usize::from(src.channels);
        let dst_x_off = (dst_x0 as usize) * ch;
        let copy_bytes = (region_w as usize) * ch;
        for r in 0..region_h {
            let src_row = src.row_bytes(r);
            let dst_row = dst.row_bytes_mut(dst_y0 + r);
            dst_row[dst_x_off..dst_x_off + copy_bytes].copy_from_slice(&src_row[..copy_bytes]);
        }
        return;
    }

    match src.channels {
        1 => match interpolation {
            Interpolation::Nearest => {
                resize_nearest_region::<1>(src, dst, dst_x0, dst_y0, region_w, region_h)
            }
            Interpolation::Bilinear => {
                resize_bilinear_region::<1>(src, dst, dst_x0, dst_y0, region_w, region_h)
            }
        },
        3 => match interpolation {
            Interpolation::Nearest => {
                resize_nearest_region::<3>(src, dst, dst_x0, dst_y0, region_w, region_h)
            }
            Interpolation::Bilinear => {
                resize_bilinear_region::<3>(src, dst, dst_x0, dst_y0, region_w, region_h)
            }
        },
        4 => match interpolation {
            Interpolation::Nearest => {
                resize_nearest_region::<4>(src, dst, dst_x0, dst_y0, region_w, region_h)
            }
            Interpolation::Bilinear => {
                resize_bilinear_region::<4>(src, dst, dst_x0, dst_y0, region_w, region_h)
            }
        },
        _ => unreachable!("channels already validated as 1, 3, or 4"),
    }
}

/// Zero-allocation stack-tiled nearest-neighbor resampling (`INTER_NEAREST_EXACT` semantics)
/// specialized for compile-time channel count `C ∈ {1, 3, 4}`.
///
/// Maps destination pixel `(dx, dy)` to source pixel
/// `(floor((dx + 0.5) * src_w / dst_w), floor((dy + 0.5) * src_h / dst_h))` clamped to
/// `[0, src_w - 1] × [0, src_h - 1]`. Precomputing `x_lut` per `X_TILE`-wide strip inside each
/// `Y_TILE`-tall band amortizes floating-point coordinate math across up to 256 rows with zero
/// heap allocations.
fn resize_nearest_region<const C: usize>(
    src: &Mat,
    dst: &mut Mat,
    dst_x0: i32,
    dst_y0: i32,
    region_w: i32,
    region_h: i32,
) {
    let scale_x = f64::from(src.cols) / f64::from(region_w);
    let scale_y = f64::from(src.rows) / f64::from(region_h);
    let max_sx = f64::from(src.cols - 1);
    let max_sy = f64::from(src.rows - 1);

    let region_w_usize = region_w as usize;
    let region_h_usize = region_h as usize;
    let dst_x0_usize = dst_x0 as usize;
    let dst_step = dst.step;
    let y_byte_start = (dst_y0 as usize) * dst_step;
    let y_byte_end = y_byte_start + region_h_usize * dst_step;

    crate::core::parallel::for_each_row_chunk_mut(
        &mut dst.data[y_byte_start..y_byte_end],
        region_h_usize,
        region_w_usize,
        dst_step,
        |stripe_y0, stripe_buf| {
            let stripe_h = (stripe_buf.len() / dst_step) as i32;
            let mut x_lut = [0usize; X_TILE];

            let mut local_y_start = 0i32;
            while local_y_start < stripe_h {
                let local_y_end = local_y_start.saturating_add(Y_TILE).min(stripe_h);

                let mut x_start = 0usize;
                while x_start < region_w_usize {
                    let tile_len = (region_w_usize - x_start).min(X_TILE);

                    for (i, slot) in x_lut[..tile_len].iter_mut().enumerate() {
                        let dx = (x_start + i) as f64;
                        *slot = ((dx + 0.5) * scale_x).floor().clamp(0.0, max_sx) as usize;
                    }

                    let dst_tile_start = dst_x0_usize + x_start;
                    let dst_tile_end = dst_tile_start + tile_len;

                    for local_dy in local_y_start..local_y_end {
                        let dy = stripe_y0 + (local_dy as usize);
                        let sy = ((dy as f64 + 0.5) * scale_y).floor().clamp(0.0, max_sy) as i32;
                        let (src_px, _) = src.row_bytes(sy).as_chunks::<C>();
                        let row_off = (local_dy as usize) * dst_step;
                        let (dst_px, _) =
                            stripe_buf[row_off..row_off + dst_step].as_chunks_mut::<C>();
                        let dst_tile = &mut dst_px[dst_tile_start..dst_tile_end];

                        for (out, &sx) in dst_tile.iter_mut().zip(&x_lut[..tile_len]) {
                            *out = src_px[sx];
                        }
                    }

                    x_start += tile_len;
                }

                local_y_start = local_y_end;
            }
        },
    );
}

/// Zero-allocation stack-tiled Q12 fixed-point bilinear resampling (`INTER_LINEAR` semantics)
/// specialized for compile-time channel count `C ∈ {1, 3, 4}`.
///
/// Maps destination pixel `(dx, dy)` to continuous pixel-center source coordinates:
/// - `sx = clamp((dx + 0.5) * src_w / dst_w - 0.5, 0, src_w - 1)`
/// - `sy = clamp((dy + 0.5) * src_h / dst_h - 0.5, 0, src_h - 1)`
///
/// Each 2×2 source neighborhood `(y0..=y1, x0..=x1)` is blended with Q12 integer weights
/// (`scale = 4096`) at full Q24 intermediate precision without clamping or `u32` overflow.
/// Monomorphizing on `C` allows LLVM to fully unroll the per-channel loop and eliminate inner
/// bounds checks.
fn resize_bilinear_region<const C: usize>(
    src: &Mat,
    dst: &mut Mat,
    dst_x0: i32,
    dst_y0: i32,
    region_w: i32,
    region_h: i32,
) {
    let scale_x = f64::from(src.cols) / f64::from(region_w);
    let scale_y = f64::from(src.rows) / f64::from(region_h);
    let max_sx = f64::from(src.cols - 1);
    let max_sy = f64::from(src.rows - 1);
    let max_sx_usize = (src.cols - 1) as usize;
    let max_sy_i32 = src.rows - 1;

    let region_w_usize = region_w as usize;
    let region_h_usize = region_h as usize;
    let dst_x0_usize = dst_x0 as usize;
    let dst_step = dst.step;
    let y_byte_start = (dst_y0 as usize) * dst_step;
    let y_byte_end = y_byte_start + region_h_usize * dst_step;

    #[inline(always)]
    fn interp_horiz_strip<const C: usize>(
        src_row: &[u8],
        x0_lut: &[usize],
        x1_lut: &[usize],
        wx_lut: &[u16],
        out: &mut [u32],
    ) {
        let (src_px, _) = src_row.as_chunks::<C>();
        let (out_px, _) = out.as_chunks_mut::<C>();
        for (((dst_p, &x0), &x1), &wx_u16) in out_px
            .iter_mut()
            .zip(x0_lut.iter())
            .zip(x1_lut.iter())
            .zip(wx_lut.iter())
        {
            let wx_q = u32::from(wx_u16);
            let inv_wx_q = COEF_SCALE - wx_q;
            let p0 = src_px[x0];
            let p1 = src_px[x1];
            for c in 0..C {
                dst_p[c] = u32::from(p0[c]) * inv_wx_q + u32::from(p1[c]) * wx_q;
            }
        }
    }

    crate::core::parallel::for_each_row_chunk_mut(
        &mut dst.data[y_byte_start..y_byte_end],
        region_h_usize,
        region_w_usize,
        dst_step,
        |stripe_y0, stripe_buf| {
            let stripe_h = (stripe_buf.len() / dst_step) as i32;
            let mut x0_lut = [0usize; X_TILE];
            let mut x1_lut = [0usize; X_TILE];
            let mut wx_lut = [0u16; X_TILE];
            // Two-row per-worker stack cache (`4 KiB`, 0 heap allocations) holding horizontally
            // Q12-interpolated strips (`tile_len * C` `u32` values). Consecutive output rows
            // sharing `y0` or `y1` reuse cached horizontal rows directly, while the vertical
            // Q24 combine runs in contiguous SIMD (`NEON` / `AVX2` / `WASM SIMD128`).
            let mut row_bufs = [[0u32; X_TILE * 4]; 2];

            let mut local_y_start = 0i32;
            while local_y_start < stripe_h {
                let local_y_end = local_y_start.saturating_add(Y_TILE).min(stripe_h);

                let mut x_start = 0usize;
                while x_start < region_w_usize {
                    let tile_len = (region_w_usize - x_start).min(X_TILE);
                    let n_elems = tile_len * C;

                    // Precompute horizontal indices and Q12 weights for this strip once per Y band.
                    for i in 0..tile_len {
                        let dx = (x_start + i) as f64;
                        let sx = ((dx + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
                        let x0 = sx.floor() as usize;
                        let x1 = (x0 + 1).min(max_sx_usize);
                        let wx = sx - (x0 as f64);
                        let wx_q =
                            ((wx * f64::from(COEF_SCALE)).round() as u32).min(COEF_SCALE) as u16;
                        x0_lut[i] = x0;
                        x1_lut[i] = x1;
                        wx_lut[i] = wx_q;
                    }

                    let dst_byte_start = (dst_x0_usize + x_start) * C;
                    let dst_byte_end = dst_byte_start + n_elems;
                    let mut cached_y = [-1i32; 2];

                    for local_dy in local_y_start..local_y_end {
                        let dy = stripe_y0 + (local_dy as usize);
                        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
                        let y0 = sy.floor() as i32;
                        let y1 = (y0 + 1).min(max_sy_i32);
                        let wy = sy - f64::from(y0);
                        let wy_q = ((wy * f64::from(COEF_SCALE)).round() as u32).min(COEF_SCALE);
                        let inv_wy_q = COEF_SCALE - wy_q;

                        let idx0 = if cached_y[0] == y0 {
                            0
                        } else if cached_y[1] == y0 {
                            1
                        } else {
                            let slot = usize::from(cached_y[0] == y1);
                            interp_horiz_strip::<C>(
                                src.row_bytes(y0),
                                &x0_lut[..tile_len],
                                &x1_lut[..tile_len],
                                &wx_lut[..tile_len],
                                &mut row_bufs[slot][..n_elems],
                            );
                            cached_y[slot] = y0;
                            slot
                        };

                        let idx1 = if y1 == y0 {
                            idx0
                        } else if cached_y[0] == y1 {
                            0
                        } else if cached_y[1] == y1 {
                            1
                        } else {
                            let slot = 1 - idx0;
                            interp_horiz_strip::<C>(
                                src.row_bytes(y1),
                                &x0_lut[..tile_len],
                                &x1_lut[..tile_len],
                                &wx_lut[..tile_len],
                                &mut row_bufs[slot][..n_elems],
                            );
                            cached_y[slot] = y1;
                            slot
                        };

                        let row_off = (local_dy as usize) * dst_step;
                        let dst_row = &mut stripe_buf[row_off..row_off + dst_step];
                        crate::simd::resize_bilinear_vert_row(
                            &row_bufs[idx0][..n_elems],
                            &row_bufs[idx1][..n_elems],
                            &mut dst_row[dst_byte_start..dst_byte_end],
                            inv_wy_q,
                            wy_q,
                        );
                    }

                    x_start += tile_len;
                }

                local_y_start = local_y_end;
            }
        },
    );
}

// Public-API unit tests live in `rustcv/tests/resize_unit.rs` to keep the packaged `.crate` lean.
