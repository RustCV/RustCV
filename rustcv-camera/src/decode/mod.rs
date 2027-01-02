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

mod dht;
mod mjpeg;
mod parallel;
mod yuv_rgb;

#[cfg(test)]
mod tests;

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};
use crate::frame::Frame;
use crate::hal::{ColorRange, ColorSpace};
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;
use crate::simd::YuvCoeffs;

pub use dht::ensure_mjpeg_huffman_tables;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub use parallel::sync_decode_parallel_pool;
#[cfg(all(target_os = "macos", feature = "parallel", not(miri)))]
pub use parallel::{enter_gcd_decode, restore_gcd_decode};
pub use parallel::{
    decode_parallel_config, enter_scoped_decode_config, restore_scoped_decode_config,
    set_decode_parallel_config, set_worker_decode_config, DecodeParallelConfig,
    DEFAULT_DECODE_MIN_PARALLEL_PIXELS, DEFAULT_DECODE_MIN_ROWS_PER_CHUNK,
};
pub use yuv_rgb::{
    bgra32_to_bgr, bgra32_to_bgr_strided, nv12_to_bgr, nv12_to_bgr_strided, rgb_to_bgr,
    yuyv_to_bgr, yuyv_to_bgr_strided,
};

use dht::ensure_mjpeg_huffman_tables_with_limits;
use mjpeg::decode_mjpeg;
use yuv_rgb::{
    copy_bgr24_strided, nv12_to_bgr_strided_coeffs, rgb_to_bgr_strided, yuyv_to_bgr_strided_coeffs,
};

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

pub(super) fn validate_dims_and_limits(
    w: u32,
    h: u32,
    limits: FrameDecodeLimits,
) -> Result<(usize, usize)> {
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
