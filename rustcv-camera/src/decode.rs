//! Colorimetry-aware pixel format decoding and conversion.
//!
//! Converts raw camera frames (`MJPEG`, `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`) to packed
//! `BGR24` [`Mat`] buffers with:
//! - Full row-stride awareness and checked buffer bounds validation (zero stale pixels on error).
//! - Explicit [`FrameDecodeLimits`] enforcement before allocation.
//! - Colorimetry-aware YUV→BGR matrices supporting `BT.601` / `BT.709` and `Limited` / `Full`
//!   quantization ranges, propagating output colorimetry onto [`Mat`].

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};
use crate::frame::Frame;
use crate::hal::{ColorRange, ColorSpace};
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;

/// Fixed-point 8-bit YUV→BGR matrix coefficients.
#[derive(Debug, Clone, Copy)]
struct YuvCoeffs {
    y_offset: i32,
    y_scale: i32,
    v_to_r: i32,
    u_to_g: i32,
    v_to_g: i32,
    u_to_b: i32,
}

impl YuvCoeffs {
    /// Select fixed-point 8-bit YUV→RGB coefficients matching `(color_space, color_range)`.
    ///
    /// Unknown colorimetry defaults to standard UVC BT.601 studio/limited range (`[16..235]`),
    /// preserving full compatibility with legacy webcams.
    const fn from_colorimetry(space: ColorSpace, range: ColorRange) -> Self {
        let is_bt709 = matches!(space, ColorSpace::Bt709 | ColorSpace::Bt2020);
        let is_full = matches!(range, ColorRange::Full);

        match (is_bt709, is_full) {
            // ITU-R BT.601 Limited (Y: 16..235, Cb/Cr: 16..240)
            (false, false) => Self {
                y_offset: 16,
                y_scale: 298,
                v_to_r: 409,
                u_to_g: 100,
                v_to_g: 208,
                u_to_b: 516,
            },
            // ITU-R BT.601 Full (Y/Cb/Cr: 0..255)
            (false, true) => Self {
                y_offset: 0,
                y_scale: 256,
                v_to_r: 359,
                u_to_g: 88,
                v_to_g: 183,
                u_to_b: 454,
            },
            // ITU-R BT.709 Limited (Y: 16..235, Cb/Cr: 16..240)
            (true, false) => Self {
                y_offset: 16,
                y_scale: 298,
                v_to_r: 459,
                u_to_g: 55,
                v_to_g: 136,
                u_to_b: 541,
            },
            // ITU-R BT.709 Full (Y/Cb/Cr: 0..255)
            (true, true) => Self {
                y_offset: 0,
                y_scale: 256,
                v_to_r: 403,
                u_to_g: 48,
                v_to_g: 120,
                u_to_b: 475,
            },
        }
    }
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
            #[cfg(feature = "turbojpeg")]
            decode_mjpeg(frame.data(), mat, limits, decompressor)?;
            #[cfg(not(feature = "turbojpeg"))]
            decode_mjpeg(frame.data(), mat, limits)?;
            let out_space = if space == ColorSpace::Unknown {
                ColorSpace::Srgb
            } else {
                space
            };
            mat.set_colorimetry(out_space, ColorRange::Full);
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

// ─── MJPEG decode ───────────────────────────────────────────────────────────

/// Decode MJPEG data to BGR using TurboJPEG (SIMD-accelerated).
#[cfg(feature = "turbojpeg")]
fn decode_mjpeg(
    src: &[u8],
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    decompressor: Option<&mut turbojpeg::Decompressor>,
) -> Result<()> {
    use turbojpeg::{Decompressor, Image, PixelFormat as TJPixelFormat};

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
    let _ = validate_dims_and_limits(w, h, limits)?;

    mat.try_resize(h, w, 3)?;
    let pitch = mat.step();
    let image = Image {
        pixels: mat.data_mut(),
        width: header.width,
        pitch,
        height: header.height,
        format: TJPixelFormat::BGR,
    };

    if let Err(e) = dec.decompress(src, image) {
        mat.clear_metadata();
        return Err(CameraError::DecodeError(format!("JPEG decompress: {}", e)));
    }

    Ok(())
}

/// Pure-Rust fallback MJPEG decoder using `jpeg-decoder` with pre-decode dimension checks.
#[cfg(not(feature = "turbojpeg"))]
fn decode_mjpeg(src: &[u8], mat: &mut Mat, limits: FrameDecodeLimits) -> Result<()> {
    let mut decoder = jpeg_decoder::Decoder::new(src);
    decoder
        .read_info()
        .map_err(|e| CameraError::DecodeError(format!("JPEG header: {}", e)))?;
    let info = decoder
        .info()
        .ok_or_else(|| CameraError::DecodeError("missing JPEG image info".into()))?;

    let w = u32::from(info.width);
    let h = u32::from(info.height);
    let _ = validate_dims_and_limits(w, h, limits)?;

    let pixels = decoder
        .decode()
        .map_err(|e| CameraError::DecodeError(format!("JPEG decode: {}", e)))?;

    let src_bpp: usize = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => 3,
        jpeg_decoder::PixelFormat::L8 => 1,
        jpeg_decoder::PixelFormat::CMYK32 => 4,
        other => {
            return Err(CameraError::DecodeError(format!(
                "unsupported JPEG pixel format: {:?}",
                other
            )));
        }
    };
    let expected_src = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(src_bpp))
        .ok_or_else(|| {
            CameraError::DecodeError(format!("JPEG buffer size overflow for {}x{}", w, h))
        })?;
    if pixels.len() < expected_src {
        return Err(CameraError::DecodeError(format!(
            "decoded JPEG buffer too small: got {} bytes, expected {}",
            pixels.len(),
            expected_src
        )));
    }

    mat.try_resize(h, w, 3)?;
    let dst = mat.data_mut();

    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            rgb_to_bgr(&pixels[..expected_src], dst);
        }
        jpeg_decoder::PixelFormat::L8 => {
            for (&gray, d) in pixels[..expected_src]
                .iter()
                .zip(dst.as_chunks_mut::<3>().0.iter_mut())
            {
                d[0] = gray;
                d[1] = gray;
                d[2] = gray;
            }
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            for (cmyk, d) in pixels[..expected_src]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<3>().0.iter_mut())
            {
                let c = cmyk[0] as u32;
                let m = cmyk[1] as u32;
                let y = cmyk[2] as u32;
                let k = cmyk[3] as u32;
                let r = (c * k) / 255;
                let g = (m * k) / 255;
                let b = (y * k) / 255;
                d[0] = b as u8;
                d[1] = g as u8;
                d[2] = r as u8;
            }
        }
        _ => unreachable!("JPEG pixel format already validated above"),
    }

    Ok(())
}

// ─── YUYV → BGR ─────────────────────────────────────────────────────────────

/// Convert tightly packed YUYV (YUV 4:2:2) data to BGR24 using BT.601 limited-range integer math.
pub fn yuyv_to_bgr(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    yuyv_to_bgr_strided(src, dst, width, height, 0);
}

/// Stride-aware YUYV (YUV 4:2:2) to packed BGR24 conversion (BT.601 limited range).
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
    let Some(packed_row_bytes) = width.checked_mul(2) else {
        return;
    };
    let src_stride = stride.max(packed_row_bytes);
    let Some(dst_row_bytes) = width.checked_mul(3) else {
        return;
    };
    let pairs_per_row = width / 2;

    if height == 0 || pairs_per_row == 0 {
        return;
    }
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

    for y in 0..height {
        let src_row = &src[y * src_stride..];
        let dst_row = &mut dst[y * dst_row_bytes..];

        for i in 0..pairs_per_row {
            let si = i * 4;
            let di = i * 6;

            let y0 = (src_row[si] as i32 - c.y_offset) * c.y_scale;
            let u = src_row[si + 1] as i32 - 128;
            let y1 = (src_row[si + 2] as i32 - c.y_offset) * c.y_scale;
            let v = src_row[si + 3] as i32 - 128;

            dst_row[di] = clamp((y0 + c.u_to_b * u + 128) >> 8);
            dst_row[di + 1] = clamp((y0 - c.u_to_g * u - c.v_to_g * v + 128) >> 8);
            dst_row[di + 2] = clamp((y0 + c.v_to_r * v + 128) >> 8);

            dst_row[di + 3] = clamp((y1 + c.u_to_b * u + 128) >> 8);
            dst_row[di + 4] = clamp((y1 - c.u_to_g * u - c.v_to_g * v + 128) >> 8);
            dst_row[di + 5] = clamp((y1 + c.v_to_r * v + 128) >> 8);
        }
    }
}

// ─── NV12 → BGR ─────────────────────────────────────────────────────────────

/// Convert tightly packed NV12 (YUV 4:2:0 semi-planar) data to BGR24 (BT.601 limited range).
pub fn nv12_to_bgr(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    nv12_to_bgr_strided(src, dst, width, height, 0);
}

/// Stride-aware NV12 (YUV 4:2:0 semi-planar) to packed BGR24 conversion (BT.601 limited range).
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
    let src_stride = stride.max(uv_row_bytes);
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
    for y in 0..height {
        let y_row = &src[y * src_stride..];
        let uv_row = &uv_plane[(y / 2) * src_stride..];
        let dst_row = &mut dst[y * dst_row_bytes..];

        for (x, &y_byte) in y_row.iter().take(width).enumerate() {
            let y_val = (y_byte as i32 - c.y_offset) * c.y_scale;
            let uv_idx = (x / 2) * 2;
            let u = uv_row[uv_idx] as i32 - 128;
            let v = uv_row[uv_idx + 1] as i32 - 128;

            let di = x * 3;
            dst_row[di] = clamp((y_val + c.u_to_b * u + 128) >> 8);
            dst_row[di + 1] = clamp((y_val - c.u_to_g * u - c.v_to_g * v + 128) >> 8);
            dst_row[di + 2] = clamp((y_val + c.v_to_r * v + 128) >> 8);
        }
    }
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
    let src_stride = stride.max(packed_row);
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

// ─── Helpers ────────────────────────────────────────────────────────────────

#[inline(always)]
fn clamp(val: i32) -> u8 {
    val.clamp(0, 255) as u8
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
}
