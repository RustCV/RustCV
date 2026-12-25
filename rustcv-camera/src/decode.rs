//! Pixel format decoding and conversion.
//!
//! Converts raw camera data (MJPEG, YUYV, NV12, BGRA32, RGB24, BGR24) to packed BGR24
//! for display and processing, with full row-stride awareness and checked buffer validation.

use crate::error::{CameraError, Result};
use crate::frame::Frame;
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;

/// Decode a [`Frame`] into a packed BGR24 [`Mat`].
///
/// Validates source dimensions, stride, and buffer bounds before resizing `mat` so
/// truncated, corrupt, or overflow-inducing frames return [`CameraError::DecodeError`]
/// cleanly without corrupting the destination buffer.
///
/// The `decompressor` parameter allows reusing a `turbojpeg::Decompressor`
/// across frames to avoid per-frame initialization overhead.
pub fn decode_frame(
    frame: &Frame<'_>,
    mat: &mut Mat,
    #[cfg(feature = "turbojpeg")] decompressor: Option<&mut turbojpeg::Decompressor>,
    #[cfg(not(feature = "turbojpeg"))] _decompressor: Option<()>,
) -> Result<()> {
    let w = frame.width();
    let h = frame.height();
    let stride = frame.stride();

    match frame.pixel_format() {
        PixelFormat::Mjpeg => {
            if frame.data().is_empty() {
                return Err(CameraError::DecodeError("empty MJPEG frame".to_string()));
            }
            #[cfg(feature = "turbojpeg")]
            decode_mjpeg(frame.data(), mat, decompressor)?;
            #[cfg(not(feature = "turbojpeg"))]
            decode_mjpeg(frame.data(), mat)?;
        }
        PixelFormat::Yuyv => {
            let (width, height) = validate_nonzero_dims(w, h)?;
            if width < 2 || !width.is_multiple_of(2) {
                return Err(CameraError::DecodeError(format!(
                    "YUYV requires even width >= 2, got {}x{}",
                    w, h
                )));
            }
            validate_strided_source(frame.data().len(), width, height, 2, stride, "YUYV")?;
            mat.try_resize(h, w, 3)?;
            yuyv_to_bgr_strided(frame.data(), mat.data_mut(), width, height, stride);
        }
        PixelFormat::Nv12 => {
            let (width, height) = validate_nonzero_dims(w, h)?;
            validate_nv12_source(frame.data().len(), width, height, stride)?;
            mat.try_resize(h, w, 3)?;
            nv12_to_bgr_strided(frame.data(), mat.data_mut(), width, height, stride);
        }
        PixelFormat::Bgr24 => {
            let (width, height) = validate_nonzero_dims(w, h)?;
            validate_strided_source(frame.data().len(), width, height, 3, stride, "BGR24")?;
            mat.try_resize(h, w, 3)?;
            copy_bgr24_strided(frame.data(), mat.data_mut(), width, height, stride);
        }
        PixelFormat::Rgb24 => {
            let (width, height) = validate_nonzero_dims(w, h)?;
            validate_strided_source(frame.data().len(), width, height, 3, stride, "RGB24")?;
            mat.try_resize(h, w, 3)?;
            rgb_to_bgr_strided(frame.data(), mat.data_mut(), width, height, stride);
        }
        PixelFormat::Bgra32 => {
            let (width, height) = validate_nonzero_dims(w, h)?;
            validate_strided_source(frame.data().len(), width, height, 4, stride, "BGRA32")?;
            mat.try_resize(h, w, 3)?;
            bgra32_to_bgr_strided(frame.data(), mat.data_mut(), width, height, stride);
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

fn validate_nonzero_dims(w: u32, h: u32) -> Result<(usize, usize)> {
    if w == 0 || h == 0 {
        return Err(CameraError::DecodeError(format!(
            "invalid zero frame dimensions: {}x{}",
            w, h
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

    if header.width == 0 || header.height == 0 {
        return Err(CameraError::DecodeError(format!(
            "invalid zero JPEG dimensions: {}x{}",
            header.width, header.height
        )));
    }
    let w = u32::try_from(header.width).map_err(|_| {
        CameraError::DecodeError(format!("JPEG width exceeds u32::MAX: {}", header.width))
    })?;
    let h = u32::try_from(header.height).map_err(|_| {
        CameraError::DecodeError(format!("JPEG height exceeds u32::MAX: {}", header.height))
    })?;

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

/// Pure-Rust fallback MJPEG decoder using `jpeg-decoder`.
#[cfg(not(feature = "turbojpeg"))]
fn decode_mjpeg(src: &[u8], mat: &mut Mat) -> Result<()> {
    let mut decoder = jpeg_decoder::Decoder::new(src);
    let pixels = decoder
        .decode()
        .map_err(|e| CameraError::DecodeError(format!("JPEG decode: {}", e)))?;
    let info = decoder
        .info()
        .ok_or_else(|| CameraError::DecodeError("missing JPEG image info".into()))?;

    let w = u32::from(info.width);
    let h = u32::from(info.height);
    if w == 0 || h == 0 {
        return Err(CameraError::DecodeError(format!(
            "invalid zero JPEG dimensions: {}x{}",
            w, h
        )));
    }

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

/// Convert tightly packed YUYV (YUV 4:2:2) data to BGR24 using BT.601 integer math.
pub fn yuyv_to_bgr(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    yuyv_to_bgr_strided(src, dst, width, height, 0);
}

/// Stride-aware YUYV (YUV 4:2:2) to packed BGR24 conversion.
pub fn yuyv_to_bgr_strided(src: &[u8], dst: &mut [u8], width: usize, height: usize, stride: usize) {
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

            let y0 = src_row[si] as i32;
            let u = src_row[si + 1] as i32 - 128;
            let y1 = src_row[si + 2] as i32;
            let v = src_row[si + 3] as i32 - 128;

            let c0 = y0 - 16;
            let c1 = y1 - 16;

            dst_row[di] = clamp((298 * c0 + 516 * u + 128) >> 8);
            dst_row[di + 1] = clamp((298 * c0 - 100 * u - 208 * v + 128) >> 8);
            dst_row[di + 2] = clamp((298 * c0 + 409 * v + 128) >> 8);

            dst_row[di + 3] = clamp((298 * c1 + 516 * u + 128) >> 8);
            dst_row[di + 4] = clamp((298 * c1 - 100 * u - 208 * v + 128) >> 8);
            dst_row[di + 5] = clamp((298 * c1 + 409 * v + 128) >> 8);
        }
    }
}

// ─── NV12 → BGR ─────────────────────────────────────────────────────────────

/// Convert tightly packed NV12 (YUV 4:2:0 semi-planar) data to BGR24.
pub fn nv12_to_bgr(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    nv12_to_bgr_strided(src, dst, width, height, 0);
}

/// Stride-aware NV12 (YUV 4:2:0 semi-planar) to packed BGR24 conversion.
pub fn nv12_to_bgr_strided(src: &[u8], dst: &mut [u8], width: usize, height: usize, stride: usize) {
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
            let y_val = y_byte as i32;
            let uv_idx = (x / 2) * 2;
            let u = uv_row[uv_idx] as i32 - 128;
            let v = uv_row[uv_idx + 1] as i32 - 128;

            let c = y_val - 16;
            let di = x * 3;
            dst_row[di] = clamp((298 * c + 516 * u + 128) >> 8);
            dst_row[di + 1] = clamp((298 * c - 100 * u - 208 * v + 128) >> 8);
            dst_row[di + 2] = clamp((298 * c + 409 * v + 128) >> 8);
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
        // 2x2 image, packed row = 4 bytes, padded stride = 8 bytes (4 bytes junk padding)
        let src = [
            235, 128, 235, 128, 0xFF, 0x00, 0xAA, 0x55, // row 0: white + padding
            16, 128, 16, 128, 0xDE, 0xAD, 0xBE, 0xEF, // row 1: black + padding
        ];
        let mut bgr = [0u8; 12];
        yuyv_to_bgr_strided(&src, &mut bgr, 2, 2, 8);

        // Row 0 should be near-white
        for &v in &bgr[0..6] {
            assert!(v > 240, "row0 expected white, got {}", v);
        }
        // Row 1 should be near-black
        for &v in &bgr[6..12] {
            assert!(v < 10, "row1 expected black, got {}", v);
        }
    }

    #[test]
    fn nv12_to_bgr_white_and_black_with_stride() {
        // 2x2 image, stride = 4 (2 bytes Y + 2 bytes padding per row)
        // Y plane: 2 rows * 4 bytes = 8 bytes
        // UV plane: 1 row * 4 bytes = 4 bytes
        let src = [
            235, 235, 0x99, 0x99, // Y row 0 (white) + pad
            16, 16, 0x88, 0x88, // Y row 1 (black) + pad
            128, 128, 0x77, 0x77, // UV row 0 (neutral) + pad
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
        // 2x2 image, packed row = 8 bytes, stride = 12 bytes
        let src = [
            10, 20, 30, 255, 40, 50, 60, 255, 0xFF, 0xFF, 0xFF, 0xFF, // row 0 + pad
            70, 80, 90, 255, 100, 110, 120, 255, 0xEE, 0xEE, 0xEE, 0xEE, // row 1 + pad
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
        // 2x2 BGR24, packed row = 6 bytes, stride = 8 bytes
        let raw = [
            1, 2, 3, 4, 5, 6, 0xAA, 0xBB, // row 0 + 2 pad
            7, 8, 9, 10, 11, 12, 0xCC, 0xDD, // row 1 + 2 pad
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
        // Seed `mat` with a valid 2x2 BGR24 frame first.
        let valid_raw = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let valid_frame = Frame::from_slice(&valid_raw, 2, 2, 0, PixelFormat::Bgr24, 0, 0);
        let mut mat = Mat::new();
        valid_frame.decode_into(&mut mat).unwrap();
        let expected_data = mat.data().to_vec();

        // Truncated buffers across all uncompressed formats must error before resizing `mat`.
        let truncated_cases = [
            Frame::from_slice(&[0u8; 4], 4, 2, 0, PixelFormat::Yuyv, 1, 0),
            Frame::from_slice(&[0u8; 4], 4, 4, 0, PixelFormat::Nv12, 2, 0),
            Frame::from_slice(&[0u8; 5], 2, 2, 0, PixelFormat::Bgr24, 3, 0),
            Frame::from_slice(&[0u8; 5], 2, 2, 0, PixelFormat::Rgb24, 4, 0),
            Frame::from_slice(&[0u8; 8], 2, 2, 0, PixelFormat::Bgra32, 5, 0),
            // Invalid stride smaller than packed row width
            Frame::from_slice(&[0u8; 64], 4, 2, 4, PixelFormat::Bgr24, 6, 0),
            // Odd NV12 width without explicit even UV stride (would overlap UV rows)
            Frame::from_slice(&[0u8; 64], 3, 4, 0, PixelFormat::Nv12, 6, 0),
            Frame::from_slice(&[0u8; 64], 3, 4, 3, PixelFormat::Nv12, 6, 0),
            // Zero dimensions
            Frame::from_slice(&[0u8; 16], 0, 4, 0, PixelFormat::Bgr24, 7, 0),
            // Corrupt and empty MJPEG payloads
            Frame::from_slice(&[], 4, 4, 0, PixelFormat::Mjpeg, 8, 0),
            Frame::from_slice(&[0xFF, 0x00, 0x12, 0x34], 4, 4, 0, PixelFormat::Mjpeg, 9, 0),
            // Extreme overflowing dimensions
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
