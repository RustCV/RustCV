//! Platform-agnostic Windows Media Foundation (MSMF) stride resolution,
//! frame-buffer copy, and stream-selection helpers.
//!
//! Extracted from `backend::windows` so all stride resolution, 2D bounded copy
//! (`IMF2DBuffer2` / `IMF2DBuffer`), flat strided / bottom-up DIB copy
//! (`IMFMediaBuffer::Lock`), and first-video-stream selection logic is thoroughly
//! unit-tested on every host OS.

use crate::error::{CameraError, Result};
use crate::pixel_format::PixelFormat;

/// Result of probing a single Media Foundation presentation stream descriptor.
pub(crate) enum StreamProbe<H> {
    /// Stream reports major type `MFMediaType_Video` and yields its media-type handler.
    Video(H),
    /// Stream is valid but non-video (e.g., audio, metadata, or still-image stream).
    NonVideo,
    /// Stream descriptor or its media-type handler could not be inspected.
    Unavailable,
}

/// Select the lowest-index video stream from `0..stream_count`, matching
/// `MF_SOURCE_READER_FIRST_VIDEO_STREAM`.
///
/// Short-circuits on the first [`StreamProbe::Video`] or fatal `Err` from `probe`,
/// skips [`StreamProbe::NonVideo`] and [`StreamProbe::Unavailable`], and returns
/// [`CameraError::FormatNotSupported`] when `stream_count == 0` or no video stream exists.
pub(crate) fn select_first_video_stream<H>(
    stream_count: u32,
    mut probe: impl FnMut(u32) -> Result<StreamProbe<H>>,
) -> Result<(u32, H)> {
    for idx in 0..stream_count {
        match probe(idx)? {
            StreamProbe::Video(handler) => return Ok((idx, handler)),
            StreamProbe::NonVideo | StreamProbe::Unavailable => continue,
        }
    }
    Err(CameraError::FormatNotSupported)
}

/// Compute tightly packed `(row_stride_bytes, total_frame_bytes)` for a video frame.
///
/// For compressed or unknown formats (`Mjpeg`, `Other`), `row_stride_bytes` is `0`
/// and `total_frame_bytes` is a conservative initial scratch capacity (`w * h * 3`).
pub(crate) fn calculate_buffer_size(
    width: u32,
    height: u32,
    format: PixelFormat,
) -> (usize, usize) {
    let w = width as usize;
    let h = height as usize;
    match format {
        PixelFormat::Nv12 => (
            w,
            w.saturating_mul(h)
                .saturating_add(w.saturating_mul(h.div_ceil(2))),
        ),
        PixelFormat::Yuyv | PixelFormat::Y16 => {
            let stride = w.saturating_mul(2);
            (stride, stride.saturating_mul(h))
        }
        PixelFormat::P010 => {
            let stride = w.saturating_mul(2);
            (
                stride,
                stride
                    .saturating_mul(h)
                    .saturating_add(stride.saturating_mul(h.div_ceil(2))),
            )
        }
        PixelFormat::Bgr24 | PixelFormat::Rgb24 => {
            let stride = w.saturating_mul(3);
            (stride, stride.saturating_mul(h))
        }
        PixelFormat::Bgra32 => {
            let stride = w.saturating_mul(4);
            (stride, stride.saturating_mul(h))
        }
        PixelFormat::Mjpeg | PixelFormat::Other(_) => (0, w.saturating_mul(h).saturating_mul(3)),
    }
}

/// Resolve the signed Media Foundation default stride in bytes.
///
/// Preference order:
/// 1. `mt_default_stride` (`MF_MT_DEFAULT_STRIDE`, stored as `u32` bit-pattern of `i32`)
///    when non-zero and `|stride| >= packed_stride`.
/// 2. `bmi_stride` (`MFGetStrideForBitmapInfoHeader`) when non-zero and
///    `|stride| >= packed_stride`.
/// 3. Tightly packed positive `packed_stride as i32`.
///
/// For compressed formats (`packed_stride == 0`), returns `0`.
pub(crate) fn resolve_default_stride(
    mt_default_stride: Option<u32>,
    bmi_stride: Option<i32>,
    packed_stride: usize,
) -> i32 {
    if packed_stride == 0 {
        return 0;
    }
    if let Some(raw) = mt_default_stride {
        let stride = raw as i32;
        if stride != 0 && (stride.unsigned_abs() as usize) >= packed_stride {
            return stride;
        }
    }
    if let Some(stride) = bmi_stride {
        if stride != 0 && (stride.unsigned_abs() as usize) >= packed_stride {
            return stride;
        }
    }
    i32::try_from(packed_stride).unwrap_or(i32::MAX)
}

/// Copy rows from a locked Media Foundation 2D buffer (`IMF2DBuffer2::Lock2DSize` or
/// `IMF2DBuffer::Lock2D`) into `frame_buf` as tightly packed top-down rows.
///
/// In Media Foundation 2D locks, `scanline0` points to logical top row `0`, and each
/// subsequent row `r` resides at `scanline0 + r * pitch` (so negative `pitch` walks
/// downward in address order for bottom-up DIB layouts).
///
/// When `buf_bounds` is `Some((buf_start, buf_len))`, every source row span
/// `[row_addr, row_addr + packed_stride)` is validated to stay within
/// `[buf_start, buf_start + buf_len)` before any copy occurs.
///
/// # Safety
/// - When `height > 0`, `scanline0` must point into a valid locked 2D surface containing
///   all logical rows (`height`, or `height + height.div_ceil(2)` for `Nv12`/`P010`) at
///   byte pitch `pitch`.
/// - When `buf_bounds` is `Some((buf_start, buf_len))`, `[buf_start, buf_start + buf_len)`
///   must describe the valid readable allocation returned by `Lock2DSize`.
pub(crate) unsafe fn copy_2d_rows_bounded(
    scanline0: *const u8,
    pitch: i32,
    buf_bounds: Option<(*const u8, usize)>,
    frame_buf: &mut Vec<u8>,
    height: u32,
    packed_stride: usize,
    pixel_format: PixelFormat,
) -> Result<usize> {
    if scanline0.is_null() {
        return Err(CameraError::DecodeError(
            "MSMF 2D buffer returned null scanline0 pointer".to_string(),
        ));
    }
    if packed_stride == 0 {
        return Err(CameraError::DecodeError(
            "MSMF 2D buffer requires non-zero packed stride".to_string(),
        ));
    }

    let src_pitch = pitch.unsigned_abs() as usize;
    if src_pitch < packed_stride {
        return Err(CameraError::DecodeError(format!(
            "MSMF 2D buffer pitch ({src_pitch}) smaller than expected stride ({packed_stride})"
        )));
    }

    let bounds = match buf_bounds {
        Some((buf_start, buf_len)) => {
            if buf_start.is_null() || buf_len == 0 {
                return Err(CameraError::DecodeError(
                    "MSMF 2D buffer returned null pointer or empty buffer".to_string(),
                ));
            }
            let base_addr = buf_start as usize;
            let end_addr = base_addr.checked_add(buf_len).ok_or_else(|| {
                CameraError::DecodeError("MSMF 2D buffer end address overflow".to_string())
            })?;
            Some((base_addr, end_addr, buf_len))
        }
        None => None,
    };

    let h = height as usize;
    if h == 0 {
        return Ok(0);
    }

    let total_rows = if matches!(pixel_format, PixelFormat::Nv12 | PixelFormat::P010) {
        let uv_h = h.div_ceil(2);
        h.checked_add(uv_h).ok_or_else(|| {
            CameraError::DecodeError("MSMF 2D planar row count overflow".to_string())
        })?
    } else {
        h
    };

    let needed = packed_stride.checked_mul(total_rows).ok_or_else(|| {
        CameraError::DecodeError("MSMF 2D buffer output size overflow".to_string())
    })?;

    let scan0_addr = scanline0 as usize;
    let checked_src_row = |row_idx: usize| -> Result<*const u8> {
        let offset = row_idx.checked_mul(src_pitch).ok_or_else(|| {
            CameraError::DecodeError("MSMF 2D buffer row offset overflow".to_string())
        })?;
        let row_addr = if pitch >= 0 {
            scan0_addr.checked_add(offset)
        } else {
            scan0_addr.checked_sub(offset)
        }
        .ok_or_else(|| {
            CameraError::DecodeError("MSMF 2D buffer row address overflow".to_string())
        })?;
        let row_end = row_addr.checked_add(packed_stride).ok_or_else(|| {
            CameraError::DecodeError("MSMF 2D buffer row end overflow".to_string())
        })?;
        if let Some((base_addr, end_addr, buf_len)) = bounds {
            if row_addr < base_addr || row_end > end_addr {
                return Err(CameraError::DecodeError(format!(
                    "MSMF 2D buffer row {row_idx} out of bounds (buf_len={buf_len})"
                )));
            }
        }
        Ok(row_addr as *const u8)
    };

    // Validate the boundary rows upfront before resizing `frame_buf`.
    checked_src_row(0)?;
    checked_src_row(total_rows - 1)?;

    if frame_buf.len() < needed {
        frame_buf.resize(needed, 0);
    }

    for row in 0..total_rows {
        let src_row = checked_src_row(row)?;
        let dst_offset = row.checked_mul(packed_stride).ok_or_else(|| {
            CameraError::DecodeError("MSMF 2D buffer destination offset overflow".to_string())
        })?;
        // SAFETY: `checked_src_row` validated arithmetic and bounds for `[src_row, src_row + packed_stride)`,
        // and `frame_buf` has been resized to at least `needed = total_rows * packed_stride`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_row,
                frame_buf.as_mut_ptr().add(dst_offset),
                packed_stride,
            );
        }
    }

    Ok(needed)
}

/// Copy a flat `IMFMediaBuffer::Lock` payload into `frame_buf`, unpacking padded row
/// strides and flipping bottom-up DIB buffers (`default_stride < 0`) to top-down order.
///
/// For compressed or unknown formats (`Mjpeg`, `Other`, or `packed_stride == 0`),
/// copies `len` bytes verbatim.
///
/// # Safety
/// - When `len > 0`, `[ptr, ptr + len)` must be valid for reads for the duration of this call.
pub(crate) unsafe fn copy_flat_buffer_strided(
    ptr: *const u8,
    len: usize,
    frame_buf: &mut Vec<u8>,
    height: u32,
    packed_stride: usize,
    default_stride: i32,
    pixel_format: PixelFormat,
) -> Result<usize> {
    if packed_stride == 0 || matches!(pixel_format, PixelFormat::Mjpeg | PixelFormat::Other(_)) {
        if len == 0 {
            return Ok(0);
        }
        if ptr.is_null() {
            return Err(CameraError::DecodeError(
                "MSMF flat buffer returned null pointer".to_string(),
            ));
        }
        if frame_buf.len() < len {
            frame_buf.resize(len, 0);
        }
        // SAFETY: Caller guarantees `[ptr, ptr + len)` is valid for reads, and `frame_buf.len() >= len`.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, frame_buf.as_mut_ptr(), len);
        }
        return Ok(len);
    }

    if ptr.is_null() {
        return Err(CameraError::DecodeError(
            "MSMF flat buffer returned null pointer".to_string(),
        ));
    }

    let h = height as usize;
    if h == 0 {
        return Ok(0);
    }
    if len == 0 {
        return Err(CameraError::DecodeError(
            "MSMF flat buffer returned empty buffer".to_string(),
        ));
    }

    let abs_default = default_stride.unsigned_abs() as usize;
    let src_pitch = if abs_default >= packed_stride {
        abs_default
    } else {
        packed_stride
    };
    let bottom_up =
        default_stride < 0 && !matches!(pixel_format, PixelFormat::Nv12 | PixelFormat::P010);

    let total_rows = if matches!(pixel_format, PixelFormat::Nv12 | PixelFormat::P010) {
        let uv_h = h.div_ceil(2);
        h.checked_add(uv_h).ok_or_else(|| {
            CameraError::DecodeError("MSMF flat planar row count overflow".to_string())
        })?
    } else {
        h
    };

    let min_len = (total_rows - 1)
        .checked_mul(src_pitch)
        .and_then(|v| v.checked_add(packed_stride))
        .ok_or_else(|| {
            CameraError::DecodeError("MSMF flat buffer minimum size overflow".to_string())
        })?;
    if len < min_len {
        return Err(CameraError::DecodeError(format!(
            "MSMF flat buffer truncated: got {len} bytes, need at least {min_len} bytes"
        )));
    }

    let needed = total_rows.checked_mul(packed_stride).ok_or_else(|| {
        CameraError::DecodeError("MSMF flat output buffer size overflow".to_string())
    })?;
    if frame_buf.len() < needed {
        frame_buf.resize(needed, 0);
    }

    if !bottom_up && src_pitch == packed_stride {
        // SAFETY: `len >= min_len == needed`, `ptr` is non-null, and `frame_buf` has `>= needed` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, frame_buf.as_mut_ptr(), needed);
        }
        return Ok(needed);
    }

    for logical_row in 0..total_rows {
        let mem_row = if bottom_up {
            total_rows - 1 - logical_row
        } else {
            logical_row
        };
        let src_offset = mem_row.checked_mul(src_pitch).ok_or_else(|| {
            CameraError::DecodeError("MSMF flat source row offset overflow".to_string())
        })?;
        let dst_offset = logical_row.checked_mul(packed_stride).ok_or_else(|| {
            CameraError::DecodeError("MSMF flat destination row offset overflow".to_string())
        })?;
        // SAFETY: `mem_row <= total_rows - 1` guarantees `src_offset + packed_stride <= min_len <= len`,
        // and `logical_row <= total_rows - 1` guarantees `dst_offset + packed_stride <= needed`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.add(src_offset),
                frame_buf.as_mut_ptr().add(dst_offset),
                packed_stride,
            );
        }
    }

    Ok(needed)
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
#[path = "windows_buffer_tests.rs"]
mod tests;

#[cfg(test)]
#[allow(clippy::type_complexity)]
#[path = "windows_stream_tests.rs"]
mod stream_tests;
