//! Platform-agnostic Windows Media Foundation (MSMF) stride resolution,
//! frame-buffer copy, and stream-selection helpers.
//!
//! Extracted from `backend::windows` so all stride resolution, 2D bounded copy
//! (`IMF2DBuffer2::Lock2DSize`), flat strided / bottom-up DIB copy
//! (`IMFMediaBuffer::Lock`), and first-video-stream selection logic is thoroughly
//! unit-tested on every host OS.

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};
use crate::pixel_format::PixelFormat;

/// RAII guard guaranteeing that a locked Media Foundation buffer (`IMF2DBuffer2::Unlock2D`
/// or `IMFMediaBuffer::Unlock`) is unlocked on every exit path—normal return, `Err`, or
/// panic unwind—preventing permanently locked driver surfaces.
#[must_use = "dropping BufferLockGuard immediately unlocks the media buffer"]
pub(crate) struct BufferLockGuard<F: FnOnce()> {
    on_unlock: Option<F>,
}

impl<F: FnOnce()> BufferLockGuard<F> {
    /// Wrap a lock-release closure to execute automatically when this guard is dropped.
    pub(crate) fn new(on_unlock: F) -> Self {
        Self {
            on_unlock: Some(on_unlock),
        }
    }
}

impl<F: FnOnce()> Drop for BufferLockGuard<F> {
    fn drop(&mut self) {
        if let Some(unlock) = self.on_unlock.take() {
            unlock();
        }
    }
}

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

/// Compute tightly packed `(row_stride_bytes, total_frame_bytes)` for a video frame
/// using overflow-checked arithmetic.
///
/// Returns `None` if `row_stride_bytes` exceeds `i32::MAX` (Media Foundation's signed
/// pitch/stride representation) or if `total_frame_bytes` overflows `usize` or exceeds
/// `isize::MAX`.
///
/// For compressed or unknown formats (`Mjpeg`, `Other`), returns `Some((0, 0))` so
/// callers do not wastefully pre-allocate `w * h * 3` bytes before seeing the actual
/// compressed payload size.
pub(crate) fn checked_calculate_buffer_size(
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Option<(usize, usize)> {
    let w = usize::try_from(width).ok()?;
    let h = usize::try_from(height).ok()?;
    let (stride, total) = match format {
        PixelFormat::Nv12 => {
            let y_bytes = w.checked_mul(h)?;
            let uv_bytes = w.checked_mul(h.div_ceil(2))?;
            (w, y_bytes.checked_add(uv_bytes)?)
        }
        PixelFormat::Yuyv | PixelFormat::Y16 => {
            let stride = w.checked_mul(2)?;
            (stride, stride.checked_mul(h)?)
        }
        PixelFormat::P010 => {
            let stride = w.checked_mul(2)?;
            let y_bytes = stride.checked_mul(h)?;
            let uv_bytes = stride.checked_mul(h.div_ceil(2))?;
            (stride, y_bytes.checked_add(uv_bytes)?)
        }
        PixelFormat::Bgr24 | PixelFormat::Rgb24 => {
            let stride = w.checked_mul(3)?;
            (stride, stride.checked_mul(h)?)
        }
        PixelFormat::Bgra32 => {
            let stride = w.checked_mul(4)?;
            (stride, stride.checked_mul(h)?)
        }
        PixelFormat::Mjpeg | PixelFormat::Other(_) => (0, 0),
    };

    if i32::try_from(stride).is_err() || total > isize::MAX as usize {
        return None;
    }
    Some((stride, total))
}

/// Return the maximum raw/compressed staging buffer size permitted for `format`
/// under `limits`.
///
/// `Bgra32` uses 4 bytes/pixel vs BGR24's 3 bytes/pixel, so its raw staging cap is
/// scaled proportionally to `(max_output_bytes / 3) * 4` (clamped to `isize::MAX`).
pub(crate) fn max_payload_bytes_for_format(
    limits: FrameDecodeLimits,
    format: PixelFormat,
) -> usize {
    let raw_cap = match format {
        PixelFormat::Bgra32 => (limits.max_output_bytes / 3).saturating_mul(4),
        _ => limits.max_output_bytes,
    };
    raw_cap.min(isize::MAX as usize)
}

/// Validate frame dimensions and staging buffer byte size against `limits` and
/// `isize::MAX`, returning `(packed_stride, total_size)` on success.
pub(crate) fn validate_frame_allocation(
    width: u32,
    height: u32,
    format: PixelFormat,
    limits: FrameDecodeLimits,
) -> Result<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(CameraError::DecodeError(format!(
            "MSMF media type reported zero frame dimensions ({width}x{height})"
        )));
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(CameraError::DecodeError(format!(
            "MSMF frame dimensions {width}x{height} exceed decode limits {}x{}",
            limits.max_width, limits.max_height
        )));
    }

    let bgr24_bytes = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            CameraError::DecodeError(format!(
                "MSMF frame dimensions {width}x{height} overflow BGR24 byte size"
            ))
        })?;
    if bgr24_bytes > limits.max_output_bytes {
        return Err(CameraError::DecodeError(format!(
            "MSMF frame {width}x{height} requires {bgr24_bytes} decoded BGR24 bytes, exceeding limit {}",
            limits.max_output_bytes
        )));
    }

    let (stride, total_size) =
        checked_calculate_buffer_size(width, height, format).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "MSMF frame {width}x{height} ({format:?}) overflows buffer stride or byte size"
            ))
        })?;

    let max_raw = max_payload_bytes_for_format(limits, format);
    if total_size > max_raw {
        return Err(CameraError::DecodeError(format!(
            "MSMF frame {width}x{height} ({format:?}) staging buffer {total_size} bytes exceeds limit {max_raw}"
        )));
    }

    Ok((stride, total_size))
}

/// Fallibly ensure `frame_buf` has at least `needed` bytes without exceeding `max_bytes`
/// or `isize::MAX`.
pub(crate) fn try_resize_frame_buf(
    frame_buf: &mut Vec<u8>,
    needed: usize,
    max_bytes: usize,
) -> Result<()> {
    let cap_limit = max_bytes.min(isize::MAX as usize);
    if needed > cap_limit {
        return Err(CameraError::DecodeError(format!(
            "MSMF frame buffer request ({needed} bytes) exceeds limit ({cap_limit} bytes)"
        )));
    }
    if frame_buf.len() < needed {
        let additional = needed - frame_buf.len();
        frame_buf.try_reserve_exact(additional).map_err(|err| {
            CameraError::DecodeError(format!(
                "MSMF frame buffer allocation failed for {needed} bytes: {err}"
            ))
        })?;
        frame_buf.resize(needed, 0);
    }
    Ok(())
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

/// Copy rows from a locked Media Foundation 2D buffer (`IMF2DBuffer2::Lock2DSize`)
/// into `frame_buf` as tightly packed top-down rows.
///
/// In Media Foundation 2D locks, `scanline0` points to logical top row `0`, and each
/// subsequent row `r` resides at `scanline0 + r * pitch` (so negative `pitch` walks
/// downward in address order for bottom-up DIB layouts).
///
/// `buf_bounds` (`(buf_start, buf_len)`) is mandatory: every source row span
/// `[row_addr, row_addr + packed_stride)` is validated to stay within
/// `[buf_start, buf_start + buf_len)` before `frame_buf` is resized or any copy occurs.
/// Callers without an `IMF2DBuffer2` allocation bound must fall back to
/// `IMFMediaBuffer::Lock` + [`copy_flat_buffer_strided`] instead of performing unbounded
/// 2D pointer arithmetic.
///
/// # Safety
/// - `[buf_start, buf_start + buf_len)` must describe the valid readable allocation returned
///   by `IMF2DBuffer2::Lock2DSize` for the duration of this call.
/// - When `height > 0`, every logical row (`height`, or `height + height.div_ceil(2)` for
///   `Nv12`/`P010`) validated within `[buf_start, buf_start + buf_len)` must be initialized
///   and readable at `scanline0 + row * pitch`.
#[cfg(test)]
pub(crate) unsafe fn copy_2d_rows_bounded(
    scanline0: *const u8,
    pitch: i32,
    buf_bounds: (*const u8, usize),
    frame_buf: &mut Vec<u8>,
    height: u32,
    packed_stride: usize,
    pixel_format: PixelFormat,
) -> Result<usize> {
    // SAFETY: Forwarded with identical pointer/bounds invariants and `isize::MAX` cap.
    unsafe {
        copy_2d_rows_bounded_with_limit(
            scanline0,
            pitch,
            buf_bounds,
            frame_buf,
            height,
            packed_stride,
            pixel_format,
            isize::MAX as usize,
        )
    }
}

/// Bounded variant of [`copy_2d_rows_bounded`] enforcing `max_bytes` and fallible
/// `try_reserve_exact` allocation before copying any rows.
///
/// # Safety
/// Same as [`copy_2d_rows_bounded`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_2d_rows_bounded_with_limit(
    scanline0: *const u8,
    pitch: i32,
    buf_bounds: (*const u8, usize),
    frame_buf: &mut Vec<u8>,
    height: u32,
    packed_stride: usize,
    pixel_format: PixelFormat,
    max_bytes: usize,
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

    let (buf_start, buf_len) = buf_bounds;
    if buf_start.is_null() || buf_len == 0 {
        return Err(CameraError::DecodeError(
            "MSMF 2D buffer returned null pointer or empty buffer".to_string(),
        ));
    }
    let base_addr = buf_start as usize;
    let end_addr = base_addr.checked_add(buf_len).ok_or_else(|| {
        CameraError::DecodeError("MSMF 2D buffer end address overflow".to_string())
    })?;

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
        if row_addr < base_addr || row_end > end_addr {
            return Err(CameraError::DecodeError(format!(
                "MSMF 2D buffer row {row_idx} out of bounds (buf_len={buf_len})"
            )));
        }
        Ok(row_addr as *const u8)
    };

    // Validate the boundary rows upfront before resizing `frame_buf`.
    checked_src_row(0)?;
    checked_src_row(total_rows - 1)?;

    try_resize_frame_buf(frame_buf, needed, max_bytes)?;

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
#[cfg(test)]
pub(crate) unsafe fn copy_flat_buffer_strided(
    ptr: *const u8,
    len: usize,
    frame_buf: &mut Vec<u8>,
    height: u32,
    packed_stride: usize,
    default_stride: i32,
    pixel_format: PixelFormat,
) -> Result<usize> {
    // SAFETY: Forwarded with identical pointer/length invariants and `isize::MAX` cap.
    unsafe {
        copy_flat_buffer_strided_with_limit(
            ptr,
            len,
            frame_buf,
            height,
            packed_stride,
            default_stride,
            pixel_format,
            isize::MAX as usize,
        )
    }
}

/// Bounded variant of [`copy_flat_buffer_strided`] enforcing `max_bytes` and fallible
/// `try_reserve_exact` allocation before copying any bytes.
///
/// # Safety
/// Same as [`copy_flat_buffer_strided`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_flat_buffer_strided_with_limit(
    ptr: *const u8,
    len: usize,
    frame_buf: &mut Vec<u8>,
    height: u32,
    packed_stride: usize,
    default_stride: i32,
    pixel_format: PixelFormat,
    max_bytes: usize,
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
        try_resize_frame_buf(frame_buf, len, max_bytes)?;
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
    try_resize_frame_buf(frame_buf, needed, max_bytes)?;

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
