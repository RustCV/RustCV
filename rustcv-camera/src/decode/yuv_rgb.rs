//! Stride- and colorimetry-aware YUV (`YUYV`/`NV12`) and RGB/BGRA to BGR24 converters.

use crate::hal::{ColorRange, ColorSpace};
use crate::simd::{nv12_row_to_bgr, yuyv_row_to_bgr, YuvCoeffs};

use super::parallel::for_each_decode_row_chunk_mut;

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

pub(super) fn yuyv_to_bgr_strided_coeffs(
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

pub(super) fn nv12_to_bgr_strided_coeffs(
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

pub(super) fn rgb_to_bgr_strided(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
) {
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

pub(super) fn copy_bgr24_strided(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
) {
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
