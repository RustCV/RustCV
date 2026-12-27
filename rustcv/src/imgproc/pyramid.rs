//! Gaussian image pyramid downsampling and upsampling ([`pyr_down`], [`pyr_down_into`],
//! [`pyr_up`], [`pyr_up_into`]).
//!
//! Both operators use the standard OpenCV 5×5 separable binomial Gaussian kernel
//! `w = [1, 4, 6, 4, 1]` with edge-replicate border clamping and single-rounding fixed-point
//! intermediate accumulation (`u16` sums stored inside `&mut ScratchBuf`), achieving exact
//! energy conservation on constant images and zero steady-state heap allocations in `*_into`
//! loops.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::error::{Result, RustCvError};

/// Validates that `src` is a non-empty `U8` interleaved (`HWC`) matrix with `1`, `3`, or `4`
/// channels and a non-overlapping row stride (`step >= cols * channels`).
fn validate_u8_hwc_header(src: &Mat, op: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: source Mat is empty"
        )));
    }
    src.validate_hwc(op)?;
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op} requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if !matches!(src.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: src.channels,
        });
    }
    let row_bytes = (src.cols as usize)
        .checked_mul(src.pixel_bytes())
        .ok_or_else(|| {
            RustCvError::InvalidDimensions(format!("{op}: source row byte width overflow"))
        })?;
    if src.step < row_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: row stride ({}) is smaller than active row width ({row_bytes})",
            src.step
        )));
    }
    Ok(())
}

/// Guards scratch byte requests against arithmetic overflow and Rust's `isize::MAX` slice limit.
fn checked_scratch_bytes(len: Option<usize>, op: &str) -> Result<usize> {
    let bytes = len.ok_or_else(|| {
        RustCvError::InvalidDimensions(format!("{op}: scratch buffer byte size overflow"))
    })?;
    if bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "{op}: scratch buffer size {bytes} exceeds address space limit"
        )));
    }
    Ok(bytes)
}

/// Downsample `src` by 2× after 5×5 Gaussian smoothing, returning a newly allocated tightly
/// packed [`Mat`] of size `((rows + 1) / 2, (cols + 1) / 2)`.
///
/// Supports `U8` interleaved (`HWC`) matrices with `1`, `3`, or `4` channels and arbitrary
/// row stride padding. Prefer [`pyr_down_into`] in loops to reuse `dst` and `scratch`.
///
/// # Errors
///
/// Returns an error if `src` is empty ([`RustCvError::InvalidDimensions`]), not `U8` or not
/// `TensorLayout::Hwc` ([`RustCvError::UnsupportedFormat`]), has unsupported channels
/// ([`RustCvError::UnsupportedChannels`]), or has a truncated backing buffer.
pub fn pyr_down(src: &Mat) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    pyr_down_into(src, &mut dst, &mut scratch)?;
    Ok(dst)
}

/// Downsample `src` by 2× into `dst` after 5×5 Gaussian smoothing, reusing `dst` and `scratch`
/// with zero steady-state heap allocations.
///
/// Output dimensions follow the OpenCV `cv::pyrDown` convention:
/// `dst_rows = (src.rows + 1) / 2`, `dst_cols = (src.cols + 1) / 2`.
///
/// ## Algorithm
///
/// Performs an exact single-rounding separable 5×5 binomial convolution (`[1, 4, 6, 4, 1]`
/// horizontally and vertically, normalized by `(sum + 128) >> 8`) sampled at even coordinates
/// `(2 * r, 2 * c)` with edge-replicate border clamping. Intermediate horizontal `u16` sums
/// (range `0..=4080`) are computed only at decimated output columns and stored in `scratch`.
///
/// # Errors
///
/// Returns an error without mutating `dst` if `src` fails validation or scratch/output sizing
/// exceeds limits.
pub fn pyr_down_into(src: &Mat, dst: &mut Mat, scratch: &mut ScratchBuf) -> Result<()> {
    validate_u8_hwc_header(src, "pyr_down")?;
    let _ = src.try_row_bytes(src.rows - 1)?;

    // Overflow-safe `(n + 1) / 2` for all positive `i32` values (including `i32::MAX`).
    let dst_rows = (src.rows / 2) + (src.rows & 1);
    let dst_cols = (src.cols / 2) + (src.cols & 1);

    let src_rows_u = src.rows as usize;
    let dst_rows_u = dst_rows as usize;
    let dst_cols_u = dst_cols as usize;
    let ch = usize::from(src.channels);
    let row_elems = dst_cols_u.checked_mul(ch).ok_or_else(|| {
        RustCvError::InvalidDimensions("pyr_down: row width overflow".to_string())
    })?;
    let scratch_bytes = checked_scratch_bytes(
        src_rows_u
            .checked_mul(row_elems)
            .and_then(|v| v.checked_mul(2)),
        "pyr_down",
    )?;

    let tmp_bytes = scratch.try_as_mut_slice(scratch_bytes)?;
    dst.ensure_size(dst_rows, dst_cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let (tmp_u16, _) = tmp_bytes.as_chunks_mut::<2>();

    // Pass 1: Horizontal `[1, 4, 6, 4, 1]` accumulation at even source columns `2 * dc`.
    match ch {
        1 => pyr_down_horiz::<1>(src, tmp_u16, dst_cols_u)?,
        3 => pyr_down_horiz::<3>(src, tmp_u16, dst_cols_u)?,
        4 => pyr_down_horiz::<4>(src, tmp_u16, dst_cols_u)?,
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }

    // Pass 2: Vertical `[1, 4, 6, 4, 1]` accumulation at even source rows `2 * dr`,
    // followed by exact single-rounding `(sum + 128) >> 8`.
    pyr_down_vert(tmp_u16, &mut dst.data, src_rows_u, dst_rows_u, row_elems);
    Ok(())
}

/// Horizontal `[1, 4, 6, 4, 1]` pass for [`pyr_down_into`] evaluated at decimated columns `2 * dc`.
fn pyr_down_horiz<const CH: usize>(src: &Mat, tmp: &mut [[u8; 2]], dst_cols: usize) -> Result<()> {
    let src_rows = src.rows as usize;
    let src_cols = src.cols as usize;
    let last_c = src_cols - 1;
    let row_elems = dst_cols * CH;
    // Interior `dc` in `1..interior_end` guarantees `2 * dc >= 2` and `2 * dc + 2 <= last_c`,
    // eliminating all border clamping branches in the hot inner loop.
    let interior_end = if src_cols >= 5 { (src_cols - 1) / 2 } else { 1 };

    for r in 0..src_rows {
        let src_row = src.try_row_bytes(r as i32)?;
        let (src_px, _) = src_row.as_chunks::<CH>();
        let tmp_row = &mut tmp[r * row_elems..(r + 1) * row_elems];
        let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();

        if src_cols < 5 {
            for (dc, dst_p) in tmp_px.iter_mut().enumerate() {
                let sc = dc * 2;
                let p0 = src_px[sc.saturating_sub(2)];
                let p1 = src_px[sc.saturating_sub(1)];
                let p2 = src_px[sc];
                let p3 = src_px[(sc + 1).min(last_c)];
                let p4 = src_px[(sc + 2).min(last_c)];
                for k in 0..CH {
                    let sum = u16::from(p0[k])
                        + 4 * u16::from(p1[k])
                        + 6 * u16::from(p2[k])
                        + 4 * u16::from(p3[k])
                        + u16::from(p4[k]);
                    dst_p[k] = sum.to_ne_bytes();
                }
            }
            continue;
        }

        // Left border (`dc = 0`, `sc = 0`): clamped taps `[0, 0, 0, 1, 2]`.
        {
            let p0 = src_px[0];
            let p3 = src_px[1];
            let p4 = src_px[2];
            for k in 0..CH {
                let sum = 11 * u16::from(p0[k]) + 4 * u16::from(p3[k]) + u16::from(p4[k]);
                tmp_px[0][k] = sum.to_ne_bytes();
            }
        }

        // Interior decimated columns (`dc in 1..interior_end`): strictly in-bounds 5-tap window.
        for (idx, dst_p) in tmp_px[1..interior_end].iter_mut().enumerate() {
            let sc = (idx + 1) * 2;
            let p0 = src_px[sc - 2];
            let p1 = src_px[sc - 1];
            let p2 = src_px[sc];
            let p3 = src_px[sc + 1];
            let p4 = src_px[sc + 2];
            for k in 0..CH {
                let sum = u16::from(p0[k])
                    + 4 * u16::from(p1[k])
                    + 6 * u16::from(p2[k])
                    + 4 * u16::from(p3[k])
                    + u16::from(p4[k]);
                dst_p[k] = sum.to_ne_bytes();
            }
        }

        // Right border (`dc in interior_end..dst_cols`).
        for (offset, dst_p) in tmp_px[interior_end..dst_cols].iter_mut().enumerate() {
            let sc = (interior_end + offset) * 2;
            let p0 = src_px[sc - 2];
            let p1 = src_px[sc - 1];
            let p2 = src_px[sc];
            let p3 = src_px[(sc + 1).min(last_c)];
            let p4 = src_px[(sc + 2).min(last_c)];
            for k in 0..CH {
                let sum = u16::from(p0[k])
                    + 4 * u16::from(p1[k])
                    + 6 * u16::from(p2[k])
                    + 4 * u16::from(p3[k])
                    + u16::from(p4[k]);
                dst_p[k] = sum.to_ne_bytes();
            }
        }
    }

    Ok(())
}

/// Vertical `[1, 4, 6, 4, 1]` pass for [`pyr_down_into`] evaluated at decimated rows `2 * dr`.
fn pyr_down_vert(
    tmp: &[[u8; 2]],
    dst: &mut [u8],
    src_rows: usize,
    dst_rows: usize,
    row_elems: usize,
) {
    let last_r = src_rows - 1;
    for dr in 0..dst_rows {
        let sr = dr * 2;
        let r0 = sr.saturating_sub(2);
        let r1 = sr.saturating_sub(1);
        let r2 = sr;
        let r3 = (sr + 1).min(last_r);
        let r4 = (sr + 2).min(last_r);

        let s0 = &tmp[r0 * row_elems..(r0 + 1) * row_elems];
        let s1 = &tmp[r1 * row_elems..(r1 + 1) * row_elems];
        let s2 = &tmp[r2 * row_elems..(r2 + 1) * row_elems];
        let s3 = &tmp[r3 * row_elems..(r3 + 1) * row_elems];
        let s4 = &tmp[r4 * row_elems..(r4 + 1) * row_elems];
        let dst_row = &mut dst[dr * row_elems..(dr + 1) * row_elems];

        for (((((d, &a), &b), &c), &e), &f) in
            dst_row.iter_mut().zip(s0).zip(s1).zip(s2).zip(s3).zip(s4)
        {
            let sum = u32::from(u16::from_ne_bytes(a))
                + 4 * u32::from(u16::from_ne_bytes(b))
                + 6 * u32::from(u16::from_ne_bytes(c))
                + 4 * u32::from(u16::from_ne_bytes(e))
                + u32::from(u16::from_ne_bytes(f));
            *d = ((sum + 128) >> 8) as u8;
        }
    }
}

/// Upsample `src` by 2× via zero-insertion followed by 4×-scaled 5×5 Gaussian smoothing,
/// returning a newly allocated tightly packed [`Mat`] of size `(rows * 2, cols * 2)`.
///
/// Supports `U8` interleaved (`HWC`) matrices with `1`, `3`, or `4` channels and arbitrary
/// row stride padding. Prefer [`pyr_up_into`] in loops to reuse `dst` and `scratch`.
///
/// # Errors
///
/// Returns an error if `src` is empty or `2 * rows` / `2 * cols` overflows `i32`
/// ([`RustCvError::InvalidDimensions`]), not `U8` or not `TensorLayout::Hwc`
/// ([`RustCvError::UnsupportedFormat`]), has unsupported channels
/// ([`RustCvError::UnsupportedChannels`]), or has a truncated backing buffer.
pub fn pyr_up(src: &Mat) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    pyr_up_into(src, &mut dst, &mut scratch)?;
    Ok(dst)
}

/// Upsample `src` by 2× into `dst` via zero-insertion and 4×-scaled 5×5 Gaussian smoothing,
/// reusing `dst` and `scratch` with zero steady-state heap allocations.
///
/// Output dimensions follow the OpenCV `cv::pyrUp` convention:
/// `dst_rows = src.rows * 2`, `dst_cols = src.cols * 2`.
///
/// ## Algorithm
///
/// Applies polyphase decomposition to the zero-inserted 4×-scaled 5×5 binomial kernel
/// `4 * G_5x5 = (1/64) * ([1, 4, 6, 4, 1]^T * [1, 4, 6, 4, 1])`:
/// - Even output indices (`2k`) convolve source neighbors with `[1, 6, 1]` (sum = 8).
/// - Odd output indices (`2k + 1`) convolve source neighbors with `[4, 4]` (sum = 8).
///
/// Combining horizontal and vertical polyphase `u16` passes yields exact total weight `64`
/// normalized via `(sum + 32) >> 6`, eliminating all wasted zero-tap multiplications while
/// preserving constant images bit-exactly.
///
/// # Errors
///
/// Returns an error without mutating `dst` if `src` fails validation, doubled dimensions
/// overflow `i32`, or scratch/output sizing exceeds limits.
pub fn pyr_up_into(src: &Mat, dst: &mut Mat, scratch: &mut ScratchBuf) -> Result<()> {
    validate_u8_hwc_header(src, "pyr_up")?;

    let dst_rows = src.rows.checked_mul(2).ok_or_else(|| {
        RustCvError::InvalidDimensions(format!(
            "pyr_up: doubled height overflows i32 ({})",
            src.rows
        ))
    })?;
    let dst_cols = src.cols.checked_mul(2).ok_or_else(|| {
        RustCvError::InvalidDimensions(format!(
            "pyr_up: doubled width overflows i32 ({})",
            src.cols
        ))
    })?;
    let _ = src.try_row_bytes(src.rows - 1)?;

    let src_rows_u = src.rows as usize;
    let dst_cols_u = dst_cols as usize;
    let ch = usize::from(src.channels);
    let row_elems = dst_cols_u
        .checked_mul(ch)
        .ok_or_else(|| RustCvError::InvalidDimensions("pyr_up: row width overflow".to_string()))?;
    let scratch_bytes = checked_scratch_bytes(
        src_rows_u
            .checked_mul(row_elems)
            .and_then(|v| v.checked_mul(2)),
        "pyr_up",
    )?;

    let tmp_bytes = scratch.try_as_mut_slice(scratch_bytes)?;
    dst.ensure_size(dst_rows, dst_cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let (tmp_u16, _) = tmp_bytes.as_chunks_mut::<2>();

    // Pass 1: Horizontal polyphase upsampling (`[1, 6, 1]` at `2c`, `[4, 4]` at `2c + 1`).
    match ch {
        1 => pyr_up_horiz::<1>(src, tmp_u16, dst_cols_u)?,
        3 => pyr_up_horiz::<3>(src, tmp_u16, dst_cols_u)?,
        4 => pyr_up_horiz::<4>(src, tmp_u16, dst_cols_u)?,
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }

    // Pass 2: Vertical polyphase upsampling (`[1, 6, 1]` at `2r`, `[4, 4]` at `2r + 1`),
    // normalized by exact single-rounding `(sum + 32) >> 6`.
    pyr_up_vert(tmp_u16, &mut dst.data, src_rows_u, row_elems);
    Ok(())
}

/// Horizontal polyphase pass for [`pyr_up_into`] emitting `dst_cols = 2 * src_cols` `u16` sums.
fn pyr_up_horiz<const CH: usize>(src: &Mat, tmp: &mut [[u8; 2]], dst_cols: usize) -> Result<()> {
    let src_rows = src.rows as usize;
    let src_cols = src.cols as usize;
    let last_c = src_cols - 1;
    let row_elems = dst_cols * CH;

    for r in 0..src_rows {
        let src_row = src.try_row_bytes(r as i32)?;
        let (src_px, _) = src_row.as_chunks::<CH>();
        let tmp_row = &mut tmp[r * row_elems..(r + 1) * row_elems];
        let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();

        if src_cols == 1 {
            let p = src_px[0];
            for k in 0..CH {
                let v = (8 * u16::from(p[k])).to_ne_bytes();
                tmp_px[0][k] = v;
                tmp_px[1][k] = v;
            }
            continue;
        }

        // Left border (`c = 0`): clamped left neighbor `src_px[0]`.
        {
            let cur = src_px[0];
            let next = src_px[1];
            for k in 0..CH {
                let even = 7 * u16::from(cur[k]) + u16::from(next[k]);
                let odd = 4 * (u16::from(cur[k]) + u16::from(next[k]));
                tmp_px[0][k] = even.to_ne_bytes();
                tmp_px[1][k] = odd.to_ne_bytes();
            }
        }

        // Interior (`c in 1..last_c`): branchless 3-pixel window emitting even & odd output pair.
        for (idx, win) in src_px.windows(3).enumerate() {
            let c = idx + 1;
            let dst_even = &mut tmp_px[c * 2];
            for k in 0..CH {
                let even = u16::from(win[0][k]) + 6 * u16::from(win[1][k]) + u16::from(win[2][k]);
                dst_even[k] = even.to_ne_bytes();
            }
            let dst_odd = &mut tmp_px[c * 2 + 1];
            for k in 0..CH {
                let odd = 4 * (u16::from(win[1][k]) + u16::from(win[2][k]));
                dst_odd[k] = odd.to_ne_bytes();
            }
        }

        // Right border (`c = last_c`): clamped right neighbor `src_px[last_c]`.
        {
            let prev = src_px[last_c - 1];
            let cur = src_px[last_c];
            for k in 0..CH {
                let even = u16::from(prev[k]) + 7 * u16::from(cur[k]);
                let odd = 8 * u16::from(cur[k]);
                tmp_px[last_c * 2][k] = even.to_ne_bytes();
                tmp_px[last_c * 2 + 1][k] = odd.to_ne_bytes();
            }
        }
    }

    Ok(())
}

/// Vertical polyphase pass for [`pyr_up_into`] emitting `2 * src_rows` output rows.
fn pyr_up_vert(tmp: &[[u8; 2]], dst: &mut [u8], src_rows: usize, row_elems: usize) {
    let last_r = src_rows - 1;
    for sr in 0..src_rows {
        let r_prev = sr.saturating_sub(1);
        let r_next = (sr + 1).min(last_r);

        let s_prev = &tmp[r_prev * row_elems..(r_prev + 1) * row_elems];
        let s_cur = &tmp[sr * row_elems..(sr + 1) * row_elems];
        let s_next = &tmp[r_next * row_elems..(r_next + 1) * row_elems];

        let even_row_off = (sr * 2) * row_elems;
        let (dst_even, dst_odd) =
            dst[even_row_off..even_row_off + 2 * row_elems].split_at_mut(row_elems);

        // Even row `2 * sr`: `[1, 6, 1]` vertical phase -> `(sum + 32) >> 6`.
        for (((d, &a), &b), &c) in dst_even.iter_mut().zip(s_prev).zip(s_cur).zip(s_next) {
            let sum = u32::from(u16::from_ne_bytes(a))
                + 6 * u32::from(u16::from_ne_bytes(b))
                + u32::from(u16::from_ne_bytes(c));
            *d = ((sum + 32) >> 6) as u8;
        }

        // Odd row `2 * sr + 1`: `[4, 4]` vertical phase -> `(4*(b + c) + 32) >> 6 == (b + c + 8) >> 4`.
        for ((d, &b), &c) in dst_odd.iter_mut().zip(s_cur).zip(s_next) {
            let sum = u32::from(u16::from_ne_bytes(b)) + u32::from(u16::from_ne_bytes(c));
            *d = ((sum + 8) >> 4) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mat::{ColorRange, ColorSpace, TensorLayout};

    /// Naive direct 2D reference for `pyr_down`: 5x5 `[1, 4, 6, 4, 1]` outer product / 256
    /// sampled at `(2 * dr, 2 * dc)` with edge-replicate clamping.
    fn ref_pyr_down(src: &Mat) -> Mat {
        const W: [u32; 5] = [1, 4, 6, 4, 1];
        let dst_rows = (src.rows + 1) / 2;
        let dst_cols = (src.cols + 1) / 2;
        let ch = usize::from(src.channels);
        let mut out = Mat::try_new(dst_rows, dst_cols, src.channels).unwrap();
        let max_r = src.rows - 1;
        let max_c = src.cols - 1;

        for dr in 0..dst_rows {
            let sr_center = dr * 2;
            for dc in 0..dst_cols {
                let sc_center = dc * 2;
                let dst_off = (dc as usize) * ch;
                for k in 0..ch {
                    let mut sum = 0u32;
                    for (ky, &wy) in W.iter().enumerate() {
                        let sr = (sr_center + (ky as i32) - 2).clamp(0, max_r);
                        let srow = src.row_bytes(sr);
                        for (kx, &wx) in W.iter().enumerate() {
                            let sc = (sc_center + (kx as i32) - 2).clamp(0, max_c);
                            sum += wy * wx * u32::from(srow[(sc as usize) * ch + k]);
                        }
                    }
                    out.row_bytes_mut(dr)[dst_off + k] = ((sum + 128) >> 8) as u8;
                }
            }
        }
        out
    }

    /// Naive direct 2D reference for `pyr_up`: polyphase zero-insertion + 4 * G_5x5
    /// with edge-replicate clamping in source coordinates.
    fn ref_pyr_up(src: &Mat) -> Mat {
        const W: [u32; 5] = [1, 4, 6, 4, 1];
        let dst_rows = src.rows * 2;
        let dst_cols = src.cols * 2;
        let ch = usize::from(src.channels);
        let mut out = Mat::try_new(dst_rows, dst_cols, src.channels).unwrap();
        let max_r = src.rows - 1;
        let max_c = src.cols - 1;

        for dr in 0..dst_rows {
            for dc in 0..dst_cols {
                let dst_off = (dc as usize) * ch;
                for k in 0..ch {
                    let mut sum = 0u32;
                    for (ky, &wy) in W.iter().enumerate() {
                        let uy = dr + (ky as i32) - 2;
                        if uy.rem_euclid(2) != 0 {
                            continue;
                        }
                        let sr = uy.div_euclid(2).clamp(0, max_r);
                        let srow = src.row_bytes(sr);
                        for (kx, &wx) in W.iter().enumerate() {
                            let ux = dc + (kx as i32) - 2;
                            if ux.rem_euclid(2) != 0 {
                                continue;
                            }
                            let sc = ux.div_euclid(2).clamp(0, max_c);
                            sum += wy * wx * u32::from(srow[(sc as usize) * ch + k]);
                        }
                    }
                    // 4 * (1/256) = 1/64
                    out.row_bytes_mut(dr)[dst_off + k] = ((sum + 32) >> 6) as u8;
                }
            }
        }
        out
    }

    fn make_pattern(rows: i32, cols: i32, channels: u8, pad_bytes: usize) -> Mat {
        let ch = usize::from(channels);
        let row_w = (cols as usize) * ch;
        let step = row_w + pad_bytes;
        let mut data = vec![0xA5u8; (rows as usize) * step];
        for r in 0..rows {
            let start = (r as usize) * step;
            for c in 0..cols {
                for k in 0..ch {
                    let v = ((r * 37 + c * 19 + (k as i32) * 73 + (r ^ c) * 11) & 0xFF) as u8;
                    data[start + (c as usize) * ch + k] = v;
                }
            }
        }
        let mut m = Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap();
        m.color_space = ColorSpace::Bt709;
        m.color_range = ColorRange::Limited;
        m
    }

    #[test]
    fn pyr_down_matches_exact_2d_reference_across_dims_channels_and_strides() {
        for channels in [1u8, 3u8, 4u8] {
            for (rows, cols) in [
                (1, 1),
                (1, 5),
                (5, 1),
                (2, 2),
                (3, 3),
                (3, 4),
                (4, 4),
                (5, 7),
                (6, 8),
                (13, 17),
            ] {
                for pad in [0usize, 13usize] {
                    let src = make_pattern(rows, cols, channels, pad);
                    let got = pyr_down(&src).unwrap();
                    let expected = ref_pyr_down(&src);

                    assert_eq!((got.rows, got.cols), ((rows + 1) / 2, (cols + 1) / 2));
                    assert_eq!(got.channels, channels);
                    assert_eq!(got.elem_type, ElementType::U8);
                    assert_eq!(got.layout, TensorLayout::Hwc);
                    assert_eq!(got.color_space, ColorSpace::Bt709);
                    assert_eq!(got.color_range, ColorRange::Limited);
                    assert!(got.is_continuous());
                    assert_eq!(
                        got.data, expected.data,
                        "pyr_down mismatch for {rows}x{cols} {channels}ch pad={pad}"
                    );
                }
            }
        }
    }

    #[test]
    fn pyr_up_matches_exact_2d_reference_across_dims_channels_and_strides() {
        for channels in [1u8, 3u8, 4u8] {
            for (rows, cols) in [(1, 1), (1, 4), (4, 1), (2, 2), (2, 3), (5, 7), (11, 9)] {
                for pad in [0usize, 11usize] {
                    let src = make_pattern(rows, cols, channels, pad);
                    let got = pyr_up(&src).unwrap();
                    let expected = ref_pyr_up(&src);

                    assert_eq!((got.rows, got.cols), (rows * 2, cols * 2));
                    assert_eq!(got.channels, channels);
                    assert_eq!(got.elem_type, ElementType::U8);
                    assert_eq!(got.layout, TensorLayout::Hwc);
                    assert_eq!(got.color_space, ColorSpace::Bt709);
                    assert_eq!(got.color_range, ColorRange::Limited);
                    assert!(got.is_continuous());
                    assert_eq!(
                        got.data, expected.data,
                        "pyr_up mismatch for {rows}x{cols} {channels}ch pad={pad}"
                    );
                }
            }
        }
    }

    #[test]
    fn pyr_down_and_pyr_up_preserve_constant_images_exactly() {
        for val in [0u8, 1u8, 127u8, 255u8] {
            for channels in [1u8, 3u8, 4u8] {
                for (rows, cols) in [(1, 1), (3, 5), (8, 8)] {
                    let mut src = Mat::try_new(rows, cols, channels).unwrap();
                    src.data.fill(val);

                    let down = pyr_down(&src).unwrap();
                    assert!(
                        down.data.iter().all(|&b| b == val),
                        "pyr_down constant {val} failed on {rows}x{cols} {channels}ch"
                    );

                    let up = pyr_up(&src).unwrap();
                    assert!(
                        up.data.iter().all(|&b| b == val),
                        "pyr_up constant {val} failed on {rows}x{cols} {channels}ch"
                    );
                }
            }
        }
    }

    #[test]
    fn pyr_into_reuses_buffers_and_preserves_dst_on_validation_errors() {
        let src = make_pattern(16, 20, 3, 7);
        let mut dst = Mat::try_new(32, 40, 3).unwrap();
        let mut scratch = ScratchBuf::with_capacity(64 * 64 * 6);
        let dst_ptr = dst.data.as_ptr();
        let dst_cap = dst.data.capacity();
        let scratch_cap = scratch.capacity();

        pyr_down_into(&src, &mut dst, &mut scratch).unwrap();
        assert_eq!((dst.rows, dst.cols), (8, 10));
        assert_eq!(dst.data.as_ptr(), dst_ptr);
        assert_eq!(dst.data.capacity(), dst_cap);
        assert_eq!(scratch.capacity(), scratch_cap);

        pyr_up_into(&src, &mut dst, &mut scratch).unwrap();
        assert_eq!((dst.rows, dst.cols), (32, 40));
        assert_eq!(dst.data.as_ptr(), dst_ptr);
        assert_eq!(dst.data.capacity(), dst_cap);
        assert_eq!(scratch.capacity(), scratch_cap);

        let snapshot = dst.clone();

        // Empty Mat
        assert!(matches!(
            pyr_down_into(&Mat::empty(), &mut dst, &mut scratch),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            pyr_up_into(&Mat::empty(), &mut dst, &mut scratch),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert_eq!(dst.data, snapshot.data);

        // Non-U8 Mat
        let f32_mat = Mat::try_new_with_type(4, 4, 1, ElementType::F32).unwrap();
        assert!(matches!(
            pyr_down_into(&f32_mat, &mut dst, &mut scratch),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            pyr_up_into(&f32_mat, &mut dst, &mut scratch),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        // CHW Mat
        let chw = Mat::try_new_chw(4, 4, 3, ElementType::U8).unwrap();
        assert!(matches!(
            pyr_down_into(&chw, &mut dst, &mut scratch),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            pyr_up_into(&chw, &mut dst, &mut scratch),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        // Unsupported channel count (2)
        let mut ch2 = Mat::try_new(4, 4, 1).unwrap();
        ch2.channels = 2;
        assert!(matches!(
            pyr_down_into(&ch2, &mut dst, &mut scratch),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));
        assert!(matches!(
            pyr_up_into(&ch2, &mut dst, &mut scratch),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));

        // Dirty non-zero ScratchBuf and previously CHW dst are cleanly overwritten / reset to HWC
        scratch.try_as_mut_slice(1024).unwrap().fill(0xFE);
        let mut chw_dst = Mat::try_new_chw(8, 8, 3, ElementType::U8).unwrap();
        pyr_down_into(&src, &mut chw_dst, &mut scratch).unwrap();
        assert_eq!(chw_dst.layout, TensorLayout::Hwc);
        assert_eq!(chw_dst.data, ref_pyr_down(&src).data);

        scratch.try_as_mut_slice(1024).unwrap().fill(0xFD);
        let mut chw_dst_up = Mat::try_new_chw(8, 8, 3, ElementType::U8).unwrap();
        pyr_up_into(&src, &mut chw_dst_up, &mut scratch).unwrap();
        assert_eq!(chw_dst_up.layout, TensorLayout::Hwc);
        assert_eq!(chw_dst_up.data, ref_pyr_up(&src).data);

        // Aliased / undersized row stride (`step < row_byte_width`)
        for bad_step in [0usize, 3usize] {
            let mut bad_stride = Mat::try_new(4, 4, 1).unwrap();
            bad_stride.step = bad_step;
            assert!(matches!(
                pyr_down_into(&bad_stride, &mut dst, &mut scratch),
                Err(RustCvError::InvalidDimensions(_))
            ));
            assert!(matches!(
                pyr_up_into(&bad_stride, &mut dst, &mut scratch),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        // Truncated backing buffer
        let mut truncated = Mat::try_new(4, 4, 3).unwrap();
        truncated.data.truncate(20);
        assert!(matches!(
            pyr_down_into(&truncated, &mut dst, &mut scratch),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            pyr_up_into(&truncated, &mut dst, &mut scratch),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Overflow in pyr_up doubled height and doubled width
        let mut huge_h = Mat::empty();
        huge_h.data = vec![0u8];
        huge_h.rows = (i32::MAX / 2) + 1;
        huge_h.cols = 1;
        huge_h.channels = 1;
        huge_h.step = 1;
        huge_h.elem_type = ElementType::U8;
        match pyr_up_into(&huge_h, &mut dst, &mut scratch) {
            Err(RustCvError::InvalidDimensions(msg)) => assert!(msg.contains("overflows i32")),
            other => panic!("expected InvalidDimensions height overflow error, got {other:?}"),
        }

        let mut huge_w = Mat::empty();
        huge_w.data = vec![0u8];
        huge_w.rows = 1;
        huge_w.cols = (i32::MAX / 2) + 1;
        huge_w.channels = 1;
        huge_w.step = ((i32::MAX / 2) + 1) as usize;
        huge_w.elem_type = ElementType::U8;
        match pyr_up_into(&huge_w, &mut dst, &mut scratch) {
            Err(RustCvError::InvalidDimensions(msg)) => assert!(msg.contains("overflows i32")),
            other => panic!("expected InvalidDimensions width overflow error, got {other:?}"),
        }

        // Verify strong exception safety: `dst` remained completely intact across all errors.
        assert_eq!((dst.rows, dst.cols, dst.channels), (32, 40, 3));
        assert_eq!(dst.data, snapshot.data);
    }
}
