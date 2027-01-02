//! Gaussian image pyramid downsampling and upsampling ([`pyr_down`], [`pyr_down_into`],
//! [`pyr_up`], [`pyr_up_into`]).
//!
//! Both operators use the standard OpenCV 5×5 separable binomial Gaussian kernel
//! `w = [1, 4, 6, 4, 1]` with edge-replicate border clamping and single-rounding 16-bit (`u16`)
//! SIMD intermediate accumulation:
//! - For typical image widths (`dst_cols * channels <= 4096`, covering 720p/1080p BGR), horizontal
//!   and vertical passes are fused inside a single parallel row-stripe sweep using a stack-resident
//!   L1 ring buffer (5 rows for `pyr_down`, 3 rows for `pyr_up`), eliminating the full-frame DRAM
//!   intermediate round-trip.
//! - Ultra-wide images (`dst_cols * channels > 4096`) fall back seamlessly to `&mut ScratchBuf`
//!   using the same 16-bit SIMD and parallel stripe kernels with zero steady-state allocations.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::core::parallel::{
    for_each_uniform_row_stripe_mut, for_each_worker_dynamic_row_tiles_mut,
};
use crate::error::{Result, RustCvError};

/// Maximum output elements per row (`dst_cols * channels`) eligible for the stack-resident L1
/// `u16` ring buffer (covers up to 1080p BGR `pyr_down` at 2880 elems and 720p BGR `pyr_up` at
/// 3840 elems). Wider rows fall back to `&mut ScratchBuf`.
const PYR_RING_MAX_ELEMS: usize = 4096;

/// Output row-tile height claimed dynamically by persistent workers in `pyr_down`
/// (`16` output rows = `32` source rows per tile).
const PYR_DOWN_TILE_ROWS: usize = 16;

/// Source row-tile height claimed dynamically by persistent workers in `pyr_up`
/// (`24` source rows = `48` output rows per tile).
const PYR_UP_TILE_ROWS: usize = 24;

#[inline]
fn pyr_down_horiz_dispatch(src_row: &[u8], dst_u16: &mut [u16], ch: usize) {
    match ch {
        1 => crate::simd::pyr_down_horiz_row_ch1(src_row, dst_u16),
        3 => crate::simd::pyr_down_horiz_row_ch3(src_row, dst_u16),
        4 => crate::simd::pyr_down_horiz_row_ch4(src_row, dst_u16),
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }
}

#[inline]
fn pyr_up_horiz_dispatch(src_row: &[u8], dst_u16: &mut [u16], ch: usize) {
    match ch {
        1 => crate::simd::pyr_up_horiz_row_ch1(src_row, dst_u16),
        3 => crate::simd::pyr_up_horiz_row_ch3(src_row, dst_u16),
        4 => crate::simd::pyr_up_horiz_row_ch4(src_row, dst_u16),
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }
}

/// Fused `pyr_down` worker loop using a worker-persistent 5-row `u16` sliding-window ring buffer
/// of tightly sized capacity `RING_CAP` and dynamic atomic row-tile claiming (reusing warm ring
/// slots across contiguous claims with zero redundant halo horizontal filtering).
#[allow(clippy::too_many_arguments)]
fn pyr_down_fused_with_cap<const RING_CAP: usize>(
    src: &Mat,
    dst: &mut [u8],
    src_rows_u: usize,
    src_cols_u: usize,
    dst_rows_u: usize,
    dst_cols_u: usize,
    row_elems: usize,
    ch: usize,
) {
    let last_r = src_rows_u - 1;
    let work_pixels = src_rows_u.saturating_mul(src_cols_u);
    for_each_worker_dynamic_row_tiles_mut(
        dst,
        dst_rows_u,
        dst_cols_u,
        work_pixels,
        row_elems,
        PYR_DOWN_TILE_ROWS,
        |mut claimer| {
            let mut ring = [[0u16; RING_CAP]; 5];
            let mut idx = [0usize, 1, 2, 3, 4];
            let mut last_loaded = usize::MAX;
            let mut prev_end_dr: Option<usize> = None;

            while let Some((dr_start, chunk)) = claimer.next_tile() {
                let tile_rows_done = chunk.len() / row_elems;
                if tile_rows_done == 0 {
                    continue;
                }
                let contiguous = prev_end_dr == Some(dr_start);
                let mut rows_iter = chunk.chunks_exact_mut(row_elems);

                let step_offset = if contiguous {
                    // For `sr' = 2 * dr_start`, slots `idx[2..5]` already hold
                    // `[sr' - 2, sr' - 1, sr']` clamped to `[0, last_r]`.
                    0usize
                } else {
                    let first_dst = rows_iter.next().expect("tile_rows_done > 0");
                    let sr0 = dr_start * 2;
                    let init_sr = [
                        sr0.saturating_sub(2),
                        sr0.saturating_sub(1),
                        sr0,
                        (sr0 + 1).min(last_r),
                        (sr0 + 2).min(last_r),
                    ];
                    last_loaded = usize::MAX;
                    for (slot, &r) in init_sr.iter().enumerate() {
                        if r == last_loaded && slot > 0 {
                            let prev_slot = slot - 1;
                            let (left, right) = ring.split_at_mut(slot);
                            right[0][..row_elems].copy_from_slice(&left[prev_slot][..row_elems]);
                        } else {
                            pyr_down_horiz_dispatch(
                                src.row_bytes(r as i32),
                                &mut ring[slot][..row_elems],
                                ch,
                            );
                            last_loaded = r;
                        }
                    }

                    idx = [0usize, 1, 2, 3, 4];
                    crate::simd::pyr_down_vert_u16_row(
                        &ring[idx[0]][..row_elems],
                        &ring[idx[1]][..row_elems],
                        &ring[idx[2]][..row_elems],
                        &ring[idx[3]][..row_elems],
                        &ring[idx[4]][..row_elems],
                        first_dst,
                    );
                    1usize
                };

                // Each output row advances `sr` by 2: reuse slots `2, 3, 4` and compute
                // strictly 2 new horizontal rows into the rotated slots `0, 1`.
                for (step, dst_row) in rows_iter.enumerate() {
                    let sr = (dr_start + step + step_offset) * 2;
                    let r3 = (sr + 1).min(last_r);
                    let r4 = (sr + 2).min(last_r);
                    let s_new3 = idx[0];
                    let s_new4 = idx[1];
                    let s_prev4 = idx[4];

                    if r3 == last_loaded {
                        let (lo, hi) = if s_new3 < s_prev4 {
                            let (a, b) = ring.split_at_mut(s_prev4);
                            (&mut a[s_new3][..row_elems], &b[0][..row_elems])
                        } else {
                            let (a, b) = ring.split_at_mut(s_new3);
                            (&mut b[0][..row_elems], &a[s_prev4][..row_elems])
                        };
                        lo.copy_from_slice(hi);
                    } else {
                        pyr_down_horiz_dispatch(
                            src.row_bytes(r3 as i32),
                            &mut ring[s_new3][..row_elems],
                            ch,
                        );
                        last_loaded = r3;
                    }

                    if r4 == last_loaded {
                        let (lo, hi) = if s_new4 < s_new3 {
                            let (a, b) = ring.split_at_mut(s_new3);
                            (&mut a[s_new4][..row_elems], &b[0][..row_elems])
                        } else {
                            let (a, b) = ring.split_at_mut(s_new4);
                            (&mut b[0][..row_elems], &a[s_new3][..row_elems])
                        };
                        lo.copy_from_slice(hi);
                    } else {
                        pyr_down_horiz_dispatch(
                            src.row_bytes(r4 as i32),
                            &mut ring[s_new4][..row_elems],
                            ch,
                        );
                        last_loaded = r4;
                    }

                    idx = [idx[2], idx[3], idx[4], s_new3, s_new4];
                    crate::simd::pyr_down_vert_u16_row(
                        &ring[idx[0]][..row_elems],
                        &ring[idx[1]][..row_elems],
                        &ring[idx[2]][..row_elems],
                        &ring[idx[3]][..row_elems],
                        &ring[idx[4]][..row_elems],
                        dst_row,
                    );
                }

                prev_end_dr = Some(dr_start + tile_rows_done);
            }
        },
    );
}

/// Fused `pyr_up` worker loop using a worker-persistent 3-row `u16` sliding-window ring buffer
/// of tightly sized capacity `RING_CAP` and dynamic atomic row-tile claiming.
#[allow(clippy::too_many_arguments)]
fn pyr_up_fused_with_cap<const RING_CAP: usize>(
    src: &Mat,
    dst: &mut [u8],
    src_rows_u: usize,
    dst_cols_u: usize,
    row_elems: usize,
    pair_row_bytes: usize,
    ch: usize,
) {
    let last_r = src_rows_u - 1;
    let work_pixels = src_rows_u.saturating_mul(dst_cols_u);
    for_each_worker_dynamic_row_tiles_mut(
        dst,
        src_rows_u,
        dst_cols_u,
        work_pixels,
        pair_row_bytes,
        PYR_UP_TILE_ROWS,
        |mut claimer| {
            let mut ring = [[0u16; RING_CAP]; 3];
            let mut idx = [0usize, 1, 2];
            let mut last_loaded = usize::MAX;
            let mut prev_end_sr: Option<usize> = None;

            while let Some((sr_start, chunk)) = claimer.next_tile() {
                let tile_pairs_done = chunk.len() / pair_row_bytes;
                if tile_pairs_done == 0 {
                    continue;
                }
                let contiguous = prev_end_sr == Some(sr_start);
                let mut pairs_iter = chunk.chunks_exact_mut(pair_row_bytes);

                let step_offset = if contiguous {
                    // `ring[idx[1..3]]` already holds horizontally upsampled `[sr_start - 1, sr_start]`.
                    0usize
                } else {
                    let first_pair = pairs_iter.next().expect("tile_pairs_done > 0");
                    let init_sr = [
                        sr_start.saturating_sub(1),
                        sr_start,
                        (sr_start + 1).min(last_r),
                    ];
                    last_loaded = usize::MAX;
                    for (slot, &r) in init_sr.iter().enumerate() {
                        if r == last_loaded && slot > 0 {
                            let prev_slot = slot - 1;
                            let (left, right) = ring.split_at_mut(slot);
                            right[0][..row_elems].copy_from_slice(&left[prev_slot][..row_elems]);
                        } else {
                            pyr_up_horiz_dispatch(
                                src.row_bytes(r as i32),
                                &mut ring[slot][..row_elems],
                                ch,
                            );
                            last_loaded = r;
                        }
                    }

                    idx = [0usize, 1, 2];
                    let (dst_even, dst_odd) = first_pair.split_at_mut(row_elems);
                    crate::simd::pyr_up_vert_even_u16_row(
                        &ring[idx[0]][..row_elems],
                        &ring[idx[1]][..row_elems],
                        &ring[idx[2]][..row_elems],
                        dst_even,
                    );
                    crate::simd::pyr_up_vert_odd_u16_row(
                        &ring[idx[1]][..row_elems],
                        &ring[idx[2]][..row_elems],
                        dst_odd,
                    );
                    1usize
                };

                for (step, dst_pair) in pairs_iter.enumerate() {
                    let sr = sr_start + step + step_offset;
                    let r_next = (sr + 1).min(last_r);
                    let s_new = idx[0];
                    let s_prev = idx[2];

                    if r_next == last_loaded {
                        let (lo, hi) = if s_new < s_prev {
                            let (a, b) = ring.split_at_mut(s_prev);
                            (&mut a[s_new][..row_elems], &b[0][..row_elems])
                        } else {
                            let (a, b) = ring.split_at_mut(s_new);
                            (&mut b[0][..row_elems], &a[s_prev][..row_elems])
                        };
                        lo.copy_from_slice(hi);
                    } else {
                        pyr_up_horiz_dispatch(
                            src.row_bytes(r_next as i32),
                            &mut ring[s_new][..row_elems],
                            ch,
                        );
                        last_loaded = r_next;
                    }

                    idx = [idx[1], idx[2], s_new];
                    let (dst_even, dst_odd) = dst_pair.split_at_mut(row_elems);
                    crate::simd::pyr_up_vert_even_u16_row(
                        &ring[idx[0]][..row_elems],
                        &ring[idx[1]][..row_elems],
                        &ring[idx[2]][..row_elems],
                        dst_even,
                    );
                    crate::simd::pyr_up_vert_odd_u16_row(
                        &ring[idx[1]][..row_elems],
                        &ring[idx[2]][..row_elems],
                        dst_odd,
                    );
                }

                prev_end_sr = Some(sr_start + tile_pairs_done);
            }
        },
    );
}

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
    let src_cols_u = src.cols as usize;
    let dst_rows_u = dst_rows as usize;
    let dst_cols_u = dst_cols as usize;
    let ch = usize::from(src.channels);
    let row_elems = dst_cols_u.checked_mul(ch).ok_or_else(|| {
        RustCvError::InvalidDimensions("pyr_down: row width overflow".to_string())
    })?;

    // Fast path: fused single-pass L1 ring-buffer stripe execution with tiered stack sizes
    // (avoiding 40 KiB stack zero-fill on 480p/720p frames) and source-pixel parallel gating.
    if row_elems <= PYR_RING_MAX_ELEMS {
        dst.ensure_size(dst_rows, dst_cols, src.channels, ElementType::U8)?;
        dst.color_space = src.color_space;
        dst.color_range = src.color_range;

        if row_elems <= 512 {
            pyr_down_fused_with_cap::<512>(
                src,
                &mut dst.data,
                src_rows_u,
                src_cols_u,
                dst_rows_u,
                dst_cols_u,
                row_elems,
                ch,
            );
        } else if row_elems <= 1024 {
            pyr_down_fused_with_cap::<1024>(
                src,
                &mut dst.data,
                src_rows_u,
                src_cols_u,
                dst_rows_u,
                dst_cols_u,
                row_elems,
                ch,
            );
        } else if row_elems <= 1920 {
            pyr_down_fused_with_cap::<1920>(
                src,
                &mut dst.data,
                src_rows_u,
                src_cols_u,
                dst_rows_u,
                dst_cols_u,
                row_elems,
                ch,
            );
        } else if row_elems <= 2048 {
            pyr_down_fused_with_cap::<2048>(
                src,
                &mut dst.data,
                src_rows_u,
                src_cols_u,
                dst_rows_u,
                dst_cols_u,
                row_elems,
                ch,
            );
        } else {
            pyr_down_fused_with_cap::<PYR_RING_MAX_ELEMS>(
                src,
                &mut dst.data,
                src_rows_u,
                src_cols_u,
                dst_rows_u,
                dst_cols_u,
                row_elems,
                ch,
            );
        }
        return Ok(());
    }

    // Ultra-wide fallback (`row_elems > PYR_RING_MAX_ELEMS`): reuse `&mut ScratchBuf` with
    // guaranteed 2-byte alignment, SIMD horizontal & vertical passes, and parallel stripes.
    let total_u16 = src_rows_u.checked_mul(row_elems).ok_or_else(|| {
        RustCvError::InvalidDimensions("pyr_down: scratch element count overflow".to_string())
    })?;
    let scratch_bytes = checked_scratch_bytes(
        total_u16.checked_mul(2).and_then(|v| v.checked_add(1)),
        "pyr_down",
    )?;

    let tmp_bytes = scratch.try_as_mut_slice(scratch_bytes)?;
    dst.ensure_size(dst_rows, dst_cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let align_off = tmp_bytes
        .as_ptr()
        .align_offset(core::mem::align_of::<u16>());
    let aligned_bytes = &mut tmp_bytes[align_off..align_off + total_u16 * 2];
    let tmp_row_bytes = row_elems * 2;

    // Pass 1: Parallel SIMD horizontal `[1, 4, 6, 4, 1]` into 2-byte-aligned `ScratchBuf`.
    for_each_uniform_row_stripe_mut(
        aligned_bytes,
        src_rows_u,
        dst_cols_u,
        tmp_row_bytes,
        |r_start, chunk| {
            for (local_r, row_bytes) in chunk.chunks_exact_mut(tmp_row_bytes).enumerate() {
                // SAFETY: `aligned_bytes` is 2-byte aligned and `tmp_row_bytes = row_elems * 2`
                // is even, so `row_bytes` is 2-byte aligned with exact length `row_elems * 2`,
                // initialized `u8` backing, and exclusive mutable borrow.
                let row_u16 = unsafe {
                    core::slice::from_raw_parts_mut(row_bytes.as_mut_ptr().cast::<u16>(), row_elems)
                };
                pyr_down_horiz_dispatch(src.row_bytes((r_start + local_r) as i32), row_u16, ch);
            }
        },
    );

    // SAFETY: `aligned_bytes` is 2-byte aligned with length `total_u16 * 2`, fully initialized
    // by Pass 1 above, and borrowed immutably during Pass 2.
    let tmp_u16 =
        unsafe { core::slice::from_raw_parts(aligned_bytes.as_ptr().cast::<u16>(), total_u16) };

    // Pass 2: Parallel SIMD vertical `[1, 4, 6, 4, 1]` reduction (`(sum + 128) >> 8`).
    let last_r = src_rows_u - 1;
    for_each_uniform_row_stripe_mut(
        &mut dst.data,
        dst_rows_u,
        dst_cols_u,
        row_elems,
        |dr_start, chunk| {
            for (local_dr, dst_row) in chunk.chunks_exact_mut(row_elems).enumerate() {
                let sr = (dr_start + local_dr) * 2;
                let r0 = sr.saturating_sub(2) * row_elems;
                let r1 = sr.saturating_sub(1) * row_elems;
                let r2 = sr * row_elems;
                let r3 = (sr + 1).min(last_r) * row_elems;
                let r4 = (sr + 2).min(last_r) * row_elems;
                crate::simd::pyr_down_vert_u16_row(
                    &tmp_u16[r0..r0 + row_elems],
                    &tmp_u16[r1..r1 + row_elems],
                    &tmp_u16[r2..r2 + row_elems],
                    &tmp_u16[r3..r3 + row_elems],
                    &tmp_u16[r4..r4 + row_elems],
                    dst_row,
                );
            }
        },
    );
    Ok(())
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
    let pair_row_bytes = row_elems.checked_mul(2).ok_or_else(|| {
        RustCvError::InvalidDimensions("pyr_up: paired row stride overflow".to_string())
    })?;

    // Fast path: fused single-pass L1 3-row ring-buffer stripe execution with tiered stack sizes.
    if row_elems <= PYR_RING_MAX_ELEMS {
        dst.ensure_size(dst_rows, dst_cols, src.channels, ElementType::U8)?;
        dst.color_space = src.color_space;
        dst.color_range = src.color_range;

        if row_elems <= 512 {
            pyr_up_fused_with_cap::<512>(
                src,
                &mut dst.data,
                src_rows_u,
                dst_cols_u,
                row_elems,
                pair_row_bytes,
                ch,
            );
        } else if row_elems <= 1024 {
            pyr_up_fused_with_cap::<1024>(
                src,
                &mut dst.data,
                src_rows_u,
                dst_cols_u,
                row_elems,
                pair_row_bytes,
                ch,
            );
        } else if row_elems <= 2048 {
            pyr_up_fused_with_cap::<2048>(
                src,
                &mut dst.data,
                src_rows_u,
                dst_cols_u,
                row_elems,
                pair_row_bytes,
                ch,
            );
        } else if row_elems <= 3840 {
            pyr_up_fused_with_cap::<3840>(
                src,
                &mut dst.data,
                src_rows_u,
                dst_cols_u,
                row_elems,
                pair_row_bytes,
                ch,
            );
        } else {
            pyr_up_fused_with_cap::<PYR_RING_MAX_ELEMS>(
                src,
                &mut dst.data,
                src_rows_u,
                dst_cols_u,
                row_elems,
                pair_row_bytes,
                ch,
            );
        }
        return Ok(());
    }

    // Ultra-wide fallback (`row_elems > PYR_RING_MAX_ELEMS`): reuse `&mut ScratchBuf` with
    // guaranteed 2-byte alignment, SIMD horizontal & vertical passes, and parallel stripes.
    let total_u16 = src_rows_u.checked_mul(row_elems).ok_or_else(|| {
        RustCvError::InvalidDimensions("pyr_up: scratch element count overflow".to_string())
    })?;
    let scratch_bytes = checked_scratch_bytes(
        total_u16.checked_mul(2).and_then(|v| v.checked_add(1)),
        "pyr_up",
    )?;

    let tmp_bytes = scratch.try_as_mut_slice(scratch_bytes)?;
    dst.ensure_size(dst_rows, dst_cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let align_off = tmp_bytes
        .as_ptr()
        .align_offset(core::mem::align_of::<u16>());
    let aligned_bytes = &mut tmp_bytes[align_off..align_off + total_u16 * 2];
    let tmp_row_bytes = row_elems * 2;

    // Pass 1: Parallel SIMD horizontal polyphase upsample into 2-byte-aligned `ScratchBuf`.
    for_each_uniform_row_stripe_mut(
        aligned_bytes,
        src_rows_u,
        dst_cols_u,
        tmp_row_bytes,
        |r_start, chunk| {
            for (local_r, row_bytes) in chunk.chunks_exact_mut(tmp_row_bytes).enumerate() {
                // SAFETY: `aligned_bytes` is 2-byte aligned and `tmp_row_bytes = row_elems * 2`
                // is even, giving an aligned, initialized, exclusively borrowed `&mut [u16]`.
                let row_u16 = unsafe {
                    core::slice::from_raw_parts_mut(row_bytes.as_mut_ptr().cast::<u16>(), row_elems)
                };
                pyr_up_horiz_dispatch(src.row_bytes((r_start + local_r) as i32), row_u16, ch);
            }
        },
    );

    // SAFETY: `aligned_bytes` is 2-byte aligned with length `total_u16 * 2`, fully initialized
    // by Pass 1 above, and borrowed immutably during Pass 2.
    let tmp_u16 =
        unsafe { core::slice::from_raw_parts(aligned_bytes.as_ptr().cast::<u16>(), total_u16) };

    // Pass 2: Parallel SIMD vertical polyphase upsample (`[1, 6, 1]` even / `[4, 4]` odd).
    let last_r = src_rows_u - 1;
    for_each_uniform_row_stripe_mut(
        &mut dst.data,
        src_rows_u,
        dst_cols_u,
        pair_row_bytes,
        |sr_start, chunk| {
            for (local_sr, dst_pair) in chunk.chunks_exact_mut(pair_row_bytes).enumerate() {
                let sr = sr_start + local_sr;
                let r_prev = sr.saturating_sub(1) * row_elems;
                let r_cur = sr * row_elems;
                let r_next = (sr + 1).min(last_r) * row_elems;
                let (dst_even, dst_odd) = dst_pair.split_at_mut(row_elems);

                crate::simd::pyr_up_vert_even_u16_row(
                    &tmp_u16[r_prev..r_prev + row_elems],
                    &tmp_u16[r_cur..r_cur + row_elems],
                    &tmp_u16[r_next..r_next + row_elems],
                    dst_even,
                );
                crate::simd::pyr_up_vert_odd_u16_row(
                    &tmp_u16[r_cur..r_cur + row_elems],
                    &tmp_u16[r_next..r_next + row_elems],
                    dst_odd,
                );
            }
        },
    );
    Ok(())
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

    #[test]
    fn pyr_down_and_pyr_up_tiered_ring_boundaries_exact() {
        const W: [u32; 5] = [1, 4, 6, 4, 1];
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();

        // Exercise every ring-buffer tier boundary (512, 1024, 2048, 4096) + ScratchBuf fallback.
        for &dst_cols in &[511i32, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097] {
            let src_cols = dst_cols * 2;
            let src = make_pattern(7, src_cols, 1, 5);
            pyr_down_into(&src, &mut dst, &mut scratch).unwrap();
            assert_eq!((dst.rows, dst.cols), (4, dst_cols));
            // Spot-check borders and interior columns against exact 2D reference.
            for dr in 0..dst.rows {
                for dc in [0, 1, dst_cols / 2, dst_cols - 2, dst_cols - 1] {
                    let mut sum = 0u32;
                    for (ky, &wy) in W.iter().enumerate() {
                        let sr = (dr * 2 + ky as i32 - 2).clamp(0, src.rows - 1);
                        let srow = src.row_bytes(sr);
                        for (kx, &wx) in W.iter().enumerate() {
                            let sc = (dc * 2 + kx as i32 - 2).clamp(0, src.cols - 1) as usize;
                            sum += wy * wx * u32::from(srow[sc]);
                        }
                    }
                    assert_eq!(
                        dst.row_bytes(dr)[dc as usize],
                        ((sum + 128) >> 8) as u8,
                        "pyr_down tier boundary mismatch dst_cols={dst_cols} at ({dr},{dc})"
                    );
                }
            }
        }

        // Exercise pyr_up across tier boundaries (row_elems = 512, 1024, 2048, 4096, 4098).
        for &src_cols in &[256i32, 257, 512, 513, 1024, 1025, 2048, 2049] {
            let src = make_pattern(5, src_cols, 1, 3);
            pyr_up_into(&src, &mut dst, &mut scratch).unwrap();
            assert_eq!((dst.rows, dst.cols), (10, src_cols * 2));
            for dr in [0, 1, 4, 5, 9] {
                for dc in [0, 1, src_cols, src_cols * 2 - 2, src_cols * 2 - 1] {
                    let mut sum = 0u32;
                    for (ky, &wy) in W.iter().enumerate() {
                        let uy = dr + ky as i32 - 2;
                        if uy.rem_euclid(2) != 0 {
                            continue;
                        }
                        let sr = uy.div_euclid(2).clamp(0, src.rows - 1);
                        let srow = src.row_bytes(sr);
                        for (kx, &wx) in W.iter().enumerate() {
                            let ux = dc + kx as i32 - 2;
                            if ux.rem_euclid(2) != 0 {
                                continue;
                            }
                            let sc = ux.div_euclid(2).clamp(0, src.cols - 1) as usize;
                            sum += wy * wx * u32::from(srow[sc]);
                        }
                    }
                    assert_eq!(
                        dst.row_bytes(dr)[dc as usize],
                        ((sum + 32) >> 6) as u8,
                        "pyr_up tier boundary mismatch src_cols={src_cols} at ({dr},{dc})"
                    );
                }
            }
        }
    }
}
