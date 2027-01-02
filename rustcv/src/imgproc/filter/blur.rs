//! Separable Gaussian blur, O(1) sliding-window box blur, and Laplacian sharpening operators.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::core::parallel::{
    for_each_uniform_row_stripe_mut, for_each_worker_dynamic_row_tiles_with_u8_scratch_mut,
};
use crate::error::{Result, RustCvError};

use super::{checked_scratch_bytes, validate_u8_multi_channel, BlurKernel};

/// Maximum active row width in bytes (`cols * channels`) eligible for the single-pass fused L1
/// persistent worker ring-buffer Gaussian blur (3 rows = 24 KiB for `Size3`, 6 rows = 48 KiB
/// for 2-row fused `Size5`, covering up to 1080p RGBA and 2560p BGR without DRAM round-trips).
/// Wider rows fall back to `&mut ScratchBuf`.
const GAUSS_RING_MAX_ROW_BYTES: usize = 8192;

/// Row-tile height claimed dynamically by persistent workers in fused Gaussian blur so P-cores
/// pull more tiles than E-cores while keeping each worker's L1 ring buffer allocated once.
const GAUSS_TILE_ROWS: usize = 16;

/// Copies one `row_bytes` slot within a flat ring buffer without `unsafe`.
#[inline]
fn copy_ring_slot_u8(ring: &mut [u8], row_bytes: usize, dst_slot: usize, src_slot: usize) {
    if dst_slot == src_slot {
        return;
    }
    let dst_off = dst_slot * row_bytes;
    let src_off = src_slot * row_bytes;
    if dst_off < src_off {
        let (left, right) = ring.split_at_mut(src_off);
        left[dst_off..dst_off + row_bytes].copy_from_slice(&right[..row_bytes]);
    } else {
        let (left, right) = ring.split_at_mut(dst_off);
        right[..row_bytes].copy_from_slice(&left[src_off..src_off + row_bytes]);
    }
}

// ============================================================================
// Gaussian Blur (Separable 3x3 & 5x5 Binomial — Fused L1 Ring-Buffer Stripes)
// ============================================================================

/// Apply a separable 3×3 or 5×5 Gaussian blur to `src` (`U8`, 1/3/4 channels).
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or has an unsupported channel count.
pub fn gaussian_blur(src: &Mat, kernel: BlurKernel) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    gaussian_blur_into(src, &mut dst, kernel, &mut scratch)?;
    Ok(dst)
}

/// Apply a separable 3×3 or 5×5 Gaussian blur into `dst` with zero steady-state heap allocations.
///
/// ## Algorithm
///
/// Separates the 2D binomial kernel `K_2D = w^T * w` into a horizontal pass followed by a
/// vertical pass (`O(2k)` per pixel):
/// - [`BlurKernel::Size3`]: 1D weights `[1, 2, 1]`, rounded via `(sum + 2) >> 2`.
/// - [`BlurKernel::Size5`]: 1D weights `[1, 4, 6, 4, 1]`, rounded via `(sum + 8) >> 4`.
///
/// For typical image widths (`cols * channels <= 8192`), both passes are fused inside a single
/// parallel row-stripe sweep using a stack-resident L1 ring buffer (3 rows for `Size3`, 5 rows
/// for `Size5`) with 1-row/2-row stripe halos, eliminating the intermediate full-frame DRAM buffer
/// and second synchronization barrier. Ultra-wide rows (`> 8192` bytes) fall back to
/// `&mut ScratchBuf` with bit-exact (`0 LSB`) parity.
///
/// Edge pixels use replicate clamping (`clamp(idx, 0, len - 1)`), preserving constant images
/// and avoiding dark borders even on `1×1` or `2×2` matrices.
///
/// # Errors
///
/// Returns an error if `src` is empty ([`RustCvError::InvalidDimensions`]), not `U8`
/// ([`RustCvError::UnsupportedFormat`]), or has unsupported channels
/// ([`RustCvError::UnsupportedChannels`]).
pub fn gaussian_blur_into(
    src: &Mat,
    dst: &mut Mat,
    kernel: BlurKernel,
    scratch: &mut ScratchBuf,
) -> Result<()> {
    validate_u8_multi_channel(src, "gaussian_blur")?;

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let ch = usize::from(src.channels);
    let row_bytes = cols
        .checked_mul(ch)
        .ok_or_else(|| RustCvError::InvalidDimensions("gaussian_blur: row overflow".to_string()))?;

    // Fast path: fused single-pass L1 ring-buffer stripes (no `scratch` DRAM round-trip).
    if row_bytes <= GAUSS_RING_MAX_ROW_BYTES {
        dst.ensure_size(src.rows, src.cols, src.channels, ElementType::U8)?;
        dst.color_space = src.color_space;
        dst.color_range = src.color_range;

        match (kernel, ch) {
            (BlurKernel::Size3, 1) => {
                gaussian_fused_3::<1>(src, &mut dst.data, rows, cols, row_bytes)
            }
            (BlurKernel::Size3, 3) => {
                gaussian_fused_3::<3>(src, &mut dst.data, rows, cols, row_bytes)
            }
            (BlurKernel::Size3, 4) => {
                gaussian_fused_3::<4>(src, &mut dst.data, rows, cols, row_bytes)
            }
            (BlurKernel::Size5, 1) => {
                gaussian_fused_5::<1>(src, &mut dst.data, rows, cols, row_bytes)
            }
            (BlurKernel::Size5, 3) => {
                gaussian_fused_5::<3>(src, &mut dst.data, rows, cols, row_bytes)
            }
            (BlurKernel::Size5, 4) => {
                gaussian_fused_5::<4>(src, &mut dst.data, rows, cols, row_bytes)
            }
            _ => unreachable!("channels validated as 1, 3, or 4"),
        }
        return Ok(());
    }

    // Ultra-wide fallback (`row_bytes > GAUSS_RING_MAX_ROW_BYTES`): two-pass via `&mut ScratchBuf`.
    let total_bytes = checked_scratch_bytes(rows.checked_mul(row_bytes), "gaussian_blur")?;
    let tmp = scratch.try_as_mut_slice(total_bytes)?;

    dst.ensure_size(src.rows, src.cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    match (kernel, ch) {
        (BlurKernel::Size3, 1) => gaussian_horiz_3::<1>(src, tmp, row_bytes),
        (BlurKernel::Size3, 3) => gaussian_horiz_3::<3>(src, tmp, row_bytes),
        (BlurKernel::Size3, 4) => gaussian_horiz_3::<4>(src, tmp, row_bytes),
        (BlurKernel::Size5, 1) => gaussian_horiz_5::<1>(src, tmp, row_bytes),
        (BlurKernel::Size5, 3) => gaussian_horiz_5::<3>(src, tmp, row_bytes),
        (BlurKernel::Size5, 4) => gaussian_horiz_5::<4>(src, tmp, row_bytes),
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }

    match kernel {
        BlurKernel::Size3 => gaussian_vert_3(tmp, &mut dst.data, rows, cols, row_bytes),
        BlurKernel::Size5 => gaussian_vert_5(tmp, &mut dst.data, rows, cols, row_bytes),
    }

    Ok(())
}

/// Applies a single-channel 5×5 Gaussian blur from `src` into tightly packed `dst_slice`,
/// using the fused L1 ring-buffer fast path when `cols <= GAUSS_RING_MAX_ROW_BYTES` and
/// `fallback_tmp` otherwise (shared by `canny_into` Stage 1 with `0 LSB` parity).
pub(super) fn gaussian_5x5_gray_to_slice(src: &Mat, dst_slice: &mut [u8], fallback_tmp: &mut [u8]) {
    let rows = src.rows as usize;
    let cols = src.cols as usize;
    if cols <= GAUSS_RING_MAX_ROW_BYTES {
        gaussian_fused_5::<1>(src, dst_slice, rows, cols, cols);
    } else {
        gaussian_horiz_5::<1>(src, fallback_tmp, cols);
        gaussian_vert_5(fallback_tmp, dst_slice, rows, cols, cols);
    }
}

/// Single-row horizontal `[1, 2, 1] / 4` Gaussian kernel for compile-time channel count `CH`.
#[inline]
fn gaussian_horiz_3_row<const CH: usize>(src_row: &[u8], tmp_row: &mut [u8], cols: usize) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    {
        let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();
        if cols == 1 {
            tmp_px[0] = src_px[0];
            return;
        }
        for k in 0..CH {
            let acc = 3 * u32::from(src_px[0][k]) + u32::from(src_px[1][k]);
            tmp_px[0][k] = ((acc + 2) >> 2) as u8;
        }
        let last = cols - 1;
        for k in 0..CH {
            let acc = u32::from(src_px[last - 1][k]) + 3 * u32::from(src_px[last][k]);
            tmp_px[last][k] = ((acc + 2) >> 2) as u8;
        }
    }

    if cols > 2 {
        let n = (cols - 2) * CH;
        crate::simd::gaussian_3tap_row(
            &src_row[..n],
            &src_row[CH..CH + n],
            &src_row[2 * CH..2 * CH + n],
            &mut tmp_row[CH..CH + n],
        );
    }
}

/// Single-row horizontal `[1, 4, 6, 4, 1] / 16` Gaussian kernel for compile-time channel count `CH`.
#[inline]
fn gaussian_horiz_5_row<const CH: usize>(src_row: &[u8], tmp_row: &mut [u8], cols: usize) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let last = cols - 1;
    if cols < 5 {
        let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();
        for c in 0..cols {
            let p0 = src_px[c.saturating_sub(2)];
            let p1 = src_px[c.saturating_sub(1)];
            let p2 = src_px[c];
            let p3 = src_px[(c + 1).min(last)];
            let p4 = src_px[(c + 2).min(last)];
            for k in 0..CH {
                let acc = u32::from(p0[k])
                    + 4 * u32::from(p1[k])
                    + 6 * u32::from(p2[k])
                    + 4 * u32::from(p3[k])
                    + u32::from(p4[k]);
                tmp_px[c][k] = ((acc + 8) >> 4) as u8;
            }
        }
        return;
    }

    {
        let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();
        for c in 0..2usize {
            let p0 = src_px[c.saturating_sub(2)];
            let p1 = src_px[c.saturating_sub(1)];
            let p2 = src_px[c];
            let p3 = src_px[c + 1];
            let p4 = src_px[c + 2];
            for k in 0..CH {
                let acc = u32::from(p0[k])
                    + 4 * u32::from(p1[k])
                    + 6 * u32::from(p2[k])
                    + 4 * u32::from(p3[k])
                    + u32::from(p4[k]);
                tmp_px[c][k] = ((acc + 8) >> 4) as u8;
            }
        }
        for c in (cols - 2)..cols {
            let p0 = src_px[c - 2];
            let p1 = src_px[c - 1];
            let p2 = src_px[c];
            let p3 = src_px[(c + 1).min(last)];
            let p4 = src_px[(c + 2).min(last)];
            for k in 0..CH {
                let acc = u32::from(p0[k])
                    + 4 * u32::from(p1[k])
                    + 6 * u32::from(p2[k])
                    + 4 * u32::from(p3[k])
                    + u32::from(p4[k]);
                tmp_px[c][k] = ((acc + 8) >> 4) as u8;
            }
        }
    }

    let n = (cols - 4) * CH;
    crate::simd::gaussian_horiz_5tap_interior_row::<CH>(src_row, &mut tmp_row[2 * CH..2 * CH + n]);
}

/// Fused single-pass 3×3 Gaussian blur using a persistent worker-owned 3-row L1 ring buffer
/// (zero stack zero-fill, zero macOS 16 KiB stack probes) and dynamic atomic row-tile claiming.
fn gaussian_fused_3<const CH: usize>(
    src: &Mat,
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
) {
    let last_r = rows - 1;
    let work_pixels = rows.saturating_mul(cols);
    for_each_worker_dynamic_row_tiles_with_u8_scratch_mut(
        dst,
        rows,
        cols,
        work_pixels,
        row_bytes,
        GAUSS_TILE_ROWS,
        |mut claimer, scratch| {
            let ring = &mut scratch[..row_bytes * 3];
            let mut idx = [0usize, 1, 2];
            let mut last_loaded = usize::MAX;
            let mut prev_end_row: Option<usize> = None;

            while let Some((r_start, chunk)) = claimer.next_tile() {
                let tile_rows_done = chunk.len() / row_bytes;
                if tile_rows_done == 0 {
                    continue;
                }
                let contiguous = prev_end_row == Some(r_start);
                let mut rows_iter = chunk.chunks_exact_mut(row_bytes);

                let step_offset = if contiguous {
                    // `ring[idx[1..3]]` already holds horizontally filtered `[r_start - 1, r_start]`.
                    0usize
                } else {
                    let first_dst = rows_iter.next().expect("tile_rows_done > 0");
                    let init_sr = [
                        r_start.saturating_sub(1),
                        r_start,
                        (r_start + 1).min(last_r),
                    ];
                    last_loaded = usize::MAX;
                    for (slot, &sr) in init_sr.iter().enumerate() {
                        if sr == last_loaded && slot > 0 {
                            copy_ring_slot_u8(ring, row_bytes, slot, slot - 1);
                        } else {
                            let off = slot * row_bytes;
                            gaussian_horiz_3_row::<CH>(
                                src.row_bytes(sr as i32),
                                &mut ring[off..off + row_bytes],
                                cols,
                            );
                            last_loaded = sr;
                        }
                    }
                    idx = [0, 1, 2];
                    let s0 = &ring[idx[0] * row_bytes..(idx[0] + 1) * row_bytes];
                    let s1 = &ring[idx[1] * row_bytes..(idx[1] + 1) * row_bytes];
                    let s2 = &ring[idx[2] * row_bytes..(idx[2] + 1) * row_bytes];
                    crate::simd::gaussian_3tap_row(s0, s1, s2, first_dst);
                    1usize
                };

                for (step, dst_row) in rows_iter.enumerate() {
                    let sr_next = (r_start + step + step_offset + 1).min(last_r);
                    let s_new = idx[0];
                    let s_prev = idx[2];

                    if sr_next == last_loaded {
                        copy_ring_slot_u8(ring, row_bytes, s_new, s_prev);
                    } else {
                        let off = s_new * row_bytes;
                        gaussian_horiz_3_row::<CH>(
                            src.row_bytes(sr_next as i32),
                            &mut ring[off..off + row_bytes],
                            cols,
                        );
                        last_loaded = sr_next;
                    }

                    idx = [idx[1], idx[2], s_new];
                    let s0 = &ring[idx[0] * row_bytes..(idx[0] + 1) * row_bytes];
                    let s1 = &ring[idx[1] * row_bytes..(idx[1] + 1) * row_bytes];
                    let s2 = &ring[idx[2] * row_bytes..(idx[2] + 1) * row_bytes];
                    crate::simd::gaussian_3tap_row(s0, s1, s2, dst_row);
                }

                prev_end_row = Some(r_start + tile_rows_done);
            }
        },
    );
}

/// Fused single-pass 5×5 Gaussian blur using a persistent worker-owned 6-row L1 ring buffer
/// (zero stack zero-fill, zero macOS 16 KiB stack probes) and 2-row fused vertical NEON
/// [`crate::simd::gaussian_5tap_2rows`] (40% fewer vertical L1 loads per output pair).
///
/// Loop invariant before emitting output row `r`:
/// - `idx[0..4]` holds horizontally filtered rows `[r - 2, r - 1, r, r + 1]` clamped to `[0, last_r]`.
/// - `last_loaded == (r + 1).min(last_r)`.
/// - `idx[4]` and `idx[5]` are free scratch slots.
fn gaussian_fused_5<const CH: usize>(
    src: &Mat,
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
) {
    let last_r = rows - 1;
    let work_pixels = rows.saturating_mul(cols);
    for_each_worker_dynamic_row_tiles_with_u8_scratch_mut(
        dst,
        rows,
        cols,
        work_pixels,
        row_bytes,
        GAUSS_TILE_ROWS,
        |mut claimer, scratch| {
            let ring = &mut scratch[..row_bytes * 6];
            let mut idx = [0usize, 1, 2, 3, 4, 5];
            let mut last_loaded = usize::MAX;
            let mut prev_end_row: Option<usize> = None;

            while let Some((r_start, chunk)) = claimer.next_tile() {
                let tile_rows_done = chunk.len() / row_bytes;
                if tile_rows_done == 0 {
                    continue;
                }
                if prev_end_row != Some(r_start) {
                    let init_sr = [
                        r_start.saturating_sub(2),
                        r_start.saturating_sub(1),
                        r_start,
                        (r_start + 1).min(last_r),
                    ];
                    last_loaded = usize::MAX;
                    for (slot, &sr) in init_sr.iter().enumerate() {
                        if sr == last_loaded && slot > 0 {
                            copy_ring_slot_u8(ring, row_bytes, slot, slot - 1);
                        } else {
                            let off = slot * row_bytes;
                            gaussian_horiz_5_row::<CH>(
                                src.row_bytes(sr as i32),
                                &mut ring[off..off + row_bytes],
                                cols,
                            );
                            last_loaded = sr;
                        }
                    }
                    idx = [0, 1, 2, 3, 4, 5];
                }

                let mut r = r_start;
                let mut rem = tile_rows_done;
                let mut cursor = 0usize;

                while rem >= 2 {
                    let sr2 = (r + 2).min(last_r);
                    let sr3 = (r + 3).min(last_r);
                    let s4 = idx[4];
                    let s5 = idx[5];

                    if sr2 == last_loaded {
                        copy_ring_slot_u8(ring, row_bytes, s4, idx[3]);
                    } else {
                        let off = s4 * row_bytes;
                        gaussian_horiz_5_row::<CH>(
                            src.row_bytes(sr2 as i32),
                            &mut ring[off..off + row_bytes],
                            cols,
                        );
                        last_loaded = sr2;
                    }

                    if sr3 == last_loaded {
                        copy_ring_slot_u8(ring, row_bytes, s5, s4);
                    } else {
                        let off = s5 * row_bytes;
                        gaussian_horiz_5_row::<CH>(
                            src.row_bytes(sr3 as i32),
                            &mut ring[off..off + row_bytes],
                            cols,
                        );
                        last_loaded = sr3;
                    }

                    let dst_pair = &mut chunk[cursor..cursor + row_bytes * 2];
                    let (dst0, dst1) = dst_pair.split_at_mut(row_bytes);
                    crate::simd::gaussian_5tap_2rows(
                        &ring[idx[0] * row_bytes..(idx[0] + 1) * row_bytes],
                        &ring[idx[1] * row_bytes..(idx[1] + 1) * row_bytes],
                        &ring[idx[2] * row_bytes..(idx[2] + 1) * row_bytes],
                        &ring[idx[3] * row_bytes..(idx[3] + 1) * row_bytes],
                        &ring[s4 * row_bytes..(s4 + 1) * row_bytes],
                        &ring[s5 * row_bytes..(s5 + 1) * row_bytes],
                        dst0,
                        dst1,
                    );

                    idx = [idx[2], idx[3], s4, s5, idx[0], idx[1]];
                    r += 2;
                    rem -= 2;
                    cursor += row_bytes * 2;
                }

                if rem == 1 {
                    let sr2 = (r + 2).min(last_r);
                    let s4 = idx[4];
                    if sr2 == last_loaded {
                        copy_ring_slot_u8(ring, row_bytes, s4, idx[3]);
                    } else {
                        let off = s4 * row_bytes;
                        gaussian_horiz_5_row::<CH>(
                            src.row_bytes(sr2 as i32),
                            &mut ring[off..off + row_bytes],
                            cols,
                        );
                        last_loaded = sr2;
                    }

                    let dst0 = &mut chunk[cursor..cursor + row_bytes];
                    crate::simd::gaussian_5tap_row(
                        &ring[idx[0] * row_bytes..(idx[0] + 1) * row_bytes],
                        &ring[idx[1] * row_bytes..(idx[1] + 1) * row_bytes],
                        &ring[idx[2] * row_bytes..(idx[2] + 1) * row_bytes],
                        &ring[idx[3] * row_bytes..(idx[3] + 1) * row_bytes],
                        &ring[s4 * row_bytes..(s4 + 1) * row_bytes],
                        dst0,
                    );

                    idx = [idx[1], idx[2], idx[3], s4, idx[5], idx[0]];
                    r += 1;
                }

                prev_end_row = Some(r);
            }
        },
    );
}

/// Horizontal `[1, 2, 1] / 4` Gaussian pass for ultra-wide fallback (`row_bytes > 8192`).
fn gaussian_horiz_3<const CH: usize>(src: &Mat, tmp: &mut [u8], row_bytes: usize) {
    let rows = src.rows as usize;
    let cols = src.cols as usize;
    for_each_uniform_row_stripe_mut(tmp, rows, cols, row_bytes, |r_start, chunk| {
        for (local_r, tmp_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            gaussian_horiz_3_row::<CH>(src.row_bytes((r_start + local_r) as i32), tmp_row, cols);
        }
    });
}

/// Horizontal `[1, 4, 6, 4, 1] / 16` Gaussian pass for ultra-wide fallback (`row_bytes > 8192`).
fn gaussian_horiz_5<const CH: usize>(src: &Mat, tmp: &mut [u8], row_bytes: usize) {
    let rows = src.rows as usize;
    let cols = src.cols as usize;
    for_each_uniform_row_stripe_mut(tmp, rows, cols, row_bytes, |r_start, chunk| {
        for (local_r, tmp_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            gaussian_horiz_5_row::<CH>(src.row_bytes((r_start + local_r) as i32), tmp_row, cols);
        }
    });
}

/// Vertical `[1, 2, 1] / 4` Gaussian pass for ultra-wide fallback (`row_bytes > 8192`).
fn gaussian_vert_3(tmp: &[u8], dst: &mut [u8], rows: usize, cols: usize, row_bytes: usize) {
    let last_r = rows - 1;
    for_each_uniform_row_stripe_mut(dst, rows, cols, row_bytes, |r_start, chunk| {
        for (local_r, dst_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let r = r_start + local_r;
            let s0 = &tmp[r.saturating_sub(1) * row_bytes..(r.saturating_sub(1) + 1) * row_bytes];
            let s1 = &tmp[r * row_bytes..(r + 1) * row_bytes];
            let r2 = (r + 1).min(last_r);
            let s2 = &tmp[r2 * row_bytes..(r2 + 1) * row_bytes];
            crate::simd::gaussian_3tap_row(s0, s1, s2, dst_row);
        }
    });
}

/// Vertical `[1, 4, 6, 4, 1] / 16` Gaussian pass for ultra-wide fallback (`row_bytes > 8192`).
fn gaussian_vert_5(tmp: &[u8], dst: &mut [u8], rows: usize, cols: usize, row_bytes: usize) {
    let last_r = rows - 1;
    for_each_uniform_row_stripe_mut(dst, rows, cols, row_bytes, |r_start, chunk| {
        for (local_r, dst_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let r = r_start + local_r;
            let r0 = r.saturating_sub(2);
            let r1 = r.saturating_sub(1);
            let r3 = (r + 1).min(last_r);
            let r4 = (r + 2).min(last_r);

            let s0 = &tmp[r0 * row_bytes..(r0 + 1) * row_bytes];
            let s1 = &tmp[r1 * row_bytes..(r1 + 1) * row_bytes];
            let s2 = &tmp[r * row_bytes..(r + 1) * row_bytes];
            let s3 = &tmp[r3 * row_bytes..(r3 + 1) * row_bytes];
            let s4 = &tmp[r4 * row_bytes..(r4 + 1) * row_bytes];
            crate::simd::gaussian_5tap_row(s0, s1, s2, s3, s4, dst_row);
        }
    });
}

// ============================================================================
// Box Blur (O(1)-Per-Pixel Separable Sliding Window)
// ============================================================================

/// Apply a separable `ksize × ksize` normalized box blur to `src` (`U8`, 1/3/4 channels).
///
/// `ksize` must be a positive odd integer (`1, 3, 5, ...`).
///
/// # Errors
///
/// Returns an error if `src` is empty, `ksize` is not positive and odd, `src` is not `U8`,
/// or `src.channels` is unsupported.
pub fn box_blur(src: &Mat, ksize: i32) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    box_blur_into(src, &mut dst, ksize, &mut scratch)?;
    Ok(dst)
}

/// Apply a separable `ksize × ksize` box blur into `dst` using `scratch` for the horizontal pass.
///
/// ## Algorithm
///
/// Uses an `O(1)`-per-pixel separable sliding-window accumulator in both horizontal and vertical
/// passes with edge-replicate border clamping (`clamp(idx, 0, len - 1)`), rounded to nearest
/// integer via `(sum + k / 2) / k` (exact round-half-up for every odd `k`).
///
/// - `ksize == 1` executes a direct strided-to-packed row copy without touching `scratch`.
/// - `ksize > width` or `ksize > height` is handled cleanly in `O(width + height)` initialization
///   using replicated border counts and `u64` accumulators so arbitrarily large odd `ksize` never
///   overflows or degrades into `O(ksize)` per pixel.
///
/// ## Scratch Layout
///
/// - `[0 .. rows * row_bytes]`: horizontal pass `u8` intermediate plane.
/// - `[rows * row_bytes ..]`: running vertical column accumulators (`row_bytes * 4` bytes of
///   SIMD-accelerated `u32` sums for `ksize <= 255`, or `row_bytes * 8` bytes of `u64` sums for
///   `ksize > 255`), enabling sequential row-major memory access with zero heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty or `ksize < 1 || ksize % 2 == 0`
/// ([`RustCvError::InvalidDimensions`]), if `src` is not `U8` ([`RustCvError::UnsupportedFormat`]),
/// or if `src.channels` is unsupported ([`RustCvError::UnsupportedChannels`]).
pub fn box_blur_into(src: &Mat, dst: &mut Mat, ksize: i32, scratch: &mut ScratchBuf) -> Result<()> {
    validate_u8_multi_channel(src, "box_blur")?;
    if ksize < 1 || ksize % 2 == 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "box_blur requires a positive odd ksize, got {ksize}"
        )));
    }

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let ch = usize::from(src.channels);
    let row_bytes = cols
        .checked_mul(ch)
        .ok_or_else(|| RustCvError::InvalidDimensions("box_blur: row overflow".to_string()))?;

    // Fast path for identity kernel `ksize == 1`: strip any source stride padding directly.
    if ksize == 1 {
        dst.ensure_size(src.rows, src.cols, src.channels, ElementType::U8)?;
        dst.color_space = src.color_space;
        dst.color_range = src.color_range;
        for r in 0..src.rows {
            let src_row = src.try_row_bytes(r)?;
            let dst_row = dst.try_row_bytes_mut(r)?;
            dst_row.copy_from_slice(src_row);
        }
        return Ok(());
    }

    let k = ksize as usize;
    let col_elem_bytes = if k <= 255 { 4usize } else { 8usize };
    let tmp_bytes = checked_scratch_bytes(rows.checked_mul(row_bytes), "box_blur")?;
    let col_sum_bytes = checked_scratch_bytes(row_bytes.checked_mul(col_elem_bytes), "box_blur")?;
    let scratch_len = checked_scratch_bytes(tmp_bytes.checked_add(col_sum_bytes), "box_blur")?;

    let (tmp, col_sums_raw) = scratch
        .try_as_mut_slice(scratch_len)?
        .split_at_mut(tmp_bytes);

    dst.ensure_size(src.rows, src.cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    // Pass 1: Horizontal O(1) sliding-window average (`src -> tmp`).
    match ch {
        1 => box_blur_horiz::<1>(src, tmp, row_bytes, k)?,
        3 => box_blur_horiz::<3>(src, tmp, row_bytes, k)?,
        4 => box_blur_horiz::<4>(src, tmp, row_bytes, k)?,
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }

    // Pass 2: Vertical O(1) sliding-window average (`tmp -> dst`).
    if k <= 255 {
        box_blur_vert_u32(tmp, col_sums_raw, &mut dst.data, rows, row_bytes, k);
    } else {
        box_blur_vert_u64(tmp, col_sums_raw, &mut dst.data, rows, row_bytes, k);
    }

    Ok(())
}

/// Horizontal O(1)-per-pixel sliding-window box blur for compile-time channel count `CH`.
fn box_blur_horiz<const CH: usize>(
    src: &Mat,
    tmp: &mut [u8],
    row_bytes: usize,
    k: usize,
) -> Result<()> {
    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let last_c = cols - 1;
    let rad = k / 2;
    let k_u64 = k as u64;
    let half_k = (k / 2) as u64;
    let left_reps = (rad + 1) as u64;
    let right_end = rad.min(last_c);
    let right_reps = rad.saturating_sub(last_c) as u64;

    for r in 0..rows {
        let src_row = src.try_row_bytes(r as i32)?;
        let tmp_row = &mut tmp[r * row_bytes..(r + 1) * row_bytes];
        let (src_px, _) = src_row.as_chunks::<CH>();
        let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();

        // Initialize window centered at c = 0: `(rad + 1)` copies of `c = 0`, actual columns
        // `1..=min(rad, cols - 1)`, and any overflow copies clamped to `cols - 1`.
        let mut acc = [0u64; CH];
        for ch in 0..CH {
            acc[ch] = left_reps * u64::from(src_px[0][ch]);
        }
        for px in &src_px[1..=right_end] {
            for ch in 0..CH {
                acc[ch] += u64::from(px[ch]);
            }
        }
        if right_reps > 0 {
            let last_px = src_px[last_c];
            for ch in 0..CH {
                acc[ch] += right_reps * u64::from(last_px[ch]);
            }
        }

        // Slide center `c` across the row: remove clamped `c - rad`, add clamped `c + rad + 1`.
        for c in 0..cols {
            for ch in 0..CH {
                tmp_px[c][ch] = ((acc[ch] + half_k) / k_u64) as u8;
            }
            if c < last_c {
                let out_px = src_px[c.saturating_sub(rad)];
                let in_px = src_px[c.saturating_add(rad).saturating_add(1).min(last_c)];
                for ch in 0..CH {
                    acc[ch] = acc[ch] + u64::from(in_px[ch]) - u64::from(out_px[ch]);
                }
            }
        }
    }

    Ok(())
}

/// SIMD-accelerated vertical O(1)-per-pixel sliding-window box blur for odd `3 <= k <= 255`
/// using 32-bit running column sums (`row_bytes * 4` bytes) and exact Q24 reciprocal division.
fn box_blur_vert_u32(
    tmp: &[u8],
    col_sums_raw: &mut [u8],
    dst: &mut [u8],
    rows: usize,
    row_bytes: usize,
    k: usize,
) {
    let last_r = rows - 1;
    let rad = k / 2;
    let k_u32 = k as u32;
    let top_reps = (rad + 1) as u32;
    let bot_end = rad.min(last_r);
    let bot_reps = rad.saturating_sub(last_r) as u32;

    {
        let (col_sums, _) = col_sums_raw.as_chunks_mut::<4>();
        let first_row = &tmp[0..row_bytes];
        for (slot, &v) in col_sums.iter_mut().zip(first_row) {
            *slot = (top_reps * u32::from(v)).to_ne_bytes();
        }
        for sr in 1..=bot_end {
            let srow = &tmp[sr * row_bytes..(sr + 1) * row_bytes];
            for (slot, &v) in col_sums.iter_mut().zip(srow) {
                let sum = u32::from_ne_bytes(*slot) + u32::from(v);
                *slot = sum.to_ne_bytes();
            }
        }
        if bot_reps > 0 {
            let last_row = &tmp[last_r * row_bytes..(last_r + 1) * row_bytes];
            for (slot, &v) in col_sums.iter_mut().zip(last_row) {
                let sum = u32::from_ne_bytes(*slot) + bot_reps * u32::from(v);
                *slot = sum.to_ne_bytes();
            }
        }
    }

    for r in 0..rows {
        let dst_row = &mut dst[r * row_bytes..(r + 1) * row_bytes];
        crate::simd::box_blur_div_u32_row(col_sums_raw, dst_row, k_u32);
        if r < last_r {
            let out_r = r.saturating_sub(rad);
            let in_r = r.saturating_add(rad).saturating_add(1).min(last_r);
            let out_row = &tmp[out_r * row_bytes..(out_r + 1) * row_bytes];
            let in_row = &tmp[in_r * row_bytes..(in_r + 1) * row_bytes];
            crate::simd::box_blur_slide_u32_row(col_sums_raw, out_row, in_row);
        }
    }
}

/// Vertical O(1)-per-pixel sliding-window box blur fallback for `k > 255`, storing running
/// per-column `u64` sums inside `col_sums_raw` (length `row_bytes * 8`).
fn box_blur_vert_u64(
    tmp: &[u8],
    col_sums_raw: &mut [u8],
    dst: &mut [u8],
    rows: usize,
    row_bytes: usize,
    k: usize,
) {
    let last_r = rows - 1;
    let rad = k / 2;
    let k_u64 = k as u64;
    let half_k = (k / 2) as u64;
    let top_reps = (rad + 1) as u64;
    let bot_end = rad.min(last_r);
    let bot_reps = rad.saturating_sub(last_r) as u64;

    let (col_sums, _) = col_sums_raw.as_chunks_mut::<8>();

    // Initialize vertical window centered at row r = 0.
    let first_row = &tmp[0..row_bytes];
    for (slot, &v) in col_sums.iter_mut().zip(first_row) {
        *slot = (top_reps * u64::from(v)).to_ne_bytes();
    }
    for sr in 1..=bot_end {
        let srow = &tmp[sr * row_bytes..(sr + 1) * row_bytes];
        for (slot, &v) in col_sums.iter_mut().zip(srow) {
            let sum = u64::from_ne_bytes(*slot) + u64::from(v);
            *slot = sum.to_ne_bytes();
        }
    }
    if bot_reps > 0 {
        let last_row = &tmp[last_r * row_bytes..(last_r + 1) * row_bytes];
        for (slot, &v) in col_sums.iter_mut().zip(last_row) {
            let sum = u64::from_ne_bytes(*slot) + bot_reps * u64::from(v);
            *slot = sum.to_ne_bytes();
        }
    }

    // Slide row-by-row from r = 0 to rows - 1 for sequential cache-friendly writes.
    for r in 0..rows {
        let dst_row = &mut dst[r * row_bytes..(r + 1) * row_bytes];
        for (d, slot) in dst_row.iter_mut().zip(col_sums.iter()) {
            *d = ((u64::from_ne_bytes(*slot) + half_k) / k_u64) as u8;
        }
        if r < last_r {
            let out_r = r.saturating_sub(rad);
            let in_r = r.saturating_add(rad).saturating_add(1).min(last_r);
            let out_row = &tmp[out_r * row_bytes..(out_r + 1) * row_bytes];
            let in_row = &tmp[in_r * row_bytes..(in_r + 1) * row_bytes];
            for ((slot, &o), &n) in col_sums.iter_mut().zip(out_row).zip(in_row) {
                let sum = u64::from_ne_bytes(*slot) + u64::from(n) - u64::from(o);
                *slot = sum.to_ne_bytes();
            }
        }
    }
}

// ============================================================================
// Sharpen (3x3 4-Neighbor Laplacian)
// ============================================================================

/// Apply a 3×3 Laplacian sharpening kernel (`[0, -1, 0; -1, 5, -1; 0, -1, 0]`) to `src`
/// (`U8`, 1/3/4 channels).
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or has unsupported channels.
pub fn sharpen(src: &Mat) -> Result<Mat> {
    let mut dst = Mat::empty();
    sharpen_into(src, &mut dst)?;
    Ok(dst)
}

/// Apply a 3×3 sharpening kernel into `dst`, reusing `dst`'s backing buffer.
///
/// ## Algorithm
///
/// Convolves each channel independently with the unity-gain unsharp/Laplacian kernel
/// `[0, -1, 0; -1, 5, -1; 0, -1, 0]` using edge-replicate border clamping and saturating
/// cast `.clamp(0, 255) as u8`. Constant regions satisfy `5*v - 4*v = v` identically.
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or has unsupported channels.
pub fn sharpen_into(src: &Mat, dst: &mut Mat) -> Result<()> {
    validate_u8_multi_channel(src, "sharpen")?;

    dst.ensure_size(src.rows, src.cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    match src.channels {
        1 => sharpen_impl::<1>(src, dst),
        3 => sharpen_impl::<3>(src, dst),
        4 => sharpen_impl::<4>(src, dst),
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }
}

/// Monomorphized 3×3 Laplacian sharpening kernel for compile-time channel count `CH`.
fn sharpen_impl<const CH: usize>(src: &Mat, dst: &mut Mat) -> Result<()> {
    let rows = src.rows;
    let cols = src.cols as usize;
    let last_r = rows - 1;
    let last_c = cols - 1;

    for r in 0..rows {
        let up_row = src.try_row_bytes((r - 1).max(0))?;
        let mid_row = src.try_row_bytes(r)?;
        let dn_row = src.try_row_bytes((r + 1).min(last_r))?;
        let dst_row = dst.try_row_bytes_mut(r)?;

        let (up_px, _) = up_row.as_chunks::<CH>();
        let (mid_px, _) = mid_row.as_chunks::<CH>();
        let (dn_px, _) = dn_row.as_chunks::<CH>();
        let (dst_px, _) = dst_row.as_chunks_mut::<CH>();

        if cols == 1 {
            for k in 0..CH {
                let val =
                    3 * i32::from(mid_px[0][k]) - i32::from(up_px[0][k]) - i32::from(dn_px[0][k]);
                dst_px[0][k] = val.clamp(0, 255) as u8;
            }
            continue;
        }

        // Left border (c = 0): left neighbor replicates c = 0, so `5*m - m - r - u - d = 4*m - r - u - d`.
        for k in 0..CH {
            let val = 4 * i32::from(mid_px[0][k])
                - i32::from(mid_px[1][k])
                - i32::from(up_px[0][k])
                - i32::from(dn_px[0][k]);
            dst_px[0][k] = val.clamp(0, 255) as u8;
        }

        // Interior columns (c in 1..cols-1).
        for (((dst_p, mid_win), up_p), dn_p) in dst_px[1..last_c]
            .iter_mut()
            .zip(mid_px.windows(3))
            .zip(&up_px[1..last_c])
            .zip(&dn_px[1..last_c])
        {
            for k in 0..CH {
                let val = 5 * i32::from(mid_win[1][k])
                    - i32::from(mid_win[0][k])
                    - i32::from(mid_win[2][k])
                    - i32::from(up_p[k])
                    - i32::from(dn_p[k]);
                dst_p[k] = val.clamp(0, 255) as u8;
            }
        }

        // Right border (c = cols - 1): right neighbor replicates c = cols - 1.
        for k in 0..CH {
            let val = 4 * i32::from(mid_px[last_c][k])
                - i32::from(mid_px[last_c - 1][k])
                - i32::from(up_px[last_c][k])
                - i32::from(dn_px[last_c][k]);
            dst_px[last_c][k] = val.clamp(0, 255) as u8;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_blur_uses_stack_ring_buffer_without_scratch_alloc_up_to_8192_row_bytes() {
        let mut src = Mat::try_new(17, 65, 3).unwrap();
        for (i, b) in src.data.iter_mut().enumerate() {
            *b = ((i * 29 + 7) & 0xFF) as u8;
        }
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();

        for kernel in [BlurKernel::Size3, BlurKernel::Size5] {
            gaussian_blur_into(&src, &mut dst, kernel, &mut scratch).unwrap();
            assert_eq!(
                scratch.capacity(),
                0,
                "gaussian_blur {kernel:?} with row_bytes <= 8192 must stay in L1 persistent ring buffer without growing ScratchBuf"
            );
        }
    }

    #[test]
    fn gaussian_blur_2row_fused_matches_scalar_reference_across_odd_even_heights_and_pools() {
        use crate::core::parallel::{ParallelConfig, ParallelPool};

        let ref_blur = |src: &Mat, kernel: BlurKernel| -> Mat {
            let w: &[u32] = match kernel {
                BlurKernel::Size3 => &[1, 2, 1],
                BlurKernel::Size5 => &[1, 4, 6, 4, 1],
            };
            let rad = (w.len() / 2) as i32;
            let shift = match kernel {
                BlurKernel::Size3 => 2,
                BlurKernel::Size5 => 4,
            };
            let round = 1u32 << (shift - 1);
            let rows = src.rows as usize;
            let cols = src.cols as usize;
            let ch = usize::from(src.channels);
            let mut horiz = vec![0u8; rows * cols * ch];
            for r in 0..rows {
                let srow = src.row_bytes(r as i32);
                for c in 0..cols {
                    for k in 0..ch {
                        let mut acc = 0u32;
                        for (i, &wt) in w.iter().enumerate() {
                            let sc = (c as i32 + i as i32 - rad).clamp(0, src.cols - 1) as usize;
                            acc += wt * u32::from(srow[sc * ch + k]);
                        }
                        horiz[(r * cols + c) * ch + k] = ((acc + round) >> shift) as u8;
                    }
                }
            }
            let mut out = Mat::try_new(src.rows, src.cols, src.channels).unwrap();
            for r in 0..rows {
                for c in 0..cols {
                    for k in 0..ch {
                        let mut acc = 0u32;
                        for (i, &wt) in w.iter().enumerate() {
                            let sr = (r as i32 + i as i32 - rad).clamp(0, src.rows - 1) as usize;
                            acc += wt * u32::from(horiz[(sr * cols + c) * ch + k]);
                        }
                        out.data[(r * cols + c) * ch + k] = ((acc + round) >> shift) as u8;
                    }
                }
            }
            out
        };

        let seq = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();
        let pool3 = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(3)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(2),
        )
        .unwrap();

        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();

        for &h in &[1i32, 2, 3, 4, 5, 6, 7, 15, 16, 17, 23, 24, 25, 63, 64, 65] {
            for &ch in &[1u8, 3, 4] {
                let mut src = Mat::try_new(h, 37, ch).unwrap();
                for (i, b) in src.data.iter_mut().enumerate() {
                    *b = ((i * 53 + 11) & 0xFF) as u8;
                }
                for kernel in [BlurKernel::Size3, BlurKernel::Size5] {
                    let expected = ref_blur(&src, kernel);
                    seq.install(|| {
                        gaussian_blur_into(&src, &mut dst, kernel, &mut scratch).unwrap();
                    });
                    assert_eq!(
                        dst.data, expected.data,
                        "1T mismatch h={h}, ch={ch}, kernel={kernel:?}"
                    );
                    pool3.install(|| {
                        gaussian_blur_into(&src, &mut dst, kernel, &mut scratch).unwrap();
                    });
                    assert_eq!(
                        dst.data, expected.data,
                        "3T mismatch h={h}, ch={ch}, kernel={kernel:?}"
                    );
                }
            }
        }
    }
}
