//! Sobel gradient magnitude and four-stage Canny edge detection operators.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::error::{Result, RustCvError};

use super::blur::{gaussian_horiz_5, gaussian_vert_5};
use super::{checked_scratch_bytes, validate_u8_single_channel};

// ============================================================================
// Sobel Edge Gradient Magnitude
// ============================================================================

/// Compute 3×3 Sobel edge gradient magnitude `min(|Gx| + |Gy|, 255)` on a 1-channel `U8` image.
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or not single-channel (`channels != 1`).
pub fn sobel(src: &Mat) -> Result<Mat> {
    let mut dst = Mat::empty();
    sobel_into(src, &mut dst)?;
    Ok(dst)
}

/// Compute 3×3 Sobel edge gradient magnitude into `dst`, reusing `dst`'s backing buffer.
///
/// ## Algorithm
///
/// Evaluates the 3×3 Sobel directional derivative kernels with edge-replicate border clamping:
/// - `Gx = [-1, 0, 1; -2, 0, 2; -1, 0, 1]`
/// - `Gy = [-1, -2, -1; 0, 0, 0; 1, 2, 1]`
///
/// Outputs the L1 gradient magnitude approximation `(gx.abs() + gy.abs()).min(255) as u8`.
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or not single-channel (`channels != 1`).
pub fn sobel_into(src: &Mat, dst: &mut Mat) -> Result<()> {
    validate_u8_single_channel(src, "sobel")?;

    dst.ensure_size(src.rows, src.cols, 1, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let rows = src.rows;
    let cols = src.cols as usize;
    let last_r = rows - 1;
    let last_c = cols - 1;

    crate::core::parallel::for_each_row_chunk_mut(
        &mut dst.data,
        rows as usize,
        cols,
        cols,
        |r_start, chunk| {
            for (local_r, dst_row) in chunk.chunks_exact_mut(cols).enumerate() {
                let r = (r_start + local_r) as i32;
                let top = src.row_bytes((r - 1).max(0));
                let mid = src.row_bytes(r);
                let bot = src.row_bytes((r + 1).min(last_r));

                if cols == 1 {
                    // Replicated horizontal neighbors make Gx == 0; Gy = 4 * (bot[0] - top[0]).
                    let gy = 4 * (i32::from(bot[0]) - i32::from(top[0]));
                    dst_row[0] = gy.abs().min(255) as u8;
                    continue;
                }

                // Left border (c = 0): left column replicates c = 0.
                {
                    let (gx, gy) = sobel_3x3(
                        top[0], top[0], top[1], mid[0], mid[1], bot[0], bot[0], bot[1],
                    );
                    dst_row[0] = (gx.abs() + gy.abs()).min(255) as u8;
                }

                // Interior columns (c in 1..cols-1): SIMD 3x3 Sobel gradient magnitude.
                if cols > 2 {
                    crate::simd::sobel_3x3_interior_row(top, mid, bot, &mut dst_row[1..last_c]);
                }

                // Right border (c = cols - 1): right column replicates c = cols - 1.
                {
                    let (gx, gy) = sobel_3x3(
                        top[last_c - 1],
                        top[last_c],
                        top[last_c],
                        mid[last_c - 1],
                        mid[last_c],
                        bot[last_c - 1],
                        bot[last_c],
                        bot[last_c],
                    );
                    dst_row[last_c] = (gx.abs() + gy.abs()).min(255) as u8;
                }
            }
        },
    );

    Ok(())
}

/// Evaluates 3×3 Sobel `(Gx, Gy)` gradients (each in `[-1020, 1020]`) from the 8 perimeter
/// neighbors surrounding a pixel.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sobel_3x3(tl: u8, tc: u8, tr: u8, ml: u8, mr: u8, bl: u8, bc: u8, br: u8) -> (i32, i32) {
    let gx = (i32::from(tr) + 2 * i32::from(mr) + i32::from(br))
        - (i32::from(tl) + 2 * i32::from(ml) + i32::from(bl));
    let gy = (i32::from(bl) + 2 * i32::from(bc) + i32::from(br))
        - (i32::from(tl) + 2 * i32::from(tc) + i32::from(tr));
    (gx, gy)
}

// ============================================================================
// Canny Four-Stage Edge Detector (Zero-Allocation Scratch Pipeline)
// ============================================================================

/// Run the full four-stage Canny edge detector on a 1-channel `U8` grayscale image:
/// 5×5 Gaussian smoothing → 3×3 Sobel gradients & 4-way orientation quantization →
/// non-maximum suppression (NMS) → double-threshold hysteresis connectivity.
///
/// Output is a 1-channel `U8` binary edge map with values in `{0, 255}`.
///
/// # Errors
///
/// Returns an error if `src` is empty or `low_threshold > high_threshold`
/// ([`RustCvError::InvalidDimensions`]), if `src` is not `U8`, or if `src.channels != 1`.
pub fn canny(src: &Mat, low_threshold: u8, high_threshold: u8) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    canny_into(src, &mut dst, low_threshold, high_threshold, &mut scratch)?;
    Ok(dst)
}

/// Run the four-stage Canny edge detector into `dst`, placing all intermediate buffers and the
/// hysteresis DFS stack inside `scratch` for zero steady-state heap allocations.
///
/// ## Scratch Memory Layout (`8 * rows * cols` bytes)
///
/// Let `P = rows * cols`:
/// - `[0 .. P]`: Stage 1 horizontal 5×5 Gaussian buffer; reused in Stage 2+ as quantized
///   4-way gradient direction `dir ∈ {0, 1, 2, 3}`.
/// - `[P .. 2*P]`: Stage 1 5×5 Gaussian smoothed image.
/// - `[2*P .. 4*P]`: Stage 2 unsaturated L1 Sobel magnitude `|Gx| + |Gy|` stored as native-endian
///   `u16` (range `0..=2040`, preserving peak ordering above `255` prior to NMS).
/// - `[4*P .. 8*P]`: Stage 4 explicit iterative DFS stack storing `u32` linear pixel indices
///   (capacity `P` entries, bounding worst-case stack usage without recursion or heap growth).
///
/// ## Orientation Quantization & NMS
///
/// Gradient direction `(Gx, Gy)` is quantized into four `45°` sectors using Q14 integer tangent
/// comparisons (`tan(22.5°) ≈ 6786 / 16384`, `tan(67.5°) ≈ 39554 / 16384`), avoiding `atan2`:
/// - `0` (`0° / 180°`, horizontal gradient): compare against `(r, c - 1)` and `(r, c + 1)`.
/// - `1` (`45° / 225°`, same sign `Gx * Gy >= 0`): compare against `(r - 1, c - 1)` and `(r + 1, c + 1)`.
/// - `2` (`90° / 270°`, vertical gradient): compare against `(r - 1, c)` and `(r + 1, c)`.
/// - `3` (`135° / 315°`, opposite sign `Gx * Gy < 0`): compare against `(r - 1, c + 1)` and `(r + 1, c - 1)`.
///
/// Asymmetric strict/non-strict NMS (`mag > prev && mag >= next`, matching OpenCV's convention)
/// suppresses flat zero/constant regions while preserving single-pixel thin ridges on symmetric
/// two-pixel step edges instead of mutually suppressing both ridge pixels.
///
/// # Errors
///
/// Returns an error if `src` is empty or `low_threshold > high_threshold`
/// ([`RustCvError::InvalidDimensions`]), if `src` is not `U8`, or if `src.channels != 1`.
pub fn canny_into(
    src: &Mat,
    dst: &mut Mat,
    low_threshold: u8,
    high_threshold: u8,
    scratch: &mut ScratchBuf,
) -> Result<()> {
    const WEAK: u8 = 1;
    const STRONG: u8 = 2;

    validate_u8_single_channel(src, "canny")?;
    if low_threshold > high_threshold {
        return Err(RustCvError::InvalidDimensions(format!(
            "canny requires low_threshold ({low_threshold}) <= high_threshold ({high_threshold})"
        )));
    }

    let rows = src.rows as usize;
    let cols = src.cols as usize;

    // Images narrower than 3 pixels in either axis have no interior NMS neighborhood,
    // so they need no scratch space: return before the scratch-size limits below, which
    // would otherwise reject a long thin strip on 32-bit targets.
    if rows < 3 || cols < 3 {
        dst.ensure_size(src.rows, src.cols, 1, ElementType::U8)?;
        dst.color_space = src.color_space;
        dst.color_range = src.color_range;
        dst.data.fill(0);
        return Ok(());
    }

    let pixels = rows
        .checked_mul(cols)
        .ok_or_else(|| RustCvError::InvalidDimensions("canny: pixel count overflow".to_string()))?;
    if pixels > u32::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "canny: pixel count {pixels} exceeds 32-bit DFS index capacity"
        )));
    }
    let scratch_bytes = checked_scratch_bytes(pixels.checked_mul(8), "canny")?;

    let workspace = scratch.try_as_mut_slice(scratch_bytes)?;

    dst.ensure_size(src.rows, src.cols, 1, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let (buf_a, rest) = workspace.split_at_mut(pixels);
    let (buf_b, rest) = rest.split_at_mut(pixels);
    let (buf_mag, buf_stack) = rest.split_at_mut(pixels * 2);

    // ------------------------------------------------------------------------
    // Stage 1: 5×5 Separable Gaussian Smoothing (`src -> buf_a -> buf_b`)
    // ------------------------------------------------------------------------
    gaussian_horiz_5::<1>(src, buf_a, cols)?;
    gaussian_vert_5(buf_a, buf_b, rows, cols, cols);

    // ------------------------------------------------------------------------
    // Stage 2: 3×3 Sobel Gradients (`buf_b -> buf_mag (u16), buf_a (dir)`)
    // ------------------------------------------------------------------------
    // Every pixel (including the 1-pixel border) is computed so interior NMS reads fresh
    // neighbor magnitudes without stale bytes from prior ScratchBuf uses.
    let (mag_chunks, _) = buf_mag.as_chunks_mut::<2>();
    let dir_buf = buf_a;
    let last_r = rows - 1;
    let last_c = cols - 1;

    for r in 0..rows {
        let top = &buf_b[r.saturating_sub(1) * cols..(r.saturating_sub(1) + 1) * cols];
        let mid = &buf_b[r * cols..(r + 1) * cols];
        let bot = &buf_b[(r + 1).min(last_r) * cols..((r + 1).min(last_r) + 1) * cols];

        let row_off = r * cols;
        let mag_row = &mut mag_chunks[row_off..row_off + cols];
        let dir_row = &mut dir_buf[row_off..row_off + cols];

        // Left border (c = 0).
        {
            let (gx, gy) = sobel_3x3(
                top[0], top[0], top[1], mid[0], mid[1], bot[0], bot[0], bot[1],
            );
            let mag = (gx.abs() + gy.abs()) as u16;
            mag_row[0] = mag.to_ne_bytes();
            dir_row[0] = quantize_gradient_dir(gx, gy);
        }

        // Interior (c in 1..cols-1).
        for ((((m_slot, d_slot), t), m), b) in mag_row[1..last_c]
            .iter_mut()
            .zip(dir_row[1..last_c].iter_mut())
            .zip(top.windows(3))
            .zip(mid.windows(3))
            .zip(bot.windows(3))
        {
            let (gx, gy) = sobel_3x3(t[0], t[1], t[2], m[0], m[2], b[0], b[1], b[2]);
            let mag = (gx.abs() + gy.abs()) as u16;
            *m_slot = mag.to_ne_bytes();
            *d_slot = quantize_gradient_dir(gx, gy);
        }

        // Right border (c = cols - 1).
        {
            let (gx, gy) = sobel_3x3(
                top[last_c - 1],
                top[last_c],
                top[last_c],
                mid[last_c - 1],
                mid[last_c],
                bot[last_c - 1],
                bot[last_c],
                bot[last_c],
            );
            let mag = (gx.abs() + gy.abs()) as u16;
            mag_row[last_c] = mag.to_ne_bytes();
            dir_row[last_c] = quantize_gradient_dir(gx, gy);
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Non-Maximum Suppression + Double Thresholding (`-> dst.data`)
    // ------------------------------------------------------------------------
    let high = u16::from(high_threshold);
    let low = u16::from(low_threshold);

    // Explicitly zero top and bottom border rows so reused `dst` buffers never leak stale data.
    dst.data[0..cols].fill(0);
    dst.data[last_r * cols..rows * cols].fill(0);

    let (stack_slots, _) = buf_stack.as_chunks_mut::<4>();
    let mut sp: usize = 0;

    for r in 1..last_r {
        let row_off = r * cols;
        dst.data[row_off] = 0;
        dst.data[row_off + last_c] = 0;

        for c in 1..last_c {
            let idx = row_off + c;
            let mag = u16::from_ne_bytes(mag_chunks[idx]);
            if mag < low || mag == 0 {
                dst.data[idx] = 0;
                continue;
            }

            let (n1_idx, n2_idx) = match dir_buf[idx] {
                // 0° horizontal gradient: left vs right.
                0 => (idx - 1, idx + 1),
                // 45° diagonal gradient (Gx*Gy >= 0): up-left vs down-right.
                1 => (idx - cols - 1, idx + cols + 1),
                // 90° vertical gradient: up vs down.
                2 => (idx - cols, idx + cols),
                // 135° anti-diagonal gradient (Gx*Gy < 0): up-right vs down-left.
                _ => (idx - cols + 1, idx + cols - 1),
            };
            let n1 = u16::from_ne_bytes(mag_chunks[n1_idx]);
            let n2 = u16::from_ne_bytes(mag_chunks[n2_idx]);

            if mag > n1 && mag >= n2 {
                if mag >= high {
                    dst.data[idx] = STRONG;
                    stack_slots[sp] = (idx as u32).to_ne_bytes();
                    sp += 1;
                } else {
                    dst.data[idx] = WEAK;
                }
            } else {
                dst.data[idx] = 0;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: Hysteresis Connectivity via Iterative DFS Stack in `scratch`
    // ------------------------------------------------------------------------
    // Every pushed pixel lies strictly in the interior `1..rows-1 × 1..cols-1` because border
    // pixels are `0` (never `WEAK`), so all 8 neighbor offsets are guaranteed in-bounds.
    while sp > 0 {
        sp -= 1;
        let idx = u32::from_ne_bytes(stack_slots[sp]) as usize;
        let neighbors = [
            idx - cols - 1,
            idx - cols,
            idx - cols + 1,
            idx - 1,
            idx + 1,
            idx + cols - 1,
            idx + cols,
            idx + cols + 1,
        ];
        for nidx in neighbors {
            if dst.data[nidx] == WEAK {
                dst.data[nidx] = STRONG;
                stack_slots[sp] = (nidx as u32).to_ne_bytes();
                sp += 1;
            }
        }
    }

    // Final binary map: strong/promoted pixels become `255`, suppressed/unconnected become `0`.
    for px in &mut dst.data {
        *px = if *px == STRONG { 255 } else { 0 };
    }

    Ok(())
}

/// Quantizes Sobel gradient `(gx, gy)` into four `45°` orientation buckets (`0..=3`) using
/// Q14 fixed-point tangent thresholds without floating-point `atan2`.
///
/// - `tan(22.5°) = sqrt(2) - 1 ≈ 0.41421356 -> 6786 / 16384`
/// - `tan(67.5°) = sqrt(2) + 1 ≈ 2.41421356 -> 39554 / 16384`
///
/// Since `|gx|, |gy| <= 1020`, `1020 * 39554 = 40_345_080` fits comfortably in `i32`.
#[inline]
fn quantize_gradient_dir(gx: i32, gy: i32) -> u8 {
    const TAN225_Q14: i32 = 6786;
    const TAN675_Q14: i32 = 39554;

    let ax = gx.abs();
    let ay_q14 = gy.abs() << 14;

    if ay_q14 <= ax * TAN225_Q14 {
        0
    } else if ay_q14 >= ax * TAN675_Q14 {
        2
    } else if (gx ^ gy) >= 0 {
        1
    } else {
        3
    }
}
