//! Thresholding (Binary/Mean/Otsu), CLAHE local contrast enhancement, and false-color LUTs.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::error::{Result, RustCvError};

use super::{checked_scratch_bytes, validate_u8_single_channel, ColorMap, ThresholdType};

// ============================================================================
// Thresholding (Binary, Global Mean, and Otsu's Method)
// ============================================================================

/// Threshold a 1-channel `U8` grayscale image using [`ThresholdType`], returning `(dst, thresh)`
/// where `thresh` is the effective threshold value applied (including computed Mean or Otsu value).
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or not single-channel (`channels != 1`).
pub fn threshold(src: &Mat, kind: ThresholdType) -> Result<(Mat, u8)> {
    let mut dst = Mat::empty();
    let t = threshold_into(src, &mut dst, kind)?;
    Ok((dst, t))
}

/// Threshold a 1-channel `U8` grayscale image into `dst` and return the effective threshold applied.
///
/// ## Algorithm
///
/// All strategies produce a binary `{0, 255}` mask using the unified inclusive rule
/// `px >= thresh ? 255 : 0`:
/// - [`ThresholdType::Binary`]: uses the caller-supplied threshold directly.
/// - [`ThresholdType::Mean`]: computes the exact integer floor mean `sum / pixels`.
/// - [`ThresholdType::Otsu`]: builds a 256-bin stack histogram and maximizes between-class
///   variance `σ_B^2(t) = w_b(t) * w_f(t) * (μ_b(t) - μ_f(t))^2` separating background (`<= t`)
///   from foreground (`> t`). When adjacent thresholds tie across a contiguous empty valley
///   between bimodal peaks, only that contiguous plateau's integer midpoint is chosen (ignoring
///   disjoint secondary global optima on symmetric multimodal histograms) and incremented by `1`
///   so `px >= thresh` is identical to `px > t` with optimal margin between modes.
///
/// On uniform constant images—including all-black images where every pixel is `0`—both `Mean`
/// and `Otsu` yield the constant intensity itself (`0` for all-black), so `px >= thresh` maps
/// every pixel to `255`.
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or not single-channel (`channels != 1`).
pub fn threshold_into(src: &Mat, dst: &mut Mat, kind: ThresholdType) -> Result<u8> {
    validate_u8_single_channel(src, "threshold")?;

    let thresh = match kind {
        ThresholdType::Binary(t) => t,
        ThresholdType::Mean => {
            let mut sum = 0u64;
            for r in 0..src.rows {
                for &px in src.try_row_bytes(r)? {
                    sum += u64::from(px);
                }
            }
            let pixels = (src.rows as u64) * (src.cols as u64);
            (sum / pixels) as u8
        }
        ThresholdType::Otsu => compute_otsu_threshold(src)?,
    };

    dst.ensure_size(src.rows, src.cols, 1, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    for r in 0..src.rows {
        let src_row = src.try_row_bytes(r)?;
        let dst_row = dst.try_row_bytes_mut(r)?;
        for (&s, d) in src_row.iter().zip(dst_row.iter_mut()) {
            *d = if s >= thresh { 255 } else { 0 };
        }
    }

    Ok(thresh)
}

/// Computes the automatic Otsu threshold `thresh` such that `px >= thresh` separates the optimal
/// foreground class (`> t*`) from background (`<= t*`).
fn compute_otsu_threshold(src: &Mat) -> Result<u8> {
    let mut hist = [0u64; 256];
    for r in 0..src.rows {
        for &px in src.try_row_bytes(r)? {
            hist[usize::from(px)] += 1;
        }
    }

    let total = ((src.rows as u64) * (src.cols as u64)) as f64;
    let mut sum_total = 0.0_f64;
    let mut first_nonzero = 0u8;
    let mut seen_nonzero = false;

    for (i, &count) in hist.iter().enumerate() {
        if count > 0 {
            if !seen_nonzero {
                first_nonzero = i as u8;
                seen_nonzero = true;
            }
            sum_total += (i as f64) * (count as f64);
        }
    }

    let mut w_b = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut best_var = -1.0_f64;
    let mut best_plateau: Option<(usize, usize)> = None;

    for (t, &count) in hist.iter().enumerate().take(255) {
        w_b += count as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += (t as f64) * (count as f64);
        let mu_b = sum_b / w_b;
        let mu_f = (sum_total - sum_b) / w_f;
        let diff = mu_b - mu_f;
        let between_var = w_b * w_f * diff * diff;

        if between_var > best_var {
            best_var = between_var;
            best_plateau = Some((t, t));
        } else if between_var == best_var {
            if let Some((_, ref mut best_t_end)) = best_plateau {
                if t == *best_t_end + 1 && count == 0 {
                    // Extend only across empty zero-count valley bins immediately following the
                    // optimal plateau. Populated tied bins (e.g., middle mode on symmetric trimodal
                    // histograms) start a separate optimal valley and must not merge plateaus.
                    *best_t_end = t;
                }
            }
        }
    }

    // Uniform image: every pixel has the exact same intensity (`first_nonzero`).
    let Some((best_t_start, best_t_end)) = best_plateau else {
        return Ok(first_nonzero);
    };

    let split_t = ((best_t_start + best_t_end) / 2) as u8;
    // Convert `px > split_t` into the unified `px >= thresh` convention.
    Ok(split_t.saturating_add(1))
}

// ============================================================================
// CLAHE (Contrast Limited Adaptive Histogram Equalization)
// ============================================================================

/// Enhance local contrast on a 1-channel `U8` grayscale image using Contrast Limited Adaptive
/// Histogram Equalization (CLAHE).
///
/// `clip_limit` caps histogram bins relative to the average bin count per tile (`0.0` disables
/// clipping; typical values are `2.0..4.0`). `tile_grid_size` specifies `(tiles_x, tiles_y)`
/// (commonly `(8, 8)`).
///
/// # Errors
///
/// Returns an error if `src` is empty, `tile_grid_size` contains values `<= 0`, or `clip_limit`
/// is negative or non-finite ([`RustCvError::InvalidDimensions`]); if `src` is not `U8`; or if
/// `src.channels != 1`.
pub fn clahe(src: &Mat, clip_limit: f32, tile_grid_size: (i32, i32)) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    clahe_into(src, &mut dst, clip_limit, tile_grid_size, &mut scratch)?;
    Ok(dst)
}

/// Apply CLAHE local contrast enhancement into `dst`, storing per-tile CDF lookup tables inside
/// `scratch` for zero steady-state heap allocations.
///
/// ## Algorithm (Standard Fixed-256-Bin Zuiderveld / OpenCV CLAHE)
///
/// 1. **Per-tile clipped histograms over fixed `[0..=255]` domain**: Partitions the image into
///    `eff_tx × eff_ty` contiguous tiles (clamped to image dimensions so every tile is non-empty,
///    using `u64` partition arithmetic safe on 32-bit `wasm32`). For each tile, accumulates a
///    256-bin `[u64; 256]` stack histogram over the full `[0..=255]` intensity domain. When
///    `clip_limit > 0.0`, bins are clipped at
///    `limit = max(round(clip_limit * tile_pixels / 256.0), ceil(tile_pixels / 256))` and the
///    excess is redistributed uniformly across all 256 bins while preserving exact total mass
///    `sum(hist) == tile_pixels` (`clip_limit == 0.0` disables clipping).
/// 2. **Direct CDF mapping**: Maps each tile's cumulative histogram directly into `[0..=255]` via
///    `round(cdf * 255 / tile_pixels)` without global `[min, max]` shrinking or `cdf_min`
///    subtraction, writing the resulting `eff_tx * eff_ty * 256`-byte LUT table into `scratch`.
///    Operating strictly on the fixed 256-bin domain bounds local contrast amplification to at most
///    `clip_limit` (preventing noise explosion on flat scenes) and guarantees zero single-outlier
///    flicker across video frames because an isolated outlier pixel cannot shift distant tiles.
/// 3. **Seamless bilinear interpolation**: Maps each output pixel `(x, y)` by bilinearly
///    interpolating the LUT responses of the 4 nearest tile centers, clamping tile indices at
///    image borders so edges and corners transition smoothly without block seams.
///
/// # Errors
///
/// Returns the same validation and allocation errors as [`clahe`], plus
/// [`RustCvError::MemoryLimitExceeded`] if `tiles_x * tiles_y > 65_536` (`16 MiB` LUT cap).
pub fn clahe_into(
    src: &Mat,
    dst: &mut Mat,
    clip_limit: f32,
    tile_grid_size: (i32, i32),
    scratch: &mut ScratchBuf,
) -> Result<()> {
    // Each tile requires a 256-byte CDF LUT in `ScratchBuf`, so `65_536` tiles (e.g. `256x256`)
    // bounds LUT scratch memory to `16 MiB` and prevents `256x` memory amplification DoS.
    const MAX_CLAHE_TILES: usize = 65_536;

    validate_u8_single_channel(src, "clahe")?;

    let (tiles_x, tiles_y) = tile_grid_size;
    if tiles_x < 1 || tiles_y < 1 {
        return Err(RustCvError::InvalidDimensions(format!(
            "clahe requires tile_grid_size >= (1, 1), got ({tiles_x}, {tiles_y})"
        )));
    }
    if (tiles_x as usize)
        .checked_mul(tiles_y as usize)
        .is_none_or(|tiles| tiles > MAX_CLAHE_TILES)
    {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "clahe tile_grid_size ({tiles_x}x{tiles_y}) exceeds maximum {MAX_CLAHE_TILES} tiles"
        )));
    }
    if !clip_limit.is_finite() || clip_limit < 0.0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "clahe requires finite non-negative clip_limit, got {clip_limit}"
        )));
    }

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let eff_tx = (tiles_x as usize).min(cols);
    let eff_ty = (tiles_y as usize).min(rows);

    let lut_bytes = checked_scratch_bytes(
        eff_tx
            .checked_mul(eff_ty)
            .and_then(|tiles| tiles.checked_mul(256)),
        "clahe",
    )?;

    let luts = scratch.try_as_mut_slice(lut_bytes)?;

    dst.ensure_size(src.rows, src.cols, 1, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let rows_u64 = rows as u64;
    let cols_u64 = cols as u64;
    let eff_tx_u64 = eff_tx as u64;
    let eff_ty_u64 = eff_ty as u64;
    let total_tiles = eff_tx * eff_ty;
    let src_data = src.data.as_slice();
    let src_step = src.step;

    // Stage 1: build one 256-entry CDF LUT per tile in parallel directly into `scratch` using
    // 4-bank stack histograms (`4 KiB` per thread, 0 heap allocs) to break store-forwarding stalls.
    crate::core::parallel::for_each_tile_chunk_mut(
        luts,
        total_tiles,
        256,
        rows.saturating_mul(cols),
        |tile_start, lut_chunk| {
            let (tile_luts, _) = lut_chunk.as_chunks_mut::<256>();
            for (local_t, tile_lut) in tile_luts.iter_mut().enumerate() {
                let tile_idx = tile_start + local_t;
                let gy = tile_idx / eff_tx;
                let gx = tile_idx % eff_tx;

                let y0 = ((gy as u64 * rows_u64) / eff_ty_u64) as usize;
                let y1 = (((gy as u64 + 1) * rows_u64) / eff_ty_u64) as usize;
                let x0 = ((gx as u64 * cols_u64) / eff_tx_u64) as usize;
                let x1 = (((gx as u64 + 1) * cols_u64) / eff_tx_u64) as usize;
                let tile_w = x1 - x0;

                let mut hist = [0u64; 256];
                accumulate_tile_hist_4bank(src_data, src_step, y0, y1, x0, x1, &mut hist);

                let tile_pixels = (tile_w as u64) * ((y1 - y0) as u64);

                // Iterative contrast limiting + uniform excess redistribution across all 256 bins.
                if clip_limit > 0.0 {
                    let min_limit = tile_pixels.div_ceil(256);
                    let raw_limit =
                        (f64::from(clip_limit) * (tile_pixels as f64) / 256.0).round() as u64;
                    let limit = raw_limit.max(min_limit);
                    clip_and_redistribute(&mut hist, limit);
                }

                // Map cumulative histogram directly into `[0..=255]`.
                build_tile_cdf_lut(&hist, tile_pixels, tile_lut);
            }
        },
    );

    // Stage 2: seamless bilinear tile-LUT interpolation across coarse parallel row stripes.
    // Fast path for a single tile (`eff_tx == 1 && eff_ty == 1`): pure SIMD LUT remap.
    let luts_ro: &[u8] = &*luts;
    if eff_tx == 1 && eff_ty == 1 {
        let single_lut: &[u8; 256] = luts_ro[..256].try_into().unwrap();
        let packed_src = src_step == cols;
        crate::core::parallel::for_each_uniform_row_stripe_mut(
            &mut dst.data,
            rows,
            cols,
            cols,
            |r_start, chunk| {
                if packed_src {
                    let src_start = r_start * cols;
                    crate::simd::lut_remap_u8_row(
                        &src_data[src_start..src_start + chunk.len()],
                        chunk,
                        single_lut,
                    );
                } else {
                    for (local_r, dst_row) in chunk.chunks_exact_mut(cols).enumerate() {
                        let off = (r_start + local_r) * src_step;
                        crate::simd::lut_remap_u8_row(
                            &src_data[off..off + cols],
                            dst_row,
                            single_lut,
                        );
                    }
                }
            },
        );
        return Ok(());
    }

    // Stack-resident horizontal tile interpolation table (`12 KiB` stack, 0 heap allocs):
    // `eff_tx <= MAX_CLAHE_TILES (65_536)` guarantees `gx0, gx1 <= 65_535` fit in `u16`, and
    // Q12 weights `wx_q12 ∈ 0..=4096` satisfy `255 * 4096^2 + 2^23 = 4_286_578_688 <= u32::MAX`.
    const CLAHE_X_BLOCK: usize = 2048;
    let eff_tx_f = eff_tx as f64;
    let eff_ty_f = eff_ty as f64;
    let cols_f = cols as f64;
    let rows_f = rows as f64;
    let max_gx = (eff_tx - 1) as f64;
    let max_gy = (eff_ty - 1) as f64;

    if cols <= CLAHE_X_BLOCK {
        // Common path (up to 1080p/2K): compute horizontal tile LUTs ONCE and share read-only
        // across all worker threads.
        let mut gx0_buf = [0u16; CLAHE_X_BLOCK];
        let mut gx1_buf = [0u16; CLAHE_X_BLOCK];
        let mut wx_buf = [0u16; CLAHE_X_BLOCK];
        fill_clahe_x_block(
            0,
            cols,
            eff_tx,
            eff_tx_f,
            cols_f,
            max_gx,
            &mut gx0_buf[..cols],
            &mut gx1_buf[..cols],
            &mut wx_buf[..cols],
        );
        let gx0_ro = &gx0_buf[..cols];
        let gx1_ro = &gx1_buf[..cols];
        let wx_ro = &wx_buf[..cols];

        crate::core::parallel::for_each_uniform_row_stripe_mut(
            &mut dst.data,
            rows,
            cols,
            cols,
            |y_start, chunk| {
                for (local_y, dst_row) in chunk.chunks_exact_mut(cols).enumerate() {
                    let y = y_start + local_y;
                    let src_off = y * src_step;
                    let src_row = &src_data[src_off..src_off + cols];
                    clahe_interpolate_row_span(
                        src_row, dst_row, luts_ro, eff_tx, eff_ty, eff_ty_f, rows_f, max_gy, y,
                        gx0_ro, gx1_ro, wx_ro,
                    );
                }
            },
        );
    } else {
        // Ultra-wide path (`cols > 2048`, e.g. 4K/8K): process 2048-pixel column blocks per
        // stripe using stripe-local stack tables (0 heap allocs, L1-cache friendly).
        crate::core::parallel::for_each_uniform_row_stripe_mut(
            &mut dst.data,
            rows,
            cols,
            cols,
            |y_start, chunk| {
                let mut gx0_buf = [0u16; CLAHE_X_BLOCK];
                let mut gx1_buf = [0u16; CLAHE_X_BLOCK];
                let mut wx_buf = [0u16; CLAHE_X_BLOCK];
                let mut bx = 0usize;
                while bx < cols {
                    let bx_end = (bx + CLAHE_X_BLOCK).min(cols);
                    let blen = bx_end - bx;
                    fill_clahe_x_block(
                        bx,
                        bx_end,
                        eff_tx,
                        eff_tx_f,
                        cols_f,
                        max_gx,
                        &mut gx0_buf[..blen],
                        &mut gx1_buf[..blen],
                        &mut wx_buf[..blen],
                    );
                    for (local_y, dst_row) in chunk.chunks_exact_mut(cols).enumerate() {
                        let y = y_start + local_y;
                        let src_off = y * src_step + bx;
                        clahe_interpolate_row_span(
                            &src_data[src_off..src_off + blen],
                            &mut dst_row[bx..bx_end],
                            luts_ro,
                            eff_tx,
                            eff_ty,
                            eff_ty_f,
                            rows_f,
                            max_gy,
                            y,
                            &gx0_buf[..blen],
                            &gx1_buf[..blen],
                            &wx_buf[..blen],
                        );
                    }
                    bx = bx_end;
                }
            },
        );
    }

    Ok(())
}

/// Accumulates a tile rectangle `[y0..y1) × [x0..x1)` into `hist` using 4-bank `u32` stack
/// unrolling (`4 KiB` stack, 0 heap allocs) with periodic overflow-safe flush to `u64`.
#[inline]
fn accumulate_tile_hist_4bank(
    src_data: &[u8],
    src_step: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    hist: &mut [u64; 256],
) {
    let tile_w = x1 - x0;
    let max_rows_per_flush = (u32::MAX as usize / tile_w.max(1)).max(1);
    let mut b0 = [0u32; 256];
    let mut b1 = [0u32; 256];
    let mut b2 = [0u32; 256];
    let mut b3 = [0u32; 256];
    let mut y = y0;

    while y < y1 {
        let flush_end = y.saturating_add(max_rows_per_flush).min(y1);
        for row_idx in y..flush_end {
            let off = row_idx * src_step + x0;
            let row = &src_data[off..off + tile_w];
            let (quads, rem) = row.as_chunks::<4>();
            for &[p0, p1, p2, p3] in quads {
                b0[usize::from(p0)] += 1;
                b1[usize::from(p1)] += 1;
                b2[usize::from(p2)] += 1;
                b3[usize::from(p3)] += 1;
            }
            for &px in rem {
                b0[usize::from(px)] += 1;
            }
        }
        for i in 0..256 {
            hist[i] += u64::from(b0[i]) + u64::from(b1[i]) + u64::from(b2[i]) + u64::from(b3[i]);
        }
        if flush_end < y1 {
            b0.fill(0);
            b1.fill(0);
            b2.fill(0);
            b3.fill(0);
        }
        y = flush_end;
    }
}

/// Precomputes horizontal tile indices `(gx0, gx1)` and Q12 weights `wx_q12 ∈ 0..=4096` for
/// columns `x_start..x_end`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_clahe_x_block(
    x_start: usize,
    x_end: usize,
    eff_tx: usize,
    eff_tx_f: f64,
    cols_f: f64,
    max_gx: f64,
    gx0_out: &mut [u16],
    gx1_out: &mut [u16],
    wx_out: &mut [u16],
) {
    let last_gx = eff_tx - 1;
    for (idx, x) in (x_start..x_end).enumerate() {
        let gx_f = (((x as f64) + 0.5) * eff_tx_f / cols_f - 0.5).clamp(0.0, max_gx);
        let gx0 = gx_f.floor() as usize;
        let gx1 = (gx0 + 1).min(last_gx);
        let wx = gx_f - (gx0 as f64);
        gx0_out[idx] = gx0 as u16;
        gx1_out[idx] = gx1 as u16;
        wx_out[idx] = (wx * 4096.0 + 0.5) as u16;
    }
}

/// Bilinearly interpolates a horizontal span of row `y` across its 4 nearest tile CDF LUTs in
/// pure 32-bit Q12 integer arithmetic, grouping runs of constant `(gx0, gx1)` to hoist the 4
/// 256-byte LUT slice references outside the inner pixel loop.
#[inline]
#[allow(clippy::too_many_arguments)]
fn clahe_interpolate_row_span(
    src_span: &[u8],
    dst_span: &mut [u8],
    luts: &[u8],
    eff_tx: usize,
    eff_ty: usize,
    eff_ty_f: f64,
    rows_f: f64,
    max_gy: f64,
    y: usize,
    gx0_slice: &[u16],
    gx1_slice: &[u16],
    wx_slice: &[u16],
) {
    let gy_f = (((y as f64) + 0.5) * eff_ty_f / rows_f - 0.5).clamp(0.0, max_gy);
    let gy0 = gy_f.floor() as usize;
    let gy1 = (gy0 + 1).min(eff_ty - 1);
    let wy_q12 = ((gy_f - (gy0 as f64)) * 4096.0 + 0.5) as u32;
    let iwy_q12 = 4096u32 - wy_q12;
    let row_lut0 = gy0 * eff_tx;
    let row_lut1 = gy1 * eff_tx;
    let len = src_span.len();

    let mut x = 0usize;
    while x < len {
        let g0 = gx0_slice[x];
        let g1 = gx1_slice[x];
        let mut run_end = x + 1;
        while run_end < len && gx0_slice[run_end] == g0 && gx1_slice[run_end] == g1 {
            run_end += 1;
        }

        let g0_u = usize::from(g0);
        let g1_u = usize::from(g1);
        let lut00: &[u8; 256] = luts[(row_lut0 + g0_u) * 256..(row_lut0 + g0_u + 1) * 256]
            .try_into()
            .unwrap();
        let lut10: &[u8; 256] = luts[(row_lut1 + g0_u) * 256..(row_lut1 + g0_u + 1) * 256]
            .try_into()
            .unwrap();

        if g0 == g1 {
            if gy0 == gy1 {
                crate::simd::lut_remap_u8_row(
                    &src_span[x..run_end],
                    &mut dst_span[x..run_end],
                    lut00,
                );
            } else {
                for (&s, d) in src_span[x..run_end].iter().zip(&mut dst_span[x..run_end]) {
                    let v = usize::from(s);
                    let acc = u32::from(lut00[v]) * iwy_q12 + u32::from(lut10[v]) * wy_q12;
                    *d = ((acc + 2048) >> 12) as u8;
                }
            }
        } else {
            let lut01: &[u8; 256] = luts[(row_lut0 + g1_u) * 256..(row_lut0 + g1_u + 1) * 256]
                .try_into()
                .unwrap();
            if gy0 == gy1 {
                for ((&s, &wx_u16), d) in src_span[x..run_end]
                    .iter()
                    .zip(&wx_slice[x..run_end])
                    .zip(&mut dst_span[x..run_end])
                {
                    let v = usize::from(s);
                    let wx = u32::from(wx_u16);
                    let iwx = 4096u32 - wx;
                    let acc = u32::from(lut00[v]) * iwx + u32::from(lut01[v]) * wx;
                    *d = ((acc + 2048) >> 12) as u8;
                }
            } else {
                let lut11: &[u8; 256] = luts[(row_lut1 + g1_u) * 256..(row_lut1 + g1_u + 1) * 256]
                    .try_into()
                    .unwrap();
                for ((&s, &wx_u16), d) in src_span[x..run_end]
                    .iter()
                    .zip(&wx_slice[x..run_end])
                    .zip(&mut dst_span[x..run_end])
                {
                    let v = usize::from(s);
                    let wx = u32::from(wx_u16);
                    let iwx = 4096u32 - wx;
                    let top = u32::from(lut00[v]) * iwx + u32::from(lut01[v]) * wx;
                    let bot = u32::from(lut10[v]) * iwx + u32::from(lut11[v]) * wx;
                    let acc = top * iwy_q12 + bot * wy_q12;
                    *d = ((acc + (1u32 << 23)) >> 24) as u8;
                }
            }
        }

        x = run_end;
    }
}

/// Clips histogram bins exceeding `limit` and iteratively redistributes the clipped excess
/// uniformly across all 256 bins while preserving exact total mass (`sum(bins)`).
///
/// Caller guarantees `256 * limit >= sum(bins)`, ensuring strict monotonic convergence.
fn clip_and_redistribute(bins: &mut [u64; 256], limit: u64) {
    const SPAN: u64 = 256;
    let mut excess = 0u64;

    for bin in bins.iter_mut() {
        if *bin > limit {
            excess += *bin - limit;
            *bin = limit;
        }
    }

    while excess > 0 {
        let avg_inc = excess / SPAN;
        if avg_inc > 0 {
            let mut rem = excess % SPAN;
            for bin in bins.iter_mut() {
                let room = limit - *bin;
                if avg_inc <= room {
                    *bin += avg_inc;
                } else {
                    *bin = limit;
                    rem += avg_inc - room;
                }
            }
            excess = rem;
        } else {
            // Fewer than 256 excess pixels remain: spread evenly across bins with room.
            let step = (SPAN / excess).max(1) as usize;
            let mut offset = 0usize;
            while excess > 0 {
                let mut i = offset;
                while i < 256 && excess > 0 {
                    if bins[i] < limit {
                        bins[i] += 1;
                        excess -= 1;
                    }
                    i += step;
                }
                offset = (offset + 1) % step;
            }
        }
    }
}

/// Converts a 256-bin histogram (`sum == tile_pixels`) directly into a `[0..=255]` CDF LUT
/// via `round(cdf * 255 / tile_pixels)` without `cdf_min` subtraction.
fn build_tile_cdf_lut(hist: &[u64; 256], tile_pixels: u64, tile_lut: &mut [u8]) {
    let denom = u128::from(tile_pixels);
    let half_denom = denom / 2;
    let mut cdf = 0u64;
    for (v, entry) in tile_lut.iter_mut().enumerate() {
        cdf += hist[v];
        let num = u128::from(cdf) * 255 + half_denom;
        *entry = (num / denom).min(255) as u8;
    }
}

// ============================================================================
// False-Color Lookup Tables (Jet & Inferno, BGR Order)
// ============================================================================

/// Evaluates one piecewise-linear trapezoidal Jet channel at intensity `v ∈ [0, 255]`
/// centered at `center_q2` (`510` for Blue, `1020` for Green, `1530` for Red).
///
/// Formula: `clamp(1.5 - |4 * (v / 255) - c|, 0, 1) * 255` evaluated in exact integer arithmetic
/// scaled by `2`: `clamp(765 - |8 * v - center_q2|, 0, 510) / 2` (rounded half-up).
const fn jet_channel(v: i32, center_q2: i32) -> u8 {
    let mut diff = 8 * v - center_q2;
    if diff < 0 {
        diff = -diff;
    }
    let mut raw = 765 - diff;
    if raw < 0 {
        raw = 0;
    } else if raw > 510 {
        raw = 510;
    }
    ((raw + 1) / 2) as u8
}

/// Builds the 256-entry OpenCV/MATLAB Jet colormap in BGR `[B, G, R]` channel order at compile time.
const fn build_jet_lut() -> [[u8; 3]; 256] {
    let mut lut = [[0u8; 3]; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as i32;
        let b = jet_channel(v, 510);
        let g = jet_channel(v, 1020);
        let r = jet_channel(v, 1530);
        lut[i] = [b, g, r];
        i += 1;
    }
    lut
}

/// Builds the 256-entry perceptually uniform Matplotlib/OpenCV Inferno colormap in BGR `[B, G, R]`
/// order at compile time by piecewise-linear interpolation between the 9 official Inferno stops.
const fn build_inferno_lut() -> [[u8; 3]; 256] {
    // Official Matplotlib Inferno control stops: (index, [R, G, B]).
    const STOPS: [(usize, [u8; 3]); 9] = [
        (0, [0, 0, 4]),
        (32, [31, 12, 72]),
        (64, [85, 15, 109]),
        (96, [136, 34, 106]),
        (128, [186, 54, 85]),
        (160, [227, 89, 51]),
        (192, [249, 140, 10]),
        (224, [249, 201, 50]),
        (255, [252, 255, 164]),
    ];

    let mut lut = [[0u8; 3]; 256];
    let mut seg = 0usize;
    while seg < STOPS.len() - 1 {
        let (x0, c0) = STOPS[seg];
        let (x1, c1) = STOPS[seg + 1];
        let span = (x1 - x0) as i32;
        let mut x = x0;
        while x <= x1 {
            let t = (x - x0) as i32;
            let r = (c0[0] as i32 * (span - t) + c1[0] as i32 * t + span / 2) / span;
            let g = (c0[1] as i32 * (span - t) + c1[1] as i32 * t + span / 2) / span;
            let b = (c0[2] as i32 * (span - t) + c1[2] as i32 * t + span / 2) / span;
            // Store in OpenCV-convention BGR order.
            lut[x] = [b as u8, g as u8, r as u8];
            x += 1;
        }
        seg += 1;
    }
    lut
}

/// Compile-time 256-entry Jet lookup table in BGR `[B, G, R]` order.
const JET_LUT: [[u8; 3]; 256] = build_jet_lut();

/// Compile-time 256-entry Inferno lookup table in BGR `[B, G, R]` order.
const INFERNO_LUT: [[u8; 3]; 256] = build_inferno_lut();

/// Map a 1-channel `U8` grayscale intensity image through a 256-entry false-color [`ColorMap`]
/// LUT, returning a 3-channel BGR [`Mat`].
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or not single-channel (`channels != 1`).
pub fn apply_color_map(src: &Mat, colormap: ColorMap) -> Result<Mat> {
    let mut dst = Mat::empty();
    apply_color_map_into(src, &mut dst, colormap)?;
    Ok(dst)
}

/// Map a 1-channel `U8` grayscale intensity image into a 3-channel BGR `dst` using a 256-entry
/// false-color [`ColorMap`] LUT with zero steady-state heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8`, or not single-channel (`channels != 1`).
pub fn apply_color_map_into(src: &Mat, dst: &mut Mat, colormap: ColorMap) -> Result<()> {
    validate_u8_single_channel(src, "apply_color_map")?;

    dst.ensure_size(src.rows, src.cols, 3, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let lut: &[[u8; 3]; 256] = match colormap {
        ColorMap::Jet => &JET_LUT,
        ColorMap::Inferno => &INFERNO_LUT,
    };

    for r in 0..src.rows {
        let src_row = src.try_row_bytes(r)?;
        let dst_row = dst.try_row_bytes_mut(r)?;
        let (dst_px, _) = dst_row.as_chunks_mut::<3>();
        for (&gray, out_px) in src_row.iter().zip(dst_px.iter_mut()) {
            *out_px = lut[usize::from(gray)];
        }
    }

    Ok(())
}
