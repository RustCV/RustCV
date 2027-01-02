//! 256-bin intensity histograms and global histogram equalization ([`calc_hist`],
//! [`calc_hist_into`], [`calc_hist_channel_into`], [`calc_hist_view`], [`calc_hist_view_into`],
//! [`calc_hist_view_channel_into`], [`equalize_hist`], [`equalize_hist_into`]).
//!
//! ## Design & Implementation Notes
//!
//! - **Stack-only zero-allocation workspace**: Both the `[u32; 256]` histogram (`1 KiB`) and the
//!   `[u64; 256]` / `[u8; 256]` equalization tables (`2.25 KiB`) live entirely on the stack,
//!   requiring no [`crate::ScratchBuf`] and performing **0 heap allocations** in `*_into` paths.
//! - **Strong exception safety**: Every `*_into` entry point completes all dimension, channel,
//!   layout, stride, and buffer-length checks before zeroing `hist` or resizing `dst`.
//! - **Exact OpenCV `cv::equalizeHist` parity**: Uses exact integer half-up rounding in `u128`
//!   (`((cdf[i] - cdf_min) * 255 + denom / 2) / denom`) so high-resolution images never overflow,
//!   and preserves uniform/constant images untouched (`cdf_min == total`).
//! - **Stride & ROI awareness**: Iterates row-by-row over active pixels (`0..cols`), safely
//!   ignoring trailing row padding on strided [`Mat`] and zero-copy [`MatView`] ROIs.

use crate::core::mat::{ElementType, Mat, MatView};
use crate::error::{Result, RustCvError};

/// Accumulates one active scanline's selected `channel` across four independent 256-bin stack
/// banks (`b0..b3`), breaking store-to-load forwarding stalls on consecutive equal-intensity
/// pixels in natural images (`4 KiB` stack workspace, 0 heap allocations).
#[inline]
fn accumulate_row_4bank(
    row: &[u8],
    channels: u8,
    channel: u8,
    b0: &mut [u32; 256],
    b1: &mut [u32; 256],
    b2: &mut [u32; 256],
    b3: &mut [u32; 256],
) {
    let ch = usize::from(channel);
    match channels {
        1 => {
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
        3 => {
            let (pixels, _) = row.as_chunks::<3>();
            let (quads, rem) = pixels.as_chunks::<4>();
            for &[p0, p1, p2, p3] in quads {
                b0[usize::from(p0[ch])] += 1;
                b1[usize::from(p1[ch])] += 1;
                b2[usize::from(p2[ch])] += 1;
                b3[usize::from(p3[ch])] += 1;
            }
            for px in rem {
                b0[usize::from(px[ch])] += 1;
            }
        }
        4 => {
            let (pixels, _) = row.as_chunks::<4>();
            let (quads, rem) = pixels.as_chunks::<4>();
            for &[p0, p1, p2, p3] in quads {
                b0[usize::from(p0[ch])] += 1;
                b1[usize::from(p1[ch])] += 1;
                b2[usize::from(p2[ch])] += 1;
                b3[usize::from(p3[ch])] += 1;
            }
            for px in rem {
                b0[usize::from(px[ch])] += 1;
            }
        }
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }
}

/// Merges four `u32` histogram banks into `hist` (exact when total pixels `<= u32::MAX`).
#[inline]
fn merge_4bank_u32(
    b0: &[u32; 256],
    b1: &[u32; 256],
    b2: &[u32; 256],
    b3: &[u32; 256],
    hist: &mut [u32; 256],
) {
    for i in 0..256 {
        hist[i] = b0[i] + b1[i] + b2[i] + b3[i];
    }
}

/// Accumulates rows `[r_start, r_end)` of a single-channel `U8` buffer into `out: &mut [u64; 256]`
/// using 4-bank `u32` stack unrolling, flushing periodically so `u32` banks never overflow even
/// on hypothetical `> 4 GP` images.
#[inline]
fn accumulate_gray_rows_4bank_u64(
    src_data: &[u8],
    src_step: usize,
    cols: usize,
    r_start: usize,
    r_end: usize,
    out: &mut [u64; 256],
) {
    // Each row contributes at most `cols` increments across all 4 banks (`cols <= i32::MAX < u32::MAX`).
    let max_rows_per_flush = (u32::MAX as usize / cols.max(1)).max(1);
    let mut b0 = [0u32; 256];
    let mut b1 = [0u32; 256];
    let mut b2 = [0u32; 256];
    let mut b3 = [0u32; 256];
    let mut r = r_start;

    while r < r_end {
        let flush_end = r.saturating_add(max_rows_per_flush).min(r_end);
        for row_idx in r..flush_end {
            let off = row_idx * src_step;
            let row = &src_data[off..off + cols];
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
            out[i] += u64::from(b0[i]) + u64::from(b1[i]) + u64::from(b2[i]) + u64::from(b3[i]);
        }
        if flush_end < r_end {
            b0.fill(0);
            b1.fill(0);
            b2.fill(0);
            b3.fill(0);
        }
        r = flush_end;
    }
}

/// Validates that `rows * cols` does not exceed `u32::MAX` so `[u32; 256]` histogram bins can
/// never overflow even on constant images.
fn validate_hist_pixel_count(rows: i32, cols: i32, op: &str) -> Result<()> {
    let total_pixels = (rows as u64).saturating_mul(cols as u64);
    if total_pixels > u64::from(u32::MAX) {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: image pixel count ({total_pixels}) exceeds u32::MAX histogram bin capacity"
        )));
    }
    Ok(())
}

/// Compute the 256-bin intensity histogram of a single-channel `U8` [`Mat`].
///
/// # Errors
///
/// Returns an error if `src` is empty, has more than `u32::MAX` pixels, is not `U8` / `Hwc`,
/// is not single-channel, or has a truncated backing buffer.
pub fn calc_hist(src: &Mat) -> Result<[u32; 256]> {
    let mut hist = [0u32; 256];
    calc_hist_into(src, &mut hist)?;
    Ok(hist)
}

/// Compute the 256-bin intensity histogram of a single-channel `U8` [`Mat`] into `hist`
/// with zero heap allocations.
///
/// Any prior counts in `hist` are overwritten on success; `hist` is left untouched if validation
/// fails.
///
/// # Errors
///
/// Returns an error without modifying `hist` if `src` fails validation.
pub fn calc_hist_into(src: &Mat, hist: &mut [u32; 256]) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "calc_hist: source Mat is empty".to_string(),
        ));
    }
    src.validate_hwc("calc_hist")?;
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "calc_hist requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if src.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: src.channels,
        });
    }
    calc_hist_channel_into(src, 0, hist)
}

/// Compute the 256-bin intensity histogram for a single `channel` (`0..src.channels`) of a
/// `1`, `3`, or `4`-channel `U8` interleaved [`Mat`] into `hist` with zero heap allocations.
///
/// Any prior counts in `hist` are overwritten on success; `hist` is left untouched if validation
/// fails.
///
/// # Errors
///
/// Returns an error without modifying `hist` if `src` fails validation or `channel >= src.channels`.
pub fn calc_hist_channel_into(src: &Mat, channel: u8, hist: &mut [u32; 256]) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "calc_hist: source Mat is empty".to_string(),
        ));
    }
    src.validate_hwc("calc_hist")?;
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "calc_hist requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if !matches!(src.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: src.channels,
        });
    }
    if channel >= src.channels {
        return Err(RustCvError::UnsupportedChannels {
            expected: format!("channel index < {}", src.channels),
            actual: channel,
        });
    }
    validate_hist_pixel_count(src.rows, src.cols, "calc_hist")?;
    let expected_row_len = (src.cols as usize)
        .checked_mul(src.pixel_bytes())
        .ok_or_else(|| {
            RustCvError::InvalidDimensions("calc_hist: row byte width overflow".to_string())
        })?;
    if src.step < expected_row_len {
        return Err(RustCvError::InvalidDimensions(format!(
            "calc_hist: row stride ({}) is smaller than active row width ({expected_row_len})",
            src.step
        )));
    }
    let _ = src.try_row_bytes(src.rows - 1)?;

    // All input validation has passed; accumulate across 4 stack banks (`4 KiB`, 0 heap allocs)
    // over only active columns (ignoring trailing stride padding), then merge into `hist`.
    let mut b0 = [0u32; 256];
    let mut b1 = [0u32; 256];
    let mut b2 = [0u32; 256];
    let mut b3 = [0u32; 256];
    for r in 0..src.rows {
        let row = src.try_row_bytes(r)?;
        accumulate_row_4bank(
            row,
            src.channels,
            channel,
            &mut b0,
            &mut b1,
            &mut b2,
            &mut b3,
        );
    }
    merge_4bank_u32(&b0, &b1, &b2, &b3, hist);
    Ok(())
}

/// Compute the 256-bin intensity histogram of a single-channel `U8` zero-copy [`MatView`] ROI.
///
/// # Errors
///
/// Returns an error if `view` is empty, has more than `u32::MAX` pixels, is not `U8`,
/// or is not single-channel.
pub fn calc_hist_view(view: &MatView<'_>) -> Result<[u32; 256]> {
    let mut hist = [0u32; 256];
    calc_hist_view_into(view, &mut hist)?;
    Ok(hist)
}

/// Compute the 256-bin intensity histogram of a single-channel `U8` zero-copy [`MatView`] ROI
/// into `hist` with zero heap allocations.
///
/// Any prior counts in `hist` are overwritten on success; `hist` is left untouched if validation
/// fails.
///
/// # Errors
///
/// Returns an error without modifying `hist` if `view` fails validation.
pub fn calc_hist_view_into(view: &MatView<'_>, hist: &mut [u32; 256]) -> Result<()> {
    if view.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "calc_hist_view: source MatView is empty".to_string(),
        ));
    }
    if view.elem_type() != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "calc_hist_view requires ElementType::U8, got {:?}",
            view.elem_type()
        )));
    }
    if view.channels() != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: view.channels(),
        });
    }
    calc_hist_view_channel_into(view, 0, hist)
}

/// Compute the 256-bin intensity histogram for `channel` (`0..view.channels()`) of a `1`, `3`,
/// or `4`-channel `U8` zero-copy [`MatView`] ROI into `hist` with zero heap allocations.
///
/// Any prior counts in `hist` are overwritten on success; `hist` is left untouched if validation
/// fails.
///
/// # Errors
///
/// Returns an error without modifying `hist` if `view` fails validation or `channel >= view.channels()`.
pub fn calc_hist_view_channel_into(
    view: &MatView<'_>,
    channel: u8,
    hist: &mut [u32; 256],
) -> Result<()> {
    if view.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "calc_hist_view: source MatView is empty".to_string(),
        ));
    }
    if view.elem_type() != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "calc_hist_view requires ElementType::U8, got {:?}",
            view.elem_type()
        )));
    }
    if !matches!(view.channels(), 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: view.channels(),
        });
    }
    if channel >= view.channels() {
        return Err(RustCvError::UnsupportedChannels {
            expected: format!("channel index < {}", view.channels()),
            actual: channel,
        });
    }
    validate_hist_pixel_count(view.rows(), view.cols(), "calc_hist_view")?;

    let expected_row_len = (view.cols() as usize)
        .checked_mul(view.pixel_bytes())
        .ok_or_else(|| {
            RustCvError::InvalidDimensions("calc_hist_view: row byte width overflow".to_string())
        })?;
    if view.step() < expected_row_len {
        return Err(RustCvError::InvalidDimensions(format!(
            "calc_hist_view: row stride ({}) is smaller than active row width ({expected_row_len})",
            view.step()
        )));
    }
    if view.row_bytes(view.rows() - 1).len() != expected_row_len {
        return Err(RustCvError::InvalidDimensions(
            "calc_hist_view: backing view buffer is truncated".to_string(),
        ));
    }

    let mut b0 = [0u32; 256];
    let mut b1 = [0u32; 256];
    let mut b2 = [0u32; 256];
    let mut b3 = [0u32; 256];
    for r in 0..view.rows() {
        let row = view.row_bytes(r);
        accumulate_row_4bank(
            row,
            view.channels(),
            channel,
            &mut b0,
            &mut b1,
            &mut b2,
            &mut b3,
        );
    }
    merge_4bank_u32(&b0, &b1, &b2, &b3, hist);
    Ok(())
}

/// Globally equalize the histogram of a single-channel `U8` [`Mat`], returning a newly
/// allocated tightly packed [`Mat`].
///
/// Matches OpenCV `cv::equalizeHist`: builds a 256-entry cumulative distribution function (CDF)
/// lookup table normalized to `[0, 255]`, preserving constant images unchanged.
/// Prefer [`equalize_hist_into`] in loops to reuse `dst` with zero heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty, not `U8` / `Hwc`, not single-channel, or has a
/// truncated backing buffer.
pub fn equalize_hist(src: &Mat) -> Result<Mat> {
    let mut dst = Mat::empty();
    equalize_hist_into(src, &mut dst)?;
    Ok(dst)
}

/// Globally equalize the histogram of a single-channel `U8` [`Mat`] into `dst`, reusing
/// `dst`'s backing allocation with zero steady-state heap allocations.
///
/// ## Algorithm
///
/// 1. Accumulates a 256-bin `u64` histogram on the stack across active scanlines.
/// 2. Locates the lowest occupied intensity `first_idx` (`cdf_min = hist[first_idx]`).
///    - If `cdf_min == total_pixels` (constant image), preserves the constant intensity directly.
///    - Otherwise maps each intensity `i >= first_idx` via exact integer rounding
///      `lut[i] = ((cdf[i] - cdf_min) * 255 + denom / 2) / denom`, where
///      `denom = total_pixels - cdf_min`.
/// 3. Remaps every pixel through `lut` into tightly packed `dst`.
///
/// # Errors
///
/// Returns an error without mutating `dst` if `src` fails validation or `dst` allocation fails.
pub fn equalize_hist_into(src: &Mat, dst: &mut Mat) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "equalize_hist: source Mat is empty".to_string(),
        ));
    }
    src.validate_hwc("equalize_hist")?;
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "equalize_hist requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if src.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: src.channels,
        });
    }
    if src.step < src.cols as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "equalize_hist: row stride ({}) is smaller than active row width ({})",
            src.step, src.cols
        )));
    }
    let _ = src.try_row_bytes(src.rows - 1)?;

    dst.ensure_size(src.rows, src.cols, 1, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let rows_u = src.rows as usize;
    let cols_u = src.cols as usize;
    let src_step = src.step;
    let src_data = src.data.as_slice();

    // Pass 1: accumulate a 64-bit histogram using 4-bank stack unrolling (`0` heap allocations).
    // Under `--features parallel`, each coarse stripe accumulates into its own thread-local 4-bank
    // arrays and merges once into a stack-resident `[AtomicU64; 256]` (zero per-pixel contention
    // and exact `0 LSB` parallel parity).
    let mut hist = [0u64; 256];
    #[cfg(all(
        feature = "parallel",
        not(target_arch = "wasm32"),
        target_has_atomic = "64"
    ))]
    {
        if crate::core::parallel::parallel_config().should_parallelize(rows_u, cols_u) {
            use std::sync::atomic::{AtomicU64, Ordering};

            let mut atomic_hist: [AtomicU64; 256] = std::array::from_fn(|_| AtomicU64::new(0));
            crate::core::parallel::for_each_uniform_row_range(rows_u, cols_u, |r_start, r_end| {
                let mut local = [0u64; 256];
                accumulate_gray_rows_4bank_u64(
                    src_data, src_step, cols_u, r_start, r_end, &mut local,
                );
                for (bin, &cnt) in local.iter().enumerate() {
                    if cnt != 0 {
                        atomic_hist[bin].fetch_add(cnt, Ordering::Relaxed);
                    }
                }
            });
            for (dst_bin, src_bin) in hist.iter_mut().zip(atomic_hist.iter_mut()) {
                *dst_bin = *src_bin.get_mut();
            }
        } else {
            accumulate_gray_rows_4bank_u64(src_data, src_step, cols_u, 0, rows_u, &mut hist);
        }
    }
    #[cfg(not(all(
        feature = "parallel",
        not(target_arch = "wasm32"),
        target_has_atomic = "64"
    )))]
    {
        accumulate_gray_rows_4bank_u64(src_data, src_step, cols_u, 0, rows_u, &mut hist);
    }

    // Locate the minimum occupied intensity `first_idx` so `cdf_min = cdf[first_idx]` maps to 0.
    let total = (src.rows as u64).saturating_mul(src.cols as u64);
    let Some(first_idx) = hist.iter().position(|&cnt| cnt > 0) else {
        return Ok(());
    };
    let cdf_min = hist[first_idx];

    // Constant image (all pixels share one intensity): match OpenCV `cv::equalizeHist` by
    // preserving the uniform intensity rather than dividing by zero.
    if cdf_min == total {
        dst.data.fill(first_idx as u8);
        return Ok(());
    }

    // Pass 2: build the 256-entry intensity remap LUT using exact half-up integer division in
    // `u128` (`(cdf - cdf_min) * 255 / (total - cdf_min)`), avoiding floating-point drift.
    let denom = u128::from(total - cdf_min);
    let half = denom / 2;
    let mut lut = [0u8; 256];
    let mut cdf = 0u64;
    for (bin, &count) in hist.iter().enumerate().skip(first_idx) {
        cdf += count;
        let scaled = (u128::from(cdf - cdf_min) * 255 + half) / denom;
        lut[bin] = scaled.min(255) as u8;
    }

    // Pass 3: remap active pixels through `lut` across coarse parallel stripes using SIMD
    // (`vqtbl4q_u8` on ARM64 NEON, 8× unrolled L1 lookup on x86_64/WASM). When `src` is tightly
    // packed (`src_step == cols_u`), process each stripe in a single contiguous call so the
    // 256-byte LUT is loaded into vector registers only once per stripe.
    let packed_src = src_step == cols_u;
    crate::core::parallel::for_each_uniform_row_stripe_mut(
        &mut dst.data,
        rows_u,
        cols_u,
        cols_u,
        |r_start, chunk| {
            if packed_src {
                let src_start = r_start * cols_u;
                crate::simd::lut_remap_u8_row(
                    &src_data[src_start..src_start + chunk.len()],
                    chunk,
                    &lut,
                );
            } else {
                for (local_r, dst_row) in chunk.chunks_exact_mut(cols_u).enumerate() {
                    let src_off = (r_start + local_r) * src_step;
                    crate::simd::lut_remap_u8_row(
                        &src_data[src_off..src_off + cols_u],
                        dst_row,
                        &lut,
                    );
                }
            }
        },
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mat::{ColorRange, ColorSpace};
    use crate::core::types::Rect;

    fn make_strided_mat(rows: i32, cols: i32, channels: u8, pad_bytes: usize) -> Mat {
        let ch = usize::from(channels);
        let row_w = (cols as usize) * ch;
        let step = row_w + pad_bytes;
        let mut data = vec![0xA5u8; (rows as usize) * step];
        for r in 0..rows {
            let start = (r as usize) * step;
            for c in 0..cols {
                for k in 0..ch {
                    let v = ((r * 23 + c * 11 + (k as i32) * 53) & 0xFF) as u8;
                    data[start + (c as usize) * ch + k] = v;
                }
            }
        }
        let mut m = Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap();
        m.color_space = ColorSpace::Bt601;
        m.color_range = ColorRange::Limited;
        m
    }

    #[test]
    fn calc_hist_counts_exact_bins_on_packed_strided_multichannel_and_roi() {
        // 1-channel strided image with 0xA5 sentinel padding
        let gray = make_strided_mat(17, 23, 1, 13);
        let hist = calc_hist(&gray).unwrap();
        let total: u32 = hist.iter().sum();
        assert_eq!(total, 17 * 23);

        let mut expected = [0u32; 256];
        for r in 0..gray.rows {
            for &px in gray.row_bytes(r) {
                expected[usize::from(px)] += 1;
            }
        }
        assert_eq!(hist, expected);

        // calc_hist_into overwrites stale non-zero counts cleanly
        let mut stale = [999u32; 256];
        calc_hist_into(&gray, &mut stale).unwrap();
        assert_eq!(stale, expected);

        // Multi-channel (3ch and 4ch) strided channel selection
        for channels in [3u8, 4u8] {
            let img = make_strided_mat(12, 15, channels, 9);
            for ch in 0..channels {
                let mut got = [7u32; 256];
                calc_hist_channel_into(&img, ch, &mut got).unwrap();
                let mut exp = [0u32; 256];
                for r in 0..img.rows {
                    let row = img.row_bytes(r);
                    for c in 0..img.cols as usize {
                        exp[usize::from(row[c * usize::from(channels) + usize::from(ch)])] += 1;
                    }
                }
                assert_eq!(
                    got, exp,
                    "channel {ch} mismatch on {channels}ch strided Mat"
                );
            }
        }

        // Zero-copy MatView ROI (grayscale and BGR channel)
        let roi_rect = Rect::new(5, 3, 9, 7);
        let gray_view = gray.roi(roi_rect).unwrap();
        let view_hist = calc_hist_view(&gray_view).unwrap();
        let mut exp_roi = [0u32; 256];
        for r in 0..roi_rect.height {
            let row = gray.row_bytes(roi_rect.y + r);
            for c in 0..roi_rect.width {
                exp_roi[usize::from(row[(roi_rect.x + c) as usize])] += 1;
            }
        }
        assert_eq!(view_hist, exp_roi);
        assert_eq!(view_hist.iter().sum::<u32>(), (9 * 7) as u32);

        let bgr = make_strided_mat(14, 18, 3, 11);
        let bgr_view = bgr.roi(Rect::new(2, 4, 10, 6)).unwrap();
        let mut view_g = [42u32; 256];
        calc_hist_view_channel_into(&bgr_view, 1, &mut view_g).unwrap();
        let mut exp_view_g = [0u32; 256];
        for r in 0..6 {
            let row = bgr.row_bytes(4 + r);
            for c in 0..10 {
                exp_view_g[usize::from(row[((2 + c) as usize) * 3 + 1])] += 1;
            }
        }
        assert_eq!(view_g, exp_view_g);
    }

    #[test]
    fn equalize_hist_matches_exact_cdf_reference_and_handles_edge_cases() {
        // 1. Constant images (including 0, 128, 255, and 1x1) stay unchanged
        for val in [0u8, 42u8, 255u8] {
            for (rows, cols) in [(1, 1), (4, 6)] {
                let mut flat = Mat::try_new(rows, cols, 1).unwrap();
                flat.data.fill(val);
                let eq = equalize_hist(&flat).unwrap();
                assert!(
                    eq.data.iter().all(|&b| b == val),
                    "constant {val} on {rows}x{cols} must remain unchanged"
                );
            }
        }

        // 2. Two-tone bimodal image maps low intensity -> 0 and high intensity -> 255
        let mut bimodal = Mat::try_new(8, 16, 1).unwrap();
        for r in 0..8 {
            for (c, px) in bimodal.row_bytes_mut(r).iter_mut().enumerate() {
                *px = if c < 8 { 60 } else { 190 };
            }
        }
        let eq_bi = equalize_hist(&bimodal).unwrap();
        for r in 0..8 {
            for (c, &px) in eq_bi.row_bytes(r).iter().enumerate() {
                assert_eq!(px, if c < 8 { 0 } else { 255 });
            }
        }

        // 3. Strided low-contrast image matches exact f64 CDF formula within <= 1 LSB
        //    and preserves colorimetry metadata while reusing dst capacity.
        let mut low = make_strided_mat(24, 32, 1, 15);
        for r in 0..low.rows {
            for (c, px) in low.row_bytes_mut(r).iter_mut().enumerate() {
                *px = 90 + (((r as usize) * 3 + c) % 41) as u8;
            }
        }
        let hist = calc_hist(&low).unwrap();
        let total = (low.rows as u64) * (low.cols as u64);
        let first_idx = hist.iter().position(|&cnt| cnt > 0).unwrap();
        let cdf_min = u64::from(hist[first_idx]);
        let denom = (total - cdf_min) as f64;
        let mut ref_lut = [0u8; 256];
        let mut cdf = 0u64;
        for i in first_idx..256 {
            cdf += u64::from(hist[i]);
            ref_lut[i] = ((((cdf - cdf_min) as f64) * 255.0) / denom)
                .round()
                .clamp(0.0, 255.0) as u8;
        }

        let mut dst = Mat::try_new(24, 32, 1).unwrap();
        let orig_ptr = dst.data.as_ptr();
        let orig_cap = dst.data.capacity();
        equalize_hist_into(&low, &mut dst).unwrap();
        assert_eq!(dst.data.as_ptr(), orig_ptr);
        assert_eq!(dst.data.capacity(), orig_cap);
        assert_eq!(dst.color_space, ColorSpace::Bt601);
        assert_eq!(dst.color_range, ColorRange::Limited);
        assert_eq!(*dst.data.iter().min().unwrap(), 0);
        assert_eq!(*dst.data.iter().max().unwrap(), 255);

        for r in 0..low.rows {
            let srow = low.row_bytes(r);
            let drow = dst.row_bytes(r);
            for c in 0..low.cols as usize {
                let expected = ref_lut[usize::from(srow[c])];
                assert!(
                    drow[c].abs_diff(expected) <= 1,
                    "equalize_hist mismatch at ({r},{c}): got {}, expected {expected}",
                    drow[c]
                );
            }
        }
    }

    #[test]
    fn validation_errors_preserve_hist_and_dst_and_reject_overflow() {
        let mut hist = [123u32; 256];
        let mut dst = Mat::try_new(4, 4, 1).unwrap();
        dst.data.fill(77);
        let dst_snap = dst.data.clone();

        // Empty Mat
        assert!(matches!(
            calc_hist_into(&Mat::empty(), &mut hist),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            equalize_hist_into(&Mat::empty(), &mut dst),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Non-U8 Mat
        let f32_mat = Mat::try_new_with_type(4, 4, 1, ElementType::F32).unwrap();
        assert!(matches!(
            calc_hist_into(&f32_mat, &mut hist),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            equalize_hist_into(&f32_mat, &mut dst),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        let f32_view = f32_mat.roi(Rect::new(0, 0, 2, 2)).unwrap();
        assert!(matches!(
            calc_hist_view_into(&f32_view, &mut hist),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        // CHW Mat
        let chw = Mat::try_new_chw(4, 4, 1, ElementType::U8).unwrap();
        assert!(matches!(
            calc_hist_into(&chw, &mut hist),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            calc_hist_channel_into(&chw, 0, &mut hist),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            equalize_hist_into(&chw, &mut dst),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        // Multi-channel rejected by single-channel APIs, out-of-range channel rejected by channel APIs
        let bgr = Mat::try_new(4, 4, 3).unwrap();
        assert!(matches!(
            calc_hist_into(&bgr, &mut hist),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            equalize_hist_into(&bgr, &mut dst),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            calc_hist_channel_into(&bgr, 3, &mut hist),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        let bgr_view = bgr.roi(Rect::new(0, 0, 2, 2)).unwrap();
        assert!(matches!(
            calc_hist_view_into(&bgr_view, &mut hist),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            calc_hist_view_channel_into(&bgr_view, 3, &mut hist),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));

        // Unsupported channel count (2) on both Mat and MatView channel APIs
        let mut ch2 = Mat::try_new(4, 4, 1).unwrap();
        ch2.channels = 2;
        ch2.step = 8;
        ch2.data.resize(32, 0);
        assert!(matches!(
            calc_hist_channel_into(&ch2, 0, &mut hist),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));
        let ch2_view = ch2.roi(Rect::new(0, 0, 2, 2)).unwrap();
        assert!(matches!(
            calc_hist_view_channel_into(&ch2_view, 0, &mut hist),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));

        // Aliased / undersized row stride (`step == 0` and `0 < step < row_byte_width`)
        for bad_step in [0usize, 3usize] {
            let mut bad_stride = Mat::try_new(4, 4, 1).unwrap();
            bad_stride.step = bad_step;
            assert!(matches!(
                calc_hist_into(&bad_stride, &mut hist),
                Err(RustCvError::InvalidDimensions(_))
            ));
            assert!(matches!(
                equalize_hist_into(&bad_stride, &mut dst),
                Err(RustCvError::InvalidDimensions(_))
            ));
            assert!(matches!(
                bad_stride.roi(Rect::new(0, 0, 4, 4)),
                Err(RustCvError::InvalidRoi(_))
            ));
            let bad_view =
                MatView::from_validated_slice(&bad_stride.data, 4, 4, bad_step, 1, ElementType::U8);
            assert!(matches!(
                calc_hist_view_into(&bad_view, &mut hist),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        // Truncated backing buffer
        let mut truncated = Mat::try_new(4, 4, 1).unwrap();
        truncated.data.truncate(10);
        assert!(matches!(
            calc_hist_into(&truncated, &mut hist),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            equalize_hist_into(&truncated, &mut dst),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Pixel count > u32::MAX rejected cleanly before histogram accumulation
        let mut huge = Mat::empty();
        huge.data = vec![0u8; 1];
        huge.rows = 65536;
        huge.cols = 65536;
        huge.channels = 1;
        huge.step = 65536;
        huge.elem_type = ElementType::U8;
        assert!(matches!(
            calc_hist_into(&huge, &mut hist),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Strong exception safety: neither `hist` nor `dst` was modified by any error
        assert!(hist.iter().all(|&v| v == 123));
        assert_eq!(dst.data, dst_snap);
    }

    #[test]
    fn four_bank_histogram_tail_lengths_and_multichannel_exact() {
        for &cols in &[1i32, 2, 3, 4, 5, 7, 15, 16, 17, 131] {
            for &pad in &[0usize, 7] {
                for channels in [1u8, 3, 4] {
                    let img = make_strided_mat(9, cols, channels, pad);
                    for ch in 0..channels {
                        let mut got = [0xBEEFu32; 256];
                        calc_hist_channel_into(&img, ch, &mut got).unwrap();
                        let mut exp = [0u32; 256];
                        for r in 0..img.rows {
                            let row = img.row_bytes(r);
                            for c in 0..cols as usize {
                                exp[usize::from(
                                    row[c * usize::from(channels) + usize::from(ch)],
                                )] += 1;
                            }
                        }
                        assert_eq!(
                            got, exp,
                            "4-bank mismatch ch={ch}/{channels} cols={cols} pad={pad}"
                        );
                    }
                }
            }
        }
    }
}
