//! Spatial filtering, edge detection, thresholding, local contrast enhancement (CLAHE),
//! and false-color LUT mapping operators.
//!
//! Every operator provides both a convenience allocating wrapper and a zero-allocation `*_into`
//! variant (borrowing `&mut ScratchBuf` whenever intermediate planes are needed) so real-time
//! video and WebAssembly loops execute with zero steady-state heap allocations.
//!
//! Spatial neighborhood operators use **edge-replicate border clamping** so arbitrary image sizes
//! (including `1×1` and `2×2`) are handled safely without artificial dark borders.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::error::{Result, RustCvError};

/// Separable discrete binomial Gaussian kernel size for [`gaussian_blur`] / [`gaussian_blur_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlurKernel {
    /// 3×3 separable kernel `[1, 2, 1] / 4` (σ ≈ 0.85).
    Size3,
    /// 5×5 separable kernel `[1, 4, 6, 4, 1] / 16` (σ ≈ 1.1).
    #[default]
    Size5,
}

/// Thresholding strategy for [`threshold`] and [`threshold_into`].
///
/// Every strategy applies the inclusive rule `px >= thresh ? 255 : 0`. Consequently, a uniform
/// constant image—including an all-black image of all `0`s where [`ThresholdType::Mean`] and
/// [`ThresholdType::Otsu`] compute `thresh = 0` (or [`ThresholdType::Binary`]`(0)`)—maps every
/// pixel to `255` rather than `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdType {
    /// Fixed binary threshold: pixels `>= thresh` become `255`, otherwise `0`.
    /// Note that `Binary(0)` maps every pixel (including `0`) to `255`.
    Binary(u8),
    /// Global mean adaptive threshold: computes the integer floor mean luma `μ` and thresholds
    /// at `>= μ`. On any constant image (including all-black `0`), `μ` equals that constant so
    /// all pixels map to `255`.
    Mean,
    /// Automatic Otsu thresholding: selects the threshold maximizing between-class variance
    /// (`σ_B^2(t)`) over the 256-bin intensity histogram and applies `>= thresh`. On any constant
    /// image (including all-black `0`), returns that constant intensity and maps all pixels to
    /// `255`.
    Otsu,
}

/// False-color lookup table for [`apply_color_map`] and [`apply_color_map_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMap {
    /// Classic high-contrast rainbow/thermal Jet palette (blue → cyan → yellow → red).
    Jet,
    /// Perceptually uniform Inferno palette (black → indigo → magenta → orange → bright yellow).
    Inferno,
}

// ============================================================================
// Validation & Checked Sizing Helpers
// ============================================================================

/// Validates that `src` is a non-empty `U8` matrix with `1`, `3`, or `4` channels and a
/// backing buffer large enough to cover the final row.
fn validate_u8_multi_channel(src: &Mat, op: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: source Mat is empty"
        )));
    }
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
    let _ = src.try_row_bytes(src.rows - 1)?;
    Ok(())
}

/// Validates that `src` is a non-empty single-channel `U8` matrix with valid backing storage.
fn validate_u8_single_channel(src: &Mat, op: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: source Mat is empty"
        )));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op} requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if src.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;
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

// ============================================================================
// Gaussian Blur (Separable 3x3 & 5x5 Binomial)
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

/// Apply a separable 3×3 or 5×5 Gaussian blur into `dst`, using `scratch` for the horizontal
/// intermediate pass with zero steady-state heap allocations.
///
/// ## Algorithm
///
/// Separates the 2D binomial kernel `K_2D = w^T * w` into a horizontal pass (`src -> scratch`)
/// followed by a vertical pass (`scratch -> dst`), reducing complexity from `O(k^2)` to `O(2k)`
/// per pixel:
/// - [`BlurKernel::Size3`]: 1D weights `[1, 2, 1]`, rounded via `(sum + 2) >> 2`.
/// - [`BlurKernel::Size5`]: 1D weights `[1, 4, 6, 4, 1]`, rounded via `(sum + 8) >> 4`.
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
    let total_bytes = checked_scratch_bytes(rows.checked_mul(row_bytes), "gaussian_blur")?;

    let tmp = scratch.try_as_mut_slice(total_bytes)?;

    dst.ensure_size(src.rows, src.cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    // Pass 1: Horizontal separable convolution from strided `src` into tightly packed `tmp`.
    match (kernel, ch) {
        (BlurKernel::Size3, 1) => gaussian_horiz_3::<1>(src, tmp, row_bytes)?,
        (BlurKernel::Size3, 3) => gaussian_horiz_3::<3>(src, tmp, row_bytes)?,
        (BlurKernel::Size3, 4) => gaussian_horiz_3::<4>(src, tmp, row_bytes)?,
        (BlurKernel::Size5, 1) => gaussian_horiz_5::<1>(src, tmp, row_bytes)?,
        (BlurKernel::Size5, 3) => gaussian_horiz_5::<3>(src, tmp, row_bytes)?,
        (BlurKernel::Size5, 4) => gaussian_horiz_5::<4>(src, tmp, row_bytes)?,
        _ => unreachable!("channels validated as 1, 3, or 4"),
    }

    // Pass 2: Vertical separable convolution from packed `tmp` into packed `dst`.
    // Because each byte column is independent across channels, the vertical pass operates
    // uniformly on contiguous row byte slices for every channel count.
    match kernel {
        BlurKernel::Size3 => gaussian_vert_3(tmp, &mut dst.data, rows, cols, row_bytes),
        BlurKernel::Size5 => gaussian_vert_5(tmp, &mut dst.data, rows, cols, row_bytes),
    }

    Ok(())
}

/// Horizontal `[1, 2, 1] / 4` Gaussian pass for compile-time channel count `CH`.
fn gaussian_horiz_3<const CH: usize>(src: &Mat, tmp: &mut [u8], row_bytes: usize) -> Result<()> {
    let rows = src.rows as usize;
    let cols = src.cols as usize;

    crate::core::parallel::for_each_row_chunk_mut(tmp, rows, cols, row_bytes, |r_start, chunk| {
        for (local_r, tmp_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let src_row = src.row_bytes((r_start + local_r) as i32);
            let (src_px, _) = src_row.as_chunks::<CH>();
            // Left border (c = 0) and right border (c = cols - 1) before running the interior SIMD pass.
            {
                let (tmp_px, _) = tmp_row.as_chunks_mut::<CH>();
                if cols == 1 {
                    tmp_px[0] = src_px[0];
                    continue;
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

            // Interior (c in 1..cols-1): channel-agnostic SIMD 3-tap row kernel.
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
    });

    Ok(())
}

/// Horizontal `[1, 4, 6, 4, 1] / 16` Gaussian pass for compile-time channel count `CH`.
fn gaussian_horiz_5<const CH: usize>(src: &Mat, tmp: &mut [u8], row_bytes: usize) -> Result<()> {
    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let last = cols - 1;

    crate::core::parallel::for_each_row_chunk_mut(tmp, rows, cols, row_bytes, |r_start, chunk| {
        for (local_r, tmp_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let src_row = src.row_bytes((r_start + local_r) as i32);
            let (src_px, _) = src_row.as_chunks::<CH>();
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
                continue;
            }

            // Left border (c = 0, 1) and right border (c = cols - 2, cols - 1) before SIMD interior.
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

            // Interior columns (c in 2..cols-2): channel-agnostic SIMD 5-tap row kernel.
            // `cols >= 5` is guaranteed by the early `if cols < 5` guard above.
            let n = (cols - 4) * CH;
            crate::simd::gaussian_5tap_row(
                &src_row[..n],
                &src_row[CH..CH + n],
                &src_row[2 * CH..2 * CH + n],
                &src_row[3 * CH..3 * CH + n],
                &src_row[4 * CH..4 * CH + n],
                &mut tmp_row[2 * CH..2 * CH + n],
            );
        }
    });

    Ok(())
}

/// Vertical `[1, 2, 1] / 4` Gaussian pass from packed `tmp` into packed `dst`.
fn gaussian_vert_3(tmp: &[u8], dst: &mut [u8], rows: usize, cols: usize, row_bytes: usize) {
    let last_r = rows - 1;
    crate::core::parallel::for_each_row_chunk_mut(dst, rows, cols, row_bytes, |r_start, chunk| {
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

/// Vertical `[1, 4, 6, 4, 1] / 16` Gaussian pass from packed `tmp` into packed `dst`.
fn gaussian_vert_5(tmp: &[u8], dst: &mut [u8], rows: usize, cols: usize, row_bytes: usize) {
    let last_r = rows - 1;
    crate::core::parallel::for_each_row_chunk_mut(dst, rows, cols, row_bytes, |r_start, chunk| {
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

    // Build one 256-entry CDF LUT per tile directly into `scratch`.
    for gy in 0..eff_ty {
        let y0 = ((gy as u64 * rows_u64) / eff_ty_u64) as usize;
        let y1 = (((gy as u64 + 1) * rows_u64) / eff_ty_u64) as usize;

        for gx in 0..eff_tx {
            let x0 = ((gx as u64 * cols_u64) / eff_tx_u64) as usize;
            let x1 = (((gx as u64 + 1) * cols_u64) / eff_tx_u64) as usize;

            let mut hist = [0u64; 256];
            for y in y0..y1 {
                let row = src.try_row_bytes(y as i32)?;
                for &px in &row[x0..x1] {
                    hist[usize::from(px)] += 1;
                }
            }

            let tile_pixels = ((x1 - x0) as u64) * ((y1 - y0) as u64);

            // Iterative contrast limiting + uniform excess redistribution across all 256 bins.
            if clip_limit > 0.0 {
                let min_limit = tile_pixels.div_ceil(256);
                let raw_limit =
                    (f64::from(clip_limit) * (tile_pixels as f64) / 256.0).round() as u64;
                let limit = raw_limit.max(min_limit);
                clip_and_redistribute(&mut hist, limit);
            }

            // Map cumulative histogram directly into `[0..=255]`.
            let lut_off = (gy * eff_tx + gx) * 256;
            let tile_lut = &mut luts[lut_off..lut_off + 256];
            build_tile_cdf_lut(&hist, tile_pixels, tile_lut);
        }
    }

    // Interpolate each pixel bilinearly across its 4 nearest tile centers.
    let eff_tx_f = eff_tx as f64;
    let eff_ty_f = eff_ty as f64;
    let cols_f = cols as f64;
    let rows_f = rows as f64;
    let max_gx = (eff_tx - 1) as f64;
    let max_gy = (eff_ty - 1) as f64;

    for y in 0..rows {
        let gy_f = (((y as f64) + 0.5) * eff_ty_f / rows_f - 0.5).clamp(0.0, max_gy);
        let gy0 = gy_f.floor() as usize;
        let gy1 = (gy0 + 1).min(eff_ty - 1);
        let wy = gy_f - (gy0 as f64);
        let inv_wy = 1.0 - wy;

        let row_lut0 = gy0 * eff_tx;
        let row_lut1 = gy1 * eff_tx;

        let src_row = src.try_row_bytes(y as i32)?;
        let dst_row = dst.try_row_bytes_mut(y as i32)?;

        for x in 0..cols {
            let gx_f = (((x as f64) + 0.5) * eff_tx_f / cols_f - 0.5).clamp(0.0, max_gx);
            let gx0 = gx_f.floor() as usize;
            let gx1 = (gx0 + 1).min(eff_tx - 1);
            let wx = gx_f - (gx0 as f64);
            let inv_wx = 1.0 - wx;

            let v = usize::from(src_row[x]);
            let c00 = f64::from(luts[(row_lut0 + gx0) * 256 + v]);
            let c01 = f64::from(luts[(row_lut0 + gx1) * 256 + v]);
            let c10 = f64::from(luts[(row_lut1 + gx0) * 256 + v]);
            let c11 = f64::from(luts[(row_lut1 + gx1) * 256 + v]);

            let top = c00 * inv_wx + c01 * wx;
            let bot = c10 * inv_wx + c11 * wx;
            dst_row[x] = (top * inv_wy + bot * wy).round().clamp(0.0, 255.0) as u8;
        }
    }

    Ok(())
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

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const PAD_SENTINEL: u8 = 0xA5;

    fn make_strided_u8(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
        let packed = (cols as usize) * usize::from(channels);
        let step = packed + extra_pad;
        let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                for ch in 0..usize::from(channels) {
                    data[r * step + c * usize::from(channels) + ch] =
                        ((r * 19 + c * 11 + ch * 67 + 5) % 256) as u8;
                }
            }
        }
        Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
    }

    fn max_abs_diff(a: &Mat, b: &Mat) -> u8 {
        assert_eq!((a.rows, a.cols, a.channels), (b.rows, b.cols, b.channels));
        let mut max_d = 0u8;
        for r in 0..a.rows {
            for (&pa, &pb) in a.row_bytes(r).iter().zip(b.row_bytes(r).iter()) {
                max_d = max_d.max(pa.abs_diff(pb));
            }
        }
        max_d
    }

    #[test]
    fn gaussian_blur_all_channels_strided_and_tiny_dims() {
        for &ch in &[1u8, 3, 4] {
            for &(rows, cols) in &[(1, 1), (2, 2), (1, 7), (7, 1), (11, 13)] {
                let src = make_strided_u8(rows, cols, ch, 7);
                for (kernel, weights) in [
                    (BlurKernel::Size3, &[1.0_f64, 2.0, 1.0][..]),
                    (BlurKernel::Size5, &[1.0_f64, 4.0, 6.0, 4.0, 1.0][..]),
                ] {
                    let actual = gaussian_blur(&src, kernel).unwrap();
                    let rad = (weights.len() / 2) as i32;
                    let wsum: f64 = weights.iter().sum();
                    let norm = wsum * wsum;

                    let mut expected = Mat::try_new(rows, cols, ch).unwrap();
                    for r in 0..rows {
                        for c in 0..cols {
                            for k in 0..usize::from(ch) {
                                let mut acc = 0.0;
                                for ky in -rad..=rad {
                                    let sy = (r + ky).clamp(0, rows - 1);
                                    let wy = weights[(ky + rad) as usize];
                                    let srow = src.row_bytes(sy);
                                    for kx in -rad..=rad {
                                        let sx = (c + kx).clamp(0, cols - 1);
                                        let wx = weights[(kx + rad) as usize];
                                        acc += f64::from(srow[sx as usize * usize::from(ch) + k])
                                            * wy
                                            * wx;
                                    }
                                }
                                expected.row_bytes_mut(r)[c as usize * usize::from(ch) + k] =
                                    (acc / norm).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }

                    let diff = max_abs_diff(&actual, &expected);
                    assert!(
                        diff <= 1,
                        "gaussian {kernel:?} {rows}x{cols} {ch}ch: diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn box_blur_ksize_1_oversized_and_validation() {
        let src = make_strided_u8(9, 11, 3, 5);

        // ksize == 1 returns exact packed copy.
        let id = box_blur(&src, 1).unwrap();
        assert_eq!(max_abs_diff(&id, &src.clone_packed()), 0);

        // ksize larger than image dimensions (e.g. 15 on 9x11) matches 2D reference.
        for &ksize in &[3i32, 5, 15] {
            let actual = box_blur(&src, ksize).unwrap();
            let rad = ksize / 2;
            let norm = f64::from(ksize * ksize);
            let mut expected = Mat::try_new(src.rows, src.cols, 3).unwrap();
            for r in 0..src.rows {
                for c in 0..src.cols {
                    for k in 0..3 {
                        let mut acc = 0.0;
                        for ky in -rad..=rad {
                            let sy = (r + ky).clamp(0, src.rows - 1);
                            let srow = src.row_bytes(sy);
                            for kx in -rad..=rad {
                                let sx = (c + kx).clamp(0, src.cols - 1);
                                acc += f64::from(srow[sx as usize * 3 + k]);
                            }
                        }
                        expected.row_bytes_mut(r)[c as usize * 3 + k] =
                            (acc / norm).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            assert!(
                max_abs_diff(&actual, &expected) <= 1,
                "box_blur ksize={ksize} exceeded 1 LSB tolerance"
            );
        }

        // 1x1 edge case with large ksize preserves value.
        let one = make_strided_u8(1, 1, 4, 3);
        let one_blur = box_blur(&one, 7).unwrap();
        assert_eq!(one_blur.row_bytes(0), one.row_bytes(0));

        // Rejects even, zero, and negative kernel sizes.
        for &bad in &[-3, 0, 2, 4] {
            assert!(matches!(
                box_blur(&src, bad),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }
    }

    #[test]
    fn sharpen_clamping_multichannel_and_1x1() {
        // Impulse saturates to 255 and neighbors clamp to 0 without wrap-around.
        let mut img = Mat::try_new(5, 5, 3).unwrap();
        img.at_bgr_mut(2, 2)
            .unwrap()
            .copy_from_slice(&[200, 100, 60]);
        let out = sharpen(&img).unwrap();
        assert_eq!(out.at_bgr(2, 2), Some([255, 255, 255]));
        assert_eq!(out.at_bgr(2, 1), Some([0, 0, 0]));

        // 1x1 preserves pixel identically.
        let one = make_strided_u8(1, 1, 4, 2);
        assert_eq!(sharpen(&one).unwrap().row_bytes(0), one.row_bytes(0));
    }

    #[test]
    fn sobel_horizontal_vertical_and_strided_edges() {
        // Horizontal step edge at y = 8 (top = 10, bottom = 210).
        let mut raw = vec![PAD_SENTINEL; 16 * 20];
        for r in 0..16usize {
            for c in 0..16usize {
                raw[r * 20 + c] = if r < 8 { 10 } else { 210 };
            }
        }
        let step = Mat::from_raw_parts(raw, 16, 16, 20, 1, ElementType::U8).unwrap();
        let grad = sobel(&step).unwrap();
        assert_eq!(grad.row_bytes(2)[8], 0);
        assert_eq!(grad.row_bytes(14)[8], 0);
        assert_eq!(grad.row_bytes(7)[8], 255);
        assert_eq!(grad.row_bytes(8)[8], 255);

        // 1x1 has zero gradient.
        let one = make_strided_u8(1, 1, 1, 3);
        assert_eq!(sobel(&one).unwrap().row_bytes(0)[0], 0);
    }

    #[test]
    fn canny_all_orientations_hysteresis_and_small_images() {
        // 1. Horizontal step edge (90° gradient direction).
        let mut horiz = Mat::try_new(32, 32, 1).unwrap();
        for r in 0..32 {
            horiz.row_bytes_mut(r).fill(if r < 16 { 20 } else { 220 });
        }
        let eh = canny(&horiz, 40, 120).unwrap();
        assert!(eh.data.iter().all(|&v| v == 0 || v == 255));
        let h_hits = (4..28)
            .filter(|&c| eh.row_bytes(15)[c] == 255 || eh.row_bytes(16)[c] == 255)
            .count();
        assert_eq!(h_hits, 24);

        // 2. Diagonal 45° step edge (r + c >= 32).
        let mut diag1 = Mat::try_new(32, 32, 1).unwrap();
        for r in 0..32 {
            for (c, px) in diag1.row_bytes_mut(r).iter_mut().enumerate() {
                *px = if r as usize + c >= 32 { 220 } else { 20 };
            }
        }
        let ed1 = canny(&diag1, 40, 120).unwrap();
        assert!(ed1.data.iter().all(|&v| v == 0 || v == 255));
        let d1_hits = (6..26)
            .filter(|&r| {
                let c = 32 - r as usize;
                ed1.row_bytes(r)[c - 1] == 255
                    || ed1.row_bytes(r)[c] == 255
                    || ed1.row_bytes(r)[c + 1] == 255
            })
            .count();
        assert_eq!(d1_hits, 20);

        // 3. Anti-diagonal 135° step edge (c >= r).
        let mut diag2 = Mat::try_new(32, 32, 1).unwrap();
        for r in 0..32 {
            for (c, px) in diag2.row_bytes_mut(r).iter_mut().enumerate() {
                *px = if c >= r as usize { 220 } else { 20 };
            }
        }
        let ed2 = canny(&diag2, 40, 120).unwrap();
        let d2_hits = (6..26)
            .filter(|&r| {
                let c = r as usize;
                ed2.row_bytes(r)[c - 1] == 255
                    || ed2.row_bytes(r)[c] == 255
                    || ed2.row_bytes(r)[c + 1] == 255
            })
            .count();
        assert_eq!(d2_hits, 20);

        // 4. Hysteresis test: smoothly fading vertical edge whose top is strong (mag ~500 >= 200)
        //    and whose connected bottom tail is weak (80 <= mag ~150 < 200) must be promoted,
        //    while an identical weak edge without any strong seed must be suppressed to 0.
        let mut hyst = Mat::try_new(32, 32, 1).unwrap();
        let mut weak_only = Mat::try_new(32, 32, 1).unwrap();
        for r in 0..32 {
            let right_fade = (220 - (r * 140) / 31) as u8;
            let row = hyst.row_bytes_mut(r);
            let wrow = weak_only.row_bytes_mut(r);
            for c in 0..32 {
                row[c] = if c >= 16 { right_fade } else { 20 };
                wrow[c] = if c >= 16 { 80 } else { 20 };
            }
        }
        let ehyst = canny(&hyst, 80, 200).unwrap();
        assert!(
            ehyst.row_bytes(28)[15] == 255 || ehyst.row_bytes(28)[16] == 255,
            "connected weak tail must be promoted by hysteresis"
        );
        let eweak = canny(&weak_only, 80, 200).unwrap();
        assert!(
            eweak.data.iter().all(|&v| v == 0),
            "disconnected weak edge without strong seeds must be suppressed"
        );

        // 5. Small images (< 3x3) return all zeros without panicking.
        for &(r, c) in &[(1, 1), (2, 2), (2, 10), (10, 2)] {
            let tiny = make_strided_u8(r, c, 1, 3);
            let out = canny(&tiny, 20, 60).unwrap();
            assert_eq!((out.rows, out.cols, out.channels), (r, c, 1));
            assert!(out.data.iter().all(|&v| v == 0));
        }

        // 6. Reusing dirty `dst` buffer clears border pixels properly.
        let mut dirty_dst = Mat::try_new(32, 32, 1).unwrap();
        dirty_dst.data.fill(255);
        let mut scratch = ScratchBuf::new();
        canny_into(&horiz, &mut dirty_dst, 40, 120, &mut scratch).unwrap();
        assert!(dirty_dst.row_bytes(0).iter().all(|&v| v == 0));
        assert!(dirty_dst.row_bytes(31).iter().all(|&v| v == 0));
    }

    #[test]
    fn threshold_otsu_constant_adjacent_and_symmetric_multimodal() {
        // Constant image does not divide by zero or panic; inclusive `>=` maps all pixels to 255.
        for &val in &[0u8, 128, 255] {
            let mut flat = Mat::try_new(8, 8, 1).unwrap();
            flat.data.fill(val);
            let (out, t) = threshold(&flat, ThresholdType::Otsu).unwrap();
            assert_eq!(t, val);
            assert!(out.data.iter().all(|&v| v == 255));
        }

        // Adjacent bimodal peaks {100, 101} split cleanly at 101.
        let mut adj = Mat::try_new(4, 8, 1).unwrap();
        for r in 0..4 {
            for c in 0..8 {
                adj.row_bytes_mut(r)[c] = if c < 4 { 100 } else { 101 };
            }
        }
        let (out, t) = threshold(&adj, ThresholdType::Otsu).unwrap();
        assert_eq!(t, 101);
        assert_eq!(out.row_bytes(0)[0], 0);
        assert_eq!(out.row_bytes(0)[7], 255);

        // Symmetric multimodal histogram `{0: 64, 96: 64, 100: 128, 104: 64, 200: 64}` has two
        // disjoint globally optimal plateaus (`t in 0..=95` and `t in 104..=199`). Contiguous
        // plateau tie-breaking must choose a genuinely optimal split rather than averaging across
        // disjoint optima into `100` (which slices the suboptimal center peak).
        let mut multi = Mat::try_new(1, 384, 1).unwrap();
        let row = multi.row_bytes_mut(0);
        row[0..64].fill(0);
        row[64..128].fill(96);
        row[128..256].fill(100);
        row[256..320].fill(104);
        row[320..384].fill(200);

        let (_, t_multi) = threshold(&multi, ThresholdType::Otsu).unwrap();
        assert_ne!(
            t_multi, 100,
            "Otsu must not average disjoint global optima into middle peak 100"
        );
        assert!(
            (1..=96).contains(&t_multi) || (105..=200).contains(&t_multi),
            "Otsu threshold {t_multi} must lie inside one of the optimal valleys (1..=96 or 105..=200)"
        );
    }

    fn make_histogram_mat(bins: &[(u8, usize)]) -> Mat {
        let total: usize = bins.iter().map(|&(_, n)| n).sum();
        let mut mat = Mat::try_new(1, total as i32, 1).unwrap();
        let row = mat.row_bytes_mut(0);
        let mut offset = 0;
        for &(val, count) in bins {
            row[offset..offset + count].fill(val);
            offset += count;
        }
        mat
    }

    #[test]
    fn otsu_symmetric_trimodal_preserves_first_empty_valley_midpoint() {
        // Table-driven symmetric equal-weight trimodal histograms `{a: 100, m: 100, b: 100}`
        // where `m = (a + b) / 2`: two optimal valleys `[a, m - 1]` and `[m, b - 1]` tie on
        // between-class variance and touch at populated bin `m`. Plateau extension must stop
        // before populated `m`, selecting the first valley midpoint `(a + m) / 2` (or `+ 1` when
        // odd, matching `(a + (m - 1)) / 2 + 1`).
        for (label, bins, expected_thresh) in [
            ("zero-based", [(0, 100), (100, 100), (200, 100)], 50u8),
            ("non-zero-offset", [(20, 100), (120, 100), (220, 100)], 70u8),
            ("narrow", [(10, 100), (12, 100), (14, 100)], 11u8),
        ] {
            let src = make_histogram_mat(&bins);
            let (mask, thresh) = threshold(&src, ThresholdType::Otsu).unwrap();
            assert_eq!(
                thresh, expected_thresh,
                "{label} trimodal Otsu expected {expected_thresh}, got {thresh}"
            );

            let low_val = bins[0].0;
            let row = mask.row_bytes(0);
            for (&s, &m) in src.row_bytes(0).iter().zip(row.iter()) {
                let expected_px = if s == low_val { 0 } else { 255 };
                assert_eq!(
                    m, expected_px,
                    "{label} trimodal mask mismatch for src={s} at thresh={thresh}"
                );
            }
        }
    }

    #[test]
    fn otsu_symmetric_trimodal_strided_mat_parity() {
        // 3 rows x 100 cols with 7 padding sentinel bytes per row (`0xA5 = 165`), verifying
        // padding bytes are excluded from the histogram and threshold/mask match packed input.
        let cols = 100usize;
        let step = cols + 7;
        let mut raw = vec![PAD_SENTINEL; 3 * step];
        for (r, &val) in [0u8, 100u8, 200u8].iter().enumerate() {
            raw[r * step..r * step + cols].fill(val);
        }
        let strided = Mat::from_raw_parts(raw, 3, cols as i32, step, 1, ElementType::U8).unwrap();

        let (mask, thresh) = threshold(&strided, ThresholdType::Otsu).unwrap();
        assert_eq!(thresh, 50);
        assert!(mask.is_continuous());
        assert!(mask.row_bytes(0).iter().all(|&v| v == 0));
        assert!(mask.row_bytes(1).iter().all(|&v| v == 255));
        assert!(mask.row_bytes(2).iter().all(|&v| v == 255));
    }

    #[test]
    fn otsu_bimodal_uniform_and_error_paths() {
        // Standard bimodal valley midpoint `{10: 100, 200: 100}` -> `(10 + 199) / 2 + 1 = 105`.
        let bimodal = make_histogram_mat(&[(10, 100), (200, 100)]);
        let (mask, thresh) = threshold(&bimodal, ThresholdType::Otsu).unwrap();
        assert_eq!(thresh, 105);
        assert!(mask.row_bytes(0)[..100].iter().all(|&v| v == 0));
        assert!(mask.row_bytes(0)[100..].iter().all(|&v| v == 255));

        // Uniform all-0 and all-255 images.
        for &val in &[0u8, 255u8] {
            let mut uniform = Mat::try_new(4, 8, 1).unwrap();
            uniform.data.fill(val);
            let (out, t) = threshold(&uniform, ThresholdType::Otsu).unwrap();
            assert_eq!(t, val);
            assert!(out.data.iter().all(|&v| v == 255));
        }

        // Error paths: empty Mat, non-U8 (U16), and multi-channel (channels == 3).
        let empty = Mat::empty();
        assert!(matches!(
            threshold(&empty, ThresholdType::Otsu),
            Err(RustCvError::InvalidDimensions(_))
        ));

        let u16_img = Mat::try_new_with_type(4, 4, 1, ElementType::U16).unwrap();
        assert!(matches!(
            threshold(&u16_img, ThresholdType::Otsu),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let bgr = Mat::try_new(4, 4, 3).unwrap();
        assert!(matches!(
            threshold(&bgr, ThresholdType::Otsu),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
    }

    #[test]
    fn clahe_edge_cases_constant_oversized_grid_and_no_clip() {
        // Constant image produces uniform output with zero seams across tiles, and at
        // clip_limit = 1.0 with 256-pixel tiles stays within 1 LSB of the input intensity.
        let mut flat = Mat::try_new(64, 64, 1).unwrap();
        flat.data.fill(77);
        let out_flat = clahe(&flat, 1.0, (4, 4)).unwrap();
        let first = out_flat.data[0];
        assert!(out_flat.data.iter().all(|&v| v == first));
        assert!(
            first.abs_diff(77) <= 1,
            "constant 77 at clip_limit=1.0 drifted to {first}"
        );

        // Tile grid larger than image dimensions clamps gracefully without panicking.
        let tiny = make_strided_u8(3, 3, 1, 5);
        let out_tiny = clahe(&tiny, 2.0, (8, 8)).unwrap();
        assert_eq!((out_tiny.rows, out_tiny.cols, out_tiny.channels), (3, 3, 1));

        // clip_limit == 0.0 (unclipped AHE) works cleanly.
        let grad = make_strided_u8(32, 32, 1, 4);
        let out_unclipped = clahe(&grad, 0.0, (4, 4)).unwrap();
        assert_eq!((out_unclipped.rows, out_unclipped.cols), (32, 32));

        // Non-finite clip_limit rejected.
        assert!(matches!(
            clahe(&grad, f32::NAN, (4, 4)),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            clahe(&grad, f32::INFINITY, (4, 4)),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }

    #[test]
    fn clahe_rejects_excessive_tile_grid_size_without_allocating_scratch() {
        let src = make_strided_u8(16, 16, 1, 0);
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();

        for bad_grid in [(1024, 1024), (257, 256), (i32::MAX, i32::MAX)] {
            let err = clahe_into(&src, &mut dst, 2.0, bad_grid, &mut scratch);
            assert!(
                matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
                "expected MemoryLimitExceeded for {bad_grid:?}, got {err:?}"
            );
            assert_eq!(
                scratch.capacity(),
                0,
                "rejected tile_grid_size {bad_grid:?} must not allocate scratch memory"
            );
            assert!(dst.is_empty());
        }

        // Boundary 256x256 (= 65_536 == MAX_CLAHE_TILES) is accepted cleanly.
        clahe_into(&src, &mut dst, 2.0, (256, 256), &mut scratch).unwrap();
        assert_eq!((dst.rows, dst.cols, dst.channels), (16, 16, 1));
    }

    #[test]
    fn clahe_standard_zuiderveld_bounded_noise_no_outlier_flicker_and_expansion() {
        // (a) Flat noisy scene `[127, 129]` at `clip_limit = 1.0` stays tightly bounded
        //     (fixed 256-bin domain prevents 128x noise explosion).
        let mut noisy = Mat::try_new(64, 64, 1).unwrap();
        for r in 0..64usize {
            let row = noisy.row_bytes_mut(r as i32);
            for (c, px) in row.iter_mut().enumerate() {
                *px = 127 + ((r * 7 + c * 13) % 3) as u8;
            }
        }
        let noisy_out = clahe(&noisy, 1.0, (4, 4)).unwrap();
        let noisy_min = *noisy_out.data.iter().min().unwrap();
        let noisy_max = *noisy_out.data.iter().max().unwrap();
        assert!(
            noisy_max - noisy_min <= 4,
            "noisy [127, 129] at clip_limit=1.0 exploded to {noisy_min}..={noisy_max}"
        );
        assert!(
            noisy_min >= 120 && noisy_max <= 136,
            "noisy [127, 129] shifted unexpectedly to {noisy_min}..={noisy_max}"
        );

        // (b) Adding a single `0` and `255` outlier pixel does NOT collapse or violently shift
        //     interior pixels (zero single-outlier flicker in video streams).
        let mut ramp = Mat::try_new(64, 64, 1).unwrap();
        for r in 0..64 {
            let row = ramp.row_bytes_mut(r);
            for (c, px) in row.iter_mut().enumerate() {
                *px = 100 + ((c * 30) / 63) as u8;
            }
        }
        let mut ramp_with_outliers = ramp.clone();
        ramp_with_outliers.row_bytes_mut(0)[0] = 0;
        ramp_with_outliers.row_bytes_mut(63)[63] = 255;

        let base_out = clahe(&ramp, 4.0, (4, 4)).unwrap();
        let outlier_out = clahe(&ramp_with_outliers, 4.0, (4, 4)).unwrap();

        // Strictly interior pixels (between inner tile centers 23.5..40.5) have zero bilinear
        // weight from the corner tiles (0, 0) and (3, 3), so they must be bit-for-bit identical.
        for r in 24..40 {
            assert_eq!(
                &base_out.row_bytes(r)[24..40],
                &outlier_out.row_bytes(r)[24..40],
                "interior row {r} shifted due to distant corner outliers"
            );
        }
        // Even non-outlier pixels inside the corner tiles must shift negligibly.
        let mut max_non_outlier_diff = 0u8;
        for r in 0..64 {
            for c in 0..64usize {
                if (r == 0 && c == 0) || (r == 63 && c == 63) {
                    continue;
                }
                let d = base_out.row_bytes(r)[c].abs_diff(outlier_out.row_bytes(r)[c]);
                max_non_outlier_diff = max_non_outlier_diff.max(d);
            }
        }
        assert!(
            max_non_outlier_diff <= 2,
            "single outliers caused excessive shift ({max_non_outlier_diff}) on non-outlier pixels"
        );

        // (c) Low-contrast `[100, 130]` expands cleanly with higher `clip_limit` while staying
        //     bounded: clip_limit = 4.0 expands notably beyond input span 30 and clip_limit = 1.0.
        let low_clip = clahe(&ramp, 1.0, (4, 4)).unwrap();
        let low_span = low_clip.data.iter().max().unwrap() - low_clip.data.iter().min().unwrap();
        let high_span = base_out.data.iter().max().unwrap() - base_out.data.iter().min().unwrap();
        assert!(
            high_span > 45 && high_span < 140,
            "clip_limit=4.0 span should expand cleanly while staying bounded, got {high_span}"
        );
        assert!(
            high_span > low_span + 15,
            "higher clip_limit (span={high_span}) must expand more than clip_limit=1.0 (span={low_span})"
        );
    }

    #[test]
    fn apply_color_map_jet_inferno_and_strided_input() {
        let mut raw = vec![PAD_SENTINEL; 2 * 10];
        raw[0..4].copy_from_slice(&[0, 64, 128, 255]);
        raw[10..14].copy_from_slice(&[255, 192, 32, 0]);
        let strided = Mat::from_raw_parts(raw, 2, 4, 10, 1, ElementType::U8).unwrap();

        let jet = apply_color_map(&strided, ColorMap::Jet).unwrap();
        assert_eq!((jet.rows, jet.cols, jet.channels), (2, 4, 3));
        assert!(jet.is_continuous());
        assert_eq!(jet.at_bgr(0, 0), Some([128, 0, 0]));
        assert_eq!(jet.at_bgr(0, 3), Some([0, 0, 128]));
        assert_eq!(jet.at_bgr(1, 0), Some([0, 0, 128]));
        assert_eq!(jet.at_bgr(1, 3), Some([128, 0, 0]));

        let inferno = apply_color_map(&strided, ColorMap::Inferno).unwrap();
        assert_eq!(inferno.at_bgr(0, 0), Some([4, 0, 0]));
        assert_eq!(inferno.at_bgr(0, 3), Some([164, 255, 252]));
    }

    #[test]
    fn rejects_empty_non_u8_and_wrong_channels() {
        let empty = Mat::empty();
        let u16_1ch = Mat::try_new_with_type(4, 4, 1, ElementType::U16).unwrap();
        let bgr = Mat::try_new(4, 4, 3).unwrap();

        assert!(matches!(
            gaussian_blur(&empty, BlurKernel::Size3),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            gaussian_blur(&u16_1ch, BlurKernel::Size3),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            box_blur(&u16_1ch, 3),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            sharpen(&u16_1ch),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            sobel(&bgr),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            canny(&bgr, 20, 60),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            threshold(&bgr, ThresholdType::Otsu),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            clahe(&bgr, 2.0, (4, 4)),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            apply_color_map(&bgr, ColorMap::Jet),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
    }

    #[test]
    fn into_variants_reuse_dst_and_scratch_allocations() {
        let bgr = make_strided_u8(16, 24, 3, 5);
        let gray = make_strided_u8(16, 24, 1, 5);
        let mut dst = Mat::try_new(16, 24, 4).unwrap();
        let mut scratch = ScratchBuf::with_capacity(16 * 24 * 12);

        let dst_ptr = dst.data.as_ptr();
        let dst_cap = dst.data.capacity();
        let scratch_cap = scratch.capacity();

        gaussian_blur_into(&bgr, &mut dst, BlurKernel::Size3, &mut scratch).unwrap();
        gaussian_blur_into(&bgr, &mut dst, BlurKernel::Size5, &mut scratch).unwrap();
        box_blur_into(&bgr, &mut dst, 5, &mut scratch).unwrap();
        sharpen_into(&bgr, &mut dst).unwrap();
        sobel_into(&gray, &mut dst).unwrap();
        canny_into(&gray, &mut dst, 30, 90, &mut scratch).unwrap();
        threshold_into(&gray, &mut dst, ThresholdType::Binary(100)).unwrap();
        threshold_into(&gray, &mut dst, ThresholdType::Mean).unwrap();
        threshold_into(&gray, &mut dst, ThresholdType::Otsu).unwrap();
        clahe_into(&gray, &mut dst, 2.5, (4, 4), &mut scratch).unwrap();
        apply_color_map_into(&gray, &mut dst, ColorMap::Jet).unwrap();
        apply_color_map_into(&gray, &mut dst, ColorMap::Inferno).unwrap();

        assert_eq!(dst.data.as_ptr(), dst_ptr);
        assert_eq!(dst.data.capacity(), dst_cap);
        assert_eq!(scratch.capacity(), scratch_cap);
    }

    #[test]
    fn into_variants_preserve_dst_strong_exception_safety_on_error() {
        use crate::core::mat::{ColorRange, ColorSpace};

        let mut dst = Mat::try_new(4, 5, 3).unwrap();
        dst.data.fill(0x5C);
        dst.color_space = ColorSpace::Bt709;
        dst.color_range = ColorRange::Limited;
        let snapshot = dst.data.clone();
        let mut scratch = ScratchBuf::new();

        let assert_dst_untouched = |d: &Mat| {
            assert_eq!(
                (d.rows, d.cols, d.channels, d.elem_type),
                (4, 5, 3, ElementType::U8)
            );
            assert_eq!(d.color_space, ColorSpace::Bt709);
            assert_eq!(d.color_range, ColorRange::Limited);
            assert_eq!(d.data, snapshot);
        };

        let empty = Mat::empty();
        let bgr = Mat::try_new(8, 8, 3).unwrap();
        let gray = Mat::try_new(8, 8, 1).unwrap();
        let f32_img = Mat::try_new_with_type(8, 8, 1, ElementType::F32).unwrap();
        let mut truncated = Mat::try_new(8, 8, 1).unwrap();
        truncated.data.truncate(10);

        assert!(gaussian_blur_into(&empty, &mut dst, BlurKernel::Size5, &mut scratch).is_err());
        assert!(gaussian_blur_into(&f32_img, &mut dst, BlurKernel::Size3, &mut scratch).is_err());
        assert!(gaussian_blur_into(&truncated, &mut dst, BlurKernel::Size3, &mut scratch).is_err());
        assert_dst_untouched(&dst);

        assert!(box_blur_into(&bgr, &mut dst, 4, &mut scratch).is_err());
        assert!(box_blur_into(&bgr, &mut dst, 0, &mut scratch).is_err());
        assert!(box_blur_into(&truncated, &mut dst, 3, &mut scratch).is_err());
        assert_dst_untouched(&dst);

        assert!(sharpen_into(&empty, &mut dst).is_err());
        assert!(sharpen_into(&f32_img, &mut dst).is_err());
        assert_dst_untouched(&dst);

        assert!(sobel_into(&bgr, &mut dst).is_err());
        assert!(sobel_into(&truncated, &mut dst).is_err());
        assert_dst_untouched(&dst);

        assert!(canny_into(&gray, &mut dst, 120, 40, &mut scratch).is_err());
        assert!(canny_into(&bgr, &mut dst, 20, 60, &mut scratch).is_err());
        assert!(canny_into(&truncated, &mut dst, 20, 60, &mut scratch).is_err());
        assert_dst_untouched(&dst);

        assert!(threshold_into(&bgr, &mut dst, ThresholdType::Otsu).is_err());
        assert!(threshold_into(&truncated, &mut dst, ThresholdType::Mean).is_err());
        assert_dst_untouched(&dst);

        assert!(clahe_into(&gray, &mut dst, -1.0, (4, 4), &mut scratch).is_err());
        assert!(clahe_into(&gray, &mut dst, 2.0, (0, 4), &mut scratch).is_err());
        assert!(clahe_into(&bgr, &mut dst, 2.0, (4, 4), &mut scratch).is_err());
        assert!(clahe_into(&truncated, &mut dst, 2.0, (4, 4), &mut scratch).is_err());
        assert_dst_untouched(&dst);

        assert!(apply_color_map_into(&bgr, &mut dst, ColorMap::Jet).is_err());
        assert!(apply_color_map_into(&truncated, &mut dst, ColorMap::Inferno).is_err());
        assert_dst_untouched(&dst);
    }
}
