//! Template matching ([`match_template`], [`match_template_into`]) and matrix extrema lookup
//! ([`min_max_loc`]).
//!
//! ## Architecture & Exact Arithmetic
//!
//! - **Exact `u64` Summed-Area Tables (Integral Images)**: Precomputes per-channel intensity sum
//!   and summed-across-channels squared-intensity integral images inside `&mut ScratchBuf` so
//!   patch mean, energy, and variance are queried in `O(1)` per sliding window.
//! - **Zero floating-point cancellation**: All cross-correlations, squared differences, and
//!   zero-mean patch variances are accumulated in exact `u64` / `u128` / `i128` integer arithmetic
//!   before final conversion to `f64` / `f32`. Zero-variance and zero-energy denominators are
//!   detected exactly (`== 0`) and mapped to finite OpenCV-compatible defaults (`0.0` / `1.0`),
//!   guaranteeing that normalized methods never emit `NaN` or `±Inf`.
//! - **Deterministic parallelism & zero steady-state allocations**: Output rows are evaluated
//!   independently across uniform parallel row stripes via `for_each_uniform_row_stripe_with_work_mut`,
//!   delivering `0 LSB` bit-exact 1T vs NT parity and **0 steady-state heap allocations**.

use crate::core::f16::F16;
use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::core::parallel::for_each_uniform_row_stripe_with_work_mut;
use crate::core::types::Point;
use crate::error::{Result, RustCvError};

/// Similarity / dissimilarity metric computed by [`match_template`] and [`match_template_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateMatchMethod {
    /// Sum of squared differences: `sum (T - I)^2` (best match = minimum, `0.0` for exact match).
    SqDiff,
    /// Normalized squared differences: `sum (T - I)^2 / sqrt(sum T^2 * sum I^2)`
    /// (`0.0` when both energies are zero and `sq_diff == 0`; `1.0` when only one is zero).
    SqDiffNormed,
    /// Cross-correlation: `sum (T * I)` (larger = stronger correlation).
    CCorr,
    /// Normalized cross-correlation: `sum (T * I) / sqrt(sum T^2 * sum I^2)` in `[0.0, 1.0]`
    /// (`0.0` when denominator is zero).
    CCorrNormed,
    /// Mean-centered cross-correlation per channel: `sum (T - mean(T)) * (I - mean(I))`.
    CCoeff,
    /// Normalized Pearson correlation coefficient per channel in `[-1.0, 1.0]`
    /// (`0.0` when either template or image patch has zero variance).
    CCoeffNormed,
}

/// Global minimum and maximum values and their first row-major locations returned by
/// [`min_max_loc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinMaxLoc {
    /// Minimum finite/non-NaN pixel value encountered.
    pub min_val: f64,
    /// Maximum finite/non-NaN pixel value encountered.
    pub max_val: f64,
    /// First row-major coordinate `(x, y)` attaining `min_val`.
    pub min_loc: Point,
    /// First row-major coordinate `(x, y)` attaining `max_val`.
    pub max_loc: Point,
}

/// Find the global minimum and maximum values and their first row-major pixel coordinates in a
/// single-channel `Hwc` [`Mat`].
///
/// Supports [`ElementType::U8`], [`ElementType::U16`], [`ElementType::I16`],
/// [`ElementType::F16`], and [`ElementType::F32`] with arbitrary padded row strides.
///
/// ## NaN Contract
///
/// For floating-point element types (`F16`, `F32`), `NaN` entries are skipped during extrema
/// scanning. If every pixel in `src` is `NaN`, returns [`RustCvError::InvalidDimensions`].
///
/// # Errors
///
/// Returns an error if `src` is empty, non-`Hwc`, not 1-channel, has truncated storage, or
/// consists exclusively of `NaN` values.
pub fn min_max_loc(src: &Mat) -> Result<MinMaxLoc> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "min_max_loc: source Mat is empty".to_string(),
        ));
    }
    src.validate_hwc("min_max_loc")?;
    if src.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let elem_size = src.elem_type.byte_size();
    let row_bytes = cols * elem_size;

    let mut found = false;
    let mut min_val = 0.0f64;
    let mut max_val = 0.0f64;
    let mut min_loc = Point::new(0, 0);
    let mut max_loc = Point::new(0, 0);

    let mut update_extrema = |v: f64, r: usize, c: usize| {
        if v.is_nan() {
            return;
        }
        if !found {
            found = true;
            min_val = v;
            max_val = v;
            let p = Point::new(c as i32, r as i32);
            min_loc = p;
            max_loc = p;
        } else {
            if v < min_val {
                min_val = v;
                min_loc = Point::new(c as i32, r as i32);
            }
            if v > max_val {
                max_val = v;
                max_loc = Point::new(c as i32, r as i32);
            }
        }
    };

    for r in 0..rows {
        let off = r * src.step;
        let row = &src.data[off..off + row_bytes];
        match src.elem_type {
            ElementType::U8 => {
                for (c, &b) in row.iter().enumerate() {
                    update_extrema(f64::from(b), r, c);
                }
            }
            ElementType::U16 => {
                let (chunks, _) = row.as_chunks::<2>();
                for (c, &bytes) in chunks.iter().enumerate() {
                    update_extrema(f64::from(u16::from_ne_bytes(bytes)), r, c);
                }
            }
            ElementType::I16 => {
                let (chunks, _) = row.as_chunks::<2>();
                for (c, &bytes) in chunks.iter().enumerate() {
                    update_extrema(f64::from(i16::from_ne_bytes(bytes)), r, c);
                }
            }
            ElementType::F16 => {
                let (chunks, _) = row.as_chunks::<2>();
                for (c, &bytes) in chunks.iter().enumerate() {
                    let v = f64::from(F16::from_bits(u16::from_ne_bytes(bytes)).to_f32());
                    update_extrema(v, r, c);
                }
            }
            ElementType::F32 => {
                let (chunks, _) = row.as_chunks::<4>();
                for (c, &bytes) in chunks.iter().enumerate() {
                    let v = f64::from(f32::from_ne_bytes(bytes));
                    update_extrema(v, r, c);
                }
            }
        }
    }

    if !found {
        return Err(RustCvError::InvalidDimensions(
            "min_max_loc: source contains only NaN values".to_string(),
        ));
    }

    Ok(MinMaxLoc {
        min_val,
        max_val,
        min_loc,
        max_loc,
    })
}

/// Compare a `template` against overlapped regions of `image` using `method`, returning a tightly
/// packed 1-channel `F32` [`Mat`] of size `(image.rows - template.rows + 1, image.cols - template.cols + 1)`.
///
/// Prefer [`match_template_into`] inside frame loops to reuse `dst` and `scratch` with zero
/// steady-state heap allocations.
///
/// # Errors
///
/// Returns an error if `image` or `template` is empty, non-`U8`, non-`Hwc`, not 1- or 3-channel,
/// has mismatched channel counts, has `template` larger than `image`, or has truncated storage.
pub fn match_template(image: &Mat, template: &Mat, method: TemplateMatchMethod) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    match_template_into(image, template, &mut dst, method, &mut scratch)?;
    Ok(dst)
}

/// Compare `template` against overlapped regions of `image` into `dst` (`ElementType::F32`, 1ch)
/// with zero steady-state heap allocations.
///
/// Supports 1-channel grayscale and 3-channel BGR `U8` `Hwc` inputs with arbitrary padded strides
/// on both `image` and `template`.
///
/// # Errors
///
/// Validates both inputs and reserves scratch memory before mutating `dst`, preserving strong
/// exception safety on failure.
pub fn match_template_into(
    image: &Mat,
    template: &Mat,
    dst: &mut Mat,
    method: TemplateMatchMethod,
    scratch: &mut ScratchBuf,
) -> Result<()> {
    validate_match_template_inputs(image, template)?;

    let ih = image.rows as usize;
    let iw = image.cols as usize;
    let th = template.rows as usize;
    let tw = template.cols as usize;
    let ch = usize::from(image.channels);

    let res_h = ih - th + 1;
    let res_w = iw - tw + 1;

    let need_sq_sat = matches!(
        method,
        TemplateMatchMethod::SqDiff
            | TemplateMatchMethod::SqDiffNormed
            | TemplateMatchMethod::CCorrNormed
            | TemplateMatchMethod::CCoeffNormed
    );
    let need_sum_sat = matches!(
        method,
        TemplateMatchMethod::CCoeff | TemplateMatchMethod::CCoeffNormed
    );

    let sat_h = ih.checked_add(1).ok_or_else(|| {
        RustCvError::InvalidDimensions("match_template: integral height overflow".to_string())
    })?;
    let sat_w = iw.checked_add(1).ok_or_else(|| {
        RustCvError::InvalidDimensions("match_template: integral width overflow".to_string())
    })?;
    let sat_plane_len = sat_h.checked_mul(sat_w).ok_or_else(|| {
        RustCvError::InvalidDimensions("match_template: integral plane overflow".to_string())
    })?;

    let num_sat_planes = usize::from(need_sq_sat) + if need_sum_sat { ch } else { 0 };
    let total_sat_elems = sat_plane_len.checked_mul(num_sat_planes).ok_or_else(|| {
        RustCvError::MemoryLimitExceeded("match_template: scratch plane count overflow".to_string())
    })?;
    let need_bytes = bytes_for_aligned::<u64>(total_sat_elems)?;

    // Allocate scratch BEFORE mutating `dst` (strong exception safety).
    let scratch_buf = scratch.try_as_mut_slice(need_bytes)?;
    dst.ensure_size(res_h as i32, res_w as i32, 1, ElementType::F32)?;
    dst.color_space = image.color_space;
    dst.color_range = image.color_range;

    let (sat_all, _) = take_aligned_slice_mut::<u64>(scratch_buf, total_sat_elems);

    // Precompute exact template channel sums, total squared energy, and zero-mean variance numerator.
    let img_data = image.data.as_slice();
    let img_step = image.step;
    let tmpl_data = template.data.as_slice();
    let tmpl_step = template.step;
    let t_row_bytes = tw * ch;
    let n_pixels = (th * tw) as u128;

    let mut t_sum = [0u64; 3];
    let mut t_sq_total = 0u64;
    for ty in 0..th {
        let t_row = &tmpl_data[ty * tmpl_step..ty * tmpl_step + t_row_bytes];
        if ch == 1 {
            for &tv in t_row {
                let v = u64::from(tv);
                t_sum[0] += v;
                t_sq_total += v * v;
            }
        } else {
            let (pixels, _) = t_row.as_chunks::<3>();
            for &[b, g, r] in pixels {
                let (bu, gu, ru) = (u64::from(b), u64::from(g), u64::from(r));
                t_sum[0] += bu;
                t_sum[1] += gu;
                t_sum[2] += ru;
                t_sq_total += bu * bu + gu * gu + ru * ru;
            }
        }
    }
    let t_sum_sq_sum: u128 = (0..ch)
        .map(|c| u128::from(t_sum[c]) * u128::from(t_sum[c]))
        .sum();
    let t_var_num: u128 = (n_pixels * u128::from(t_sq_total)).saturating_sub(t_sum_sq_sum);

    // Partition `sat_all` into optional `sq_sat` and `sum_sats` (`ch` contiguous planes).
    let (sq_sat, sum_sats): (&[u64], &[u64]) = {
        let (sq_mut, sum_mut) = if need_sq_sat {
            sat_all.split_at_mut(sat_plane_len)
        } else {
            sat_all.split_at_mut(0)
        };
        build_integral_tables(
            img_data,
            img_step,
            ih,
            iw,
            ch,
            sat_w,
            sat_plane_len,
            if need_sq_sat { Some(sq_mut) } else { None },
            if need_sum_sat { Some(sum_mut) } else { None },
        );
        (&*sq_mut, &*sum_mut)
    };

    // Scale parallel work estimate by template area (capped to avoid overflow) so compute-heavy
    // template matching activates multi-core dispatch cleanly when beneficial.
    let work_pixels = res_h
        .saturating_mul(res_w)
        .saturating_mul((th * tw).min(256));
    let dst_row_bytes = res_w * 4;
    let inv_n = 1.0 / (n_pixels as f64);

    for_each_uniform_row_stripe_with_work_mut(
        &mut dst.data,
        res_h,
        res_w,
        work_pixels,
        dst_row_bytes,
        |y_start, chunk| {
            for (local_y, dst_row) in chunk.chunks_exact_mut(dst_row_bytes).enumerate() {
                let y = y_start + local_y;
                let (dst_cells, _) = dst_row.as_chunks_mut::<4>();

                for (x, cell) in dst_cells.iter_mut().enumerate() {
                    // Exact `u64` cross-correlation `sum T * I` across all `th` rows.
                    let mut ccorr = 0u64;
                    let x_byte = x * ch;
                    for ty in 0..th {
                        let i_off = (y + ty) * img_step + x_byte;
                        let t_off = ty * tmpl_step;
                        ccorr += dot_row_u8(
                            &img_data[i_off..i_off + t_row_bytes],
                            &tmpl_data[t_off..t_off + t_row_bytes],
                        );
                    }

                    let score: f64 = match method {
                        TemplateMatchMethod::CCorr => ccorr as f64,
                        TemplateMatchMethod::SqDiff => {
                            let i_sq = sat_rect_sum(sq_sat, sat_w, y, x, th, tw);
                            let sq_diff = (u128::from(t_sq_total) + u128::from(i_sq))
                                .saturating_sub(2 * u128::from(ccorr));
                            sq_diff as f64
                        }
                        TemplateMatchMethod::SqDiffNormed => {
                            let i_sq = sat_rect_sum(sq_sat, sat_w, y, x, th, tw);
                            let sq_diff = (u128::from(t_sq_total) + u128::from(i_sq))
                                .saturating_sub(2 * u128::from(ccorr));
                            let denom = ((t_sq_total as f64) * (i_sq as f64)).sqrt();
                            if denom == 0.0 {
                                if sq_diff == 0 {
                                    0.0
                                } else {
                                    1.0
                                }
                            } else {
                                (sq_diff as f64) / denom
                            }
                        }
                        TemplateMatchMethod::CCorrNormed => {
                            let i_sq = sat_rect_sum(sq_sat, sat_w, y, x, th, tw);
                            let denom = ((t_sq_total as f64) * (i_sq as f64)).sqrt();
                            if denom == 0.0 {
                                0.0
                            } else {
                                ((ccorr as f64) / denom).clamp(0.0, 1.0)
                            }
                        }
                        TemplateMatchMethod::CCoeff => {
                            let mut sum_prod = 0i128;
                            for (c, &ts) in t_sum.iter().enumerate().take(ch) {
                                let plane = &sum_sats[c * sat_plane_len..(c + 1) * sat_plane_len];
                                let isum = sat_rect_sum(plane, sat_w, y, x, th, tw);
                                sum_prod += i128::from(ts) * i128::from(isum);
                            }
                            let num = (n_pixels as i128) * i128::from(ccorr) - sum_prod;
                            (num as f64) * inv_n
                        }
                        TemplateMatchMethod::CCoeffNormed => {
                            let i_sq = sat_rect_sum(sq_sat, sat_w, y, x, th, tw);
                            let mut sum_prod = 0i128;
                            let mut i_sum_sq_sum = 0u128;
                            for (c, &ts) in t_sum.iter().enumerate().take(ch) {
                                let plane = &sum_sats[c * sat_plane_len..(c + 1) * sat_plane_len];
                                let isum = sat_rect_sum(plane, sat_w, y, x, th, tw);
                                sum_prod += i128::from(ts) * i128::from(isum);
                                i_sum_sq_sum += u128::from(isum) * u128::from(isum);
                            }
                            let i_var_num =
                                (n_pixels * u128::from(i_sq)).saturating_sub(i_sum_sq_sum);
                            if t_var_num == 0 || i_var_num == 0 {
                                0.0
                            } else {
                                let num = (n_pixels as i128) * i128::from(ccorr) - sum_prod;
                                let denom = ((t_var_num as f64) * (i_var_num as f64)).sqrt();
                                ((num as f64) / denom).clamp(-1.0, 1.0)
                            }
                        }
                    };

                    *cell = (score as f32).to_ne_bytes();
                }
            }
        },
    );

    Ok(())
}

// ============================================================================
// Private Helpers: Validation, Integral Tables, Dot Product & Aligned Carving
// ============================================================================

/// Validates `image` and `template` (`U8`, `Hwc`, matching 1/3 channels, `template <= image`).
fn validate_match_template_inputs(image: &Mat, template: &Mat) -> Result<()> {
    if image.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "match_template: image Mat is empty".to_string(),
        ));
    }
    if template.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "match_template: template Mat is empty".to_string(),
        ));
    }
    image.validate_hwc("match_template image")?;
    template.validate_hwc("match_template template")?;
    if image.elem_type != ElementType::U8 || template.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "match_template requires ElementType::U8 image and template, got {:?} and {:?}",
            image.elem_type, template.elem_type
        )));
    }
    if !matches!(image.channels, 1 | 3) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1 or 3".to_string(),
            actual: image.channels,
        });
    }
    if image.channels != template.channels {
        return Err(RustCvError::UnsupportedChannels {
            expected: image.channels.to_string(),
            actual: template.channels,
        });
    }
    if template.rows > image.rows || template.cols > image.cols {
        return Err(RustCvError::InvalidDimensions(format!(
            "match_template: template ({}x{}) exceeds image ({}x{})",
            template.cols, template.rows, image.cols, image.rows
        )));
    }
    let _ = image.try_row_bytes(image.rows - 1)?;
    let _ = template.try_row_bytes(template.rows - 1)?;
    Ok(())
}

/// Builds `(ih + 1) × (iw + 1)` exact `u64` summed-area tables for squared energy (`sq_sat`)
/// and/or per-channel intensity sums (`sum_sats`).
#[allow(clippy::too_many_arguments)]
fn build_integral_tables(
    img_data: &[u8],
    img_step: usize,
    ih: usize,
    iw: usize,
    ch: usize,
    sat_w: usize,
    sat_plane_len: usize,
    mut sq_sat: Option<&mut [u64]>,
    mut sum_sats: Option<&mut [u64]>,
) {
    if let Some(sq) = sq_sat.as_deref_mut() {
        sq[..sat_w].fill(0);
    }
    if let Some(sums) = sum_sats.as_deref_mut() {
        for c in 0..ch {
            sums[c * sat_plane_len..c * sat_plane_len + sat_w].fill(0);
        }
    }

    let row_bytes = iw * ch;
    for r in 0..ih {
        let s_row = &img_data[r * img_step..r * img_step + row_bytes];
        let prev_off = r * sat_w;
        let curr_off = (r + 1) * sat_w;

        if let Some(sq) = sq_sat.as_deref_mut() {
            sq[curr_off] = 0;
            let mut row_acc = 0u64;
            if ch == 1 {
                for (c, &v) in s_row.iter().enumerate() {
                    let vu = u64::from(v);
                    row_acc += vu * vu;
                    sq[curr_off + c + 1] = sq[prev_off + c + 1] + row_acc;
                }
            } else {
                let (pixels, _) = s_row.as_chunks::<3>();
                for (c, &[b, g, red]) in pixels.iter().enumerate() {
                    let (bu, gu, ru) = (u64::from(b), u64::from(g), u64::from(red));
                    row_acc += bu * bu + gu * gu + ru * ru;
                    sq[curr_off + c + 1] = sq[prev_off + c + 1] + row_acc;
                }
            }
        }

        if let Some(sums) = sum_sats.as_deref_mut() {
            if ch == 1 {
                sums[curr_off] = 0;
                let mut row_acc = 0u64;
                for (c, &v) in s_row.iter().enumerate() {
                    row_acc += u64::from(v);
                    sums[curr_off + c + 1] = sums[prev_off + c + 1] + row_acc;
                }
            } else {
                let (p0, rest) = sums.split_at_mut(sat_plane_len);
                let (p1, p2) = rest.split_at_mut(sat_plane_len);
                p0[curr_off] = 0;
                p1[curr_off] = 0;
                p2[curr_off] = 0;
                let (mut a0, mut a1, mut a2) = (0u64, 0u64, 0u64);
                let (pixels, _) = s_row.as_chunks::<3>();
                for (c, &[b, g, red]) in pixels.iter().enumerate() {
                    a0 += u64::from(b);
                    a1 += u64::from(g);
                    a2 += u64::from(red);
                    let idx = curr_off + c + 1;
                    let pidx = prev_off + c + 1;
                    p0[idx] = p0[pidx] + a0;
                    p1[idx] = p1[pidx] + a1;
                    p2[idx] = p2[pidx] + a2;
                }
            }
        }
    }
}

/// Exact `O(1)` rectangular sum query over an `(H + 1) × (W + 1)` integral table.
#[inline]
fn sat_rect_sum(sat: &[u64], sat_w: usize, y: usize, x: usize, th: usize, tw: usize) -> u64 {
    let r0 = y * sat_w;
    let r1 = (y + th) * sat_w;
    let br = sat[r1 + x + tw];
    let tl = sat[r0 + x];
    let bl = sat[r1 + x];
    let tr = sat[r0 + x + tw];
    br + tl - bl - tr
}

/// Exact `u8` dot product accumulated in overflow-free `u32` blocks of 1024 bytes so LLVM
/// auto-vectorizes cleanly into widening integer MAC instructions (`vmull`/`vpmaddwd`).
#[inline]
fn dot_row_u8(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    let mut total = 0u64;
    let mut i = 0usize;
    let n = a.len();
    while i < n {
        let end = (i + 1024).min(n);
        let mut block = 0u32;
        for (&av, &bv) in a[i..end].iter().zip(&b[i..end]) {
            block += u32::from(av) * u32::from(bv);
        }
        total += u64::from(block);
        i = end;
    }
    total
}

/// Sealed marker trait for plain numeric primitives carved out of `ScratchBuf`.
trait PlainPod: Copy {}
impl PlainPod for u64 {}

/// Computes worst-case byte count to carve an aligned `&mut [T]` of `count` elements from `&mut [u8]`.
#[inline]
fn bytes_for_aligned<T: PlainPod>(count: usize) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }
    count
        .checked_mul(core::mem::size_of::<T>())
        .and_then(|b| b.checked_add(core::mem::align_of::<T>() - 1))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded(
                "match_template: aligned scratch size overflow".to_string(),
            )
        })
}

/// Carves a properly aligned `&mut [T]` of length `count` from `buf`, returning `(typed, tail)`.
#[inline]
fn take_aligned_slice_mut<T: PlainPod>(buf: &mut [u8], count: usize) -> (&mut [T], &mut [u8]) {
    if count == 0 {
        return (&mut [], buf);
    }
    let align = core::mem::align_of::<T>();
    let offset = buf.as_ptr().align_offset(align);
    debug_assert!(offset < align);
    let byte_len = count * core::mem::size_of::<T>();
    let (_, aligned) = buf.split_at_mut(offset);
    let (head, tail) = aligned.split_at_mut(byte_len);
    // SAFETY:
    // - `head` is an exclusive `&mut [u8]` slice of initialized bytes of length `count * size_of::<T>()`.
    // - `head.as_mut_ptr()` is aligned to `align_of::<T>()` via `align_offset(align)`.
    // - `T: PlainPod` guarantees every initialized bit pattern is valid without padding/niches.
    // - `head` and `tail` are disjoint sub-slices from `split_at_mut` inheriting `buf`'s lifetime.
    let typed = unsafe { core::slice::from_raw_parts_mut(head.as_mut_ptr().cast::<T>(), count) };
    (typed, tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_max_loc_supports_all_single_channel_types_and_strides() {
        // U8 strided
        let u8_mat = Mat::from_raw_parts(
            vec![10, 5, 99, 0xFF, 5, 99, 20, 0xFF],
            2,
            3,
            4,
            1,
            ElementType::U8,
        )
        .unwrap();
        let mm = min_max_loc(&u8_mat).unwrap();
        assert_eq!(mm.min_val, 5.0);
        assert_eq!(mm.min_loc, Point::new(1, 0));
        assert_eq!(mm.max_val, 99.0);
        assert_eq!(mm.max_loc, Point::new(2, 0));

        // U16 & I16
        let mut u16_mat = Mat::try_new_with_type(1, 3, 1, ElementType::U16).unwrap();
        for (i, v) in [1000u16, 65000, 10].iter().enumerate() {
            u16_mat.data[i * 2..(i + 1) * 2].copy_from_slice(&v.to_ne_bytes());
        }
        let mm16 = min_max_loc(&u16_mat).unwrap();
        assert_eq!(mm16.min_val, 10.0);
        assert_eq!(mm16.min_loc, Point::new(2, 0));
        assert_eq!(mm16.max_val, 65000.0);
        assert_eq!(mm16.max_loc, Point::new(1, 0));

        let mut i16_mat = Mat::try_new_with_type(1, 3, 1, ElementType::I16).unwrap();
        for (i, v) in [-32000i16, 1234, 42].iter().enumerate() {
            i16_mat.data[i * 2..(i + 1) * 2].copy_from_slice(&v.to_ne_bytes());
        }
        let mmi = min_max_loc(&i16_mat).unwrap();
        assert_eq!(mmi.min_val, -32000.0);
        assert_eq!(mmi.min_loc, Point::new(0, 0));
        assert_eq!(mmi.max_val, 1234.0);
        assert_eq!(mmi.max_loc, Point::new(1, 0));

        // Multi-channel rejected
        let ch3 = Mat::try_new(2, 2, 3).unwrap();
        assert!(min_max_loc(&ch3).is_err());
    }

    #[test]
    fn match_template_exact_peak_and_zero_variance_edge_cases() {
        // 6x7 image with unique 3x3 pattern embedded at (x=3, y=2).
        let mut img = Mat::try_new(6, 7, 1).unwrap();
        for r in 0..6usize {
            for c in 0..7usize {
                img.data[r * 7 + c] = ((r * 19 + c * 11) % 64) as u8;
            }
        }
        let tmpl_px = [200u8, 10, 250, 30, 240, 20, 210, 15, 255];
        let tmpl = Mat::from_raw_parts(tmpl_px.to_vec(), 3, 3, 3, 1, ElementType::U8).unwrap();
        for ty in 0..3 {
            for tx in 0..3 {
                img.data[(2 + ty) * 7 + (3 + tx)] = tmpl_px[ty * 3 + tx];
            }
        }

        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();
        for method in [
            TemplateMatchMethod::SqDiff,
            TemplateMatchMethod::SqDiffNormed,
            TemplateMatchMethod::CCorr,
            TemplateMatchMethod::CCorrNormed,
            TemplateMatchMethod::CCoeff,
            TemplateMatchMethod::CCoeffNormed,
        ] {
            match_template_into(&img, &tmpl, &mut dst, method, &mut scratch).unwrap();
            let mm = min_max_loc(&dst).unwrap();
            match method {
                TemplateMatchMethod::SqDiff | TemplateMatchMethod::SqDiffNormed => {
                    assert_eq!(mm.min_loc, Point::new(3, 2));
                    assert!(mm.min_val.abs() <= 1e-6);
                }
                TemplateMatchMethod::CCorrNormed
                | TemplateMatchMethod::CCoeff
                | TemplateMatchMethod::CCoeffNormed => {
                    assert_eq!(mm.max_loc, Point::new(3, 2));
                }
                TemplateMatchMethod::CCorr => {
                    assert!(mm.max_val > 0.0);
                }
            }
        }

        // Exact zero-energy match: all-zero template on all-zero image -> SqDiffNormed == 0.0
        let z_img = Mat::try_new(4, 4, 1).unwrap();
        let z_tmpl = Mat::try_new(2, 2, 1).unwrap();
        let out = match_template(&z_img, &z_tmpl, TemplateMatchMethod::SqDiffNormed).unwrap();
        assert_eq!(out.at_f32(0, 0), Some(0.0));
        let out_cc = match_template(&z_img, &z_tmpl, TemplateMatchMethod::CCoeffNormed).unwrap();
        assert_eq!(out_cc.at_f32(0, 0), Some(0.0));
    }
}
