//! ARM64 NEON hot-path `imgproc` kernels (`cvt_color`, `resize`, `gaussian_blur`, `box_blur`,
//! `sobel`).
//!
//! ## Fixed-Point Design & 0-LSB Parity
//!
//! Every kernel matches the scalar reference **bit-for-bit (`0 LSB`)** by preserving identical
//! integer widths and rounding biases:
//! - `BGR -> Gray`: 2× unrolled (32 pixels / 96 B -> 32 B per iter) using paired `vld3q_u8`
//!   de-interleave + `vmull_u8`/`vmlal_u8` (`29*B + 150*G + 77*R <= 65_280 <= u16::MAX`) +
//!   `vrshrn_n_u16::<8>` for exact `(sum + 128) >> 8`.
//! - `BGR -> HSV`: 16 pixels / iter via `vld3q_u8`/`vst3q_u8`, branchless `vbslq_u8` sector
//!   selection, and Q17 `.rodata` reciprocal LUT (`HSV_SDIV_LUT` / `HSV_HDIV_LUT`) multiply-add
//!   with zero integer divisions (`0 LSB` bit-exact).
//! - `resize` vertical blend: processes 4 `u32` lanes per vector (16 elements / iter) via
//!   `vmulq_u32` / `vmlaq_u32` + `vshrq_n_u32::<24>` in Q24 (`peak 4,286,578,688 <= u32::MAX`).
//! - `gaussian_blur` (`3×3` & `5×5`): exact `[1, 2, 1] / 4` (`vrshrn::<2>`) and
//!   `[1, 4, 6, 4, 1] / 16` (`vrshrn::<4>`) in widened `u16` lanes.
//! - `box_blur`: replaces integer division with 32-bit `vmulq_u32` by `box_blur_u32_recip(k)`
//!   and logical `vshrq_n_u32::<24>` (`peak 4,286,610,688 <= u32::MAX`) for `k <= 255`.
//! - `sobel`: widened signed 16-bit `Gx` / `Gy` (`[-1020, +1020]`) with saturating `|Gx| + |Gy|`
//!   clamped to `[0, 255]` via `vqmovun_s16`.
//!
//! Any trailing tail shorter than one SIMD vector falls through to the matching scalar function.

use std::arch::aarch64::*;

use super::{
    bgr_to_bgra_row_scalar, bgr_to_gray_row_scalar, bgr_to_hsv_row_scalar, bgra_to_bgr_row_scalar,
    box_blur_div_u32_row_scalar, box_blur_slide_u32_row_scalar, box_blur_u32_recip,
    gaussian_3tap_row_scalar, gaussian_5tap_row_scalar, lut_remap_u8_row_scalar,
    morph_max3_u8_row_scalar, morph_max_acc_u8_row_scalar, morph_min3_u8_row_scalar,
    morph_min_acc_u8_row_scalar, pyr_down_horiz_row_ch1_scalar, pyr_down_horiz_row_ch3_scalar,
    pyr_down_horiz_row_ch4_scalar, pyr_down_vert_u16_row_scalar, pyr_up_horiz_row_ch1_scalar,
    pyr_up_horiz_row_ch3_scalar, pyr_up_horiz_row_ch4_scalar, pyr_up_vert_even_u16_row_scalar,
    pyr_up_vert_odd_u16_row_scalar, resize_bilinear_horiz_2x_ch1_scalar,
    resize_bilinear_horiz_2x_ch3_scalar, resize_bilinear_horiz_2x_ch4_scalar,
    resize_bilinear_horiz_row_ch1_scalar, resize_bilinear_horiz_row_ch3_scalar,
    resize_bilinear_horiz_row_ch4_scalar, resize_bilinear_vert_u16_row_scalar,
    resize_bilinear_vert_u8_row_scalar, sobel_3x3_interior_row_scalar, swap_rb_row_scalar,
    warp_affine_bilinear_interior_ch1_scalar, warp_affine_bilinear_interior_ch3_scalar,
    warp_affine_bilinear_interior_ch4_scalar, warp_affine_interior_bounds_valid, HSV_HALF_I32,
    HSV_HALF_U32, HSV_HDIV_LUT, HSV_SDIV_LUT,
};

/// NEON `BGR <-> RGB` row swap using 16-pixel `vld3q_u8` / `vst3q_u8` (48 B / iter).
pub(crate) fn swap_rb_row_neon(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();
        // SAFETY: `aarch64` with NEON is enforced by the module `#[cfg]`.
        // `px + 16 <= n_px` guarantees `px * 3 + 48 <= src_row.len()` and `dst_row.len()`.
        unsafe {
            while px + 16 <= n_px {
                let off = px * 3;
                let v = vld3q_u8(src_ptr.add(off));
                vst3q_u8(dst_ptr.add(off), uint8x16x3_t(v.2, v.1, v.0));
                px += 16;
            }
        }
    }

    if px < n_px {
        swap_rb_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// NEON `BGR -> Gray` row conversion (`(29*B + 150*G + 77*R + 128) >> 8`), 2× unrolled
/// (32 px / 96 B -> 32 B per iter) with a 16-pixel remainder and scalar tail.
pub(crate) fn bgr_to_gray_row_neon(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len());
    let mut px = 0usize;

    if n_px >= 16 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();
        // SAFETY: `aarch64` with NEON is enforced by the module `#[cfg]`.
        // - In the 2× unrolled loop, `px + 32 <= n_px` guarantees `px * 3 + 96 <= src_row.len()`
        //   (96 readable bytes) and `px + 32 <= dst_row.len()` (32 writable bytes).
        // - In the 16-pixel remainder, `px + 16 <= n_px` guarantees 48 readable bytes in `src_row`
        //   and 16 writable bytes in `dst_row`.
        // - Max weighted sum `256 * 255 = 65_280 <= u16::MAX`; `vrshrn_n_u16::<8>` performs exact
        //   17-bit `(sum + 128) >> 8` rounding without overflow.
        unsafe {
            let wb = vdup_n_u8(29);
            let wg = vdup_n_u8(150);
            let wr = vdup_n_u8(77);

            while px + 32 <= n_px {
                let off = px * 3;
                let v0 = vld3q_u8(src_ptr.add(off));
                let v1 = vld3q_u8(src_ptr.add(off + 48));

                let lo0 = vmlal_u8(
                    vmlal_u8(vmull_u8(vget_low_u8(v0.0), wb), vget_low_u8(v0.1), wg),
                    vget_low_u8(v0.2),
                    wr,
                );
                let lo1 = vmlal_u8(
                    vmlal_u8(vmull_u8(vget_low_u8(v1.0), wb), vget_low_u8(v1.1), wg),
                    vget_low_u8(v1.2),
                    wr,
                );
                let hi0 = vmlal_u8(
                    vmlal_u8(vmull_u8(vget_high_u8(v0.0), wb), vget_high_u8(v0.1), wg),
                    vget_high_u8(v0.2),
                    wr,
                );
                let hi1 = vmlal_u8(
                    vmlal_u8(vmull_u8(vget_high_u8(v1.0), wb), vget_high_u8(v1.1), wg),
                    vget_high_u8(v1.2),
                    wr,
                );

                let out0 = vcombine_u8(vrshrn_n_u16::<8>(lo0), vrshrn_n_u16::<8>(hi0));
                let out1 = vcombine_u8(vrshrn_n_u16::<8>(lo1), vrshrn_n_u16::<8>(hi1));
                vst1q_u8(dst_ptr.add(px), out0);
                vst1q_u8(dst_ptr.add(px + 16), out1);
                px += 32;
            }

            if px + 16 <= n_px {
                let v = vld3q_u8(src_ptr.add(px * 3));
                let lo = vmlal_u8(
                    vmlal_u8(vmull_u8(vget_low_u8(v.0), wb), vget_low_u8(v.1), wg),
                    vget_low_u8(v.2),
                    wr,
                );
                let hi = vmlal_u8(
                    vmlal_u8(vmull_u8(vget_high_u8(v.0), wb), vget_high_u8(v.1), wg),
                    vget_high_u8(v.2),
                    wr,
                );
                let out = vcombine_u8(vrshrn_n_u16::<8>(lo), vrshrn_n_u16::<8>(hi));
                vst1q_u8(dst_ptr.add(px), out);
                px += 16;
            }
        }
    }

    if px < n_px {
        bgr_to_gray_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px..n_px]);
    }
}

/// NEON division-free `BGR -> HSV` row conversion (16 px / 48 B per iter) using `vld3q_u8` /
/// `vst3q_u8`, branchless `vbslq_u8` sector selection, and Q17 `.rodata` reciprocal LUTs
/// (`0 LSB` bit-exact with [`bgr_to_hsv_row_scalar`]).
pub(crate) fn bgr_to_hsv_row_neon(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();

        // SAFETY: `aarch64` with NEON is enforced by the module `#[cfg]`.
        // `px + 16 <= n_px` guarantees `px * 3 + 48 <= src_row.len()` and `dst_row.len()`.
        // Every stack buffer (`max_arr`, `delta_arr`, `sdiv_arr`, `hdiv_arr`) has exact length 16,
        // matching the 16-byte `vst1q_u8` stores and four 4-lane `vld1q_u32`/`vld1q_s32` loads.
        // All LUT indices come from `u8` values (`0..=255`), strictly within the 256-entry LUTs.
        unsafe {
            let v0 = vdupq_n_u8(0);
            let v60 = vdupq_n_u8(60);
            let v120 = vdupq_n_u8(120);
            let v180_s16 = vdupq_n_s16(180);
            let v_half_u32 = vdupq_n_u32(HSV_HALF_U32);
            let v_half_s32 = vdupq_n_s32(HSV_HALF_I32);

            let mut max_arr = [0u8; 16];
            let mut delta_arr = [0u8; 16];
            let mut sdiv_arr = [0u32; 16];
            let mut hdiv_arr = [0i32; 16];

            while px + 16 <= n_px {
                let off = px * 3;
                let v = vld3q_u8(src_ptr.add(off));
                let b = v.0;
                let g = v.1;
                let r = v.2;

                let vmax = vmaxq_u8(vmaxq_u8(b, g), r);
                let vmin = vminq_u8(vminq_u8(b, g), r);
                let vdelta = vsubq_u8(vmax, vmin);

                // Priority: `max == r` -> base 0, diff = g - b;
                // else `max == g` -> base 60, diff = b - r;
                // else (`max == b`) -> base 120, diff = r - g.
                let mask_r = vceqq_u8(vmax, r);
                let mask_g = vceqq_u8(vmax, g);
                let base8 = vbslq_u8(mask_r, v0, vbslq_u8(mask_g, v60, v120));
                let diff_a = vbslq_u8(mask_r, g, vbslq_u8(mask_g, b, r));
                let diff_c = vbslq_u8(mask_r, b, vbslq_u8(mask_g, r, g));

                // `vsubl_u8` wraps in `u16` and reinterprets identically as signed `i16 ∈ [-255, 255]`.
                let diff_lo16 =
                    vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(diff_a), vget_low_u8(diff_c)));
                let diff_hi16 =
                    vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(diff_a), vget_high_u8(diff_c)));

                // Gather Q17 reciprocals from `.rodata` LUTs (L1-resident, 2 KiB total).
                vst1q_u8(max_arr.as_mut_ptr(), vmax);
                vst1q_u8(delta_arr.as_mut_ptr(), vdelta);
                for i in 0..16 {
                    sdiv_arr[i] = HSV_SDIV_LUT[usize::from(max_arr[i])];
                    hdiv_arr[i] = HSV_HDIV_LUT[usize::from(delta_arr[i])];
                }

                // Saturation S = ((delta * SDIV[max] + 2^16) >> 17) across 4 × 4 u32 lanes.
                let d_lo16 = vmovl_u8(vget_low_u8(vdelta));
                let d_hi16 = vmovl_u8(vget_high_u8(vdelta));
                let s0 = vmovn_u32(vshrq_n_u32::<17>(vmlaq_u32(
                    v_half_u32,
                    vmovl_u16(vget_low_u16(d_lo16)),
                    vld1q_u32(sdiv_arr.as_ptr()),
                )));
                let s1 = vmovn_u32(vshrq_n_u32::<17>(vmlaq_u32(
                    v_half_u32,
                    vmovl_u16(vget_high_u16(d_lo16)),
                    vld1q_u32(sdiv_arr.as_ptr().add(4)),
                )));
                let s2 = vmovn_u32(vshrq_n_u32::<17>(vmlaq_u32(
                    v_half_u32,
                    vmovl_u16(vget_low_u16(d_hi16)),
                    vld1q_u32(sdiv_arr.as_ptr().add(8)),
                )));
                let s3 = vmovn_u32(vshrq_n_u32::<17>(vmlaq_u32(
                    v_half_u32,
                    vmovl_u16(vget_high_u16(d_hi16)),
                    vld1q_u32(sdiv_arr.as_ptr().add(12)),
                )));
                let s_u8 = vcombine_u8(
                    vmovn_u16(vcombine_u16(s0, s1)),
                    vmovn_u16(vcombine_u16(s2, s3)),
                );

                // Hue q = (diff * HDIV[delta] + 2^16 + (diff >> 31)) >> 17 across 4 × 4 i32 lanes.
                let df0 = vmovl_s16(vget_low_s16(diff_lo16));
                let df1 = vmovl_s16(vget_high_s16(diff_lo16));
                let df2 = vmovl_s16(vget_low_s16(diff_hi16));
                let df3 = vmovl_s16(vget_high_s16(diff_hi16));

                let q0 = vmovn_s32(vshrq_n_s32::<17>(vaddq_s32(
                    vmlaq_s32(v_half_s32, df0, vld1q_s32(hdiv_arr.as_ptr())),
                    vshrq_n_s32::<31>(df0),
                )));
                let q1 = vmovn_s32(vshrq_n_s32::<17>(vaddq_s32(
                    vmlaq_s32(v_half_s32, df1, vld1q_s32(hdiv_arr.as_ptr().add(4))),
                    vshrq_n_s32::<31>(df1),
                )));
                let q2 = vmovn_s32(vshrq_n_s32::<17>(vaddq_s32(
                    vmlaq_s32(v_half_s32, df2, vld1q_s32(hdiv_arr.as_ptr().add(8))),
                    vshrq_n_s32::<31>(df2),
                )));
                let q3 = vmovn_s32(vshrq_n_s32::<17>(vaddq_s32(
                    vmlaq_s32(v_half_s32, df3, vld1q_s32(hdiv_arr.as_ptr().add(12))),
                    vshrq_n_s32::<31>(df3),
                )));

                // Branchless wrap: `h_raw = base + q ∈ [-30, +150]`; add 180 where `h_raw < 0`.
                let base_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(base8)));
                let base_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(base8)));
                let h_raw_lo = vaddq_s16(base_lo, vcombine_s16(q0, q1));
                let h_raw_hi = vaddq_s16(base_hi, vcombine_s16(q2, q3));

                let h_lo = vaddq_s16(h_raw_lo, vandq_s16(vshrq_n_s16::<15>(h_raw_lo), v180_s16));
                let h_hi = vaddq_s16(h_raw_hi, vandq_s16(vshrq_n_s16::<15>(h_raw_hi), v180_s16));
                let h_u8 = vcombine_u8(
                    vmovn_u16(vreinterpretq_u16_s16(h_lo)),
                    vmovn_u16(vreinterpretq_u16_s16(h_hi)),
                );

                vst3q_u8(dst_ptr.add(off), uint8x16x3_t(h_u8, s_u8, vmax));
                px += 16;
            }
        }
    }

    if px < n_px {
        bgr_to_hsv_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// NEON `BGRA -> BGR` row conversion using 16-pixel `vld4q_u8` / `vst3q_u8` (64 B -> 48 B).
pub(crate) fn bgra_to_bgr_row_neon(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 4).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();
        // SAFETY: `px + 16 <= n_px` guarantees `64` readable bytes and `48` writable bytes.
        unsafe {
            while px + 16 <= n_px {
                let v = vld4q_u8(src_ptr.add(px * 4));
                vst3q_u8(dst_ptr.add(px * 3), uint8x16x3_t(v.0, v.1, v.2));
                px += 16;
            }
        }
    }

    if px < n_px {
        bgra_to_bgr_row_scalar(&src_row[px * 4..n_px * 4], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// NEON `BGR -> BGRA` row conversion using 16-pixel `vld3q_u8` / `vst4q_u8` (48 B -> 64 B).
pub(crate) fn bgr_to_bgra_row_neon(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 4);
    let mut px = 0usize;

    if n_px >= 16 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();
        // SAFETY: `px + 16 <= n_px` guarantees `48` readable bytes and `64` writable bytes.
        unsafe {
            let alpha = vdupq_n_u8(255);
            while px + 16 <= n_px {
                let v = vld3q_u8(src_ptr.add(px * 3));
                vst4q_u8(dst_ptr.add(px * 4), uint8x16x4_t(v.0, v.1, v.2, alpha));
                px += 16;
            }
        }
    }

    if px < n_px {
        bgr_to_bgra_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 4..n_px * 4]);
    }
}

/// NEON 1:1 horizontal vertical-only bilinear blend `u8 × u8 -> u8` (Q15 -> Q7 -> u8), 16 B/iter.
pub(crate) fn resize_bilinear_vert_u8_row_neon(
    top: &[u8],
    bot: &[u8],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let tp = top.as_ptr();
        let bp = bot.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable bytes in `top`/`bot` and 16 writable bytes
        // in `dst`. `t_q7, b_q7 ∈ [0, 32_640]`, so `b_q7 - t_q7 ∈ [-32_640, +32_640]`, matching
        // scalar `q15mulr` bit-for-bit via `vqrdmulhq_s16` and `vrshrn_n_u16::<7>`.
        unsafe {
            let v_wy = vdupq_n_s16(wy_q15);
            while i + 16 <= n {
                let tv = vld1q_u8(tp.add(i));
                let bv = vld1q_u8(bp.add(i));

                let t_lo = vreinterpretq_s16_u16(vshll_n_u8::<7>(vget_low_u8(tv)));
                let b_lo = vreinterpretq_s16_u16(vshll_n_u8::<7>(vget_low_u8(bv)));
                let v_lo = vreinterpretq_u16_s16(vaddq_s16(
                    t_lo,
                    vqrdmulhq_s16(vsubq_s16(b_lo, t_lo), v_wy),
                ));

                let t_hi = vreinterpretq_s16_u16(vshll_n_u8::<7>(vget_high_u8(tv)));
                let b_hi = vreinterpretq_s16_u16(vshll_n_u8::<7>(vget_high_u8(bv)));
                let v_hi = vreinterpretq_u16_s16(vaddq_s16(
                    t_hi,
                    vqrdmulhq_s16(vsubq_s16(b_hi, t_hi), v_wy),
                ));

                let out = vcombine_u8(vrshrn_n_u16::<7>(v_lo), vrshrn_n_u16::<7>(v_hi));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        resize_bilinear_vert_u8_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], wy_q15);
    }
}

/// NEON 16-bit Q7 (`0..=32_640`) vertical bilinear blend `u16 × u16 -> u8`, 16 elements / iter.
pub(crate) fn resize_bilinear_vert_u16_row_neon(
    top: &[u16],
    bot: &[u16],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let tp = top.as_ptr().cast::<i16>();
        let bp = bot.as_ptr().cast::<i16>();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`/`i16` elements in `top`/`bot` and
        // 16 writable `u8` bytes in `dst`. Inputs lie in `0..=32_640 <= i16::MAX`.
        unsafe {
            let v_wy = vdupq_n_s16(wy_q15);
            while i + 16 <= n {
                let t0 = vld1q_s16(tp.add(i));
                let b0 = vld1q_s16(bp.add(i));
                let t1 = vld1q_s16(tp.add(i + 8));
                let b1 = vld1q_s16(bp.add(i + 8));

                let v0 =
                    vreinterpretq_u16_s16(vaddq_s16(t0, vqrdmulhq_s16(vsubq_s16(b0, t0), v_wy)));
                let v1 =
                    vreinterpretq_u16_s16(vaddq_s16(t1, vqrdmulhq_s16(vsubq_s16(b1, t1), v_wy)));
                let out = vcombine_u8(vrshrn_n_u16::<7>(v0), vrshrn_n_u16::<7>(v1));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        resize_bilinear_vert_u16_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], wy_q15);
    }
}

/// NEON exact 2:1 horizontal bilinear decimation (`(p0 + p1) << 6`), 1-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_2x_ch1_neon(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = dst_q7.len().min(src_row.len() / 2);
    let mut dc = 0usize;
    if n_dst >= 8 {
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        // SAFETY: `dc + 8 <= n_dst` guarantees `dc * 2 + 16 <= src_row.len()` and `dc + 8 <= dst_q7.len()`.
        unsafe {
            while dc + 8 <= n_dst {
                let v = vld1q_u8(sp.add(dc * 2));
                vst1q_u16(dp.add(dc), vshlq_n_u16::<6>(vpaddlq_u8(v)));
                dc += 8;
            }
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch1_scalar(&src_row[dc * 2..n_dst * 2], &mut dst_q7[dc..n_dst]);
    }
}

/// NEON exact 2:1 horizontal bilinear decimation (`(p0 + p1) << 6`), 3-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_2x_ch3_neon(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = (dst_q7.len() / 3).min(src_row.len() / 6);
    let mut dc = 0usize;
    if n_dst >= 8 {
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        // SAFETY: `dc + 8 <= n_dst` guarantees 48 readable bytes at `dc * 6` and 24 writable `u16`s at `dc * 3`.
        unsafe {
            while dc + 8 <= n_dst {
                let v = vld3q_u8(sp.add(dc * 6));
                let o0 = vshlq_n_u16::<6>(vpaddlq_u8(v.0));
                let o1 = vshlq_n_u16::<6>(vpaddlq_u8(v.1));
                let o2 = vshlq_n_u16::<6>(vpaddlq_u8(v.2));
                vst3q_u16(dp.add(dc * 3), uint16x8x3_t(o0, o1, o2));
                dc += 8;
            }
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch3_scalar(
            &src_row[dc * 6..n_dst * 6],
            &mut dst_q7[dc * 3..n_dst * 3],
        );
    }
}

/// NEON exact 2:1 horizontal bilinear decimation (`(p0 + p1) << 6`), 4-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_2x_ch4_neon(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = (dst_q7.len() / 4).min(src_row.len() / 8);
    let mut dc = 0usize;
    if n_dst >= 8 {
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        // SAFETY: `dc + 8 <= n_dst` guarantees 64 readable bytes at `dc * 8` and 32 writable `u16`s at `dc * 4`.
        unsafe {
            while dc + 8 <= n_dst {
                let v = vld4q_u8(sp.add(dc * 8));
                let o0 = vshlq_n_u16::<6>(vpaddlq_u8(v.0));
                let o1 = vshlq_n_u16::<6>(vpaddlq_u8(v.1));
                let o2 = vshlq_n_u16::<6>(vpaddlq_u8(v.2));
                let o3 = vshlq_n_u16::<6>(vpaddlq_u8(v.3));
                vst4q_u16(dp.add(dc * 4), uint16x8x4_t(o0, o1, o2, o3));
                dc += 8;
            }
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch4_scalar(
            &src_row[dc * 8..n_dst * 8],
            &mut dst_q7[dc * 4..n_dst * 4],
        );
    }
}

/// NEON general horizontal Q15 -> Q7 interpolation, 1-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_row_ch1_neon(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    let n = dst_q7
        .len()
        .min(x0_lut.len())
        .min(x1_lut.len())
        .min(wx_q15.len());
    if src_row.is_empty() || n == 0 {
        return;
    }
    let mut k = 0usize;
    if n >= 8 {
        let wp = wx_q15.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        let mut p0_arr = [0u8; 8];
        let mut p1_arr = [0u8; 8];
        // SAFETY: `k + 8 <= n` guarantees 8 readable `i16` weights at `wp.add(k)` and 8 writable
        // `u16`s at `dp.add(k)`; source pixels are bounds-checked via safe slice indexing.
        unsafe {
            while k + 8 <= n {
                for j in 0..8 {
                    p0_arr[j] = src_row[x0_lut[k + j] as usize];
                    p1_arr[j] = src_row[x1_lut[k + j] as usize];
                }
                let a = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(p0_arr.as_ptr())));
                let b = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(p1_arr.as_ptr())));
                let wx = vld1q_s16(wp.add(k));
                let out = vreinterpretq_u16_s16(vaddq_s16(a, vqrdmulhq_s16(vsubq_s16(b, a), wx)));
                vst1q_u16(dp.add(k), out);
                k += 8;
            }
        }
    }
    if k < n {
        resize_bilinear_horiz_row_ch1_scalar(
            src_row,
            &x0_lut[k..n],
            &x1_lut[k..n],
            &wx_q15[k..n],
            &mut dst_q7[k..n],
        );
    }
}

/// NEON general horizontal Q15 -> Q7 interpolation, 3-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_row_ch3_neon(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let n = (dst_q7.len() / 3)
        .min(x0_lut.len())
        .min(x1_lut.len())
        .min(wx_q15.len());
    if src_px.is_empty() || n == 0 {
        return;
    }
    let mut k = 0usize;
    if n >= 8 {
        let wp = wx_q15.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        let mut a0 = [0u8; 8];
        let mut a1 = [0u8; 8];
        let mut a2 = [0u8; 8];
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        let mut b2 = [0u8; 8];
        // SAFETY: `k + 8 <= n` guarantees 8 readable `i16` weights and 24 writable `u16`s at `k * 3`.
        // Source reads are bounds-checked via safe `src_px[idx]` indexing.
        unsafe {
            while k + 8 <= n {
                for j in 0..8 {
                    let s0 = src_px[x0_lut[k + j] as usize];
                    let s1 = src_px[x1_lut[k + j] as usize];
                    a0[j] = s0[0];
                    a1[j] = s0[1];
                    a2[j] = s0[2];
                    b0[j] = s1[0];
                    b1[j] = s1[1];
                    b2[j] = s1[2];
                }
                let wx = vld1q_s16(wp.add(k));
                let interp = |pa: &[u8; 8], pb: &[u8; 8]| -> uint16x8_t {
                    let va = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(pa.as_ptr())));
                    let vb = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(pb.as_ptr())));
                    vreinterpretq_u16_s16(vaddq_s16(va, vqrdmulhq_s16(vsubq_s16(vb, va), wx)))
                };
                let o0 = interp(&a0, &b0);
                let o1 = interp(&a1, &b1);
                let o2 = interp(&a2, &b2);
                vst3q_u16(dp.add(k * 3), uint16x8x3_t(o0, o1, o2));
                k += 8;
            }
        }
    }
    if k < n {
        resize_bilinear_horiz_row_ch3_scalar(
            src_row,
            &x0_lut[k..n],
            &x1_lut[k..n],
            &wx_q15[k..n],
            &mut dst_q7[k * 3..n * 3],
        );
    }
}

/// NEON general horizontal Q15 -> Q7 interpolation, 4-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_row_ch4_neon(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    let (src_px, _) = src_row.as_chunks::<4>();
    let n = (dst_q7.len() / 4)
        .min(x0_lut.len())
        .min(x1_lut.len())
        .min(wx_q15.len());
    if src_px.is_empty() || n == 0 {
        return;
    }
    let mut k = 0usize;
    if n >= 8 {
        let wp = wx_q15.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        let mut a0 = [0u8; 8];
        let mut a1 = [0u8; 8];
        let mut a2 = [0u8; 8];
        let mut a3 = [0u8; 8];
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        let mut b2 = [0u8; 8];
        let mut b3 = [0u8; 8];
        // SAFETY: `k + 8 <= n` guarantees 8 readable `i16` weights and 32 writable `u16`s at `k * 4`.
        // Source reads are bounds-checked via safe `src_px[idx]` indexing.
        unsafe {
            while k + 8 <= n {
                for j in 0..8 {
                    let s0 = src_px[x0_lut[k + j] as usize];
                    let s1 = src_px[x1_lut[k + j] as usize];
                    a0[j] = s0[0];
                    a1[j] = s0[1];
                    a2[j] = s0[2];
                    a3[j] = s0[3];
                    b0[j] = s1[0];
                    b1[j] = s1[1];
                    b2[j] = s1[2];
                    b3[j] = s1[3];
                }
                let wx = vld1q_s16(wp.add(k));
                let interp = |pa: &[u8; 8], pb: &[u8; 8]| -> uint16x8_t {
                    let va = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(pa.as_ptr())));
                    let vb = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(pb.as_ptr())));
                    vreinterpretq_u16_s16(vaddq_s16(va, vqrdmulhq_s16(vsubq_s16(vb, va), wx)))
                };
                let o0 = interp(&a0, &b0);
                let o1 = interp(&a1, &b1);
                let o2 = interp(&a2, &b2);
                let o3 = interp(&a3, &b3);
                vst4q_u16(dp.add(k * 4), uint16x8x4_t(o0, o1, o2, o3));
                k += 8;
            }
        }
    }
    if k < n {
        resize_bilinear_horiz_row_ch4_scalar(
            src_row,
            &x0_lut[k..n],
            &x1_lut[k..n],
            &wx_q15[k..n],
            &mut dst_q7[k * 4..n * 4],
        );
    }
}

/// NEON 3-tap binomial `[1, 2, 1] / 4` kernel (`(s0 + 2*s1 + s2 + 2) >> 2`), 16 bytes / iter.
pub(crate) fn gaussian_3tap_row_neon(s0: &[u8], s1: &[u8], s2: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(s0.len()).min(s1.len()).min(s2.len());
    let mut i = 0usize;

    if n >= 16 {
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 valid bytes in all four slices.
        unsafe {
            while i + 16 <= n {
                let a = vld1q_u8(p0.add(i));
                let b = vld1q_u8(p1.add(i));
                let c = vld1q_u8(p2.add(i));

                let lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a), vget_low_u8(c)),
                    vshll_n_u8::<1>(vget_low_u8(b)),
                );
                let hi = vaddq_u16(
                    vaddl_u8(vget_high_u8(a), vget_high_u8(c)),
                    vshll_n_u8::<1>(vget_high_u8(b)),
                );
                let out = vcombine_u8(vrshrn_n_u16::<2>(lo), vrshrn_n_u16::<2>(hi));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        gaussian_3tap_row_scalar(&s0[i..n], &s1[i..n], &s2[i..n], &mut dst[i..n]);
    }
}

/// NEON 5-tap binomial `[1, 4, 6, 4, 1] / 16` pure shift-add kernel (`0 LSB` exact).
#[inline(always)]
unsafe fn five_tap_16_shift_add(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    v4: uint8x16_t,
) -> uint8x16_t {
    // `(v0 + v4) + 4*(v1 + v3 + v2) + 2*v2`, max `16 * 255 = 4_080 << u16::MAX`.
    let lo04 = vaddl_u8(vget_low_u8(v0), vget_low_u8(v4));
    let lo13 = vaddl_u8(vget_low_u8(v1), vget_low_u8(v3));
    let lo2 = vmovl_u8(vget_low_u8(v2));
    let lo = vaddq_u16(
        vaddq_u16(lo04, vshlq_n_u16::<2>(vaddq_u16(lo13, lo2))),
        vshlq_n_u16::<1>(lo2),
    );

    let hi04 = vaddl_high_u8(v0, v4);
    let hi13 = vaddl_high_u8(v1, v3);
    let hi2 = vmovl_high_u8(v2);
    let hi = vaddq_u16(
        vaddq_u16(hi04, vshlq_n_u16::<2>(vaddq_u16(hi13, hi2))),
        vshlq_n_u16::<1>(hi2),
    );

    vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(lo), hi)
}

/// NEON 5-tap binomial `[1, 4, 6, 4, 1] / 16` kernel, 2× unrolled (32 bytes / iter) using
/// multiply-free shift-add `(v0 + v4) + 4*(v1 + v3 + v2) + 2*v2` + `vrshrn_n_u16::<4>`.
pub(crate) fn gaussian_5tap_row_neon(
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    s4: &[u8],
    dst: &mut [u8],
) {
    let n = dst
        .len()
        .min(s0.len())
        .min(s1.len())
        .min(s2.len())
        .min(s3.len())
        .min(s4.len());
    let mut i = 0usize;

    if n >= 16 {
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let p3 = s3.as_ptr();
        let p4 = s4.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `aarch64` with NEON is enforced by the module `#[cfg]`.
        // - In the 2× unrolled loop, `i + 32 <= n` guarantees 32 readable bytes in `s0..s4`
        //   and 32 writable bytes in `dst`.
        // - In the 16-byte remainder, `i + 16 <= n` guarantees 16 valid bytes in all six slices.
        // - Max weighted sum `16 * 255 = 4_080 << u16::MAX`, and `vrshrn_n_u16::<4>` computes
        //   exact `(sum + 8) >> 4` without overflow.
        unsafe {
            while i + 32 <= n {
                let out0 = five_tap_16_shift_add(
                    vld1q_u8(p0.add(i)),
                    vld1q_u8(p1.add(i)),
                    vld1q_u8(p2.add(i)),
                    vld1q_u8(p3.add(i)),
                    vld1q_u8(p4.add(i)),
                );
                vst1q_u8(dp.add(i), out0);

                let out1 = five_tap_16_shift_add(
                    vld1q_u8(p0.add(i + 16)),
                    vld1q_u8(p1.add(i + 16)),
                    vld1q_u8(p2.add(i + 16)),
                    vld1q_u8(p3.add(i + 16)),
                    vld1q_u8(p4.add(i + 16)),
                );
                vst1q_u8(dp.add(i + 16), out1);
                i += 32;
            }

            if i + 16 <= n {
                let out = five_tap_16_shift_add(
                    vld1q_u8(p0.add(i)),
                    vld1q_u8(p1.add(i)),
                    vld1q_u8(p2.add(i)),
                    vld1q_u8(p3.add(i)),
                    vld1q_u8(p4.add(i)),
                );
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        gaussian_5tap_row_scalar(
            &s0[i..n],
            &s1[i..n],
            &s2[i..n],
            &s3[i..n],
            &s4[i..n],
            &mut dst[i..n],
        );
    }
}

/// NEON rolling-load horizontal 5-tap `[1, 4, 6, 4, 1] / 16` interior kernel (1-channel).
///
/// Uses sequential `vld1q_u8` + in-register `vextq_u8` extraction (2 loads per 32 output bytes
/// instead of 10 overlapping loads) with multiply-free shift-add (`0 LSB` bit-exact).
pub(crate) fn gaussian_horiz_5tap_ch1_neon(src_row: &[u8], dst_interior: &mut [u8]) {
    let src_len = src_row.len();
    let n = dst_interior.len().min(src_len.saturating_sub(4));
    let mut i = 0usize;

    if n >= 16 && src_len >= 32 {
        let sp = src_row.as_ptr();
        let dp = dst_interior.as_mut_ptr();
        // SAFETY: `i + 32 <= n && i + 48 <= src_len` guards both 16-byte loads and stores in the
        // 2× unrolled loop; `i + 16 <= n && i + 32 <= src_len` guards the 16-byte remainder.
        unsafe {
            let mut v0 = vld1q_u8(sp);
            while i + 32 <= n && i + 48 <= src_len {
                let v1 = vld1q_u8(sp.add(i + 16));
                let v2 = vld1q_u8(sp.add(i + 32));
                let out0 = five_tap_16_shift_add(
                    v0,
                    vextq_u8::<1>(v0, v1),
                    vextq_u8::<2>(v0, v1),
                    vextq_u8::<3>(v0, v1),
                    vextq_u8::<4>(v0, v1),
                );
                let out1 = five_tap_16_shift_add(
                    v1,
                    vextq_u8::<1>(v1, v2),
                    vextq_u8::<2>(v1, v2),
                    vextq_u8::<3>(v1, v2),
                    vextq_u8::<4>(v1, v2),
                );
                vst1q_u8(dp.add(i), out0);
                vst1q_u8(dp.add(i + 16), out1);
                v0 = v2;
                i += 32;
            }
            if i + 16 <= n && i + 32 <= src_len {
                let v1 = vld1q_u8(sp.add(i + 16));
                let out = five_tap_16_shift_add(
                    v0,
                    vextq_u8::<1>(v0, v1),
                    vextq_u8::<2>(v0, v1),
                    vextq_u8::<3>(v0, v1),
                    vextq_u8::<4>(v0, v1),
                );
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        gaussian_5tap_row_scalar(
            &src_row[i..n],
            &src_row[i + 1..n + 1],
            &src_row[i + 2..n + 2],
            &src_row[i + 3..n + 3],
            &src_row[i + 4..n + 4],
            &mut dst_interior[i..n],
        );
    }
}

/// NEON rolling-load horizontal 5-tap `[1, 4, 6, 4, 1] / 16` interior kernel (3-channel).
pub(crate) fn gaussian_horiz_5tap_ch3_neon(src_row: &[u8], dst_interior: &mut [u8]) {
    let src_len = src_row.len();
    let n = dst_interior.len().min(src_len.saturating_sub(12));
    let mut i = 0usize;

    if n >= 16 && src_len >= 32 {
        let sp = src_row.as_ptr();
        let dp = dst_interior.as_mut_ptr();
        // SAFETY: `i + 32 <= n && i + 48 <= src_len` guards both 16-byte loads and stores in the
        // 2× unrolled loop; `i + 16 <= n && i + 32 <= src_len` guards the 16-byte remainder.
        // Max tap offset for `out1` is `i + 16 + 15 + 12 = i + 43 < i + 48 <= src_len`.
        unsafe {
            let mut v0 = vld1q_u8(sp);
            while i + 32 <= n && i + 48 <= src_len {
                let v1 = vld1q_u8(sp.add(i + 16));
                let v2 = vld1q_u8(sp.add(i + 32));
                let out0 = five_tap_16_shift_add(
                    v0,
                    vextq_u8::<3>(v0, v1),
                    vextq_u8::<6>(v0, v1),
                    vextq_u8::<9>(v0, v1),
                    vextq_u8::<12>(v0, v1),
                );
                let out1 = five_tap_16_shift_add(
                    v1,
                    vextq_u8::<3>(v1, v2),
                    vextq_u8::<6>(v1, v2),
                    vextq_u8::<9>(v1, v2),
                    vextq_u8::<12>(v1, v2),
                );
                vst1q_u8(dp.add(i), out0);
                vst1q_u8(dp.add(i + 16), out1);
                v0 = v2;
                i += 32;
            }
            if i + 16 <= n && i + 32 <= src_len {
                let v1 = vld1q_u8(sp.add(i + 16));
                let out = five_tap_16_shift_add(
                    v0,
                    vextq_u8::<3>(v0, v1),
                    vextq_u8::<6>(v0, v1),
                    vextq_u8::<9>(v0, v1),
                    vextq_u8::<12>(v0, v1),
                );
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        gaussian_5tap_row_scalar(
            &src_row[i..n],
            &src_row[i + 3..n + 3],
            &src_row[i + 6..n + 6],
            &src_row[i + 9..n + 9],
            &src_row[i + 12..n + 12],
            &mut dst_interior[i..n],
        );
    }
}

/// NEON rolling-load horizontal 5-tap `[1, 4, 6, 4, 1] / 16` interior kernel (4-channel).
pub(crate) fn gaussian_horiz_5tap_ch4_neon(src_row: &[u8], dst_interior: &mut [u8]) {
    let src_len = src_row.len();
    let n = dst_interior.len().min(src_len.saturating_sub(16));
    let mut i = 0usize;

    if n >= 16 && src_len >= 32 {
        let sp = src_row.as_ptr();
        let dp = dst_interior.as_mut_ptr();
        // SAFETY: `i + 32 <= n && i + 48 <= src_len` guards both 16-byte loads and stores in the
        // 2× unrolled loop; `i + 16 <= n && i + 32 <= src_len` guards the 16-byte remainder.
        // Max tap offset for `out1` is `i + 16 + 15 + 16 = i + 47 < i + 48 <= src_len`.
        unsafe {
            let mut v0 = vld1q_u8(sp);
            while i + 32 <= n && i + 48 <= src_len {
                let v1 = vld1q_u8(sp.add(i + 16));
                let v2 = vld1q_u8(sp.add(i + 32));
                let out0 = five_tap_16_shift_add(
                    v0,
                    vextq_u8::<4>(v0, v1),
                    vextq_u8::<8>(v0, v1),
                    vextq_u8::<12>(v0, v1),
                    v1,
                );
                let out1 = five_tap_16_shift_add(
                    v1,
                    vextq_u8::<4>(v1, v2),
                    vextq_u8::<8>(v1, v2),
                    vextq_u8::<12>(v1, v2),
                    v2,
                );
                vst1q_u8(dp.add(i), out0);
                vst1q_u8(dp.add(i + 16), out1);
                v0 = v2;
                i += 32;
            }
            if i + 16 <= n && i + 32 <= src_len {
                let v1 = vld1q_u8(sp.add(i + 16));
                let out = five_tap_16_shift_add(
                    v0,
                    vextq_u8::<4>(v0, v1),
                    vextq_u8::<8>(v0, v1),
                    vextq_u8::<12>(v0, v1),
                    v1,
                );
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        gaussian_5tap_row_scalar(
            &src_row[i..n],
            &src_row[i + 4..n + 4],
            &src_row[i + 8..n + 8],
            &src_row[i + 12..n + 12],
            &src_row[i + 16..n + 16],
            &mut dst_interior[i..n],
        );
    }
}

/// NEON vertical `u32` box-blur reciprocal division (`3 <= k <= 255`), 16 elements / iter.
pub(crate) fn box_blur_div_u32_row_neon(col_sums_bytes: &[u8], dst: &mut [u8], k: u32) {
    let n = dst.len().min(col_sums_bytes.len() / 4);
    let mut i = 0usize;

    if n >= 16 {
        let half_k = k / 2;
        let recip = box_blur_u32_recip(k);
        let sp = col_sums_bytes.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 64 readable bytes in `col_sums_bytes` (loaded via
        // unaligned `vld1q_u8` so arbitrary `ScratchBuf` alignment is always sound) and 16
        // writable bytes in `dst`.
        unsafe {
            let v_half = vdupq_n_u32(half_k);
            let v_recip = vdupq_n_u32(recip);
            while i + 16 <= n {
                let s0 = vreinterpretq_u32_u8(vld1q_u8(sp.add(i * 4)));
                let s1 = vreinterpretq_u32_u8(vld1q_u8(sp.add((i + 4) * 4)));
                let s2 = vreinterpretq_u32_u8(vld1q_u8(sp.add((i + 8) * 4)));
                let s3 = vreinterpretq_u32_u8(vld1q_u8(sp.add((i + 12) * 4)));

                let r0 = vmovn_u32(vshrq_n_u32::<24>(vmulq_u32(vaddq_u32(s0, v_half), v_recip)));
                let r1 = vmovn_u32(vshrq_n_u32::<24>(vmulq_u32(vaddq_u32(s1, v_half), v_recip)));
                let r2 = vmovn_u32(vshrq_n_u32::<24>(vmulq_u32(vaddq_u32(s2, v_half), v_recip)));
                let r3 = vmovn_u32(vshrq_n_u32::<24>(vmulq_u32(vaddq_u32(s3, v_half), v_recip)));

                let out = vcombine_u8(
                    vmovn_u16(vcombine_u16(r0, r1)),
                    vmovn_u16(vcombine_u16(r2, r3)),
                );
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        box_blur_div_u32_row_scalar(&col_sums_bytes[i * 4..n * 4], &mut dst[i..n], k);
    }
}

/// NEON vertical `u32` box-blur sliding-window update (`sum += in - out`), 16 elements / iter.
pub(crate) fn box_blur_slide_u32_row_neon(
    col_sums_bytes: &mut [u8],
    out_row: &[u8],
    in_row: &[u8],
) {
    let n = (col_sums_bytes.len() / 4)
        .min(out_row.len())
        .min(in_row.len());
    let mut i = 0usize;

    if n >= 16 {
        let sp = col_sums_bytes.as_mut_ptr();
        let op = out_row.as_ptr();
        let ip = in_row.as_ptr();
        // SAFETY: `i + 16 <= n` guarantees 64 read/write bytes in `col_sums_bytes` (unaligned
        // byte loads/stores) and 16 readable bytes in `out_row`/`in_row`.
        unsafe {
            while i + 16 <= n {
                let o16 = vld1q_u8(op.add(i));
                let n16 = vld1q_u8(ip.add(i));

                let o_lo16 = vmovl_u8(vget_low_u8(o16));
                let o_hi16 = vmovl_u8(vget_high_u8(o16));
                let n_lo16 = vmovl_u8(vget_low_u8(n16));
                let n_hi16 = vmovl_u8(vget_high_u8(n16));

                let o0 = vmovl_u16(vget_low_u16(o_lo16));
                let o1 = vmovl_u16(vget_high_u16(o_lo16));
                let o2 = vmovl_u16(vget_low_u16(o_hi16));
                let o3 = vmovl_u16(vget_high_u16(o_hi16));

                let n0 = vmovl_u16(vget_low_u16(n_lo16));
                let n1 = vmovl_u16(vget_high_u16(n_lo16));
                let n2 = vmovl_u16(vget_low_u16(n_hi16));
                let n3 = vmovl_u16(vget_high_u16(n_hi16));

                let s0 = vreinterpretq_u32_u8(vld1q_u8(sp.add(i * 4)));
                let s1 = vreinterpretq_u32_u8(vld1q_u8(sp.add((i + 4) * 4)));
                let s2 = vreinterpretq_u32_u8(vld1q_u8(sp.add((i + 8) * 4)));
                let s3 = vreinterpretq_u32_u8(vld1q_u8(sp.add((i + 12) * 4)));

                vst1q_u8(
                    sp.add(i * 4),
                    vreinterpretq_u8_u32(vsubq_u32(vaddq_u32(s0, n0), o0)),
                );
                vst1q_u8(
                    sp.add((i + 4) * 4),
                    vreinterpretq_u8_u32(vsubq_u32(vaddq_u32(s1, n1), o1)),
                );
                vst1q_u8(
                    sp.add((i + 8) * 4),
                    vreinterpretq_u8_u32(vsubq_u32(vaddq_u32(s2, n2), o2)),
                );
                vst1q_u8(
                    sp.add((i + 12) * 4),
                    vreinterpretq_u8_u32(vsubq_u32(vaddq_u32(s3, n3), o3)),
                );
                i += 16;
            }
        }
    }

    if i < n {
        box_blur_slide_u32_row_scalar(
            &mut col_sums_bytes[i * 4..n * 4],
            &out_row[i..n],
            &in_row[i..n],
        );
    }
}

/// NEON 3×3 Sobel interior row gradient magnitude `min(|Gx| + |Gy|, 255)`, 16 px / iter.
pub(crate) fn sobel_3x3_interior_row_neon(top: &[u8], mid: &[u8], bot: &[u8], dst: &mut [u8]) {
    let n = dst
        .len()
        .min(top.len().saturating_sub(2))
        .min(mid.len().saturating_sub(2))
        .min(bot.len().saturating_sub(2));
    let mut i = 0usize;

    if n >= 16 {
        let tp = top.as_ptr();
        let mp = mid.as_ptr();
        let bp = bot.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` and `n + 2 <= top/mid/bot.len()`, so offset `i + 2` has at
        // least 16 readable bytes in all three source rows and `dst[i..i+16]` is valid.
        unsafe {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn sobel8(
                tl: uint8x8_t,
                tc: uint8x8_t,
                tr: uint8x8_t,
                ml: uint8x8_t,
                mr: uint8x8_t,
                bl: uint8x8_t,
                bc: uint8x8_t,
                br: uint8x8_t,
            ) -> uint8x8_t {
                unsafe {
                    let pos_x = vaddq_u16(vaddl_u8(tr, br), vshll_n_u8::<1>(mr));
                    let neg_x = vaddq_u16(vaddl_u8(tl, bl), vshll_n_u8::<1>(ml));
                    let gx = vsubq_s16(vreinterpretq_s16_u16(pos_x), vreinterpretq_s16_u16(neg_x));

                    let pos_y = vaddq_u16(vaddl_u8(bl, br), vshll_n_u8::<1>(bc));
                    let neg_y = vaddq_u16(vaddl_u8(tl, tr), vshll_n_u8::<1>(tc));
                    let gy = vsubq_s16(vreinterpretq_s16_u16(pos_y), vreinterpretq_s16_u16(neg_y));

                    let mag = vqaddq_s16(vabsq_s16(gx), vabsq_s16(gy));
                    vqmovun_s16(mag)
                }
            }

            while i + 16 <= n {
                let tl = vld1q_u8(tp.add(i));
                let tc = vld1q_u8(tp.add(i + 1));
                let tr = vld1q_u8(tp.add(i + 2));
                let ml = vld1q_u8(mp.add(i));
                let mr = vld1q_u8(mp.add(i + 2));
                let bl = vld1q_u8(bp.add(i));
                let bc = vld1q_u8(bp.add(i + 1));
                let br = vld1q_u8(bp.add(i + 2));

                let lo = sobel8(
                    vget_low_u8(tl),
                    vget_low_u8(tc),
                    vget_low_u8(tr),
                    vget_low_u8(ml),
                    vget_low_u8(mr),
                    vget_low_u8(bl),
                    vget_low_u8(bc),
                    vget_low_u8(br),
                );
                let hi = sobel8(
                    vget_high_u8(tl),
                    vget_high_u8(tc),
                    vget_high_u8(tr),
                    vget_high_u8(ml),
                    vget_high_u8(mr),
                    vget_high_u8(bl),
                    vget_high_u8(bc),
                    vget_high_u8(br),
                );
                vst1q_u8(dp.add(i), vcombine_u8(lo, hi));
                i += 16;
            }
        }
    }

    if i < n {
        sobel_3x3_interior_row_scalar(
            &top[i..n + 2],
            &mid[i..n + 2],
            &bot[i..n + 2],
            &mut dst[i..n],
        );
    }
}

/// Evaluates `[1, 4, 6, 4, 1]` decimated horizontal 5-tap sum on a single de-interleaved channel:
/// `a` holds 16 pixels `[sc-2 .. sc+13]` and `b_q` holds pixels starting at `sc+14` (at least the
/// low 8 lanes valid). Returns 8 `u16` sums for output columns `dc .. dc+8` (range `0..=4080`).
#[inline(always)]
unsafe fn neon_pyr_down_5tap_ch_q(a: uint8x16_t, b_q: uint8x16_t) -> uint16x8_t {
    let ev = vuzp1q_u8(a, b_q); // [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, ...]
    let od = vuzp2q_u8(a, b_q); // [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, ...]
    let p0 = vget_low_u8(ev);
    let p2 = vget_low_u8(vextq_u8::<1>(ev, ev));
    let p4 = vget_low_u8(vextq_u8::<2>(ev, ev));
    let p1 = vget_low_u8(od);
    let p3 = vget_low_u8(vextq_u8::<1>(od, od));

    // `(p0 + p4) + 4 * (p1 + p3 + p2) + 2 * p2` — zero multiplies, exact `u16 <= 4080`.
    let s04 = vaddl_u8(p0, p4);
    let s13 = vaddl_u8(p1, p3);
    let s2 = vmovl_u8(p2);
    vaddq_u16(
        vaddq_u16(s04, vshlq_n_u16::<2>(vaddq_u16(s13, s2))),
        vshlq_n_u16::<1>(s2),
    )
}

#[inline(always)]
unsafe fn neon_pyr_down_5tap_ch(a: uint8x16_t, b: uint8x8_t) -> uint16x8_t {
    neon_pyr_down_5tap_ch_q(a, vcombine_u8(b, b))
}

/// Scalar tail helper for `pyr_down_horiz_row_ch*_neon` covering `dc_start..dst_cols` (including
/// right border clamping).
#[inline]
fn pyr_down_horiz_tail_scalar<const CH: usize>(
    src_row: &[u8],
    dst_u16: &mut [u16],
    dc_start: usize,
) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let (dst_px, _) = dst_u16.as_chunks_mut::<CH>();
    let src_cols = src_px.len();
    let dst_cols = dst_px.len().min(src_cols.div_ceil(2));
    let last_c = src_cols - 1;
    for (offset, dst_p) in dst_px[dc_start..dst_cols].iter_mut().enumerate() {
        let sc = (dc_start + offset) * 2;
        let p0 = src_px[sc - 2];
        let p1 = src_px[sc - 1];
        let p2 = src_px[sc];
        let p3 = src_px[(sc + 1).min(last_c)];
        let p4 = src_px[(sc + 2).min(last_c)];
        for k in 0..CH {
            dst_p[k] = u16::from(p0[k])
                + 4 * u16::from(p1[k])
                + 6 * u16::from(p2[k])
                + 4 * u16::from(p3[k])
                + u16::from(p4[k]);
        }
    }
}

/// NEON 1-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`), 8 dst px/iter.
pub(crate) fn pyr_down_horiz_row_ch1_neon(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len();
    let dst_cols = dst_u16.len().min(src_cols.div_ceil(2));
    if src_cols < 24 || dst_cols < 9 {
        pyr_down_horiz_row_ch1_scalar(src_row, dst_u16);
        return;
    }

    dst_u16[0] = 11 * u16::from(src_row[0]) + 4 * u16::from(src_row[1]) + u16::from(src_row[2]);
    let mut dc = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY:
    // - `src_cols >= 24 && dst_cols >= 9` guarantees the `vld1q_u8(sp)` preload (`0..16`) and
    //   `else if` loads (`0..16`, `16..24`) are strictly in-bounds.
    // - In the rolling loop, `dc >= 1`, `dc + 8 <= dst_cols`, and `2 * dc + 30 <= src_cols`
    //   guarantee 16 readable bytes at `2 * dc + 14` (while `cur` holds `[2*dc-2 .. 2*dc+14)`)
    //   and 8 writable `u16`s at `dp.add(dc)`.
    // - In the optional trailing 8-pixel step, `2 * dc + 22 <= src_cols` guarantees 8 readable
    //   bytes at `2 * dc + 14` and 8 writable `u16`s at `dp.add(dc)`.
    unsafe {
        if dc + 8 <= dst_cols && 2 * dc + 30 <= src_cols {
            let mut cur = vld1q_u8(sp);
            while dc + 8 <= dst_cols && 2 * dc + 30 <= src_cols {
                let next = vld1q_u8(sp.add(2 * dc + 14));
                vst1q_u16(dp.add(dc), neon_pyr_down_5tap_ch_q(cur, next));
                cur = next;
                dc += 8;
            }
            if dc + 8 <= dst_cols && 2 * dc + 22 <= src_cols {
                let tail_b = vld1_u8(sp.add(2 * dc + 14));
                vst1q_u16(dp.add(dc), neon_pyr_down_5tap_ch(cur, tail_b));
                dc += 8;
            }
        } else if dc + 8 <= dst_cols && 2 * dc + 22 <= src_cols {
            let a = vld1q_u8(sp);
            let b = vld1_u8(sp.add(16));
            vst1q_u16(dp.add(dc), neon_pyr_down_5tap_ch(a, b));
            dc += 8;
        }
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<1>(src_row, dst_u16, dc);
    }
}

/// NEON 3-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`), 8 dst px/iter
/// with rolling `vld3q_u8` reuse (eliminates the redundant overlapping `vld3_u8` each iteration).
pub(crate) fn pyr_down_horiz_row_ch3_neon(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len() / 3;
    let dst_cols = (dst_u16.len() / 3).min(src_cols.div_ceil(2));
    if src_cols < 24 || dst_cols < 9 {
        pyr_down_horiz_row_ch3_scalar(src_row, dst_u16);
        return;
    }

    for k in 0..3 {
        dst_u16[k] =
            11 * u16::from(src_row[k]) + 4 * u16::from(src_row[3 + k]) + u16::from(src_row[6 + k]);
    }
    let mut dc = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY:
    // - In the rolling loop, `dc >= 1`, `dc + 8 <= dst_cols`, and `2 * dc + 30 <= src_cols`
    //   guarantee 48 readable bytes at `(2 * dc + 14) * 3` and 24 writable `u16`s at `dc * 3`.
    // - In the optional trailing 8-pixel step, `2 * dc + 22 <= src_cols` guarantees 24 readable
    //   bytes at `(2 * dc + 14) * 3`.
    unsafe {
        if dc + 8 <= dst_cols && 2 * dc + 30 <= src_cols {
            let mut cur = vld3q_u8(sp);
            while dc + 8 <= dst_cols && 2 * dc + 30 <= src_cols {
                let next = vld3q_u8(sp.add((2 * dc + 14) * 3));
                let o0 = neon_pyr_down_5tap_ch_q(cur.0, next.0);
                let o1 = neon_pyr_down_5tap_ch_q(cur.1, next.1);
                let o2 = neon_pyr_down_5tap_ch_q(cur.2, next.2);
                vst3q_u16(dp.add(dc * 3), uint16x8x3_t(o0, o1, o2));
                cur = next;
                dc += 8;
            }
            if dc + 8 <= dst_cols && 2 * dc + 22 <= src_cols {
                let tail_b = vld3_u8(sp.add((2 * dc + 14) * 3));
                let o0 = neon_pyr_down_5tap_ch(cur.0, tail_b.0);
                let o1 = neon_pyr_down_5tap_ch(cur.1, tail_b.1);
                let o2 = neon_pyr_down_5tap_ch(cur.2, tail_b.2);
                vst3q_u16(dp.add(dc * 3), uint16x8x3_t(o0, o1, o2));
                dc += 8;
            }
        } else if dc + 8 <= dst_cols && 2 * dc + 22 <= src_cols {
            let a = vld3q_u8(sp);
            let b = vld3_u8(sp.add(16 * 3));
            let o0 = neon_pyr_down_5tap_ch(a.0, b.0);
            let o1 = neon_pyr_down_5tap_ch(a.1, b.1);
            let o2 = neon_pyr_down_5tap_ch(a.2, b.2);
            vst3q_u16(dp.add(dc * 3), uint16x8x3_t(o0, o1, o2));
            dc += 8;
        }
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<3>(src_row, dst_u16, dc);
    }
}

/// NEON 4-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`), 8 dst px/iter
/// with rolling `vld4q_u8` reuse (eliminates the redundant overlapping `vld4_u8` each iteration).
pub(crate) fn pyr_down_horiz_row_ch4_neon(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len() / 4;
    let dst_cols = (dst_u16.len() / 4).min(src_cols.div_ceil(2));
    if src_cols < 24 || dst_cols < 9 {
        pyr_down_horiz_row_ch4_scalar(src_row, dst_u16);
        return;
    }

    for k in 0..4 {
        dst_u16[k] =
            11 * u16::from(src_row[k]) + 4 * u16::from(src_row[4 + k]) + u16::from(src_row[8 + k]);
    }
    let mut dc = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY:
    // - In the rolling loop, `dc >= 1`, `dc + 8 <= dst_cols`, and `2 * dc + 30 <= src_cols`
    //   guarantee 64 readable bytes at `(2 * dc + 14) * 4` and 32 writable `u16`s at `dc * 4`.
    // - In the optional trailing 8-pixel step, `2 * dc + 22 <= src_cols` guarantees 32 readable
    //   bytes at `(2 * dc + 14) * 4`.
    unsafe {
        if dc + 8 <= dst_cols && 2 * dc + 30 <= src_cols {
            let mut cur = vld4q_u8(sp);
            while dc + 8 <= dst_cols && 2 * dc + 30 <= src_cols {
                let next = vld4q_u8(sp.add((2 * dc + 14) * 4));
                let o0 = neon_pyr_down_5tap_ch_q(cur.0, next.0);
                let o1 = neon_pyr_down_5tap_ch_q(cur.1, next.1);
                let o2 = neon_pyr_down_5tap_ch_q(cur.2, next.2);
                let o3 = neon_pyr_down_5tap_ch_q(cur.3, next.3);
                vst4q_u16(dp.add(dc * 4), uint16x8x4_t(o0, o1, o2, o3));
                cur = next;
                dc += 8;
            }
            if dc + 8 <= dst_cols && 2 * dc + 22 <= src_cols {
                let tail_b = vld4_u8(sp.add((2 * dc + 14) * 4));
                let o0 = neon_pyr_down_5tap_ch(cur.0, tail_b.0);
                let o1 = neon_pyr_down_5tap_ch(cur.1, tail_b.1);
                let o2 = neon_pyr_down_5tap_ch(cur.2, tail_b.2);
                let o3 = neon_pyr_down_5tap_ch(cur.3, tail_b.3);
                vst4q_u16(dp.add(dc * 4), uint16x8x4_t(o0, o1, o2, o3));
                dc += 8;
            }
        } else if dc + 8 <= dst_cols && 2 * dc + 22 <= src_cols {
            let a = vld4q_u8(sp);
            let b = vld4_u8(sp.add(16 * 4));
            let o0 = neon_pyr_down_5tap_ch(a.0, b.0);
            let o1 = neon_pyr_down_5tap_ch(a.1, b.1);
            let o2 = neon_pyr_down_5tap_ch(a.2, b.2);
            let o3 = neon_pyr_down_5tap_ch(a.3, b.3);
            vst4q_u16(dp.add(dc * 4), uint16x8x4_t(o0, o1, o2, o3));
            dc += 8;
        }
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<4>(src_row, dst_u16, dc);
    }
}

/// NEON vertical 5-tap `[1, 4, 6, 4, 1]` `u16 -> u8` reduction (`(sum + 128) >> 8`), 16 elems/iter.
pub(crate) fn pyr_down_vert_u16_row_neon(
    s0: &[u16],
    s1: &[u16],
    s2: &[u16],
    s3: &[u16],
    s4: &[u16],
    dst: &mut [u8],
) {
    let n = dst
        .len()
        .min(s0.len())
        .min(s1.len())
        .min(s2.len())
        .min(s3.len())
        .min(s4.len());
    let mut i = 0usize;

    if n >= 16 {
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let p3 = s3.as_ptr();
        let p4 = s4.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s in each input slice and 16 writable
        // `u8`s in `dst`. Max sum `16 * 4080 = 65_280 <= u16::MAX`; `vrshrn_n_u16::<8>` computes
        // exact 17-bit `(sum + 128) >> 8` without overflow.
        unsafe {
            while i + 16 <= n {
                let a0 = vld1q_u16(p0.add(i));
                let b0 = vld1q_u16(p1.add(i));
                let c0 = vld1q_u16(p2.add(i));
                let e0 = vld1q_u16(p3.add(i));
                let f0 = vld1q_u16(p4.add(i));

                let a1 = vld1q_u16(p0.add(i + 8));
                let b1 = vld1q_u16(p1.add(i + 8));
                let c1 = vld1q_u16(p2.add(i + 8));
                let e1 = vld1q_u16(p3.add(i + 8));
                let f1 = vld1q_u16(p4.add(i + 8));

                let sum0 = vaddq_u16(
                    vaddq_u16(
                        vaddq_u16(a0, f0),
                        vshlq_n_u16::<2>(vaddq_u16(vaddq_u16(b0, e0), c0)),
                    ),
                    vshlq_n_u16::<1>(c0),
                );
                let sum1 = vaddq_u16(
                    vaddq_u16(
                        vaddq_u16(a1, f1),
                        vshlq_n_u16::<2>(vaddq_u16(vaddq_u16(b1, e1), c1)),
                    ),
                    vshlq_n_u16::<1>(c1),
                );

                let out = vcombine_u8(vrshrn_n_u16::<8>(sum0), vrshrn_n_u16::<8>(sum1));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        pyr_down_vert_u16_row_scalar(
            &s0[i..n],
            &s1[i..n],
            &s2[i..n],
            &s3[i..n],
            &s4[i..n],
            &mut dst[i..n],
        );
    }
}

/// Scalar tail helper for `pyr_up_horiz_row_ch*_neon` covering `c_start..src_cols` (including
/// right border clamping at `src_cols - 1`).
#[inline]
fn pyr_up_horiz_tail_scalar<const CH: usize>(src_row: &[u8], dst_u16: &mut [u16], c_start: usize) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let (dst_px, _) = dst_u16.as_chunks_mut::<CH>();
    let src_cols = src_px.len().min(dst_px.len() / 2);
    let last_c = src_cols - 1;
    for c in c_start..last_c {
        let prev = src_px[c - 1];
        let cur = src_px[c];
        let next = src_px[c + 1];
        for k in 0..CH {
            dst_px[c * 2][k] = u16::from(prev[k]) + 6 * u16::from(cur[k]) + u16::from(next[k]);
            dst_px[c * 2 + 1][k] = 4 * (u16::from(cur[k]) + u16::from(next[k]));
        }
    }
    let prev = src_px[last_c - 1];
    let cur = src_px[last_c];
    for k in 0..CH {
        dst_px[last_c * 2][k] = u16::from(prev[k]) + 7 * u16::from(cur[k]);
        dst_px[last_c * 2 + 1][k] = 8 * u16::from(cur[k]);
    }
}

/// NEON 1-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`), 8 src px/iter.
pub(crate) fn pyr_up_horiz_row_ch1_neon(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len().min(dst_u16.len() / 2);
    if src_cols < 10 {
        pyr_up_horiz_row_ch1_scalar(src_row, dst_u16);
        return;
    }

    dst_u16[0] = 7 * u16::from(src_row[0]) + u16::from(src_row[1]);
    dst_u16[1] = 4 * (u16::from(src_row[0]) + u16::from(src_row[1]));
    let last_c = src_cols - 1;
    let mut c = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY: `c >= 1` ensures `c - 1 >= 0`, `c + 8 <= last_c` ensures `c + 9 <= src_cols`
    // (8 readable bytes at `c - 1`, `c`, `c + 1`) and `16` writable `u16`s at `c * 2`.
    unsafe {
        while c + 8 <= last_c {
            let prev = vld1_u8(sp.add(c - 1));
            let cur = vld1_u8(sp.add(c));
            let next = vld1_u8(sp.add(c + 1));

            let even = vaddq_u16(
                vaddl_u8(prev, next),
                vaddq_u16(vshll_n_u8::<2>(cur), vshll_n_u8::<1>(cur)),
            );
            let odd = vshlq_n_u16::<2>(vaddl_u8(cur, next));
            vst2q_u16(dp.add(c * 2), uint16x8x2_t(even, odd));
            c += 8;
        }
    }

    pyr_up_horiz_tail_scalar::<1>(src_row, dst_u16, c);
}

/// NEON 3-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`), 8 src px/iter.
pub(crate) fn pyr_up_horiz_row_ch3_neon(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = (src_row.len() / 3).min(dst_u16.len() / 6);
    if src_cols < 10 {
        pyr_up_horiz_row_ch3_scalar(src_row, dst_u16);
        return;
    }

    for k in 0..3 {
        dst_u16[k] = 7 * u16::from(src_row[k]) + u16::from(src_row[3 + k]);
        dst_u16[3 + k] = 4 * (u16::from(src_row[k]) + u16::from(src_row[3 + k]));
    }
    let last_c = src_cols - 1;
    let mut c = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY: `c >= 1` and `c + 8 <= last_c` guarantee 24 readable bytes at `(c-1)*3`, `c*3`,
    // `(c+1)*3`, and 48 writable `u16`s at `c * 6`.
    unsafe {
        while c + 8 <= last_c {
            let p = vld3_u8(sp.add((c - 1) * 3));
            let cur = vld3_u8(sp.add(c * 3));
            let n = vld3_u8(sp.add((c + 1) * 3));

            let e0 = vaddq_u16(
                vaddl_u8(p.0, n.0),
                vaddq_u16(vshll_n_u8::<2>(cur.0), vshll_n_u8::<1>(cur.0)),
            );
            let e1 = vaddq_u16(
                vaddl_u8(p.1, n.1),
                vaddq_u16(vshll_n_u8::<2>(cur.1), vshll_n_u8::<1>(cur.1)),
            );
            let e2 = vaddq_u16(
                vaddl_u8(p.2, n.2),
                vaddq_u16(vshll_n_u8::<2>(cur.2), vshll_n_u8::<1>(cur.2)),
            );

            let o0 = vshlq_n_u16::<2>(vaddl_u8(cur.0, n.0));
            let o1 = vshlq_n_u16::<2>(vaddl_u8(cur.1, n.1));
            let o2 = vshlq_n_u16::<2>(vaddl_u8(cur.2, n.2));

            let lo = uint16x8x3_t(vzip1q_u16(e0, o0), vzip1q_u16(e1, o1), vzip1q_u16(e2, o2));
            let hi = uint16x8x3_t(vzip2q_u16(e0, o0), vzip2q_u16(e1, o1), vzip2q_u16(e2, o2));
            vst3q_u16(dp.add(c * 6), lo);
            vst3q_u16(dp.add(c * 6 + 24), hi);
            c += 8;
        }
    }

    pyr_up_horiz_tail_scalar::<3>(src_row, dst_u16, c);
}

/// NEON 4-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`), 4 src px/iter.
pub(crate) fn pyr_up_horiz_row_ch4_neon(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = (src_row.len() / 4).min(dst_u16.len() / 8);
    if src_cols < 6 {
        pyr_up_horiz_row_ch4_scalar(src_row, dst_u16);
        return;
    }

    for k in 0..4 {
        dst_u16[k] = 7 * u16::from(src_row[k]) + u16::from(src_row[4 + k]);
        dst_u16[4 + k] = 4 * (u16::from(src_row[k]) + u16::from(src_row[4 + k]));
    }
    let last_c = src_cols - 1;
    let mut c = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY: `c >= 1` and `c + 4 <= last_c` guarantee 16 readable bytes at `(c-1)*4`, `c*4`,
    // `(c+1)*4`, and 32 writable `u16`s at `c * 8`.
    unsafe {
        while c + 4 <= last_c {
            let p = vld1q_u8(sp.add((c - 1) * 4));
            let cur = vld1q_u8(sp.add(c * 4));
            let n = vld1q_u8(sp.add((c + 1) * 4));

            let e_lo = vaddq_u16(
                vaddl_u8(vget_low_u8(p), vget_low_u8(n)),
                vaddq_u16(
                    vshll_n_u8::<2>(vget_low_u8(cur)),
                    vshll_n_u8::<1>(vget_low_u8(cur)),
                ),
            );
            let o_lo = vshlq_n_u16::<2>(vaddl_u8(vget_low_u8(cur), vget_low_u8(n)));

            let e_hi = vaddq_u16(
                vaddl_u8(vget_high_u8(p), vget_high_u8(n)),
                vaddq_u16(
                    vshll_n_u8::<2>(vget_high_u8(cur)),
                    vshll_n_u8::<1>(vget_high_u8(cur)),
                ),
            );
            let o_hi = vshlq_n_u16::<2>(vaddl_u8(vget_high_u8(cur), vget_high_u8(n)));

            let out_base = dp.add(c * 8);
            vst1q_u16(
                out_base,
                vcombine_u16(vget_low_u16(e_lo), vget_low_u16(o_lo)),
            );
            vst1q_u16(
                out_base.add(8),
                vcombine_u16(vget_high_u16(e_lo), vget_high_u16(o_lo)),
            );
            vst1q_u16(
                out_base.add(16),
                vcombine_u16(vget_low_u16(e_hi), vget_low_u16(o_hi)),
            );
            vst1q_u16(
                out_base.add(24),
                vcombine_u16(vget_high_u16(e_hi), vget_high_u16(o_hi)),
            );
            c += 4;
        }
    }

    pyr_up_horiz_tail_scalar::<4>(src_row, dst_u16, c);
}

/// NEON vertical even-row polyphase `[1, 6, 1]` `u16 -> u8` (`(sum + 32) >> 6`), 16 elems/iter.
pub(crate) fn pyr_up_vert_even_u16_row_neon(
    s_prev: &[u16],
    s_cur: &[u16],
    s_next: &[u16],
    dst: &mut [u8],
) {
    let n = dst
        .len()
        .min(s_prev.len())
        .min(s_cur.len())
        .min(s_next.len());
    let mut i = 0usize;

    if n >= 16 {
        let p0 = s_prev.as_ptr();
        let p1 = s_cur.as_ptr();
        let p2 = s_next.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s in each input and 16 writable `u8`s.
        // Max sum `8 * 2040 = 16_320 << u16::MAX`; `vrshrn_n_u16::<6>` computes exact `(sum + 32) >> 6`.
        unsafe {
            while i + 16 <= n {
                let a0 = vld1q_u16(p0.add(i));
                let b0 = vld1q_u16(p1.add(i));
                let c0 = vld1q_u16(p2.add(i));
                let a1 = vld1q_u16(p0.add(i + 8));
                let b1 = vld1q_u16(p1.add(i + 8));
                let c1 = vld1q_u16(p2.add(i + 8));

                let sum0 = vaddq_u16(
                    vaddq_u16(a0, c0),
                    vaddq_u16(vshlq_n_u16::<2>(b0), vshlq_n_u16::<1>(b0)),
                );
                let sum1 = vaddq_u16(
                    vaddq_u16(a1, c1),
                    vaddq_u16(vshlq_n_u16::<2>(b1), vshlq_n_u16::<1>(b1)),
                );
                let out = vcombine_u8(vrshrn_n_u16::<6>(sum0), vrshrn_n_u16::<6>(sum1));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        pyr_up_vert_even_u16_row_scalar(&s_prev[i..n], &s_cur[i..n], &s_next[i..n], &mut dst[i..n]);
    }
}

/// NEON vertical odd-row polyphase `[4, 4]` `u16 -> u8` (`(b + c + 8) >> 4`), 16 elems/iter.
pub(crate) fn pyr_up_vert_odd_u16_row_neon(s_cur: &[u16], s_next: &[u16], dst: &mut [u8]) {
    let n = dst.len().min(s_cur.len()).min(s_next.len());
    let mut i = 0usize;

    if n >= 16 {
        let p1 = s_cur.as_ptr();
        let p2 = s_next.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s in each input and 16 writable `u8`s.
        // Max sum `2 * 2040 = 4080 << u16::MAX`; `vrshrn_n_u16::<4>` computes exact `(sum + 8) >> 4`.
        unsafe {
            while i + 16 <= n {
                let sum0 = vaddq_u16(vld1q_u16(p1.add(i)), vld1q_u16(p2.add(i)));
                let sum1 = vaddq_u16(vld1q_u16(p1.add(i + 8)), vld1q_u16(p2.add(i + 8)));
                let out = vcombine_u8(vrshrn_n_u16::<4>(sum0), vrshrn_n_u16::<4>(sum1));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        pyr_up_vert_odd_u16_row_scalar(&s_cur[i..n], &s_next[i..n], &mut dst[i..n]);
    }
}

/// NEON Q16 fixed-point affine interior bilinear kernel (1-channel, 8 pixels / iter).
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch1_neon(
    src_data: &[u8],
    src_rows: usize,
    src_cols: usize,
    src_step: usize,
    dst: &mut [u8],
    fx_start: i32,
    fy_start: i32,
    step_x: i32,
    step_y: i32,
) {
    let Some(count) = warp_affine_interior_bounds_valid::<1>(
        src_data,
        src_rows,
        src_cols,
        src_step,
        dst.len(),
        fx_start,
        fy_start,
        step_x,
        step_y,
    ) else {
        return;
    };

    let mut k = 0usize;
    let mut fx = fx_start;
    let mut fy = fy_start;

    if count >= 8 {
        let sp = src_data.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut p00_buf = [0u8; 8];
        let mut p01_buf = [0u8; 8];
        let mut p10_buf = [0u8; 8];
        let mut p11_buf = [0u8; 8];
        let mut wx_buf = [0i16; 8];
        let mut wy_buf = [0i16; 8];

        // SAFETY: `warp_affine_interior_bounds_valid::<1>` guarantees that for every
        // `idx ∈ 0..count`, `0 <= (fx >> 16) <= src_cols - 2`, `0 <= (fy >> 16) <= src_rows - 2`,
        // both `r0` and `r1 = r0 + src_step` have at least 2 readable bytes inside `src_data`,
        // and `k + 8 <= count` guarantees 8 writable bytes at `dp.add(k)`.
        unsafe {
            while k + 8 <= count {
                for j in 0..8 {
                    let x0 = (fx >> 16) as usize;
                    let y0 = (fy >> 16) as usize;
                    wx_buf[j] = ((fx & 0xFFFF) >> 1) as i16;
                    wy_buf[j] = ((fy & 0xFFFF) >> 1) as i16;
                    let r0 = y0 * src_step + x0;
                    let r1 = r0 + src_step;
                    p00_buf[j] = *sp.add(r0);
                    p01_buf[j] = *sp.add(r0 + 1);
                    p10_buf[j] = *sp.add(r1);
                    p11_buf[j] = *sp.add(r1 + 1);
                    fx = fx.wrapping_add(step_x);
                    fy = fy.wrapping_add(step_y);
                }

                let p00 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(p00_buf.as_ptr())));
                let p01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(p01_buf.as_ptr())));
                let p10 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(p10_buf.as_ptr())));
                let p11 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(p11_buf.as_ptr())));
                let wx = vld1q_s16(wx_buf.as_ptr());
                let wy = vld1q_s16(wy_buf.as_ptr());

                let top = vaddq_s16(p00, vqrdmulhq_s16(vsubq_s16(p01, p00), wx));
                let bot = vaddq_s16(p10, vqrdmulhq_s16(vsubq_s16(p11, p10), wx));
                let val =
                    vreinterpretq_u16_s16(vaddq_s16(top, vqrdmulhq_s16(vsubq_s16(bot, top), wy)));
                vst1_u8(dp.add(k), vrshrn_n_u16::<7>(val));
                k += 8;
            }
        }
    }

    if k < count {
        warp_affine_bilinear_interior_ch1_scalar(
            src_data,
            src_rows,
            src_cols,
            src_step,
            &mut dst[k..count],
            fx,
            fy,
            step_x,
            step_y,
        );
    }
}

/// NEON Q16 fixed-point affine interior bilinear kernel (3-channel BGR, 4 pixels / iter).
///
/// Each pixel's 2-tap horizontal pair (`6` bytes `[B0, G0, R0, B1, G1, R1]`) is loaded with
/// zero over-read via an unaligned `u32` + `u16` pair, unpacked into two 4-byte lanes
/// (`[B0, G0, R0, _]` and `[B1, G1, R1, 0]`), blended in Q15 -> Q7 `int16x8_t` (2 pixels per
/// vector), and compacted to 12 contiguous bytes via a single `vqtbl1q_u8` table lookup.
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch3_neon(
    src_data: &[u8],
    src_rows: usize,
    src_cols: usize,
    src_step: usize,
    dst: &mut [u8],
    fx_start: i32,
    fy_start: i32,
    step_x: i32,
    step_y: i32,
) {
    #[cfg(not(target_endian = "little"))]
    {
        warp_affine_bilinear_interior_ch3_scalar(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
        return;
    }

    #[cfg(target_endian = "little")]
    {
        let Some(count) = warp_affine_interior_bounds_valid::<3>(
            src_data,
            src_rows,
            src_cols,
            src_step,
            dst.len(),
            fx_start,
            fy_start,
            step_x,
            step_y,
        ) else {
            return;
        };

        let mut k = 0usize;
        let mut fx = fx_start;
        let mut fy = fy_start;

        if count >= 4 {
            const PACK_RGB_4PX: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0];
            let sp = src_data.as_ptr();
            let dp = dst.as_mut_ptr();

            // SAFETY: `warp_affine_interior_bounds_valid::<3>` guarantees that for every
            // `idx ∈ 0..count`, both `r0` and `r1 = r0 + src_step` have at least 6 readable bytes
            // inside `src_data` (`u32` at `+0` and `u16` at `+4` perform strictly 6-byte reads
            // with zero over-read), and `k + 4 <= count` guarantees 12 writable bytes at `k * 3`.
            unsafe {
                let pack_tbl = vld1q_u8(PACK_RGB_4PX.as_ptr());

                while k + 4 <= count {
                    let mut p00_u32 = [0u32; 4];
                    let mut p01_u32 = [0u32; 4];
                    let mut p10_u32 = [0u32; 4];
                    let mut p11_u32 = [0u32; 4];
                    let mut wx_arr = [0i16; 4];
                    let mut wy_arr = [0i16; 4];

                    for j in 0..4 {
                        let x0 = (fx >> 16) as usize;
                        let y0 = (fy >> 16) as usize;
                        wx_arr[j] = ((fx & 0xFFFF) >> 1) as i16;
                        wy_arr[j] = ((fy & 0xFFFF) >> 1) as i16;

                        let r0 = y0 * src_step + x0 * 3;
                        let r1 = r0 + src_step;

                        let w0_t = sp.add(r0).cast::<u32>().read_unaligned();
                        let w1_t = sp.add(r0 + 4).cast::<u16>().read_unaligned();
                        p00_u32[j] = w0_t;
                        p01_u32[j] = (w0_t >> 24) | (u32::from(w1_t) << 8);

                        let w0_b = sp.add(r1).cast::<u32>().read_unaligned();
                        let w1_b = sp.add(r1 + 4).cast::<u16>().read_unaligned();
                        p10_u32[j] = w0_b;
                        p11_u32[j] = (w0_b >> 24) | (u32::from(w1_b) << 8);

                        fx = fx.wrapping_add(step_x);
                        fy = fy.wrapping_add(step_y);
                    }

                    // Pixels 0 & 1 (2 pixels × 4 lanes = 8 × i16)
                    let p00_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p00_u32[0]) | (u64::from(p00_u32[1]) << 32)),
                    )));
                    let p01_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p01_u32[0]) | (u64::from(p01_u32[1]) << 32)),
                    )));
                    let p10_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p10_u32[0]) | (u64::from(p10_u32[1]) << 32)),
                    )));
                    let p11_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p11_u32[0]) | (u64::from(p11_u32[1]) << 32)),
                    )));
                    let wx_01 = vcombine_s16(vdup_n_s16(wx_arr[0]), vdup_n_s16(wx_arr[1]));
                    let wy_01 = vcombine_s16(vdup_n_s16(wy_arr[0]), vdup_n_s16(wy_arr[1]));
                    let top_01 = vaddq_s16(p00_01, vqrdmulhq_s16(vsubq_s16(p01_01, p00_01), wx_01));
                    let bot_01 = vaddq_s16(p10_01, vqrdmulhq_s16(vsubq_s16(p11_01, p10_01), wx_01));
                    let val_01 = vreinterpretq_u16_s16(vaddq_s16(
                        top_01,
                        vqrdmulhq_s16(vsubq_s16(bot_01, top_01), wy_01),
                    ));

                    // Pixels 2 & 3 (2 pixels × 4 lanes = 8 × i16)
                    let p00_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p00_u32[2]) | (u64::from(p00_u32[3]) << 32)),
                    )));
                    let p01_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p01_u32[2]) | (u64::from(p01_u32[3]) << 32)),
                    )));
                    let p10_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p10_u32[2]) | (u64::from(p10_u32[3]) << 32)),
                    )));
                    let p11_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p11_u32[2]) | (u64::from(p11_u32[3]) << 32)),
                    )));
                    let wx_23 = vcombine_s16(vdup_n_s16(wx_arr[2]), vdup_n_s16(wx_arr[3]));
                    let wy_23 = vcombine_s16(vdup_n_s16(wy_arr[2]), vdup_n_s16(wy_arr[3]));
                    let top_23 = vaddq_s16(p00_23, vqrdmulhq_s16(vsubq_s16(p01_23, p00_23), wx_23));
                    let bot_23 = vaddq_s16(p10_23, vqrdmulhq_s16(vsubq_s16(p11_23, p10_23), wx_23));
                    let val_23 = vreinterpretq_u16_s16(vaddq_s16(
                        top_23,
                        vqrdmulhq_s16(vsubq_s16(bot_23, top_23), wy_23),
                    ));

                    let rgba_4px =
                        vcombine_u8(vrshrn_n_u16::<7>(val_01), vrshrn_n_u16::<7>(val_23));
                    let packed = vqtbl1q_u8(rgba_4px, pack_tbl);
                    let out_ptr = dp.add(k * 3);
                    vst1_u8(out_ptr, vget_low_u8(packed));
                    out_ptr
                        .add(8)
                        .cast::<u32>()
                        .write_unaligned(vgetq_lane_u32::<2>(vreinterpretq_u32_u8(packed)));
                    k += 4;
                }
            }
        }

        if k < count {
            warp_affine_bilinear_interior_ch3_scalar(
                src_data,
                src_rows,
                src_cols,
                src_step,
                &mut dst[k * 3..count * 3],
                fx,
                fy,
                step_x,
                step_y,
            );
        }
    }
}

/// NEON Q16 fixed-point affine interior bilinear kernel (4-channel BGRA, 4 pixels / iter).
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch4_neon(
    src_data: &[u8],
    src_rows: usize,
    src_cols: usize,
    src_step: usize,
    dst: &mut [u8],
    fx_start: i32,
    fy_start: i32,
    step_x: i32,
    step_y: i32,
) {
    #[cfg(not(target_endian = "little"))]
    {
        warp_affine_bilinear_interior_ch4_scalar(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
        return;
    }

    #[cfg(target_endian = "little")]
    {
        let Some(count) = warp_affine_interior_bounds_valid::<4>(
            src_data,
            src_rows,
            src_cols,
            src_step,
            dst.len(),
            fx_start,
            fy_start,
            step_x,
            step_y,
        ) else {
            return;
        };

        let mut k = 0usize;
        let mut fx = fx_start;
        let mut fy = fy_start;

        if count >= 4 {
            let sp = src_data.as_ptr();
            let dp = dst.as_mut_ptr();

            // SAFETY: `warp_affine_interior_bounds_valid::<4>` guarantees that for every
            // `idx ∈ 0..count`, both `r0` and `r1 = r0 + src_step` have at least 8 readable bytes
            // (`u64` pair load), and `k + 4 <= count` guarantees 16 writable bytes at `k * 4`.
            unsafe {
                while k + 4 <= count {
                    let mut p00_u32 = [0u32; 4];
                    let mut p01_u32 = [0u32; 4];
                    let mut p10_u32 = [0u32; 4];
                    let mut p11_u32 = [0u32; 4];
                    let mut wx_arr = [0i16; 4];
                    let mut wy_arr = [0i16; 4];

                    for j in 0..4 {
                        let x0 = (fx >> 16) as usize;
                        let y0 = (fy >> 16) as usize;
                        wx_arr[j] = ((fx & 0xFFFF) >> 1) as i16;
                        wy_arr[j] = ((fy & 0xFFFF) >> 1) as i16;

                        let r0 = y0 * src_step + x0 * 4;
                        let r1 = r0 + src_step;

                        let t_pair = sp.add(r0).cast::<u64>().read_unaligned();
                        p00_u32[j] = t_pair as u32;
                        p01_u32[j] = (t_pair >> 32) as u32;

                        let b_pair = sp.add(r1).cast::<u64>().read_unaligned();
                        p10_u32[j] = b_pair as u32;
                        p11_u32[j] = (b_pair >> 32) as u32;

                        fx = fx.wrapping_add(step_x);
                        fy = fy.wrapping_add(step_y);
                    }

                    let p00_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p00_u32[0]) | (u64::from(p00_u32[1]) << 32)),
                    )));
                    let p01_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p01_u32[0]) | (u64::from(p01_u32[1]) << 32)),
                    )));
                    let p10_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p10_u32[0]) | (u64::from(p10_u32[1]) << 32)),
                    )));
                    let p11_01 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p11_u32[0]) | (u64::from(p11_u32[1]) << 32)),
                    )));
                    let wx_01 = vcombine_s16(vdup_n_s16(wx_arr[0]), vdup_n_s16(wx_arr[1]));
                    let wy_01 = vcombine_s16(vdup_n_s16(wy_arr[0]), vdup_n_s16(wy_arr[1]));
                    let top_01 = vaddq_s16(p00_01, vqrdmulhq_s16(vsubq_s16(p01_01, p00_01), wx_01));
                    let bot_01 = vaddq_s16(p10_01, vqrdmulhq_s16(vsubq_s16(p11_01, p10_01), wx_01));
                    let val_01 = vreinterpretq_u16_s16(vaddq_s16(
                        top_01,
                        vqrdmulhq_s16(vsubq_s16(bot_01, top_01), wy_01),
                    ));

                    let p00_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p00_u32[2]) | (u64::from(p00_u32[3]) << 32)),
                    )));
                    let p01_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p01_u32[2]) | (u64::from(p01_u32[3]) << 32)),
                    )));
                    let p10_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p10_u32[2]) | (u64::from(p10_u32[3]) << 32)),
                    )));
                    let p11_23 = vreinterpretq_s16_u16(vshll_n_u8::<7>(vreinterpret_u8_u64(
                        vcreate_u64(u64::from(p11_u32[2]) | (u64::from(p11_u32[3]) << 32)),
                    )));
                    let wx_23 = vcombine_s16(vdup_n_s16(wx_arr[2]), vdup_n_s16(wx_arr[3]));
                    let wy_23 = vcombine_s16(vdup_n_s16(wy_arr[2]), vdup_n_s16(wy_arr[3]));
                    let top_23 = vaddq_s16(p00_23, vqrdmulhq_s16(vsubq_s16(p01_23, p00_23), wx_23));
                    let bot_23 = vaddq_s16(p10_23, vqrdmulhq_s16(vsubq_s16(p11_23, p10_23), wx_23));
                    let val_23 = vreinterpretq_u16_s16(vaddq_s16(
                        top_23,
                        vqrdmulhq_s16(vsubq_s16(bot_23, top_23), wy_23),
                    ));

                    let out = vcombine_u8(vrshrn_n_u16::<7>(val_01), vrshrn_n_u16::<7>(val_23));
                    vst1q_u8(dp.add(k * 4), out);
                    k += 4;
                }
            }
        }

        if k < count {
            warp_affine_bilinear_interior_ch4_scalar(
                src_data,
                src_rows,
                src_cols,
                src_step,
                &mut dst[k * 4..count * 4],
                fx,
                fy,
                step_x,
                step_y,
            );
        }
    }
}

/// NEON in-register 256-entry `u8` LUT remap using four 64-byte `vqtbl4q_u8` quarters
/// (2× unrolled 32 bytes / iter + 16-byte loop + scalar tail, `0 LSB` bit-exact).
///
/// ## Quarter-Partition Wrap-Around Proof
///
/// `vqtbl4q_u8(table, idx)` returns `table[idx]` for `idx < 64` and `0` for `idx >= 64`.
/// Splitting `lut[0..256]` into four 64-byte quarters `t0..t3` and indexing with wrapping
/// unsigned subtractions `idx`, `idx - 64`, `idx - 128`, `idx - 192` guarantees that for
/// every `idx ∈ 0..=255`, **exactly one** quarter sees an offset in `0..64` while the other
/// three see offsets in `64..=255` and emit `0`. Bitwise OR-merging all four results therefore
/// equals `lut[idx]` identically with zero memory loads from `lut` inside the hot loop.
pub(crate) fn lut_remap_u8_row_neon(src: &[u8], dst: &mut [u8], lut: &[u8; 256]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;

    if n >= 16 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let lp = lut.as_ptr();

        // SAFETY: `lut` is a 256-byte array (`[u8; 256]`), so loading 4 × 64 bytes (`t0..t3`)
        // at offsets `0, 64, 128, 192` is strictly in-bounds. Inside the loops, `i + 32 <= n`
        // and `i + 16 <= n` guarantee readable bytes in `src` and writable bytes in `dst`.
        unsafe {
            let t0 = vld1q_u8_x4(lp);
            let t1 = vld1q_u8_x4(lp.add(64));
            let t2 = vld1q_u8_x4(lp.add(128));
            let t3 = vld1q_u8_x4(lp.add(192));
            let v64 = vdupq_n_u8(64);
            let v128 = vdupq_n_u8(128);
            let v192 = vdupq_n_u8(192);

            while i + 32 <= n {
                let idx0 = vld1q_u8(sp.add(i));
                let idx1 = vld1q_u8(sp.add(i + 16));

                let r0_0 = vqtbl4q_u8(t0, idx0);
                let r0_1 = vqtbl4q_u8(t1, vsubq_u8(idx0, v64));
                let r0_2 = vqtbl4q_u8(t2, vsubq_u8(idx0, v128));
                let r0_3 = vqtbl4q_u8(t3, vsubq_u8(idx0, v192));
                let out0 = vorrq_u8(vorrq_u8(r0_0, r0_1), vorrq_u8(r0_2, r0_3));

                let r1_0 = vqtbl4q_u8(t0, idx1);
                let r1_1 = vqtbl4q_u8(t1, vsubq_u8(idx1, v64));
                let r1_2 = vqtbl4q_u8(t2, vsubq_u8(idx1, v128));
                let r1_3 = vqtbl4q_u8(t3, vsubq_u8(idx1, v192));
                let out1 = vorrq_u8(vorrq_u8(r1_0, r1_1), vorrq_u8(r1_2, r1_3));

                vst1q_u8(dp.add(i), out0);
                vst1q_u8(dp.add(i + 16), out1);
                i += 32;
            }

            if i + 16 <= n {
                let idx = vld1q_u8(sp.add(i));
                let r0 = vqtbl4q_u8(t0, idx);
                let r1 = vqtbl4q_u8(t1, vsubq_u8(idx, v64));
                let r2 = vqtbl4q_u8(t2, vsubq_u8(idx, v128));
                let r3 = vqtbl4q_u8(t3, vsubq_u8(idx, v192));
                let out = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                vst1q_u8(dp.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        lut_remap_u8_row_scalar(&src[i..n], &mut dst[i..n], lut);
    }
}

/// NEON 3-way unsigned byte minimum `dst[i] = min(a[i], b[i], c[i])`, 32 bytes / iter.
pub(crate) fn morph_min3_u8_row_neon(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut i = 0usize;
    if n >= 16 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pc = c.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 32 <= n` and `i + 16 <= n` guarantee readable bytes in `a, b, c` and
        // writable bytes in `dst`.
        unsafe {
            while i + 32 <= n {
                let m0 = vminq_u8(
                    vminq_u8(vld1q_u8(pa.add(i)), vld1q_u8(pb.add(i))),
                    vld1q_u8(pc.add(i)),
                );
                let m1 = vminq_u8(
                    vminq_u8(vld1q_u8(pa.add(i + 16)), vld1q_u8(pb.add(i + 16))),
                    vld1q_u8(pc.add(i + 16)),
                );
                vst1q_u8(dp.add(i), m0);
                vst1q_u8(dp.add(i + 16), m1);
                i += 32;
            }
            if i + 16 <= n {
                let m = vminq_u8(
                    vminq_u8(vld1q_u8(pa.add(i)), vld1q_u8(pb.add(i))),
                    vld1q_u8(pc.add(i)),
                );
                vst1q_u8(dp.add(i), m);
                i += 16;
            }
        }
    }
    if i < n {
        morph_min3_u8_row_scalar(&a[i..n], &b[i..n], &c[i..n], &mut dst[i..n]);
    }
}

/// NEON 3-way unsigned byte maximum `dst[i] = max(a[i], b[i], c[i])`, 32 bytes / iter.
pub(crate) fn morph_max3_u8_row_neon(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut i = 0usize;
    if n >= 16 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pc = c.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 32 <= n` and `i + 16 <= n` guarantee readable bytes in `a, b, c` and
        // writable bytes in `dst`.
        unsafe {
            while i + 32 <= n {
                let m0 = vmaxq_u8(
                    vmaxq_u8(vld1q_u8(pa.add(i)), vld1q_u8(pb.add(i))),
                    vld1q_u8(pc.add(i)),
                );
                let m1 = vmaxq_u8(
                    vmaxq_u8(vld1q_u8(pa.add(i + 16)), vld1q_u8(pb.add(i + 16))),
                    vld1q_u8(pc.add(i + 16)),
                );
                vst1q_u8(dp.add(i), m0);
                vst1q_u8(dp.add(i + 16), m1);
                i += 32;
            }
            if i + 16 <= n {
                let m = vmaxq_u8(
                    vmaxq_u8(vld1q_u8(pa.add(i)), vld1q_u8(pb.add(i))),
                    vld1q_u8(pc.add(i)),
                );
                vst1q_u8(dp.add(i), m);
                i += 16;
            }
        }
    }
    if i < n {
        morph_max3_u8_row_scalar(&a[i..n], &b[i..n], &c[i..n], &mut dst[i..n]);
    }
}

/// NEON in-place unsigned byte minimum accumulate `dst[i] = dst[i].min(src[i])`, 32 bytes / iter.
pub(crate) fn morph_min_acc_u8_row_neon(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    if n >= 16 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 32 <= n` and `i + 16 <= n` guarantee readable/writable bytes in `dst`/`src`.
        unsafe {
            while i + 32 <= n {
                let m0 = vminq_u8(vld1q_u8(dp.add(i)), vld1q_u8(sp.add(i)));
                let m1 = vminq_u8(vld1q_u8(dp.add(i + 16)), vld1q_u8(sp.add(i + 16)));
                vst1q_u8(dp.add(i), m0);
                vst1q_u8(dp.add(i + 16), m1);
                i += 32;
            }
            if i + 16 <= n {
                let m = vminq_u8(vld1q_u8(dp.add(i)), vld1q_u8(sp.add(i)));
                vst1q_u8(dp.add(i), m);
                i += 16;
            }
        }
    }
    if i < n {
        morph_min_acc_u8_row_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// NEON in-place unsigned byte maximum accumulate `dst[i] = dst[i].max(src[i])`, 32 bytes / iter.
pub(crate) fn morph_max_acc_u8_row_neon(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    if n >= 16 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 32 <= n` and `i + 16 <= n` guarantee readable/writable bytes in `dst`/`src`.
        unsafe {
            while i + 32 <= n {
                let m0 = vmaxq_u8(vld1q_u8(dp.add(i)), vld1q_u8(sp.add(i)));
                let m1 = vmaxq_u8(vld1q_u8(dp.add(i + 16)), vld1q_u8(sp.add(i + 16)));
                vst1q_u8(dp.add(i), m0);
                vst1q_u8(dp.add(i + 16), m1);
                i += 32;
            }
            if i + 16 <= n {
                let m = vmaxq_u8(vld1q_u8(dp.add(i)), vld1q_u8(sp.add(i)));
                vst1q_u8(dp.add(i), m);
                i += 16;
            }
        }
    }
    if i < n {
        morph_max_acc_u8_row_scalar(&mut dst[i..n], &src[i..n]);
    }
}
