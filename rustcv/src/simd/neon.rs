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
    gaussian_3tap_row_scalar, gaussian_5tap_row_scalar, resize_bilinear_vert_row_scalar,
    sobel_3x3_interior_row_scalar, swap_rb_row_scalar, HSV_HALF_I32, HSV_HALF_U32, HSV_HDIV_LUT,
    HSV_SDIV_LUT,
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

/// NEON Q24 bilinear vertical blend (`((top * inv_wy + bot * wy + (1 << 23)) >> 24) as u8`),
/// 16 elements / iter.
pub(crate) fn resize_bilinear_vert_row_neon(
    top: &[u32],
    bot: &[u32],
    dst: &mut [u8],
    inv_wy: u32,
    wy: u32,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let top_ptr = top.as_ptr();
        let bot_ptr = bot.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable `u32` elements in `top`/`bot` and
        // 16 writable `u8` bytes in `dst`.
        unsafe {
            let v_inv = vdupq_n_u32(inv_wy);
            let v_wy = vdupq_n_u32(wy);
            let v_bias = vdupq_n_u32(1 << 23);

            while i + 16 <= n {
                let r0 = vmovn_u32(vshrq_n_u32::<24>(vaddq_u32(
                    vmlaq_u32(
                        vmulq_u32(vld1q_u32(top_ptr.add(i)), v_inv),
                        vld1q_u32(bot_ptr.add(i)),
                        v_wy,
                    ),
                    v_bias,
                )));
                let r1 = vmovn_u32(vshrq_n_u32::<24>(vaddq_u32(
                    vmlaq_u32(
                        vmulq_u32(vld1q_u32(top_ptr.add(i + 4)), v_inv),
                        vld1q_u32(bot_ptr.add(i + 4)),
                        v_wy,
                    ),
                    v_bias,
                )));
                let r2 = vmovn_u32(vshrq_n_u32::<24>(vaddq_u32(
                    vmlaq_u32(
                        vmulq_u32(vld1q_u32(top_ptr.add(i + 8)), v_inv),
                        vld1q_u32(bot_ptr.add(i + 8)),
                        v_wy,
                    ),
                    v_bias,
                )));
                let r3 = vmovn_u32(vshrq_n_u32::<24>(vaddq_u32(
                    vmlaq_u32(
                        vmulq_u32(vld1q_u32(top_ptr.add(i + 12)), v_inv),
                        vld1q_u32(bot_ptr.add(i + 12)),
                        v_wy,
                    ),
                    v_bias,
                )));

                let out = vcombine_u8(
                    vmovn_u16(vcombine_u16(r0, r1)),
                    vmovn_u16(vcombine_u16(r2, r3)),
                );
                vst1q_u8(dst_ptr.add(i), out);
                i += 16;
            }
        }
    }

    if i < n {
        resize_bilinear_vert_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], inv_wy, wy);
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

/// NEON 5-tap binomial `[1, 4, 6, 4, 1] / 16` kernel, 16 bytes / iter.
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
        // SAFETY: `i + 16 <= n` guarantees 16 valid bytes in all six slices.
        unsafe {
            let v6 = vdupq_n_u16(6);
            while i + 16 <= n {
                let v0 = vld1q_u8(p0.add(i));
                let v1 = vld1q_u8(p1.add(i));
                let v2 = vld1q_u8(p2.add(i));
                let v3 = vld1q_u8(p3.add(i));
                let v4 = vld1q_u8(p4.add(i));

                let lo = vaddq_u16(
                    vaddq_u16(
                        vaddl_u8(vget_low_u8(v0), vget_low_u8(v4)),
                        vshlq_n_u16::<2>(vaddl_u8(vget_low_u8(v1), vget_low_u8(v3))),
                    ),
                    vmulq_u16(vmovl_u8(vget_low_u8(v2)), v6),
                );
                let hi = vaddq_u16(
                    vaddq_u16(
                        vaddl_u8(vget_high_u8(v0), vget_high_u8(v4)),
                        vshlq_n_u16::<2>(vaddl_u8(vget_high_u8(v1), vget_high_u8(v3))),
                    ),
                    vmulq_u16(vmovl_u8(vget_high_u8(v2)), v6),
                );
                let out = vcombine_u8(vrshrn_n_u16::<4>(lo), vrshrn_n_u16::<4>(hi));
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
