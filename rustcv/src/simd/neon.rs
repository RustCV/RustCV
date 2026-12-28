//! ARM64 NEON hot-path `imgproc` kernels (`cvt_color`, `resize`, `gaussian_blur`, `box_blur`,
//! `sobel`).
//!
//! ## Fixed-Point Design & 0-LSB Parity
//!
//! Every kernel matches the scalar reference **bit-for-bit (`0 LSB`)** by preserving identical
//! integer widths and rounding biases:
//! - `BGR -> Gray`: `vld3q_u8` de-interleaves 16 pixels into `(B, G, R)` planes; `vmull_u8` /
//!   `vmlal_u8` accumulate `29*B + 150*G + 77*R <= 65_280 <= u16::MAX`, and `vrshrn_n_u16::<8>`
//!   computes exact `(sum + 128) >> 8`.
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
    bgr_to_bgra_row_scalar, bgr_to_gray_row_scalar, bgra_to_bgr_row_scalar,
    box_blur_div_u32_row_scalar, box_blur_slide_u32_row_scalar, box_blur_u32_recip,
    gaussian_3tap_row_scalar, gaussian_5tap_row_scalar, resize_bilinear_vert_row_scalar,
    sobel_3x3_interior_row_scalar, swap_rb_row_scalar,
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

/// NEON `BGR -> Gray` row conversion (`(29*B + 150*G + 77*R + 128) >> 8`), 16 px / iter.
pub(crate) fn bgr_to_gray_row_neon(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len());
    let mut px = 0usize;

    if n_px >= 16 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();
        // SAFETY: `px + 16 <= n_px` guarantees 48 readable bytes in `src_row` and 16 writable
        // bytes in `dst_row`. Max weighted sum `256 * 255 = 65_280 <= u16::MAX`; `vrshrn_n_u16`
        // performs exact 17-bit `(sum + 128) >> 8` rounding without overflow.
        unsafe {
            let wb = vdup_n_u8(29);
            let wg = vdup_n_u8(150);
            let wr = vdup_n_u8(77);
            while px + 16 <= n_px {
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
