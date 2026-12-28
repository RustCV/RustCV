//! ARM64 NEON fixed-point YUV→BGR24 decode kernels (`YUYV` and `NV12`).
//!
//! Uses `int32x4_t` intermediate lanes to match the Q8 integer arithmetic of the scalar decoder
//! bit-for-bit (`0 LSB` error) across all 6 colorimetry matrices (`BT.601`/`BT.709`/`BT.2020`
//! × `Limited`/`Full`) without risking `i16` overflow when `y_scale == 298` (`239 * 298 = 71,222`).

use std::arch::aarch64::*;

use super::{nv12_row_to_bgr_scalar, yuyv_row_to_bgr_scalar, YuvCoeffs};

/// Pre-splatted NEON coefficient vectors for a scanline's colorimetry matrix.
struct NeonYuvCoeffs {
    y_offset: int32x4_t,
    y_scale: int32x4_t,
    u_to_b: int32x4_t,
    u_to_g: int32x4_t,
    v_to_g: int32x4_t,
    v_to_r: int32x4_t,
    bias_128: int32x4_t,
    chroma_128: int32x4_t,
}

impl NeonYuvCoeffs {
    /// SAFETY: Caller is executing on `aarch64` with NEON enabled.
    #[inline(always)]
    unsafe fn new(c: YuvCoeffs) -> Self {
        unsafe {
            Self {
                y_offset: vdupq_n_s32(c.y_offset),
                y_scale: vdupq_n_s32(c.y_scale),
                u_to_b: vdupq_n_s32(c.u_to_b),
                u_to_g: vdupq_n_s32(c.u_to_g),
                v_to_g: vdupq_n_s32(c.v_to_g),
                v_to_r: vdupq_n_s32(c.v_to_r),
                bias_128: vdupq_n_s32(128),
                chroma_128: vdupq_n_s32(128),
            }
        }
    }
}

/// Convert 4 pixels `(y, u, v)` stored as unsigned 0..=255 values inside `int32x4_t` lanes into
/// signed 16-bit `(b, g, r)` lanes (values in `[-293, 550]`, ready for saturating `vqmovun_s16`).
///
/// SAFETY: Caller is executing on `aarch64` with NEON enabled.
#[inline(always)]
unsafe fn yuv4_to_bgr4_s16(
    y: int32x4_t,
    u_raw: int32x4_t,
    v_raw: int32x4_t,
    c: &NeonYuvCoeffs,
) -> (int16x4_t, int16x4_t, int16x4_t) {
    unsafe {
        let y_scaled = vmulq_s32(vsubq_s32(y, c.y_offset), c.y_scale);
        let u = vsubq_s32(u_raw, c.chroma_128);
        let v = vsubq_s32(v_raw, c.chroma_128);

        let b32 = vshrq_n_s32::<8>(vaddq_s32(
            vaddq_s32(y_scaled, vmulq_s32(u, c.u_to_b)),
            c.bias_128,
        ));
        let g32 = vshrq_n_s32::<8>(vaddq_s32(
            vsubq_s32(
                vsubq_s32(y_scaled, vmulq_s32(u, c.u_to_g)),
                vmulq_s32(v, c.v_to_g),
            ),
            c.bias_128,
        ));
        let r32 = vshrq_n_s32::<8>(vaddq_s32(
            vaddq_s32(y_scaled, vmulq_s32(v, c.v_to_r)),
            c.bias_128,
        ));

        (vqmovn_s32(b32), vqmovn_s32(g32), vqmovn_s32(r32))
    }
}

/// Convert 8 pixels `(y8, u8, v8)` into saturated `(b8, g8, r8)` `uint8x8_t` vectors.
///
/// SAFETY: Caller is executing on `aarch64` with NEON enabled.
#[inline(always)]
unsafe fn yuv8_to_bgr8_u8(
    y8: uint8x8_t,
    u8_vec: uint8x8_t,
    v8_vec: uint8x8_t,
    c: &NeonYuvCoeffs,
) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
    unsafe {
        let y16 = vmovl_u8(y8);
        let u16_vec = vmovl_u8(u8_vec);
        let v16_vec = vmovl_u8(v8_vec);

        let y_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y16)));
        let y_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(y16)));
        let u_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16_vec)));
        let u_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16_vec)));
        let v_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16_vec)));
        let v_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v16_vec)));

        let (b_lo, g_lo, r_lo) = yuv4_to_bgr4_s16(y_lo, u_lo, v_lo, c);
        let (b_hi, g_hi, r_hi) = yuv4_to_bgr4_s16(y_hi, u_hi, v_hi, c);

        (
            vqmovun_s16(vcombine_s16(b_lo, b_hi)),
            vqmovun_s16(vcombine_s16(g_lo, g_hi)),
            vqmovun_s16(vcombine_s16(r_lo, r_hi)),
        )
    }
}

/// NEON-accelerated YUYV scanline decoder processing 8 macropixels (16 pixels, 32 B -> 48 B)
/// per iteration using hardware `vld4_u8` de-interleave and `vst3q_u8` interleave.
pub(crate) fn yuyv_row_to_bgr_neon(src_row: &[u8], dst_row: &mut [u8], pairs: usize, c: YuvCoeffs) {
    let safe_pairs = pairs.min(src_row.len() / 4).min(dst_row.len() / 6);
    let mut pair_idx = 0usize;

    if safe_pairs >= 8 {
        let src_ptr = src_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();

        // SAFETY: `aarch64` with `target_feature = "neon"` is gated by the module `#[cfg]`.
        // Loop bound `pair_idx + 8 <= safe_pairs` guarantees:
        // - `src_ptr.add(pair_idx * 4)` has at least `8 * 4 = 32` readable bytes.
        // - `dst_ptr.add(pair_idx * 6)` has at least `8 * 6 = 48` writable bytes.
        unsafe {
            let coeffs = NeonYuvCoeffs::new(c);
            while pair_idx + 8 <= safe_pairs {
                let raw = vld4_u8(src_ptr.add(pair_idx * 4));
                let (b0, g0, r0) = yuv8_to_bgr8_u8(raw.0, raw.1, raw.3, &coeffs);
                let (b1, g1, r1) = yuv8_to_bgr8_u8(raw.2, raw.1, raw.3, &coeffs);

                let b16 = vcombine_u8(vzip1_u8(b0, b1), vzip2_u8(b0, b1));
                let g16 = vcombine_u8(vzip1_u8(g0, g1), vzip2_u8(g0, g1));
                let r16 = vcombine_u8(vzip1_u8(r0, r1), vzip2_u8(r0, r1));

                vst3q_u8(dst_ptr.add(pair_idx * 6), uint8x16x3_t(b16, g16, r16));
                pair_idx += 8;
            }
        }
    }

    if pair_idx < safe_pairs {
        yuyv_row_to_bgr_scalar(
            &src_row[pair_idx * 4..],
            &mut dst_row[pair_idx * 6..],
            safe_pairs - pair_idx,
            c,
        );
    }
}

/// NEON-accelerated NV12 scanline decoder processing 16 pixels (16 Y + 16 UV -> 48 BGR bytes)
/// per iteration using hardware `vld2_u8` chroma de-interleave and `vst3q_u8` BGR interleave.
pub(crate) fn nv12_row_to_bgr_neon(
    y_row: &[u8],
    uv_row: &[u8],
    dst_row: &mut [u8],
    width: usize,
    c: YuvCoeffs,
) {
    let safe_width = width.min(y_row.len()).min(dst_row.len() / 3);
    let simd_limit = safe_width.min(uv_row.len() & !1);
    let mut x = 0usize;

    if simd_limit >= 16 {
        let y_ptr = y_row.as_ptr();
        let uv_ptr = uv_row.as_ptr();
        let dst_ptr = dst_row.as_mut_ptr();

        // SAFETY: `aarch64` with `target_feature = "neon"` is gated by the module `#[cfg]`.
        // Loop bound `x + 16 <= simd_limit` (with `x` always a multiple of 16) guarantees:
        // - `y_ptr.add(x)` has at least 16 readable bytes (`simd_limit <= y_row.len()`).
        // - `uv_ptr.add(x)` has at least 16 readable bytes (`simd_limit <= uv_row.len()`).
        // - `dst_ptr.add(x * 3)` has at least 48 writable bytes (`simd_limit * 3 <= dst_row.len()`).
        unsafe {
            let coeffs = NeonYuvCoeffs::new(c);
            while x + 16 <= simd_limit {
                let y16 = vld1q_u8(y_ptr.add(x));
                let uv8 = vld2_u8(uv_ptr.add(x));

                let u_lo = vzip1_u8(uv8.0, uv8.0);
                let u_hi = vzip2_u8(uv8.0, uv8.0);
                let v_lo = vzip1_u8(uv8.1, uv8.1);
                let v_hi = vzip2_u8(uv8.1, uv8.1);

                let (b_lo, g_lo, r_lo) = yuv8_to_bgr8_u8(vget_low_u8(y16), u_lo, v_lo, &coeffs);
                let (b_hi, g_hi, r_hi) = yuv8_to_bgr8_u8(vget_high_u8(y16), u_hi, v_hi, &coeffs);

                let b16 = vcombine_u8(b_lo, b_hi);
                let g16 = vcombine_u8(g_lo, g_hi);
                let r16 = vcombine_u8(r_lo, r_hi);

                vst3q_u8(dst_ptr.add(x * 3), uint8x16x3_t(b16, g16, r16));
                x += 16;
            }
        }
    }

    if x < safe_width {
        nv12_row_to_bgr_scalar(
            &y_row[x..],
            &uv_row[x..],
            &mut dst_row[x * 3..],
            safe_width - x,
            c,
        );
    }
}
