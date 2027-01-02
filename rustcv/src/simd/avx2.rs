//! x86_64 AVX2 hot-path `imgproc` kernels (`cvt_color`, `resize`, `gaussian_blur`, `box_blur`,
//! `sobel`), dispatched at runtime via `std::arch::is_x86_feature_detected!("avx2")`.
//!
//! ## Fixed-Point Design & 0-LSB Parity
//!
//! All kernels are compiled with `#[target_feature(enable = "avx2")]` (never requiring global
//! `-C target-cpu=native`, keeping portable binaries safe on non-AVX2 CPUs via scalar fallback)
//! and match the scalar reference **bit-for-bit (`0 LSB`)**:
//! - `BGR <-> RGB` / `BGRA <-> BGR`: 3-register (48 B / 64 B) `pshufb` shuffle networks swap or
//!   pack/unpack 16 pixels per iteration with zero branch mispredictions.
//! - `BGR -> Gray`: 2× unrolled (32 pixels / 96 B -> 32 B per iter) extracting `(B, G, R)` planes
//!   into `u16` lanes, accumulating `29*B + 150*G + 77*R + 128`, shifting right by 8, and packing
//!   to `u8` via `_mm_packus_epi16`.
//! - `BGR -> HSV`: 16 pixels / iter via `pshufb` de-interleave, `_mm_blendv_epi8` sector masks,
//!   `_mm256_i32gather_epi32` + `_mm256_mullo_epi32` Q17 LUT math, and `pshufb` re-interleave
//!   (`0 LSB` bit-exact).
//! - `resize` vertical blend & `box_blur` reciprocal: uses 32-bit `_mm256_mullo_epi32` +
//!   logical `_mm256_srli_epi32::<24>` across 8 `u32` lanes per vector (both peak products stay
//!   `<= 4,286,610,688 <= u32::MAX`, matching scalar `u32` arithmetic identically).
//! - `gaussian_blur` (`3×3`/`5×5`) & `sobel`: operates on 16 widened `u16`/`i16` lanes per cycle
//!   with exact half-up rounding and saturating pack to `u8`.

use std::arch::x86_64::*;

use super::{
    bgr_to_bgra_row_scalar, bgr_to_gray_row_scalar, bgr_to_hsv_row_scalar, bgra_to_bgr_row_scalar,
    box_blur_div_u32_row_scalar, box_blur_slide_u32_row_scalar, box_blur_u32_recip,
    gaussian_3tap_row_scalar, gaussian_5tap_row_scalar, morph_max3_u8_row_scalar,
    morph_max_acc_u8_row_scalar, morph_min3_u8_row_scalar, morph_min_acc_u8_row_scalar,
    pyr_down_horiz_row_ch1_scalar, pyr_down_horiz_row_ch3_scalar, pyr_down_horiz_row_ch4_scalar,
    pyr_down_vert_u16_row_scalar, pyr_up_horiz_row_ch1_scalar, pyr_up_horiz_row_ch3_scalar,
    pyr_up_horiz_row_ch4_scalar, pyr_up_vert_even_u16_row_scalar, pyr_up_vert_odd_u16_row_scalar,
    resize_bilinear_horiz_2x_ch1_scalar, resize_bilinear_horiz_2x_ch3_scalar,
    resize_bilinear_horiz_2x_ch4_scalar, resize_bilinear_horiz_row_ch1_scalar,
    resize_bilinear_horiz_row_ch3_scalar, resize_bilinear_horiz_row_ch4_scalar,
    resize_bilinear_vert_u16_row_scalar, resize_bilinear_vert_u8_row_scalar,
    sobel_3x3_interior_row_scalar, swap_rb_row_scalar, warp_affine_bilinear_interior_ch1_scalar,
    warp_affine_bilinear_interior_ch3_scalar, warp_affine_bilinear_interior_ch4_scalar,
    warp_affine_interior_bounds_valid, HSV_HALF_I32, HSV_HDIV_LUT, HSV_SDIV_LUT,
};

/// Pack 16 non-negative `i16`/`u16` values (each `<= 32767`) across both 128-bit lanes of a
/// `__m256i` into 16 saturated `u8` bytes in lane order `0..16`.
///
/// SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_u16x16_to_u8x16(v: __m256i) -> __m128i {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    _mm_packus_epi16(lo, hi)
}

/// Pack 8 `u32` values (each in `0..=255`) from a `__m256i` into 8 `u8` bytes in lane order `0..8`.
///
/// SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_u32x8_to_u8x8(v: __m256i) -> [u8; 8] {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let v16 = _mm_packs_epi32(lo, hi);
    let v8 = _mm_packus_epi16(v16, v16);
    (_mm_cvtsi128_si64(v8) as u64).to_ne_bytes()
}

/// AVX2/SSSE3 `BGR <-> RGB` row swap processing 16 pixels (48 B = 3 × 16 B) per iteration.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn swap_rb_row_avx2(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let m0_a = _mm_setr_epi8(2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, -1);
        let m0_b = _mm_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1,
        );

        let m1_a = _mm_setr_epi8(
            -1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let m1_b = _mm_setr_epi8(0, -1, 4, 3, 2, 7, 6, 5, 10, 9, 8, 13, 12, 11, -1, 15);
        let m1_c = _mm_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1,
        );

        let m2_b = _mm_setr_epi8(
            14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let m2_c = _mm_setr_epi8(-1, 3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10, 15, 14, 13);

        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        while px + 16 <= n_px {
            let off = px * 3;
            // SAFETY: `px + 16 <= n_px` guarantees 48 valid bytes in `src_row` and `dst_row`.
            unsafe {
                let a = _mm_loadu_si128(sp.add(off).cast::<__m128i>());
                let b = _mm_loadu_si128(sp.add(off + 16).cast::<__m128i>());
                let c = _mm_loadu_si128(sp.add(off + 32).cast::<__m128i>());

                let out0 = _mm_or_si128(_mm_shuffle_epi8(a, m0_a), _mm_shuffle_epi8(b, m0_b));
                let out1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, m1_a), _mm_shuffle_epi8(b, m1_b)),
                    _mm_shuffle_epi8(c, m1_c),
                );
                let out2 = _mm_or_si128(_mm_shuffle_epi8(b, m2_b), _mm_shuffle_epi8(c, m2_c));

                _mm_storeu_si128(dp.add(off).cast::<__m128i>(), out0);
                _mm_storeu_si128(dp.add(off + 16).cast::<__m128i>(), out1);
                _mm_storeu_si128(dp.add(off + 32).cast::<__m128i>(), out2);
            }
            px += 16;
        }
    }

    if px < n_px {
        swap_rb_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// AVX2 `BGR -> Gray` row conversion (`(29*B + 150*G + 77*R + 128) >> 8`), 2× unrolled
/// (32 px / 96 B -> 32 B per iter) with a 16-pixel remainder and scalar tail.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bgr_to_gray_row_avx2(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len());
    let mut px = 0usize;

    if n_px >= 16 {
        let mb_a = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let mb_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let mb_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

        let mg_a = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let mg_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let mg_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

        let mr_a = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let mr_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let mr_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        let wb = _mm256_set1_epi16(29);
        let wg = _mm256_set1_epi16(150);
        let wr = _mm256_set1_epi16(77);
        let bias = _mm256_set1_epi16(128);

        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        // 2× unrolled loop: 32 pixels (96 B -> 32 B) per iteration to hide shuffle/mul latency.
        while px + 32 <= n_px {
            let off = px * 3;
            // SAFETY: `px + 32 <= n_px` guarantees `px * 3 + 96 <= src_row.len()` (96 readable
            // bytes) and `px + 32 <= dst_row.len()` (32 writable bytes).
            unsafe {
                let a0 = _mm_loadu_si128(sp.add(off).cast::<__m128i>());
                let b0 = _mm_loadu_si128(sp.add(off + 16).cast::<__m128i>());
                let c0 = _mm_loadu_si128(sp.add(off + 32).cast::<__m128i>());
                let a1 = _mm_loadu_si128(sp.add(off + 48).cast::<__m128i>());
                let b1 = _mm_loadu_si128(sp.add(off + 64).cast::<__m128i>());
                let c1 = _mm_loadu_si128(sp.add(off + 80).cast::<__m128i>());

                let b8_0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a0, mb_a), _mm_shuffle_epi8(b0, mb_b)),
                    _mm_shuffle_epi8(c0, mb_c),
                );
                let g8_0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a0, mg_a), _mm_shuffle_epi8(b0, mg_b)),
                    _mm_shuffle_epi8(c0, mg_c),
                );
                let r8_0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a0, mr_a), _mm_shuffle_epi8(b0, mr_b)),
                    _mm_shuffle_epi8(c0, mr_c),
                );

                let b8_1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a1, mb_a), _mm_shuffle_epi8(b1, mb_b)),
                    _mm_shuffle_epi8(c1, mb_c),
                );
                let g8_1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a1, mg_a), _mm_shuffle_epi8(b1, mg_b)),
                    _mm_shuffle_epi8(c1, mg_c),
                );
                let r8_1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a1, mr_a), _mm_shuffle_epi8(b1, mr_b)),
                    _mm_shuffle_epi8(c1, mr_c),
                );

                // Max sum `256 * 255 + 128 = 65_408 <= u16::MAX`; logical `_mm256_srli_epi16`
                // preserves unsigned high bit before narrowing to `[0..=255]`.
                let sum0 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(b8_0), wb),
                        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(g8_0), wg),
                    ),
                    _mm256_add_epi16(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(r8_0), wr), bias),
                );
                let sum1 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(b8_1), wb),
                        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(g8_1), wg),
                    ),
                    _mm256_add_epi16(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(r8_1), wr), bias),
                );

                let out0 = pack_u16x16_to_u8x16(_mm256_srli_epi16::<8>(sum0));
                let out1 = pack_u16x16_to_u8x16(_mm256_srli_epi16::<8>(sum1));
                _mm_storeu_si128(dp.add(px).cast::<__m128i>(), out0);
                _mm_storeu_si128(dp.add(px + 16).cast::<__m128i>(), out1);
            }
            px += 32;
        }

        if px + 16 <= n_px {
            let off = px * 3;
            // SAFETY: `px + 16 <= n_px` guarantees 48 readable bytes and 16 writable bytes.
            unsafe {
                let a = _mm_loadu_si128(sp.add(off).cast::<__m128i>());
                let b = _mm_loadu_si128(sp.add(off + 16).cast::<__m128i>());
                let c = _mm_loadu_si128(sp.add(off + 32).cast::<__m128i>());

                let b8 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, mb_a), _mm_shuffle_epi8(b, mb_b)),
                    _mm_shuffle_epi8(c, mb_c),
                );
                let g8 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, mg_a), _mm_shuffle_epi8(b, mg_b)),
                    _mm_shuffle_epi8(c, mg_c),
                );
                let r8 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, mr_a), _mm_shuffle_epi8(b, mr_b)),
                    _mm_shuffle_epi8(c, mr_c),
                );

                let sum = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(b8), wb),
                        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(g8), wg),
                    ),
                    _mm256_add_epi16(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(r8), wr), bias),
                );
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<8>(sum));
                _mm_storeu_si128(dp.add(px).cast::<__m128i>(), out);
            }
            px += 16;
        }
    }

    if px < n_px {
        bgr_to_gray_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px..n_px]);
    }
}

/// AVX2 division-free `BGR -> HSV` row conversion (16 px / 48 B per iter) via `pshufb`
/// de-interleave, `_mm256_i32gather_epi32` + `_mm256_mullo_epi32` Q17 LUT arithmetic, and
/// `pshufb` re-interleave (`0 LSB` bit-exact with [`bgr_to_hsv_row_scalar`]).
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bgr_to_hsv_row_avx2(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        // De-interleave 48 B -> (B, G, R) 16-byte vectors.
        let mb_a = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let mb_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let mb_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

        let mg_a = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let mg_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let mg_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

        let mr_a = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let mr_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let mr_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        // Re-interleave (H, S, V) 16-byte vectors -> 48 B interleaved HSV.
        let i0_h = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
        let i0_s = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
        let i0_v = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);

        let i1_h = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
        let i1_s = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
        let i1_v = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);

        let i2_h = _mm_setr_epi8(
            -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1,
        );
        let i2_s = _mm_setr_epi8(
            -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1,
        );
        let i2_v = _mm_setr_epi8(
            10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15,
        );

        let v0 = _mm_setzero_si128();
        let v60 = _mm_set1_epi8(60);
        let v120 = _mm_set1_epi8(120);
        let v180 = _mm256_set1_epi16(180);
        let v_half = _mm256_set1_epi32(HSV_HALF_I32);

        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();
        let sdiv_ptr = HSV_SDIV_LUT.as_ptr().cast::<i32>();
        let hdiv_ptr = HSV_HDIV_LUT.as_ptr();

        while px + 16 <= n_px {
            let off = px * 3;
            // SAFETY: `px + 16 <= n_px` guarantees 48 readable bytes in `src_row` and 48 writable
            // bytes in `dst_row`. Every index vector passed to `_mm256_i32gather_epi32::<4>` is
            // zero-extended from `u8` (`0..=255`), strictly within the 256-entry static `.rodata`
            // tables `HSV_SDIV_LUT` (`[u32; 256]`, max entry `<= i32::MAX`) and `HSV_HDIV_LUT`.
            unsafe {
                let a = _mm_loadu_si128(sp.add(off).cast::<__m128i>());
                let b = _mm_loadu_si128(sp.add(off + 16).cast::<__m128i>());
                let c = _mm_loadu_si128(sp.add(off + 32).cast::<__m128i>());

                let b8 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, mb_a), _mm_shuffle_epi8(b, mb_b)),
                    _mm_shuffle_epi8(c, mb_c),
                );
                let g8 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, mg_a), _mm_shuffle_epi8(b, mg_b)),
                    _mm_shuffle_epi8(c, mg_c),
                );
                let r8 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(a, mr_a), _mm_shuffle_epi8(b, mr_b)),
                    _mm_shuffle_epi8(c, mr_c),
                );

                let vmax = _mm_max_epu8(_mm_max_epu8(b8, g8), r8);
                let vmin = _mm_min_epu8(_mm_min_epu8(b8, g8), r8);
                let vdelta = _mm_sub_epi8(vmax, vmin);

                let mask_r = _mm_cmpeq_epi8(vmax, r8);
                let mask_g = _mm_cmpeq_epi8(vmax, g8);
                let base8 = _mm_blendv_epi8(_mm_blendv_epi8(v120, v60, mask_g), v0, mask_r);
                let diff_a = _mm_blendv_epi8(_mm_blendv_epi8(r8, b8, mask_g), g8, mask_r);
                let diff_c = _mm_blendv_epi8(_mm_blendv_epi8(g8, r8, mask_g), b8, mask_r);

                let diff16 =
                    _mm256_sub_epi16(_mm256_cvtepu8_epi16(diff_a), _mm256_cvtepu8_epi16(diff_c));

                let max_lo = _mm256_cvtepu8_epi32(vmax);
                let max_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vmax));
                let delta_lo = _mm256_cvtepu8_epi32(vdelta);
                let delta_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vdelta));

                // Gather Q17 reciprocals for 16 lanes in two 8-lane vectors.
                let sdiv_lo = _mm256_i32gather_epi32::<4>(sdiv_ptr, max_lo);
                let sdiv_hi = _mm256_i32gather_epi32::<4>(sdiv_ptr, max_hi);
                let hdiv_lo = _mm256_i32gather_epi32::<4>(hdiv_ptr, delta_lo);
                let hdiv_hi = _mm256_i32gather_epi32::<4>(hdiv_ptr, delta_hi);

                // Saturation S = (delta * SDIV[max] + 2^16) >> 17.
                let s_lo = _mm256_srli_epi32::<17>(_mm256_add_epi32(
                    _mm256_mullo_epi32(delta_lo, sdiv_lo),
                    v_half,
                ));
                let s_hi = _mm256_srli_epi32::<17>(_mm256_add_epi32(
                    _mm256_mullo_epi32(delta_hi, sdiv_hi),
                    v_half,
                ));
                let s16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(s_lo, s_hi));
                let s8 = pack_u16x16_to_u8x16(s16);

                // Hue q = (diff * HDIV[delta] + 2^16 + (diff >> 31)) >> 17.
                let df_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff16));
                let df_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(diff16));
                let q_lo = _mm256_srai_epi32::<17>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(df_lo, hdiv_lo), v_half),
                    _mm256_srai_epi32::<31>(df_lo),
                ));
                let q_hi = _mm256_srai_epi32::<17>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(df_hi, hdiv_hi), v_half),
                    _mm256_srai_epi32::<31>(df_hi),
                ));
                let q16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q_lo, q_hi));
                let h_raw = _mm256_add_epi16(_mm256_cvtepu8_epi16(base8), q16);
                let h16 = _mm256_add_epi16(
                    h_raw,
                    _mm256_and_si256(_mm256_srai_epi16::<15>(h_raw), v180),
                );
                let h8 = pack_u16x16_to_u8x16(h16);

                // Re-interleave (h8, s8, vmax) into 48 bytes.
                let out0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(h8, i0_h), _mm_shuffle_epi8(s8, i0_s)),
                    _mm_shuffle_epi8(vmax, i0_v),
                );
                let out1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(h8, i1_h), _mm_shuffle_epi8(s8, i1_s)),
                    _mm_shuffle_epi8(vmax, i1_v),
                );
                let out2 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(h8, i2_h), _mm_shuffle_epi8(s8, i2_s)),
                    _mm_shuffle_epi8(vmax, i2_v),
                );

                _mm_storeu_si128(dp.add(off).cast::<__m128i>(), out0);
                _mm_storeu_si128(dp.add(off + 16).cast::<__m128i>(), out1);
                _mm_storeu_si128(dp.add(off + 32).cast::<__m128i>(), out2);
            }
            px += 16;
        }
    }

    if px < n_px {
        bgr_to_hsv_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// AVX2/SSSE3 `BGRA -> BGR` row conversion, 16 pixels (64 B -> 48 B) per iteration.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bgra_to_bgr_row_avx2(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 4).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let pack12 = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        while px + 16 <= n_px {
            // SAFETY: `px + 16 <= n_px` guarantees 64 readable bytes and 48 writable bytes.
            unsafe {
                let p0 =
                    _mm_shuffle_epi8(_mm_loadu_si128(sp.add(px * 4).cast::<__m128i>()), pack12);
                let p1 = _mm_shuffle_epi8(
                    _mm_loadu_si128(sp.add(px * 4 + 16).cast::<__m128i>()),
                    pack12,
                );
                let p2 = _mm_shuffle_epi8(
                    _mm_loadu_si128(sp.add(px * 4 + 32).cast::<__m128i>()),
                    pack12,
                );
                let p3 = _mm_shuffle_epi8(
                    _mm_loadu_si128(sp.add(px * 4 + 48).cast::<__m128i>()),
                    pack12,
                );

                let out0 = _mm_or_si128(p0, _mm_slli_si128::<12>(p1));
                let out1 = _mm_or_si128(_mm_srli_si128::<4>(p1), _mm_slli_si128::<8>(p2));
                let out2 = _mm_or_si128(_mm_srli_si128::<8>(p2), _mm_slli_si128::<4>(p3));

                let d_off = px * 3;
                _mm_storeu_si128(dp.add(d_off).cast::<__m128i>(), out0);
                _mm_storeu_si128(dp.add(d_off + 16).cast::<__m128i>(), out1);
                _mm_storeu_si128(dp.add(d_off + 32).cast::<__m128i>(), out2);
            }
            px += 16;
        }
    }

    if px < n_px {
        bgra_to_bgr_row_scalar(&src_row[px * 4..n_px * 4], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// AVX2/SSSE3 `BGR -> BGRA` row conversion (alpha = 255), 16 pixels (48 B -> 64 B) per iteration.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bgr_to_bgra_row_avx2(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 4);
    let mut px = 0usize;

    if n_px >= 16 {
        let expand = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        let alpha = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        while px + 16 <= n_px {
            let s_off = px * 3;
            let d_off = px * 4;
            // SAFETY: `px + 16 <= n_px` guarantees 48 readable bytes and 64 writable bytes.
            unsafe {
                let a = _mm_loadu_si128(sp.add(s_off).cast::<__m128i>());
                let b = _mm_loadu_si128(sp.add(s_off + 16).cast::<__m128i>());
                let c = _mm_loadu_si128(sp.add(s_off + 32).cast::<__m128i>());

                let s0 = a;
                let s1 = _mm_alignr_epi8::<12>(b, a);
                let s2 = _mm_alignr_epi8::<8>(c, b);
                let s3 = _mm_srli_si128::<4>(c);

                let out0 = _mm_or_si128(_mm_shuffle_epi8(s0, expand), alpha);
                let out1 = _mm_or_si128(_mm_shuffle_epi8(s1, expand), alpha);
                let out2 = _mm_or_si128(_mm_shuffle_epi8(s2, expand), alpha);
                let out3 = _mm_or_si128(_mm_shuffle_epi8(s3, expand), alpha);

                _mm_storeu_si128(dp.add(d_off).cast::<__m128i>(), out0);
                _mm_storeu_si128(dp.add(d_off + 16).cast::<__m128i>(), out1);
                _mm_storeu_si128(dp.add(d_off + 32).cast::<__m128i>(), out2);
                _mm_storeu_si128(dp.add(d_off + 48).cast::<__m128i>(), out3);
            }
            px += 16;
        }
    }

    if px < n_px {
        bgr_to_bgra_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 4..n_px * 4]);
    }
}

/// AVX2 1:1 horizontal vertical-only bilinear blend `u8 × u8 -> u8` (Q15 -> Q7 -> u8), 16 B/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_vert_u8_row_avx2(
    top: &[u8],
    bot: &[u8],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let v_wy = _mm256_set1_epi16(wy_q15);
        let v_bias = _mm256_set1_epi16(64);
        let tp = top.as_ptr();
        let bp = bot.as_ptr();
        let dp = dst.as_mut_ptr();

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 16 readable bytes in `top`/`bot` and 16 writable
            // bytes in `dst`. `t, b ∈ [0, 32_640]`, `v + 64 <= 32_704 <= i16::MAX`.
            unsafe {
                let t = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    tp.add(i).cast::<__m128i>(),
                )));
                let b = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    bp.add(i).cast::<__m128i>(),
                )));
                let v = _mm256_add_epi16(t, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, t), v_wy));
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<7>(_mm256_add_epi16(v, v_bias)));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
        }
    }

    if i < n {
        resize_bilinear_vert_u8_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], wy_q15);
    }
}

/// AVX2 16-bit Q7 (`0..=32_640`) vertical bilinear blend `u16 × u16 -> u8`, 16 elements / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_vert_u16_row_avx2(
    top: &[u16],
    bot: &[u16],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let v_wy = _mm256_set1_epi16(wy_q15);
        let v_bias = _mm256_set1_epi16(64);
        let tp = top.as_ptr();
        let bp = bot.as_ptr();
        let dp = dst.as_mut_ptr();

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 32 readable bytes in `top`/`bot` and 16 writable
            // bytes in `dst`.
            unsafe {
                let t = _mm256_loadu_si256(tp.add(i).cast::<__m256i>());
                let b = _mm256_loadu_si256(bp.add(i).cast::<__m256i>());
                let v = _mm256_add_epi16(t, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, t), v_wy));
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<7>(_mm256_add_epi16(v, v_bias)));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
        }
    }

    if i < n {
        resize_bilinear_vert_u16_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], wy_q15);
    }
}

/// AVX2 exact 2:1 horizontal decimation (`(p0 + p1) << 6`), 1-channel, 16 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_horiz_2x_ch1_avx2(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = dst_q7.len().min(src_row.len() / 2);
    let mut dc = 0usize;
    if n_dst >= 16 {
        let ones = _mm256_set1_epi8(1);
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        while dc + 16 <= n_dst {
            // SAFETY: `dc + 16 <= n_dst` guarantees 32 readable bytes at `dc * 2` and 32 writable bytes at `dc`.
            unsafe {
                let v = _mm256_loadu_si256(sp.add(dc * 2).cast::<__m256i>());
                let sum = _mm256_slli_epi16::<6>(_mm256_maddubs_epi16(v, ones));
                _mm256_storeu_si256(dp.add(dc).cast::<__m256i>(), sum);
            }
            dc += 16;
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch1_scalar(&src_row[dc * 2..n_dst * 2], &mut dst_q7[dc..n_dst]);
    }
}

/// AVX2 exact 2:1 horizontal decimation (`(p0 + p1) << 6`), 3-channel, 4 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_horiz_2x_ch3_avx2(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = (dst_q7.len() / 3).min(src_row.len() / 6);
    let mut dc = 0usize;
    if n_dst >= 4 {
        let ev_a = _mm_setr_epi8(0, 1, 2, 6, 7, 8, 12, 13, 14, -1, -1, -1, -1, -1, -1, -1);
        let ev_b = _mm_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, 10, 11, 12, -1, -1, -1, -1,
        );
        let od_a = _mm_setr_epi8(3, 4, 5, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let od_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 7, 8, 9, 13, 14, 15, -1, -1, -1, -1);
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        while dc + 4 <= n_dst {
            let base = dc * 6;
            // SAFETY: `dc + 4 <= n_dst` guarantees 24 readable bytes (`base..base+24`, covered by
            // 16-byte loads at `base` and `base + 8`) and 12 writable `u16`s at `dp.add(dc * 3)`.
            unsafe {
                let a = _mm_loadu_si128(sp.add(base).cast::<__m128i>());
                let b = _mm_loadu_si128(sp.add(base + 8).cast::<__m128i>());
                let ev = _mm256_cvtepu8_epi16(_mm_or_si128(
                    _mm_shuffle_epi8(a, ev_a),
                    _mm_shuffle_epi8(b, ev_b),
                ));
                let od = _mm256_cvtepu8_epi16(_mm_or_si128(
                    _mm_shuffle_epi8(a, od_a),
                    _mm_shuffle_epi8(b, od_b),
                ));
                let sum = _mm256_slli_epi16::<6>(_mm256_add_epi16(ev, od));
                let out_ptr = dp.add(dc * 3);
                _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm256_castsi256_si128(sum));
                _mm_storel_epi64(
                    out_ptr.add(8).cast::<__m128i>(),
                    _mm256_extracti128_si256::<1>(sum),
                );
            }
            dc += 4;
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch3_scalar(
            &src_row[dc * 6..n_dst * 6],
            &mut dst_q7[dc * 3..n_dst * 3],
        );
    }
}

/// AVX2 exact 2:1 horizontal decimation (`(p0 + p1) << 6`), 4-channel, 4 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_horiz_2x_ch4_avx2(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = (dst_q7.len() / 4).min(src_row.len() / 8);
    let mut dc = 0usize;
    if n_dst >= 4 {
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        while dc + 4 <= n_dst {
            let base = dc * 8;
            // SAFETY: `dc + 4 <= n_dst` guarantees 32 readable bytes at `base` and 16 writable `u16`s.
            unsafe {
                let lo = _mm_loadu_si128(sp.add(base).cast::<__m128i>());
                let hi = _mm_loadu_si128(sp.add(base + 16).cast::<__m128i>());
                let ev = _mm256_cvtepu8_epi16(_mm_castps_si128(_mm_shuffle_ps::<0x88>(
                    _mm_castsi128_ps(lo),
                    _mm_castsi128_ps(hi),
                )));
                let od = _mm256_cvtepu8_epi16(_mm_castps_si128(_mm_shuffle_ps::<0xDD>(
                    _mm_castsi128_ps(lo),
                    _mm_castsi128_ps(hi),
                )));
                let sum = _mm256_slli_epi16::<6>(_mm256_add_epi16(ev, od));
                _mm256_storeu_si256(dp.add(dc * 4).cast::<__m256i>(), sum);
            }
            dc += 4;
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch4_scalar(
            &src_row[dc * 8..n_dst * 8],
            &mut dst_q7[dc * 4..n_dst * 4],
        );
    }
}

/// AVX2 general horizontal Q15 -> Q7 interpolation, 1-channel, 16 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_horiz_row_ch1_avx2(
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
    if n >= 16 {
        let wp = wx_q15.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        let mut p0_arr = [0u8; 16];
        let mut p1_arr = [0u8; 16];
        while k + 16 <= n {
            for j in 0..16 {
                p0_arr[j] = src_row[x0_lut[k + j] as usize];
                p1_arr[j] = src_row[x1_lut[k + j] as usize];
            }
            // SAFETY: `k + 16 <= n` guarantees 32 readable bytes at `wp.add(k)` and 32 writable bytes at `dp.add(k)`.
            unsafe {
                let a = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p0_arr.as_ptr().cast::<__m128i>(),
                )));
                let b = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p1_arr.as_ptr().cast::<__m128i>(),
                )));
                let wx = _mm256_loadu_si256(wp.add(k).cast::<__m256i>());
                let out = _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), wx));
                _mm256_storeu_si256(dp.add(k).cast::<__m256i>(), out);
            }
            k += 16;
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

/// AVX2 general horizontal Q15 -> Q7 interpolation, 3-channel, 4 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_horiz_row_ch3_avx2(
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
    if n >= 4 {
        let dp = dst_q7.as_mut_ptr();
        let mut p0_arr = [0u8; 16];
        let mut p1_arr = [0u8; 16];
        let mut w_arr = [0i16; 16];
        while k + 4 <= n {
            for j in 0..4 {
                let s0 = src_px[x0_lut[k + j] as usize];
                let s1 = src_px[x1_lut[k + j] as usize];
                let w = wx_q15[k + j];
                let off = j * 3;
                p0_arr[off..off + 3].copy_from_slice(&s0);
                p1_arr[off..off + 3].copy_from_slice(&s1);
                w_arr[off] = w;
                w_arr[off + 1] = w;
                w_arr[off + 2] = w;
            }
            // SAFETY: `k + 4 <= n` guarantees 12 writable `u16`s at `dp.add(k * 3)`.
            unsafe {
                let a = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p0_arr.as_ptr().cast::<__m128i>(),
                )));
                let b = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p1_arr.as_ptr().cast::<__m128i>(),
                )));
                let wx = _mm256_loadu_si256(w_arr.as_ptr().cast::<__m256i>());
                let out = _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), wx));
                let out_ptr = dp.add(k * 3);
                _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm256_castsi256_si128(out));
                _mm_storel_epi64(
                    out_ptr.add(8).cast::<__m128i>(),
                    _mm256_extracti128_si256::<1>(out),
                );
            }
            k += 4;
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

/// AVX2 general horizontal Q15 -> Q7 interpolation, 4-channel, 4 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn resize_bilinear_horiz_row_ch4_avx2(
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
    if n >= 4 {
        let dp = dst_q7.as_mut_ptr();
        let mut p0_arr = [0u8; 16];
        let mut p1_arr = [0u8; 16];
        let mut w_arr = [0i16; 16];
        while k + 4 <= n {
            for j in 0..4 {
                let s0 = src_px[x0_lut[k + j] as usize];
                let s1 = src_px[x1_lut[k + j] as usize];
                let w = wx_q15[k + j];
                let off = j * 4;
                p0_arr[off..off + 4].copy_from_slice(&s0);
                p1_arr[off..off + 4].copy_from_slice(&s1);
                w_arr[off..off + 4].fill(w);
            }
            // SAFETY: `k + 4 <= n` guarantees 16 writable `u16`s at `dp.add(k * 4)`.
            unsafe {
                let a = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p0_arr.as_ptr().cast::<__m128i>(),
                )));
                let b = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p1_arr.as_ptr().cast::<__m128i>(),
                )));
                let wx = _mm256_loadu_si256(w_arr.as_ptr().cast::<__m256i>());
                let out = _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), wx));
                _mm256_storeu_si256(dp.add(k * 4).cast::<__m256i>(), out);
            }
            k += 4;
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

/// AVX2 3-tap binomial `[1, 2, 1] / 4` row kernel, 16 bytes / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gaussian_3tap_row_avx2(s0: &[u8], s1: &[u8], s2: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(s0.len()).min(s1.len()).min(s2.len());
    let mut i = 0usize;

    if n >= 16 {
        let v2 = _mm256_set1_epi16(2);
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let dp = dst.as_mut_ptr();

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 16 valid bytes in all four slices.
            unsafe {
                let a = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(i).cast::<__m128i>()));
                let b = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(i).cast::<__m128i>()));
                let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(i).cast::<__m128i>()));
                let acc = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_add_epi16(a, c), _mm256_slli_epi16::<1>(b)),
                    v2,
                );
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<2>(acc));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
        }
    }

    if i < n {
        gaussian_3tap_row_scalar(&s0[i..n], &s1[i..n], &s2[i..n], &mut dst[i..n]);
    }
}

/// AVX2 5-tap binomial `[1, 4, 6, 4, 1] / 16` row kernel, 2× unrolled (32 bytes / iter) using
/// multiply-free shift-add `(a + e) + 4*(b + d + c) + 2*c + 8`.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gaussian_5tap_row_avx2(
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
        let v8 = _mm256_set1_epi16(8);
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let p3 = s3.as_ptr();
        let p4 = s4.as_ptr();
        let dp = dst.as_mut_ptr();

        // 2× unrolled loop: 32 bytes / iter.
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 readable bytes in `s0..s4` and 32 writable bytes
            // in `dst`. Max sum `16 * 255 + 8 = 4_088 << i16::MAX`.
            unsafe {
                let a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(i).cast::<__m128i>()));
                let b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(i).cast::<__m128i>()));
                let c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(i).cast::<__m128i>()));
                let d0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p3.add(i).cast::<__m128i>()));
                let e0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p4.add(i).cast::<__m128i>()));

                let a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(i + 16).cast::<__m128i>()));
                let b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(i + 16).cast::<__m128i>()));
                let c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(i + 16).cast::<__m128i>()));
                let d1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p3.add(i + 16).cast::<__m128i>()));
                let e1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p4.add(i + 16).cast::<__m128i>()));

                let acc0 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_add_epi16(a0, e0),
                        _mm256_slli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(b0, d0), c0)),
                    ),
                    _mm256_add_epi16(_mm256_slli_epi16::<1>(c0), v8),
                );
                let acc1 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_add_epi16(a1, e1),
                        _mm256_slli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(b1, d1), c1)),
                    ),
                    _mm256_add_epi16(_mm256_slli_epi16::<1>(c1), v8),
                );

                let out0 = pack_u16x16_to_u8x16(_mm256_srli_epi16::<4>(acc0));
                let out1 = pack_u16x16_to_u8x16(_mm256_srli_epi16::<4>(acc1));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out0);
                _mm_storeu_si128(dp.add(i + 16).cast::<__m128i>(), out1);
            }
            i += 32;
        }

        if i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 16 valid bytes in all six slices.
            unsafe {
                let a = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0.add(i).cast::<__m128i>()));
                let b = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1.add(i).cast::<__m128i>()));
                let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(p2.add(i).cast::<__m128i>()));
                let d = _mm256_cvtepu8_epi16(_mm_loadu_si128(p3.add(i).cast::<__m128i>()));
                let e = _mm256_cvtepu8_epi16(_mm_loadu_si128(p4.add(i).cast::<__m128i>()));

                let acc = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_add_epi16(a, e),
                        _mm256_slli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(b, d), c)),
                    ),
                    _mm256_add_epi16(_mm256_slli_epi16::<1>(c), v8),
                );
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<4>(acc));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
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

/// AVX2 vertical `u32` box-blur reciprocal division (`3 <= k <= 255`), 8 elements / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn box_blur_div_u32_row_avx2(col_sums_bytes: &[u8], dst: &mut [u8], k: u32) {
    let n = dst.len().min(col_sums_bytes.len() / 4);
    let mut i = 0usize;

    if n >= 8 {
        let v_half = _mm256_set1_epi32((k / 2) as i32);
        let v_recip = _mm256_set1_epi32(box_blur_u32_recip(k) as i32);
        let sp = col_sums_bytes.as_ptr();

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees 32 readable bytes via unaligned load.
            let sums = unsafe { _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>()) };
            let res = _mm256_srli_epi32::<24>(_mm256_mullo_epi32(
                _mm256_add_epi32(sums, v_half),
                v_recip,
            ));
            // SAFETY: AVX2 is enabled via `#[target_feature(enable = "avx2")]` on this function.
            let packed = unsafe { pack_u32x8_to_u8x8(res) };
            dst[i..i + 8].copy_from_slice(&packed);
            i += 8;
        }
    }

    if i < n {
        box_blur_div_u32_row_scalar(&col_sums_bytes[i * 4..n * 4], &mut dst[i..n], k);
    }
}

/// AVX2 vertical `u32` box-blur sliding-window update (`sum += in - out`), 8 elements / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn box_blur_slide_u32_row_avx2(
    col_sums_bytes: &mut [u8],
    out_row: &[u8],
    in_row: &[u8],
) {
    let n = (col_sums_bytes.len() / 4)
        .min(out_row.len())
        .min(in_row.len());
    let mut i = 0usize;

    if n >= 8 {
        let sp = col_sums_bytes.as_mut_ptr();
        let op = out_row.as_ptr();
        let ip = in_row.as_ptr();

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees 32 read/write bytes in `col_sums_bytes` and
            // 8 readable bytes in `out_row`/`in_row`.
            unsafe {
                let ptr = sp.add(i * 4).cast::<__m256i>();
                let sums = _mm256_loadu_si256(ptr);
                let out_v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(op.add(i).cast::<__m128i>()));
                let in_v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ip.add(i).cast::<__m128i>()));
                let updated = _mm256_sub_epi32(_mm256_add_epi32(sums, in_v), out_v);
                _mm256_storeu_si256(ptr, updated);
            }
            i += 8;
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

/// AVX2 3×3 Sobel interior row gradient magnitude `min(|Gx| + |Gy|, 255)`, 16 px / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sobel_3x3_interior_row_avx2(
    top: &[u8],
    mid: &[u8],
    bot: &[u8],
    dst: &mut [u8],
) {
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

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` and `n + 2 <= top/mid/bot.len()`, so offset `i + 2` has at
            // least 16 readable bytes in all three source rows and `dst[i..i+16]` is valid.
            unsafe {
                let tl = _mm256_cvtepu8_epi16(_mm_loadu_si128(tp.add(i).cast::<__m128i>()));
                let tc = _mm256_cvtepu8_epi16(_mm_loadu_si128(tp.add(i + 1).cast::<__m128i>()));
                let tr = _mm256_cvtepu8_epi16(_mm_loadu_si128(tp.add(i + 2).cast::<__m128i>()));
                let ml = _mm256_cvtepu8_epi16(_mm_loadu_si128(mp.add(i).cast::<__m128i>()));
                let mr = _mm256_cvtepu8_epi16(_mm_loadu_si128(mp.add(i + 2).cast::<__m128i>()));
                let bl = _mm256_cvtepu8_epi16(_mm_loadu_si128(bp.add(i).cast::<__m128i>()));
                let bc = _mm256_cvtepu8_epi16(_mm_loadu_si128(bp.add(i + 1).cast::<__m128i>()));
                let br = _mm256_cvtepu8_epi16(_mm_loadu_si128(bp.add(i + 2).cast::<__m128i>()));

                let gx = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_add_epi16(tr, br), _mm256_slli_epi16::<1>(mr)),
                    _mm256_add_epi16(_mm256_add_epi16(tl, bl), _mm256_slli_epi16::<1>(ml)),
                );
                let gy = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_add_epi16(bl, br), _mm256_slli_epi16::<1>(bc)),
                    _mm256_add_epi16(_mm256_add_epi16(tl, tr), _mm256_slli_epi16::<1>(tc)),
                );
                let mag = _mm256_add_epi16(_mm256_abs_epi16(gx), _mm256_abs_epi16(gy));
                let out = pack_u16x16_to_u8x16(mag);
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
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

/// AVX2 1-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`), 8 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_down_horiz_row_ch1_avx2(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len();
    let dst_cols = dst_u16.len().min(src_cols.div_ceil(2));
    if src_cols < 20 || dst_cols < 9 {
        pyr_down_horiz_row_ch1_scalar(src_row, dst_u16);
        return;
    }

    dst_u16[0] = 11 * u16::from(src_row[0]) + 4 * u16::from(src_row[1]) + u16::from(src_row[2]);
    let mut dc = 1usize;
    let ev_mask = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    while dc + 8 <= dst_cols && 2 * dc + 18 <= src_cols {
        let sc = dc * 2;
        // SAFETY: `dc >= 1` (`sc >= 2`), `2 * dc + 18 <= src_cols` guarantees 16 readable bytes
        // at `sc - 2 ..= sc + 2`, and `dc + 8 <= dst_cols` guarantees 16 writable bytes at `dp.add(dc)`.
        unsafe {
            let p0 = _mm_cvtepu8_epi16(_mm_shuffle_epi8(
                _mm_loadu_si128(sp.add(sc - 2).cast::<__m128i>()),
                ev_mask,
            ));
            let p1 = _mm_cvtepu8_epi16(_mm_shuffle_epi8(
                _mm_loadu_si128(sp.add(sc - 1).cast::<__m128i>()),
                ev_mask,
            ));
            let p2 = _mm_cvtepu8_epi16(_mm_shuffle_epi8(
                _mm_loadu_si128(sp.add(sc).cast::<__m128i>()),
                ev_mask,
            ));
            let p3 = _mm_cvtepu8_epi16(_mm_shuffle_epi8(
                _mm_loadu_si128(sp.add(sc + 1).cast::<__m128i>()),
                ev_mask,
            ));
            let p4 = _mm_cvtepu8_epi16(_mm_shuffle_epi8(
                _mm_loadu_si128(sp.add(sc + 2).cast::<__m128i>()),
                ev_mask,
            ));

            let sum = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(p0, p4),
                    _mm_slli_epi16::<2>(_mm_add_epi16(_mm_add_epi16(p1, p3), p2)),
                ),
                _mm_slli_epi16::<1>(p2),
            );
            _mm_storeu_si128(dp.add(dc).cast::<__m128i>(), sum);
        }
        dc += 8;
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<1>(src_row, dst_u16, dc);
    }
}

/// AVX2 3-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`), 4 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_down_horiz_row_ch3_avx2(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len() / 3;
    let dst_cols = (dst_u16.len() / 3).min(src_cols.div_ceil(2));
    if src_cols < 12 || dst_cols < 5 {
        pyr_down_horiz_row_ch3_scalar(src_row, dst_u16);
        return;
    }

    for k in 0..3 {
        dst_u16[k] =
            11 * u16::from(src_row[k]) + 4 * u16::from(src_row[3 + k]) + u16::from(src_row[6 + k]);
    }
    let mut dc = 1usize;

    let m0_v0 = _mm_setr_epi8(0, 1, 2, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m0_v1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 0, 1, 2, 6, 7, 8, -1, -1, -1, -1);

    let m1_v0 = _mm_setr_epi8(3, 4, 5, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_v1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 3, 4, 5, 9, 10, 11, -1, -1, -1, -1);

    let m2_v0 = _mm_setr_epi8(6, 7, 8, 12, 13, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m2_v1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 6, 7, 8, 12, 13, 14, -1, -1, -1, -1);

    let m3_v0 = _mm_setr_epi8(
        9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let m3_v1 = _mm_setr_epi8(-1, -1, -1, 3, 4, 5, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1);
    let m3_v2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, 7, 8, 9, -1, -1, -1, -1);

    let m4_v1 = _mm_setr_epi8(0, 1, 2, 6, 7, 8, 12, 13, 14, -1, -1, -1, -1, -1, -1, -1);
    let m4_v2 = _mm_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1, 10, 11, 12, -1, -1, -1, -1,
    );

    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    while dc + 4 <= dst_cols && 2 * dc + 10 <= src_cols {
        let base = (dc * 2 - 2) * 3;
        // SAFETY: `2 * dc + 10 <= src_cols` guarantees `base + 36 <= src_cols * 3` (covering
        // 16-byte loads at `base`, `base + 12`, `base + 20`), and `dc + 4 <= dst_cols` guarantees
        // 12 writable `u16` elements (24 bytes) at `dp.add(dc * 3)`.
        unsafe {
            let v0 = _mm_loadu_si128(sp.add(base).cast::<__m128i>());
            let v1 = _mm_loadu_si128(sp.add(base + 12).cast::<__m128i>());
            let v2 = _mm_loadu_si128(sp.add(base + 20).cast::<__m128i>());

            let p0 = _mm256_cvtepu8_epi16(_mm_or_si128(
                _mm_shuffle_epi8(v0, m0_v0),
                _mm_shuffle_epi8(v1, m0_v1),
            ));
            let p1 = _mm256_cvtepu8_epi16(_mm_or_si128(
                _mm_shuffle_epi8(v0, m1_v0),
                _mm_shuffle_epi8(v1, m1_v1),
            ));
            let p2 = _mm256_cvtepu8_epi16(_mm_or_si128(
                _mm_shuffle_epi8(v0, m2_v0),
                _mm_shuffle_epi8(v1, m2_v1),
            ));
            let p3 = _mm256_cvtepu8_epi16(_mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(v0, m3_v0), _mm_shuffle_epi8(v1, m3_v1)),
                _mm_shuffle_epi8(v2, m3_v2),
            ));
            let p4 = _mm256_cvtepu8_epi16(_mm_or_si128(
                _mm_shuffle_epi8(v1, m4_v1),
                _mm_shuffle_epi8(v2, m4_v2),
            ));

            let sum = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(p0, p4),
                    _mm256_slli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(p1, p3), p2)),
                ),
                _mm256_slli_epi16::<1>(p2),
            );
            let out_ptr = dp.add(dc * 3);
            _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm256_castsi256_si128(sum));
            _mm_storel_epi64(
                out_ptr.add(8).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(sum),
            );
        }
        dc += 4;
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<3>(src_row, dst_u16, dc);
    }
}

/// AVX2 4-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`), 4 dst px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_down_horiz_row_ch4_avx2(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len() / 4;
    let dst_cols = (dst_u16.len() / 4).min(src_cols.div_ceil(2));
    if src_cols < 12 || dst_cols < 5 {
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

    while dc + 4 <= dst_cols && 2 * dc + 10 <= src_cols {
        let sc = dc * 2;
        // SAFETY: `2 * dc + 10 <= src_cols` guarantees 32 readable bytes (8 RGBA pixels) at
        // `(sc - 2) * 4 ..= (sc + 2) * 4`, and `dc + 4 <= dst_cols` guarantees 16 writable `u16`s.
        unsafe {
            let load_even4 = |px_off: usize| -> __m256i {
                let lo = _mm_loadu_si128(sp.add(px_off * 4).cast::<__m128i>());
                let hi = _mm_loadu_si128(sp.add((px_off + 4) * 4).cast::<__m128i>());
                let evens = _mm_castps_si128(_mm_shuffle_ps::<0x88>(
                    _mm_castsi128_ps(lo),
                    _mm_castsi128_ps(hi),
                ));
                _mm256_cvtepu8_epi16(evens)
            };
            let p0 = load_even4(sc - 2);
            let p1 = load_even4(sc - 1);
            let p2 = load_even4(sc);
            let p3 = load_even4(sc + 1);
            let p4 = load_even4(sc + 2);

            let sum = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(p0, p4),
                    _mm256_slli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(p1, p3), p2)),
                ),
                _mm256_slli_epi16::<1>(p2),
            );
            _mm256_storeu_si256(dp.add(dc * 4).cast::<__m256i>(), sum);
        }
        dc += 4;
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<4>(src_row, dst_u16, dc);
    }
}

/// AVX2 vertical 5-tap `[1, 4, 6, 4, 1]` `u16 -> u8` reduction (`(sum + 128) >> 8`), 16 elems/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_down_vert_u16_row_avx2(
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
        let bias = _mm256_set1_epi16(128);
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let p3 = s3.as_ptr();
        let p4 = s4.as_ptr();
        let dp = dst.as_mut_ptr();

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 32 readable bytes in each input slice and 16
            // writable bytes in `dst`. Max `sum + 128 = 65_408 <= u16::MAX`; logical right shift
            // by 8 produces `[0..=255]` before saturating pack.
            unsafe {
                let a = _mm256_loadu_si256(p0.add(i).cast::<__m256i>());
                let b = _mm256_loadu_si256(p1.add(i).cast::<__m256i>());
                let c = _mm256_loadu_si256(p2.add(i).cast::<__m256i>());
                let e = _mm256_loadu_si256(p3.add(i).cast::<__m256i>());
                let f = _mm256_loadu_si256(p4.add(i).cast::<__m256i>());

                let sum = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_add_epi16(a, f),
                        _mm256_slli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(b, e), c)),
                    ),
                    _mm256_add_epi16(_mm256_slli_epi16::<1>(c), bias),
                );
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<8>(sum));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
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

/// AVX2 1-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`), 8 src px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_up_horiz_row_ch1_avx2(src_row: &[u8], dst_u16: &mut [u16]) {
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

    while c + 8 <= last_c {
        // SAFETY: `c >= 1` and `c + 8 <= last_c` guarantee 8 readable bytes at `c-1, c, c+1`
        // and 16 writable `u16`s at `c * 2`.
        unsafe {
            let p = _mm_cvtepu8_epi16(_mm_loadl_epi64(sp.add(c - 1).cast::<__m128i>()));
            let cur = _mm_cvtepu8_epi16(_mm_loadl_epi64(sp.add(c).cast::<__m128i>()));
            let n = _mm_cvtepu8_epi16(_mm_loadl_epi64(sp.add(c + 1).cast::<__m128i>()));

            let even = _mm_add_epi16(
                _mm_add_epi16(p, n),
                _mm_add_epi16(_mm_slli_epi16::<2>(cur), _mm_slli_epi16::<1>(cur)),
            );
            let odd = _mm_slli_epi16::<2>(_mm_add_epi16(cur, n));
            _mm_storeu_si128(
                dp.add(c * 2).cast::<__m128i>(),
                _mm_unpacklo_epi16(even, odd),
            );
            _mm_storeu_si128(
                dp.add(c * 2 + 8).cast::<__m128i>(),
                _mm_unpackhi_epi16(even, odd),
            );
        }
        c += 8;
    }

    pyr_up_horiz_tail_scalar::<1>(src_row, dst_u16, c);
}

/// AVX2 3-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`), 4 src px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_up_horiz_row_ch3_avx2(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = (src_row.len() / 3).min(dst_u16.len() / 6);
    if src_cols < 8 {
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
    let mut even_buf = [0u16; 16];
    let mut odd_buf = [0u16; 16];

    while c + 4 <= last_c && (c + 1) * 3 + 16 <= src_row.len() {
        // SAFETY: `(c + 1) * 3 + 16 <= src_row.len()` guarantees 16 readable bytes at `(c-1)*3`,
        // `c*3`, `(c+1)*3`, and `even_buf`/`odd_buf` each hold 16 `u16` elements (32 bytes).
        unsafe {
            let p = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add((c - 1) * 3).cast::<__m128i>()));
            let cur = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add(c * 3).cast::<__m128i>()));
            let n = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add((c + 1) * 3).cast::<__m128i>()));

            let even = _mm256_add_epi16(
                _mm256_add_epi16(p, n),
                _mm256_add_epi16(_mm256_slli_epi16::<2>(cur), _mm256_slli_epi16::<1>(cur)),
            );
            let odd = _mm256_slli_epi16::<2>(_mm256_add_epi16(cur, n));
            _mm256_storeu_si256(even_buf.as_mut_ptr().cast::<__m256i>(), even);
            _mm256_storeu_si256(odd_buf.as_mut_ptr().cast::<__m256i>(), odd);
        }
        let base_out = c * 6;
        for px_i in 0..4 {
            let src_off = px_i * 3;
            let dst_off = base_out + px_i * 6;
            dst_u16[dst_off..dst_off + 3].copy_from_slice(&even_buf[src_off..src_off + 3]);
            dst_u16[dst_off + 3..dst_off + 6].copy_from_slice(&odd_buf[src_off..src_off + 3]);
        }
        c += 4;
    }

    pyr_up_horiz_tail_scalar::<3>(src_row, dst_u16, c);
}

/// AVX2 4-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`), 4 src px/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_up_horiz_row_ch4_avx2(src_row: &[u8], dst_u16: &mut [u16]) {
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

    while c + 4 <= last_c {
        // SAFETY: `c >= 1` and `c + 4 <= last_c` guarantee 16 readable bytes at `(c-1)*4`, `c*4`,
        // `(c+1)*4`, and 32 writable `u16`s at `c * 8`.
        unsafe {
            let p = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add((c - 1) * 4).cast::<__m128i>()));
            let cur = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add(c * 4).cast::<__m128i>()));
            let n = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add((c + 1) * 4).cast::<__m128i>()));

            let even = _mm256_add_epi16(
                _mm256_add_epi16(p, n),
                _mm256_add_epi16(_mm256_slli_epi16::<2>(cur), _mm256_slli_epi16::<1>(cur)),
            );
            let odd = _mm256_slli_epi16::<2>(_mm256_add_epi16(cur, n));

            let lo = _mm256_unpacklo_epi64(even, odd); // [e0, o0 | e2, o2]
            let hi = _mm256_unpackhi_epi64(even, odd); // [e1, o1 | e3, o3]
            let out_base = dp.add(c * 8);
            _mm_storeu_si128(out_base.cast::<__m128i>(), _mm256_castsi256_si128(lo));
            _mm_storeu_si128(
                out_base.add(8).cast::<__m128i>(),
                _mm256_castsi256_si128(hi),
            );
            _mm_storeu_si128(
                out_base.add(16).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(lo),
            );
            _mm_storeu_si128(
                out_base.add(24).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(hi),
            );
        }
        c += 4;
    }

    pyr_up_horiz_tail_scalar::<4>(src_row, dst_u16, c);
}

/// AVX2 vertical even-row polyphase `[1, 6, 1]` `u16 -> u8` (`(sum + 32) >> 6`), 16 elems/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_up_vert_even_u16_row_avx2(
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
        let bias = _mm256_set1_epi16(32);
        let p0 = s_prev.as_ptr();
        let p1 = s_cur.as_ptr();
        let p2 = s_next.as_ptr();
        let dp = dst.as_mut_ptr();

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 32 readable bytes in each input slice and 16
            // writable bytes in `dst`. Max `sum + 32 = 16_352 << u16::MAX`.
            unsafe {
                let a = _mm256_loadu_si256(p0.add(i).cast::<__m256i>());
                let b = _mm256_loadu_si256(p1.add(i).cast::<__m256i>());
                let c = _mm256_loadu_si256(p2.add(i).cast::<__m256i>());
                let sum = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_add_epi16(a, c), bias),
                    _mm256_add_epi16(_mm256_slli_epi16::<2>(b), _mm256_slli_epi16::<1>(b)),
                );
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<6>(sum));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
        }
    }

    if i < n {
        pyr_up_vert_even_u16_row_scalar(&s_prev[i..n], &s_cur[i..n], &s_next[i..n], &mut dst[i..n]);
    }
}

/// AVX2 vertical odd-row polyphase `[4, 4]` `u16 -> u8` (`(b + c + 8) >> 4`), 16 elems/iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pyr_up_vert_odd_u16_row_avx2(s_cur: &[u16], s_next: &[u16], dst: &mut [u8]) {
    let n = dst.len().min(s_cur.len()).min(s_next.len());
    let mut i = 0usize;

    if n >= 16 {
        let bias = _mm256_set1_epi16(8);
        let p1 = s_cur.as_ptr();
        let p2 = s_next.as_ptr();
        let dp = dst.as_mut_ptr();

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 32 readable bytes in each input slice and 16
            // writable bytes in `dst`. Max `b + c + 8 = 4_088 << u16::MAX`.
            unsafe {
                let b = _mm256_loadu_si256(p1.add(i).cast::<__m256i>());
                let c = _mm256_loadu_si256(p2.add(i).cast::<__m256i>());
                let sum = _mm256_add_epi16(_mm256_add_epi16(b, c), bias);
                let out = pack_u16x16_to_u8x16(_mm256_srli_epi16::<4>(sum));
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), out);
            }
            i += 16;
        }
    }

    if i < n {
        pyr_up_vert_odd_u16_row_scalar(&s_cur[i..n], &s_next[i..n], &mut dst[i..n]);
    }
}

/// AVX2 Q16 fixed-point affine interior bilinear kernel (1-channel, 16 pixels / iter).
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn warp_affine_bilinear_interior_ch1_avx2(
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

    if count >= 16 {
        let sp = src_data.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut p00_buf = [0u8; 16];
        let mut p01_buf = [0u8; 16];
        let mut p10_buf = [0u8; 16];
        let mut p11_buf = [0u8; 16];
        let mut wx_buf = [0i16; 16];
        let mut wy_buf = [0i16; 16];
        let round64 = _mm256_set1_epi16(64);

        while k + 16 <= count {
            // SAFETY: `warp_affine_interior_bounds_valid::<1>` guarantees every gathered pixel
            // tap `[r0..r0+2]` and `[r1..r1+2]` is strictly in-bounds of `src_data`, and
            // `k + 16 <= count` guarantees 16 writable bytes at `dp.add(k)`.
            unsafe {
                for j in 0..16 {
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

                let p00 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p00_buf.as_ptr().cast::<__m128i>(),
                )));
                let p01 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p01_buf.as_ptr().cast::<__m128i>(),
                )));
                let p10 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p10_buf.as_ptr().cast::<__m128i>(),
                )));
                let p11 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p11_buf.as_ptr().cast::<__m128i>(),
                )));
                let wx = _mm256_loadu_si256(wx_buf.as_ptr().cast::<__m256i>());
                let wy = _mm256_loadu_si256(wy_buf.as_ptr().cast::<__m256i>());

                let top =
                    _mm256_add_epi16(p00, _mm256_mulhrs_epi16(_mm256_sub_epi16(p01, p00), wx));
                let bot =
                    _mm256_add_epi16(p10, _mm256_mulhrs_epi16(_mm256_sub_epi16(p11, p10), wx));
                let val =
                    _mm256_add_epi16(top, _mm256_mulhrs_epi16(_mm256_sub_epi16(bot, top), wy));
                let out =
                    pack_u16x16_to_u8x16(_mm256_srli_epi16::<7>(_mm256_add_epi16(val, round64)));
                _mm_storeu_si128(dp.add(k).cast::<__m128i>(), out);
            }
            k += 16;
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

/// AVX2 Q16 fixed-point affine interior bilinear kernel (3-channel BGR, 4 pixels / iter).
///
/// Packs 4 BGR pixels into 16 `i16` lanes (`4 px × 4 padded lanes`) inside a single `__m256i`
/// register, evaluates Q15 -> Q7 bilinear interpolation via three `_mm256_mulhrs_epi16` ops,
/// compacts 12 output bytes via `_mm_shuffle_epi8`, and writes strictly 12 bytes (`u64` + `u32`).
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn warp_affine_bilinear_interior_ch3_avx2(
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
        let sp = src_data.as_ptr();
        let dp = dst.as_mut_ptr();
        let round64 = _mm256_set1_epi16(64);
        let pack_rgb = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);

        while k + 4 <= count {
            // SAFETY: `warp_affine_interior_bounds_valid::<3>` guarantees 6 readable bytes at
            // `r0` and `r1` (`u32` at `+0` + `u16` at `+4` perform zero over-read), and
            // `k + 4 <= count` guarantees 12 writable bytes (`u64` + `u32`) at `dp.add(k * 3)`.
            unsafe {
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

                let p00 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p00_u32.as_ptr().cast::<__m128i>(),
                )));
                let p01 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p01_u32.as_ptr().cast::<__m128i>(),
                )));
                let p10 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p10_u32.as_ptr().cast::<__m128i>(),
                )));
                let p11 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p11_u32.as_ptr().cast::<__m128i>(),
                )));

                let wx = _mm256_setr_epi16(
                    wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[1], wx_arr[1], wx_arr[1],
                    wx_arr[1], wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[3], wx_arr[3],
                    wx_arr[3], wx_arr[3],
                );
                let wy = _mm256_setr_epi16(
                    wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[1], wy_arr[1], wy_arr[1],
                    wy_arr[1], wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[3], wy_arr[3],
                    wy_arr[3], wy_arr[3],
                );

                let top =
                    _mm256_add_epi16(p00, _mm256_mulhrs_epi16(_mm256_sub_epi16(p01, p00), wx));
                let bot =
                    _mm256_add_epi16(p10, _mm256_mulhrs_epi16(_mm256_sub_epi16(p11, p10), wx));
                let val =
                    _mm256_add_epi16(top, _mm256_mulhrs_epi16(_mm256_sub_epi16(bot, top), wy));
                let rgba_4px =
                    pack_u16x16_to_u8x16(_mm256_srli_epi16::<7>(_mm256_add_epi16(val, round64)));
                let packed = _mm_shuffle_epi8(rgba_4px, pack_rgb);

                let out_ptr = dp.add(k * 3);
                out_ptr
                    .cast::<u64>()
                    .write_unaligned(_mm_cvtsi128_si64(packed) as u64);
                out_ptr
                    .add(8)
                    .cast::<u32>()
                    .write_unaligned(_mm_extract_epi32::<2>(packed) as u32);
            }
            k += 4;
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

/// AVX2 Q16 fixed-point affine interior bilinear kernel (4-channel BGRA, 4 pixels / iter).
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn warp_affine_bilinear_interior_ch4_avx2(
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
        let round64 = _mm256_set1_epi16(64);

        while k + 4 <= count {
            // SAFETY: `warp_affine_interior_bounds_valid::<4>` guarantees 8 readable bytes at
            // `r0` and `r1`, and `k + 4 <= count` guarantees 16 writable bytes at `dp.add(k * 4)`.
            unsafe {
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

                let p00 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p00_u32.as_ptr().cast::<__m128i>(),
                )));
                let p01 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p01_u32.as_ptr().cast::<__m128i>(),
                )));
                let p10 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p10_u32.as_ptr().cast::<__m128i>(),
                )));
                let p11 = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(_mm_loadu_si128(
                    p11_u32.as_ptr().cast::<__m128i>(),
                )));

                let wx = _mm256_setr_epi16(
                    wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[1], wx_arr[1], wx_arr[1],
                    wx_arr[1], wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[3], wx_arr[3],
                    wx_arr[3], wx_arr[3],
                );
                let wy = _mm256_setr_epi16(
                    wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[1], wy_arr[1], wy_arr[1],
                    wy_arr[1], wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[3], wy_arr[3],
                    wy_arr[3], wy_arr[3],
                );

                let top =
                    _mm256_add_epi16(p00, _mm256_mulhrs_epi16(_mm256_sub_epi16(p01, p00), wx));
                let bot =
                    _mm256_add_epi16(p10, _mm256_mulhrs_epi16(_mm256_sub_epi16(p11, p10), wx));
                let val =
                    _mm256_add_epi16(top, _mm256_mulhrs_epi16(_mm256_sub_epi16(bot, top), wy));
                let out =
                    pack_u16x16_to_u8x16(_mm256_srli_epi16::<7>(_mm256_add_epi16(val, round64)));
                _mm_storeu_si128(dp.add(k * 4).cast::<__m128i>(), out);
            }
            k += 4;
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

/// AVX2 3-way unsigned byte minimum `dst[i] = min(a[i], b[i], c[i])`, 32 bytes / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn morph_min3_u8_row_avx2(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut i = 0usize;
    if n >= 32 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pc = c.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 readable bytes in `a, b, c` and 32 writable bytes in `dst`.
            unsafe {
                let va = _mm256_loadu_si256(pa.add(i).cast::<__m256i>());
                let vb = _mm256_loadu_si256(pb.add(i).cast::<__m256i>());
                let vc = _mm256_loadu_si256(pc.add(i).cast::<__m256i>());
                let m = _mm256_min_epu8(_mm256_min_epu8(va, vb), vc);
                _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), m);
            }
            i += 32;
        }
    }
    if i < n {
        morph_min3_u8_row_scalar(&a[i..n], &b[i..n], &c[i..n], &mut dst[i..n]);
    }
}

/// AVX2 3-way unsigned byte maximum `dst[i] = max(a[i], b[i], c[i])`, 32 bytes / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn morph_max3_u8_row_avx2(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut i = 0usize;
    if n >= 32 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pc = c.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 readable bytes in `a, b, c` and 32 writable bytes in `dst`.
            unsafe {
                let va = _mm256_loadu_si256(pa.add(i).cast::<__m256i>());
                let vb = _mm256_loadu_si256(pb.add(i).cast::<__m256i>());
                let vc = _mm256_loadu_si256(pc.add(i).cast::<__m256i>());
                let m = _mm256_max_epu8(_mm256_max_epu8(va, vb), vc);
                _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), m);
            }
            i += 32;
        }
    }
    if i < n {
        morph_max3_u8_row_scalar(&a[i..n], &b[i..n], &c[i..n], &mut dst[i..n]);
    }
}

/// AVX2 in-place unsigned byte minimum accumulate `dst[i] = dst[i].min(src[i])`, 32 bytes / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn morph_min_acc_u8_row_avx2(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    if n >= 32 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 readable/writable bytes in `dst` and `src`.
            unsafe {
                let vd = _mm256_loadu_si256(dp.add(i).cast::<__m256i>());
                let vs = _mm256_loadu_si256(sp.add(i).cast::<__m256i>());
                _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), _mm256_min_epu8(vd, vs));
            }
            i += 32;
        }
    }
    if i < n {
        morph_min_acc_u8_row_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// AVX2 in-place unsigned byte maximum accumulate `dst[i] = dst[i].max(src[i])`, 32 bytes / iter.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn morph_max_acc_u8_row_avx2(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    if n >= 32 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees 32 readable/writable bytes in `dst` and `src`.
            unsafe {
                let vd = _mm256_loadu_si256(dp.add(i).cast::<__m256i>());
                let vs = _mm256_loadu_si256(sp.add(i).cast::<__m256i>());
                _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), _mm256_max_epu8(vd, vs));
            }
            i += 32;
        }
    }
    if i < n {
        morph_max_acc_u8_row_scalar(&mut dst[i..n], &src[i..n]);
    }
}
