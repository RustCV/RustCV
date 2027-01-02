//! WebAssembly SIMD128 (`target_feature = "simd128"`) hot-path `imgproc` kernels
//! (`cvt_color`, `resize`, `gaussian_blur`, `box_blur`, `sobel`).
//!
//! ## Fixed-Point Design & Browser Bundle Constraints
//!
//! Enabled statically when compiling `wasm32-unknown-unknown` with
//! `-C target-feature=+simd128`. Every kernel mirrors the scalar reference **bit-for-bit
//! (`0 LSB`)** while keeping generated WebAssembly bytecode compact (`< 60 KiB` for the live
//! 7-mode demo on `rustcv.org`):
//! - `BGR <-> RGB` / `BGRA <-> BGR`: 128-bit `i8x16_shuffle` + `u8x16_swizzle` 3-register
//!   networks process 16 pixels per iteration with unaligned `v128_load` / `v128_store`.
//! - `BGR -> Gray`, `gaussian_blur`, `sobel`: widen to `u16x8` / `i16x8` lanes (`u16x8_extend_*`)
//!   with identical rounding bias and saturating narrow (`u8x16_narrow_i16x8`).
//! - `resize` vertical blend & `box_blur` reciprocal: use 32-bit `i32x4_mul` + logical
//!   `u32x4_shr(..., 24)` across 4 `u32` lanes per vector (both peak products stay
//!   `<= 4,286,610,688 <= u32::MAX`), matching NEON, AVX2, and scalar outputs identically.

use core::arch::wasm32::*;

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

/// WASM SIMD128 `BGR <-> RGB` row swap processing 16 pixels (48 B = 3 × 16 B) per iteration.
pub(crate) fn swap_rb_row_wasm(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let m1_a = u8x16(
            255, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        // Slot 1 of `out1` comes from `a[15]`, so zero slot 1 in `out1_bc` via mask.
        let mask_slot1 = u8x16(
            255, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        // SAFETY: `wasm32` + `simd128` is gated by module `#[cfg]`.
        // `px + 16 <= n_px` guarantees 48 valid bytes in `src_row` and `dst_row`.
        unsafe {
            while px + 16 <= n_px {
                let off = px * 3;
                let a = v128_load(sp.add(off).cast::<v128>());
                let b = v128_load(sp.add(off + 16).cast::<v128>());
                let c = v128_load(sp.add(off + 32).cast::<v128>());

                let out0 =
                    i8x16_shuffle::<2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, 17>(a, b);
                let out1_bc =
                    i8x16_shuffle::<0, 16, 4, 3, 2, 7, 6, 5, 10, 9, 8, 13, 12, 11, 16, 15>(b, c);
                let out1 = v128_or(u8x16_swizzle(a, m1_a), v128_and(out1_bc, mask_slot1));
                let out2 = i8x16_shuffle::<
                    14,
                    19,
                    18,
                    17,
                    22,
                    21,
                    20,
                    25,
                    24,
                    23,
                    28,
                    27,
                    26,
                    31,
                    30,
                    29,
                >(b, c);

                v128_store(dp.add(off).cast::<v128>(), out0);
                v128_store(dp.add(off + 16).cast::<v128>(), out1);
                v128_store(dp.add(off + 32).cast::<v128>(), out2);
                px += 16;
            }
        }
    }

    if px < n_px {
        swap_rb_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// WASM SIMD128 `BGR -> Gray` row conversion (`(29*B + 150*G + 77*R + 128) >> 8`), 16 px / iter.
pub(crate) fn bgr_to_gray_row_wasm(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len());
    let mut px = 0usize;

    if n_px >= 16 {
        let mb_a = u8x16(
            0, 3, 6, 9, 12, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let mb_b = u8x16(
            255, 255, 255, 255, 255, 255, 2, 5, 8, 11, 14, 255, 255, 255, 255, 255,
        );
        let mb_c = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1, 4, 7, 10, 13,
        );

        let mg_a = u8x16(
            1, 4, 7, 10, 13, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let mg_b = u8x16(
            255, 255, 255, 255, 255, 0, 3, 6, 9, 12, 15, 255, 255, 255, 255, 255,
        );
        let mg_c = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 2, 5, 8, 11, 14,
        );

        let mr_a = u8x16(
            2, 5, 8, 11, 14, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let mr_b = u8x16(
            255, 255, 255, 255, 255, 1, 4, 7, 10, 13, 255, 255, 255, 255, 255, 255,
        );
        let mr_c = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 3, 6, 9, 12, 15,
        );

        let wb = u16x8_splat(29);
        let wg = u16x8_splat(150);
        let wr = u16x8_splat(77);
        let bias = u16x8_splat(128);

        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        // SAFETY: `px + 16 <= n_px` guarantees 48 readable bytes and 16 writable bytes.
        unsafe {
            while px + 16 <= n_px {
                let off = px * 3;
                let a = v128_load(sp.add(off).cast::<v128>());
                let b = v128_load(sp.add(off + 16).cast::<v128>());
                let c = v128_load(sp.add(off + 32).cast::<v128>());

                let b8 = v128_or(
                    v128_or(u8x16_swizzle(a, mb_a), u8x16_swizzle(b, mb_b)),
                    u8x16_swizzle(c, mb_c),
                );
                let g8 = v128_or(
                    v128_or(u8x16_swizzle(a, mg_a), u8x16_swizzle(b, mg_b)),
                    u8x16_swizzle(c, mg_c),
                );
                let r8 = v128_or(
                    v128_or(u8x16_swizzle(a, mr_a), u8x16_swizzle(b, mr_b)),
                    u8x16_swizzle(c, mr_c),
                );

                let lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(u16x8_extend_low_u8x16(b8), wb),
                            i16x8_mul(u16x8_extend_low_u8x16(g8), wg),
                        ),
                        i16x8_add(i16x8_mul(u16x8_extend_low_u8x16(r8), wr), bias),
                    ),
                    8,
                );
                let hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(u16x8_extend_high_u8x16(b8), wb),
                            i16x8_mul(u16x8_extend_high_u8x16(g8), wg),
                        ),
                        i16x8_add(i16x8_mul(u16x8_extend_high_u8x16(r8), wr), bias),
                    ),
                    8,
                );
                v128_store(dp.add(px).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
                px += 16;
            }
        }
    }

    if px < n_px {
        bgr_to_gray_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px..n_px]);
    }
}

/// WASM SIMD128 division-free `BGR -> HSV` row conversion (16 px / 48 B per iter) using
/// `u8x16_swizzle`, `v128_bitselect`, and Q17 `.rodata` reciprocal LUTs (`0 LSB` bit-exact).
pub(crate) fn bgr_to_hsv_row_wasm(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let mb_a = u8x16(
            0, 3, 6, 9, 12, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let mb_b = u8x16(
            255, 255, 255, 255, 255, 255, 2, 5, 8, 11, 14, 255, 255, 255, 255, 255,
        );
        let mb_c = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1, 4, 7, 10, 13,
        );

        let mg_a = u8x16(
            1, 4, 7, 10, 13, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let mg_b = u8x16(
            255, 255, 255, 255, 255, 0, 3, 6, 9, 12, 15, 255, 255, 255, 255, 255,
        );
        let mg_c = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 2, 5, 8, 11, 14,
        );

        let mr_a = u8x16(
            2, 5, 8, 11, 14, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let mr_b = u8x16(
            255, 255, 255, 255, 255, 1, 4, 7, 10, 13, 255, 255, 255, 255, 255, 255,
        );
        let mr_c = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 3, 6, 9, 12, 15,
        );

        let i0_h = u8x16(
            0, 255, 255, 1, 255, 255, 2, 255, 255, 3, 255, 255, 4, 255, 255, 5,
        );
        let i0_s = u8x16(
            255, 0, 255, 255, 1, 255, 255, 2, 255, 255, 3, 255, 255, 4, 255, 255,
        );
        let i0_v = u8x16(
            255, 255, 0, 255, 255, 1, 255, 255, 2, 255, 255, 3, 255, 255, 4, 255,
        );

        let i1_h = u8x16(
            255, 255, 6, 255, 255, 7, 255, 255, 8, 255, 255, 9, 255, 255, 10, 255,
        );
        let i1_s = u8x16(
            5, 255, 255, 6, 255, 255, 7, 255, 255, 8, 255, 255, 9, 255, 255, 10,
        );
        let i1_v = u8x16(
            255, 5, 255, 255, 6, 255, 255, 7, 255, 255, 8, 255, 255, 9, 255, 255,
        );

        let i2_h = u8x16(
            255, 11, 255, 255, 12, 255, 255, 13, 255, 255, 14, 255, 255, 15, 255, 255,
        );
        let i2_s = u8x16(
            255, 255, 11, 255, 255, 12, 255, 255, 13, 255, 255, 14, 255, 255, 15, 255,
        );
        let i2_v = u8x16(
            10, 255, 255, 11, 255, 255, 12, 255, 255, 13, 255, 255, 14, 255, 255, 15,
        );

        let v0 = u8x16_splat(0);
        let v60 = u8x16_splat(60);
        let v120 = u8x16_splat(120);
        let v180 = i16x8_splat(180);
        let v_half = i32x4_splat(HSV_HALF_I32);

        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();
        let mut max_arr = [0u8; 16];
        let mut delta_arr = [0u8; 16];
        let mut sdiv_arr = [0u32; 16];
        let mut hdiv_arr = [0i32; 16];

        // SAFETY: `wasm32` + `simd128` is gated by module `#[cfg]`.
        // `px + 16 <= n_px` guarantees 48 readable bytes in `src_row` and 48 writable bytes in
        // `dst_row`. Stack arrays have exact length 16 for 128-bit `v128_store`/`v128_load`, and
        // every LUT index is a `u8` in `0..=255`.
        unsafe {
            while px + 16 <= n_px {
                let off = px * 3;
                let a = v128_load(sp.add(off).cast::<v128>());
                let b = v128_load(sp.add(off + 16).cast::<v128>());
                let c = v128_load(sp.add(off + 32).cast::<v128>());

                let b8 = v128_or(
                    v128_or(u8x16_swizzle(a, mb_a), u8x16_swizzle(b, mb_b)),
                    u8x16_swizzle(c, mb_c),
                );
                let g8 = v128_or(
                    v128_or(u8x16_swizzle(a, mg_a), u8x16_swizzle(b, mg_b)),
                    u8x16_swizzle(c, mg_c),
                );
                let r8 = v128_or(
                    v128_or(u8x16_swizzle(a, mr_a), u8x16_swizzle(b, mr_b)),
                    u8x16_swizzle(c, mr_c),
                );

                let vmax = u8x16_max(u8x16_max(b8, g8), r8);
                let vmin = u8x16_min(u8x16_min(b8, g8), r8);
                let vdelta = i8x16_sub(vmax, vmin);

                let mask_r = i8x16_eq(vmax, r8);
                let mask_g = i8x16_eq(vmax, g8);
                let base8 = v128_bitselect(v0, v128_bitselect(v60, v120, mask_g), mask_r);
                let diff_a = v128_bitselect(g8, v128_bitselect(b8, r8, mask_g), mask_r);
                let diff_c = v128_bitselect(b8, v128_bitselect(r8, g8, mask_g), mask_r);

                let diff_lo16 = i16x8_sub(
                    u16x8_extend_low_u8x16(diff_a),
                    u16x8_extend_low_u8x16(diff_c),
                );
                let diff_hi16 = i16x8_sub(
                    u16x8_extend_high_u8x16(diff_a),
                    u16x8_extend_high_u8x16(diff_c),
                );

                v128_store(max_arr.as_mut_ptr().cast::<v128>(), vmax);
                v128_store(delta_arr.as_mut_ptr().cast::<v128>(), vdelta);
                for i in 0..16 {
                    sdiv_arr[i] = HSV_SDIV_LUT[usize::from(max_arr[i])];
                    hdiv_arr[i] = HSV_HDIV_LUT[usize::from(delta_arr[i])];
                }

                // Saturation S = (delta * SDIV[max] + 2^16) >> 17.
                let d_lo16 = u16x8_extend_low_u8x16(vdelta);
                let d_hi16 = u16x8_extend_high_u8x16(vdelta);
                let s0 = u32x4_shr(
                    i32x4_add(
                        i32x4_mul(
                            u32x4_extend_low_u16x8(d_lo16),
                            v128_load(sdiv_arr.as_ptr().cast::<v128>()),
                        ),
                        v_half,
                    ),
                    17,
                );
                let s1 = u32x4_shr(
                    i32x4_add(
                        i32x4_mul(
                            u32x4_extend_high_u16x8(d_lo16),
                            v128_load(sdiv_arr.as_ptr().add(4).cast::<v128>()),
                        ),
                        v_half,
                    ),
                    17,
                );
                let s2 = u32x4_shr(
                    i32x4_add(
                        i32x4_mul(
                            u32x4_extend_low_u16x8(d_hi16),
                            v128_load(sdiv_arr.as_ptr().add(8).cast::<v128>()),
                        ),
                        v_half,
                    ),
                    17,
                );
                let s3 = u32x4_shr(
                    i32x4_add(
                        i32x4_mul(
                            u32x4_extend_high_u16x8(d_hi16),
                            v128_load(sdiv_arr.as_ptr().add(12).cast::<v128>()),
                        ),
                        v_half,
                    ),
                    17,
                );
                let s8 = u8x16_narrow_i16x8(i16x8_narrow_i32x4(s0, s1), i16x8_narrow_i32x4(s2, s3));

                // Hue q = (diff * HDIV[delta] + 2^16 + (diff >> 31)) >> 17.
                let df0 = i32x4_extend_low_i16x8(diff_lo16);
                let df1 = i32x4_extend_high_i16x8(diff_lo16);
                let df2 = i32x4_extend_low_i16x8(diff_hi16);
                let df3 = i32x4_extend_high_i16x8(diff_hi16);

                let q0 = i32x4_shr(
                    i32x4_add(
                        i32x4_add(
                            i32x4_mul(df0, v128_load(hdiv_arr.as_ptr().cast::<v128>())),
                            v_half,
                        ),
                        i32x4_shr(df0, 31),
                    ),
                    17,
                );
                let q1 = i32x4_shr(
                    i32x4_add(
                        i32x4_add(
                            i32x4_mul(df1, v128_load(hdiv_arr.as_ptr().add(4).cast::<v128>())),
                            v_half,
                        ),
                        i32x4_shr(df1, 31),
                    ),
                    17,
                );
                let q2 = i32x4_shr(
                    i32x4_add(
                        i32x4_add(
                            i32x4_mul(df2, v128_load(hdiv_arr.as_ptr().add(8).cast::<v128>())),
                            v_half,
                        ),
                        i32x4_shr(df2, 31),
                    ),
                    17,
                );
                let q3 = i32x4_shr(
                    i32x4_add(
                        i32x4_add(
                            i32x4_mul(df3, v128_load(hdiv_arr.as_ptr().add(12).cast::<v128>())),
                            v_half,
                        ),
                        i32x4_shr(df3, 31),
                    ),
                    17,
                );

                let h_raw_lo = i16x8_add(u16x8_extend_low_u8x16(base8), i16x8_narrow_i32x4(q0, q1));
                let h_raw_hi =
                    i16x8_add(u16x8_extend_high_u8x16(base8), i16x8_narrow_i32x4(q2, q3));
                let h_lo = i16x8_add(h_raw_lo, v128_and(i16x8_shr(h_raw_lo, 15), v180));
                let h_hi = i16x8_add(h_raw_hi, v128_and(i16x8_shr(h_raw_hi, 15), v180));
                let h8 = u8x16_narrow_i16x8(h_lo, h_hi);

                let out0 = v128_or(
                    v128_or(u8x16_swizzle(h8, i0_h), u8x16_swizzle(s8, i0_s)),
                    u8x16_swizzle(vmax, i0_v),
                );
                let out1 = v128_or(
                    v128_or(u8x16_swizzle(h8, i1_h), u8x16_swizzle(s8, i1_s)),
                    u8x16_swizzle(vmax, i1_v),
                );
                let out2 = v128_or(
                    v128_or(u8x16_swizzle(h8, i2_h), u8x16_swizzle(s8, i2_s)),
                    u8x16_swizzle(vmax, i2_v),
                );

                v128_store(dp.add(off).cast::<v128>(), out0);
                v128_store(dp.add(off + 16).cast::<v128>(), out1);
                v128_store(dp.add(off + 32).cast::<v128>(), out2);
                px += 16;
            }
        }
    }

    if px < n_px {
        bgr_to_hsv_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// WASM SIMD128 `BGRA -> BGR` row conversion, 16 pixels (64 B -> 48 B) per iteration.
pub(crate) fn bgra_to_bgr_row_wasm(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 4).min(dst_row.len() / 3);
    let mut px = 0usize;

    if n_px >= 16 {
        let pack12 = u8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 255, 255, 255, 255);
        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        // SAFETY: `px + 16 <= n_px` guarantees 64 readable bytes and 48 writable bytes.
        unsafe {
            while px + 16 <= n_px {
                let p0 = u8x16_swizzle(v128_load(sp.add(px * 4).cast::<v128>()), pack12);
                let p1 = u8x16_swizzle(v128_load(sp.add(px * 4 + 16).cast::<v128>()), pack12);
                let p2 = u8x16_swizzle(v128_load(sp.add(px * 4 + 32).cast::<v128>()), pack12);
                let p3 = u8x16_swizzle(v128_load(sp.add(px * 4 + 48).cast::<v128>()), pack12);

                let out0 =
                    i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19>(p0, p1);
                let out1 = i8x16_shuffle::<4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23>(
                    p1, p2,
                );
                let out2 =
                    i8x16_shuffle::<8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                        p2, p3,
                    );

                let d_off = px * 3;
                v128_store(dp.add(d_off).cast::<v128>(), out0);
                v128_store(dp.add(d_off + 16).cast::<v128>(), out1);
                v128_store(dp.add(d_off + 32).cast::<v128>(), out2);
                px += 16;
            }
        }
    }

    if px < n_px {
        bgra_to_bgr_row_scalar(&src_row[px * 4..n_px * 4], &mut dst_row[px * 3..n_px * 3]);
    }
}

/// WASM SIMD128 `BGR -> BGRA` row conversion (alpha = 255), 16 pixels (48 B -> 64 B) per iteration.
pub(crate) fn bgr_to_bgra_row_wasm(src_row: &[u8], dst_row: &mut [u8]) {
    let n_px = (src_row.len() / 3).min(dst_row.len() / 4);
    let mut px = 0usize;

    if n_px >= 16 {
        let expand = u8x16(0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255);
        let alpha = u32x4_splat(0xFF00_0000);
        let sp = src_row.as_ptr();
        let dp = dst_row.as_mut_ptr();

        // SAFETY: `px + 16 <= n_px` guarantees 48 readable bytes and 64 writable bytes.
        unsafe {
            while px + 16 <= n_px {
                let s_off = px * 3;
                let d_off = px * 4;
                let a = v128_load(sp.add(s_off).cast::<v128>());
                let b = v128_load(sp.add(s_off + 16).cast::<v128>());
                let c = v128_load(sp.add(s_off + 32).cast::<v128>());

                let s0 = a;
                let s1 = i8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 0, 0, 0, 0>(
                    a, b,
                );
                let s2 =
                    i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0, 0, 0, 0>(b, c);
                let s3 =
                    i8x16_shuffle::<4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0>(c, c);

                v128_store(
                    dp.add(d_off).cast::<v128>(),
                    v128_or(u8x16_swizzle(s0, expand), alpha),
                );
                v128_store(
                    dp.add(d_off + 16).cast::<v128>(),
                    v128_or(u8x16_swizzle(s1, expand), alpha),
                );
                v128_store(
                    dp.add(d_off + 32).cast::<v128>(),
                    v128_or(u8x16_swizzle(s2, expand), alpha),
                );
                v128_store(
                    dp.add(d_off + 48).cast::<v128>(),
                    v128_or(u8x16_swizzle(s3, expand), alpha),
                );
                px += 16;
            }
        }
    }

    if px < n_px {
        bgr_to_bgra_row_scalar(&src_row[px * 3..n_px * 3], &mut dst_row[px * 4..n_px * 4]);
    }
}

/// WASM SIMD128 1:1 horizontal vertical-only bilinear blend `u8 × u8 -> u8`, 16 bytes / iter.
pub(crate) fn resize_bilinear_vert_u8_row_wasm(
    top: &[u8],
    bot: &[u8],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let v_wy = i16x8_splat(wy_q15);
        let v_bias = u16x8_splat(64);
        let tp = top.as_ptr();
        let bp = bot.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 readable bytes in `top`/`bot` and 16 writable bytes in `dst`.
        unsafe {
            while i + 16 <= n {
                let tv = v128_load(tp.add(i).cast::<v128>());
                let bv = v128_load(bp.add(i).cast::<v128>());

                let t_lo = i16x8_shl(u16x8_extend_low_u8x16(tv), 7);
                let b_lo = i16x8_shl(u16x8_extend_low_u8x16(bv), 7);
                let v_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(t_lo, i16x8_q15mulr_sat(i16x8_sub(b_lo, t_lo), v_wy)),
                        v_bias,
                    ),
                    7,
                );

                let t_hi = i16x8_shl(u16x8_extend_high_u8x16(tv), 7);
                let b_hi = i16x8_shl(u16x8_extend_high_u8x16(bv), 7);
                let v_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(t_hi, i16x8_q15mulr_sat(i16x8_sub(b_hi, t_hi), v_wy)),
                        v_bias,
                    ),
                    7,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(v_lo, v_hi));
                i += 16;
            }
        }
    }

    if i < n {
        resize_bilinear_vert_u8_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], wy_q15);
    }
}

/// WASM SIMD128 16-bit Q7 vertical bilinear blend `u16 × u16 -> u8`, 16 elements / iter.
pub(crate) fn resize_bilinear_vert_u16_row_wasm(
    top: &[u16],
    bot: &[u16],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 16 {
        let v_wy = i16x8_splat(wy_q15);
        let v_bias = u16x8_splat(64);
        let tp = top.as_ptr();
        let bp = bot.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s in `top`/`bot` and 16 writable bytes in `dst`.
        unsafe {
            while i + 16 <= n {
                let t0 = v128_load(tp.add(i).cast::<v128>());
                let b0 = v128_load(bp.add(i).cast::<v128>());
                let t1 = v128_load(tp.add(i + 8).cast::<v128>());
                let b1 = v128_load(bp.add(i + 8).cast::<v128>());

                let v0 = u16x8_shr(
                    i16x8_add(
                        i16x8_add(t0, i16x8_q15mulr_sat(i16x8_sub(b0, t0), v_wy)),
                        v_bias,
                    ),
                    7,
                );
                let v1 = u16x8_shr(
                    i16x8_add(
                        i16x8_add(t1, i16x8_q15mulr_sat(i16x8_sub(b1, t1), v_wy)),
                        v_bias,
                    ),
                    7,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(v0, v1));
                i += 16;
            }
        }
    }

    if i < n {
        resize_bilinear_vert_u16_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], wy_q15);
    }
}

/// WASM SIMD128 exact 2:1 horizontal decimation (`(p0 + p1) << 6`), 1-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_2x_ch1_wasm(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = dst_q7.len().min(src_row.len() / 2);
    let mut dc = 0usize;
    if n_dst >= 8 {
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        // SAFETY: `dc + 8 <= n_dst` guarantees 16 readable bytes at `dc * 2` and 8 writable `u16`s at `dc`.
        unsafe {
            while dc + 8 <= n_dst {
                let v = v128_load(sp.add(dc * 2).cast::<v128>());
                v128_store(
                    dp.add(dc).cast::<v128>(),
                    i16x8_shl(u16x8_extadd_pairwise_u8x16(v), 6),
                );
                dc += 8;
            }
        }
    }
    if dc < n_dst {
        resize_bilinear_horiz_2x_ch1_scalar(&src_row[dc * 2..n_dst * 2], &mut dst_q7[dc..n_dst]);
    }
}

/// WASM SIMD128 exact 2:1 horizontal decimation (`(p0 + p1) << 6`), 3-channel, 4 dst px/iter.
pub(crate) fn resize_bilinear_horiz_2x_ch3_wasm(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = (dst_q7.len() / 3).min(src_row.len() / 6);
    let mut dc = 0usize;
    if n_dst >= 4 {
        let ev_a = u8x16(
            0, 1, 2, 6, 7, 8, 12, 13, 14, 255, 255, 255, 255, 255, 255, 255,
        );
        let ev_b = u8x16(
            255, 255, 255, 255, 255, 255, 255, 255, 255, 10, 11, 12, 255, 255, 255, 255,
        );
        let od_a = u8x16(
            3, 4, 5, 9, 10, 11, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        );
        let od_b = u8x16(
            255, 255, 255, 255, 255, 255, 7, 8, 9, 13, 14, 15, 255, 255, 255, 255,
        );
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        let mut hi_buf = [0u16; 8];
        // SAFETY: `dc + 4 <= n_dst` guarantees 24 readable bytes at `dc * 6` and 12 writable `u16`s.
        unsafe {
            while dc + 4 <= n_dst {
                let base = dc * 6;
                let a = v128_load(sp.add(base).cast::<v128>());
                let b = v128_load(sp.add(base + 8).cast::<v128>());
                let ev = v128_or(u8x16_swizzle(a, ev_a), u8x16_swizzle(b, ev_b));
                let od = v128_or(u8x16_swizzle(a, od_a), u8x16_swizzle(b, od_b));
                let lo = i16x8_shl(
                    i16x8_add(u16x8_extend_low_u8x16(ev), u16x8_extend_low_u8x16(od)),
                    6,
                );
                let hi = i16x8_shl(
                    i16x8_add(u16x8_extend_high_u8x16(ev), u16x8_extend_high_u8x16(od)),
                    6,
                );
                v128_store(dp.add(dc * 3).cast::<v128>(), lo);
                v128_store(hi_buf.as_mut_ptr().cast::<v128>(), hi);
                dst_q7[dc * 3 + 8..dc * 3 + 12].copy_from_slice(&hi_buf[..4]);
                dc += 4;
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

/// WASM SIMD128 exact 2:1 horizontal decimation (`(p0 + p1) << 6`), 4-channel, 4 dst px/iter.
pub(crate) fn resize_bilinear_horiz_2x_ch4_wasm(src_row: &[u8], dst_q7: &mut [u16]) {
    let n_dst = (dst_q7.len() / 4).min(src_row.len() / 8);
    let mut dc = 0usize;
    if n_dst >= 4 {
        let sp = src_row.as_ptr();
        let dp = dst_q7.as_mut_ptr();
        // SAFETY: `dc + 4 <= n_dst` guarantees 32 readable bytes at `dc * 8` and 16 writable `u16`s.
        unsafe {
            while dc + 4 <= n_dst {
                let base = dc * 8;
                let lo = v128_load(sp.add(base).cast::<v128>());
                let hi = v128_load(sp.add(base + 16).cast::<v128>());
                let ev = u32x4_shuffle::<0, 2, 4, 6>(lo, hi);
                let od = u32x4_shuffle::<1, 3, 5, 7>(lo, hi);
                let out_lo = i16x8_shl(
                    i16x8_add(u16x8_extend_low_u8x16(ev), u16x8_extend_low_u8x16(od)),
                    6,
                );
                let out_hi = i16x8_shl(
                    i16x8_add(u16x8_extend_high_u8x16(ev), u16x8_extend_high_u8x16(od)),
                    6,
                );
                v128_store(dp.add(dc * 4).cast::<v128>(), out_lo);
                v128_store(dp.add(dc * 4 + 8).cast::<v128>(), out_hi);
                dc += 4;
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

/// WASM SIMD128 general horizontal Q15 -> Q7 interpolation, 1-channel, 8 dst px/iter.
pub(crate) fn resize_bilinear_horiz_row_ch1_wasm(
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
        // SAFETY: `k + 8 <= n` guarantees 8 readable `i16` weights and 8 writable `u16`s.
        unsafe {
            while k + 8 <= n {
                for j in 0..8 {
                    p0_arr[j] = src_row[x0_lut[k + j] as usize];
                    p1_arr[j] = src_row[x1_lut[k + j] as usize];
                }
                let a = i16x8_shl(
                    u16x8_extend_low_u8x16(v128_load64_zero(p0_arr.as_ptr().cast::<u64>())),
                    7,
                );
                let b = i16x8_shl(
                    u16x8_extend_low_u8x16(v128_load64_zero(p1_arr.as_ptr().cast::<u64>())),
                    7,
                );
                let wx = v128_load(wp.add(k).cast::<v128>());
                let out = i16x8_add(a, i16x8_q15mulr_sat(i16x8_sub(b, a), wx));
                v128_store(dp.add(k).cast::<v128>(), out);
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

/// WASM SIMD128 general horizontal Q15 -> Q7 interpolation, 3-channel, 4 dst px/iter.
pub(crate) fn resize_bilinear_horiz_row_ch3_wasm(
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
        let mut hi_buf = [0u16; 8];
        // SAFETY: `k + 4 <= n` guarantees 12 writable `u16`s at `dp.add(k * 3)`.
        unsafe {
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
                let p0v = v128_load(p0_arr.as_ptr().cast::<v128>());
                let p1v = v128_load(p1_arr.as_ptr().cast::<v128>());
                let a_lo = i16x8_shl(u16x8_extend_low_u8x16(p0v), 7);
                let b_lo = i16x8_shl(u16x8_extend_low_u8x16(p1v), 7);
                let w_lo = v128_load(w_arr.as_ptr().cast::<v128>());
                let o_lo = i16x8_add(a_lo, i16x8_q15mulr_sat(i16x8_sub(b_lo, a_lo), w_lo));

                let a_hi = i16x8_shl(u16x8_extend_high_u8x16(p0v), 7);
                let b_hi = i16x8_shl(u16x8_extend_high_u8x16(p1v), 7);
                let w_hi = v128_load(w_arr.as_ptr().add(8).cast::<v128>());
                let o_hi = i16x8_add(a_hi, i16x8_q15mulr_sat(i16x8_sub(b_hi, a_hi), w_hi));

                v128_store(dp.add(k * 3).cast::<v128>(), o_lo);
                v128_store(hi_buf.as_mut_ptr().cast::<v128>(), o_hi);
                dst_q7[k * 3 + 8..k * 3 + 12].copy_from_slice(&hi_buf[..4]);
                k += 4;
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

/// WASM SIMD128 general horizontal Q15 -> Q7 interpolation, 4-channel, 4 dst px/iter.
pub(crate) fn resize_bilinear_horiz_row_ch4_wasm(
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
        // SAFETY: `k + 4 <= n` guarantees 16 writable `u16`s at `dp.add(k * 4)`.
        unsafe {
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
                let p0v = v128_load(p0_arr.as_ptr().cast::<v128>());
                let p1v = v128_load(p1_arr.as_ptr().cast::<v128>());
                let a_lo = i16x8_shl(u16x8_extend_low_u8x16(p0v), 7);
                let b_lo = i16x8_shl(u16x8_extend_low_u8x16(p1v), 7);
                let w_lo = v128_load(w_arr.as_ptr().cast::<v128>());
                let o_lo = i16x8_add(a_lo, i16x8_q15mulr_sat(i16x8_sub(b_lo, a_lo), w_lo));

                let a_hi = i16x8_shl(u16x8_extend_high_u8x16(p0v), 7);
                let b_hi = i16x8_shl(u16x8_extend_high_u8x16(p1v), 7);
                let w_hi = v128_load(w_arr.as_ptr().add(8).cast::<v128>());
                let o_hi = i16x8_add(a_hi, i16x8_q15mulr_sat(i16x8_sub(b_hi, a_hi), w_hi));

                v128_store(dp.add(k * 4).cast::<v128>(), o_lo);
                v128_store(dp.add(k * 4 + 8).cast::<v128>(), o_hi);
                k += 4;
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

/// WASM SIMD128 3-tap binomial `[1, 2, 1] / 4` row kernel, 16 bytes / iter.
pub(crate) fn gaussian_3tap_row_wasm(s0: &[u8], s1: &[u8], s2: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(s0.len()).min(s1.len()).min(s2.len());
    let mut i = 0usize;

    if n >= 16 {
        let v2 = u16x8_splat(2);
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 valid bytes in all four slices.
        unsafe {
            while i + 16 <= n {
                let a = v128_load(p0.add(i).cast::<v128>());
                let b = v128_load(p1.add(i).cast::<v128>());
                let c = v128_load(p2.add(i).cast::<v128>());

                let lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_add(u16x8_extend_low_u8x16(a), u16x8_extend_low_u8x16(c)),
                            i16x8_shl(u16x8_extend_low_u8x16(b), 1),
                        ),
                        v2,
                    ),
                    2,
                );
                let hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_add(u16x8_extend_high_u8x16(a), u16x8_extend_high_u8x16(c)),
                            i16x8_shl(u16x8_extend_high_u8x16(b), 1),
                        ),
                        v2,
                    ),
                    2,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
                i += 16;
            }
        }
    }

    if i < n {
        gaussian_3tap_row_scalar(&s0[i..n], &s1[i..n], &s2[i..n], &mut dst[i..n]);
    }
}

/// WASM SIMD128 5-tap binomial `[1, 4, 6, 4, 1] / 16` row kernel, 16 bytes / iter.
pub(crate) fn gaussian_5tap_row_wasm(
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
        let v6 = u16x8_splat(6);
        let v8 = u16x8_splat(8);
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let p3 = s3.as_ptr();
        let p4 = s4.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 valid bytes in all six slices.
        unsafe {
            while i + 16 <= n {
                let a = v128_load(p0.add(i).cast::<v128>());
                let b = v128_load(p1.add(i).cast::<v128>());
                let c = v128_load(p2.add(i).cast::<v128>());
                let d = v128_load(p3.add(i).cast::<v128>());
                let e = v128_load(p4.add(i).cast::<v128>());

                let lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_add(u16x8_extend_low_u8x16(a), u16x8_extend_low_u8x16(e)),
                            i16x8_shl(
                                i16x8_add(u16x8_extend_low_u8x16(b), u16x8_extend_low_u8x16(d)),
                                2,
                            ),
                        ),
                        i16x8_add(i16x8_mul(u16x8_extend_low_u8x16(c), v6), v8),
                    ),
                    4,
                );
                let hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_add(u16x8_extend_high_u8x16(a), u16x8_extend_high_u8x16(e)),
                            i16x8_shl(
                                i16x8_add(u16x8_extend_high_u8x16(b), u16x8_extend_high_u8x16(d)),
                                2,
                            ),
                        ),
                        i16x8_add(i16x8_mul(u16x8_extend_high_u8x16(c), v6), v8),
                    ),
                    4,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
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

/// WASM SIMD128 vertical `u32` box-blur reciprocal division (`3 <= k <= 255`), 4 elements / iter.
pub(crate) fn box_blur_div_u32_row_wasm(col_sums_bytes: &[u8], dst: &mut [u8], k: u32) {
    let n = dst.len().min(col_sums_bytes.len() / 4);
    let mut i = 0usize;

    if n >= 4 {
        let v_half = u32x4_splat(k / 2);
        let v_recip = u32x4_splat(box_blur_u32_recip(k));
        let sp = col_sums_bytes.as_ptr();

        // SAFETY: `i + 4 <= n` guarantees 16 readable bytes in `col_sums_bytes`.
        unsafe {
            while i + 4 <= n {
                let sums = v128_load(sp.add(i * 4).cast::<v128>());
                let res = u32x4_shr(i32x4_mul(i32x4_add(sums, v_half), v_recip), 24);
                dst[i] = u32x4_extract_lane::<0>(res) as u8;
                dst[i + 1] = u32x4_extract_lane::<1>(res) as u8;
                dst[i + 2] = u32x4_extract_lane::<2>(res) as u8;
                dst[i + 3] = u32x4_extract_lane::<3>(res) as u8;
                i += 4;
            }
        }
    }

    if i < n {
        box_blur_div_u32_row_scalar(&col_sums_bytes[i * 4..n * 4], &mut dst[i..n], k);
    }
}

/// WASM SIMD128 vertical `u32` box-blur sliding-window update (`sum += in - out`),
/// 16 elements / iter.
pub(crate) fn box_blur_slide_u32_row_wasm(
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

        // SAFETY: `i + 16 <= n` guarantees 64 read/write bytes in `col_sums_bytes` and
        // 16 readable bytes in `out_row`/`in_row`.
        unsafe {
            while i + 16 <= n {
                let o16 = v128_load(op.add(i).cast::<v128>());
                let n16 = v128_load(ip.add(i).cast::<v128>());

                let o_lo = u16x8_extend_low_u8x16(o16);
                let o_hi = u16x8_extend_high_u8x16(o16);
                let n_lo = u16x8_extend_low_u8x16(n16);
                let n_hi = u16x8_extend_high_u8x16(n16);

                let outs = [
                    u32x4_extend_low_u16x8(o_lo),
                    u32x4_extend_high_u16x8(o_lo),
                    u32x4_extend_low_u16x8(o_hi),
                    u32x4_extend_high_u16x8(o_hi),
                ];
                let ins = [
                    u32x4_extend_low_u16x8(n_lo),
                    u32x4_extend_high_u16x8(n_lo),
                    u32x4_extend_low_u16x8(n_hi),
                    u32x4_extend_high_u16x8(n_hi),
                ];

                for k in 0..4 {
                    let ptr = sp.add((i + k * 4) * 4).cast::<v128>();
                    let cur = v128_load(ptr);
                    v128_store(ptr, i32x4_sub(i32x4_add(cur, ins[k]), outs[k]));
                }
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

/// WASM SIMD128 3×3 Sobel interior row gradient magnitude `min(|Gx| + |Gy|, 255)`, 16 px / iter.
pub(crate) fn sobel_3x3_interior_row_wasm(top: &[u8], mid: &[u8], bot: &[u8], dst: &mut [u8]) {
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
            fn sobel8(
                tl: v128,
                tc: v128,
                tr: v128,
                ml: v128,
                mr: v128,
                bl: v128,
                bc: v128,
                br: v128,
            ) -> v128 {
                let gx = i16x8_sub(
                    i16x8_add(i16x8_add(tr, br), i16x8_shl(mr, 1)),
                    i16x8_add(i16x8_add(tl, bl), i16x8_shl(ml, 1)),
                );
                let gy = i16x8_sub(
                    i16x8_add(i16x8_add(bl, br), i16x8_shl(bc, 1)),
                    i16x8_add(i16x8_add(tl, tr), i16x8_shl(tc, 1)),
                );
                i16x8_add(i16x8_abs(gx), i16x8_abs(gy))
            }

            while i + 16 <= n {
                let tl = v128_load(tp.add(i).cast::<v128>());
                let tc = v128_load(tp.add(i + 1).cast::<v128>());
                let tr = v128_load(tp.add(i + 2).cast::<v128>());
                let ml = v128_load(mp.add(i).cast::<v128>());
                let mr = v128_load(mp.add(i + 2).cast::<v128>());
                let bl = v128_load(bp.add(i).cast::<v128>());
                let bc = v128_load(bp.add(i + 1).cast::<v128>());
                let br = v128_load(bp.add(i + 2).cast::<v128>());

                let lo = sobel8(
                    u16x8_extend_low_u8x16(tl),
                    u16x8_extend_low_u8x16(tc),
                    u16x8_extend_low_u8x16(tr),
                    u16x8_extend_low_u8x16(ml),
                    u16x8_extend_low_u8x16(mr),
                    u16x8_extend_low_u8x16(bl),
                    u16x8_extend_low_u8x16(bc),
                    u16x8_extend_low_u8x16(br),
                );
                let hi = sobel8(
                    u16x8_extend_high_u8x16(tl),
                    u16x8_extend_high_u8x16(tc),
                    u16x8_extend_high_u8x16(tr),
                    u16x8_extend_high_u8x16(ml),
                    u16x8_extend_high_u8x16(mr),
                    u16x8_extend_high_u8x16(bl),
                    u16x8_extend_high_u8x16(bc),
                    u16x8_extend_high_u8x16(br),
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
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

#[inline]
fn wasm_pyr_down_5tap_u16x8(p0: v128, p1: v128, p2: v128, p3: v128, p4: v128) -> v128 {
    i16x8_add(
        i16x8_add(
            i16x8_add(p0, p4),
            i16x8_shl(i16x8_add(i16x8_add(p1, p3), p2), 2),
        ),
        i16x8_shl(p2, 1),
    )
}

/// WASM SIMD128 1-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`).
pub(crate) fn pyr_down_horiz_row_ch1_wasm(src_row: &[u8], dst_u16: &mut [u16]) {
    let src_cols = src_row.len();
    let dst_cols = dst_u16.len().min(src_cols.div_ceil(2));
    if src_cols < 20 || dst_cols < 9 {
        pyr_down_horiz_row_ch1_scalar(src_row, dst_u16);
        return;
    }

    dst_u16[0] = 11 * u16::from(src_row[0]) + 4 * u16::from(src_row[1]) + u16::from(src_row[2]);
    let mut dc = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();

    // SAFETY: `dc >= 1`, `2 * dc + 18 <= src_cols` guarantees 16 readable bytes at `sc - 2 ..= sc + 2`,
    // and `dc + 8 <= dst_cols` guarantees 8 writable `u16`s at `dp.add(dc)`.
    unsafe {
        while dc + 8 <= dst_cols && 2 * dc + 18 <= src_cols {
            let sc = dc * 2;
            let load_ev = |off: usize| -> v128 {
                let v = v128_load(sp.add(off).cast::<v128>());
                let ev = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
                u16x8_extend_low_u8x16(ev)
            };
            let sum = wasm_pyr_down_5tap_u16x8(
                load_ev(sc - 2),
                load_ev(sc - 1),
                load_ev(sc),
                load_ev(sc + 1),
                load_ev(sc + 2),
            );
            v128_store(dp.add(dc).cast::<v128>(), sum);
            dc += 8;
        }
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<1>(src_row, dst_u16, dc);
    }
}

/// WASM SIMD128 3-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`).
pub(crate) fn pyr_down_horiz_row_ch3_wasm(src_row: &[u8], dst_u16: &mut [u16]) {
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
    let m0_v0 = u8x16(
        0, 1, 2, 6, 7, 8, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    );
    let m0_v1 = u8x16(
        255, 255, 255, 255, 255, 255, 0, 1, 2, 6, 7, 8, 255, 255, 255, 255,
    );
    let m1_v0 = u8x16(
        3, 4, 5, 9, 10, 11, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    );
    let m1_v1 = u8x16(
        255, 255, 255, 255, 255, 255, 3, 4, 5, 9, 10, 11, 255, 255, 255, 255,
    );
    let m2_v0 = u8x16(
        6, 7, 8, 12, 13, 14, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    );
    let m2_v1 = u8x16(
        255, 255, 255, 255, 255, 255, 6, 7, 8, 12, 13, 14, 255, 255, 255, 255,
    );
    let m3_v0 = u8x16(
        9, 10, 11, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    );
    let m3_v1 = u8x16(
        255, 255, 255, 3, 4, 5, 9, 10, 11, 255, 255, 255, 255, 255, 255, 255,
    );
    let m3_v2 = u8x16(
        255, 255, 255, 255, 255, 255, 255, 255, 255, 7, 8, 9, 255, 255, 255, 255,
    );
    let m4_v1 = u8x16(
        0, 1, 2, 6, 7, 8, 12, 13, 14, 255, 255, 255, 255, 255, 255, 255,
    );
    let m4_v2 = u8x16(
        255, 255, 255, 255, 255, 255, 255, 255, 255, 10, 11, 12, 255, 255, 255, 255,
    );

    let mut dc = 1usize;
    let sp = src_row.as_ptr();
    let dp = dst_u16.as_mut_ptr();
    let mut hi_buf = [0u16; 8];

    // SAFETY: `2 * dc + 10 <= src_cols` guarantees 36 readable bytes from `(2 * dc - 2) * 3`,
    // and `dc + 4 <= dst_cols` guarantees 12 writable `u16`s at `dp.add(dc * 3)`.
    unsafe {
        while dc + 4 <= dst_cols && 2 * dc + 10 <= src_cols {
            let base = (dc * 2 - 2) * 3;
            let v0 = v128_load(sp.add(base).cast::<v128>());
            let v1 = v128_load(sp.add(base + 12).cast::<v128>());
            let v2 = v128_load(sp.add(base + 20).cast::<v128>());

            let b0 = v128_or(u8x16_swizzle(v0, m0_v0), u8x16_swizzle(v1, m0_v1));
            let b1 = v128_or(u8x16_swizzle(v0, m1_v0), u8x16_swizzle(v1, m1_v1));
            let b2 = v128_or(u8x16_swizzle(v0, m2_v0), u8x16_swizzle(v1, m2_v1));
            let b3 = v128_or(
                v128_or(u8x16_swizzle(v0, m3_v0), u8x16_swizzle(v1, m3_v1)),
                u8x16_swizzle(v2, m3_v2),
            );
            let b4 = v128_or(u8x16_swizzle(v1, m4_v1), u8x16_swizzle(v2, m4_v2));

            let lo = wasm_pyr_down_5tap_u16x8(
                u16x8_extend_low_u8x16(b0),
                u16x8_extend_low_u8x16(b1),
                u16x8_extend_low_u8x16(b2),
                u16x8_extend_low_u8x16(b3),
                u16x8_extend_low_u8x16(b4),
            );
            let hi = wasm_pyr_down_5tap_u16x8(
                u16x8_extend_high_u8x16(b0),
                u16x8_extend_high_u8x16(b1),
                u16x8_extend_high_u8x16(b2),
                u16x8_extend_high_u8x16(b3),
                u16x8_extend_high_u8x16(b4),
            );
            v128_store(dp.add(dc * 3).cast::<v128>(), lo);
            v128_store(hi_buf.as_mut_ptr().cast::<v128>(), hi);
            dst_u16[dc * 3 + 8..dc * 3 + 12].copy_from_slice(&hi_buf[..4]);
            dc += 4;
        }
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<3>(src_row, dst_u16, dc);
    }
}

/// WASM SIMD128 4-channel decimated horizontal 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`).
pub(crate) fn pyr_down_horiz_row_ch4_wasm(src_row: &[u8], dst_u16: &mut [u16]) {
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

    // SAFETY: `2 * dc + 10 <= src_cols` guarantees 32 readable bytes at `(sc-2)*4 ..= (sc+2)*4`,
    // and `dc + 4 <= dst_cols` guarantees 16 writable `u16`s at `dp.add(dc * 4)`.
    unsafe {
        while dc + 4 <= dst_cols && 2 * dc + 10 <= src_cols {
            let sc = dc * 2;
            let load_ev4 = |px_off: usize| -> v128 {
                let lo = v128_load(sp.add(px_off * 4).cast::<v128>());
                let hi = v128_load(sp.add((px_off + 4) * 4).cast::<v128>());
                u32x4_shuffle::<0, 2, 4, 6>(lo, hi)
            };
            let b0 = load_ev4(sc - 2);
            let b1 = load_ev4(sc - 1);
            let b2 = load_ev4(sc);
            let b3 = load_ev4(sc + 1);
            let b4 = load_ev4(sc + 2);

            let lo = wasm_pyr_down_5tap_u16x8(
                u16x8_extend_low_u8x16(b0),
                u16x8_extend_low_u8x16(b1),
                u16x8_extend_low_u8x16(b2),
                u16x8_extend_low_u8x16(b3),
                u16x8_extend_low_u8x16(b4),
            );
            let hi = wasm_pyr_down_5tap_u16x8(
                u16x8_extend_high_u8x16(b0),
                u16x8_extend_high_u8x16(b1),
                u16x8_extend_high_u8x16(b2),
                u16x8_extend_high_u8x16(b3),
                u16x8_extend_high_u8x16(b4),
            );
            v128_store(dp.add(dc * 4).cast::<v128>(), lo);
            v128_store(dp.add(dc * 4 + 8).cast::<v128>(), hi);
            dc += 4;
        }
    }

    if dc < dst_cols {
        pyr_down_horiz_tail_scalar::<4>(src_row, dst_u16, dc);
    }
}

/// WASM SIMD128 vertical 5-tap `[1, 4, 6, 4, 1]` `u16 -> u8` (`(sum + 128) >> 8`), 16 elems/iter.
pub(crate) fn pyr_down_vert_u16_row_wasm(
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
        let bias = u16x8_splat(128);
        let p0 = s0.as_ptr();
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let p3 = s3.as_ptr();
        let p4 = s4.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s per input and 16 writable `u8`s.
        unsafe {
            while i + 16 <= n {
                let lo = u16x8_shr(
                    i16x8_add(
                        wasm_pyr_down_5tap_u16x8(
                            v128_load(p0.add(i).cast::<v128>()),
                            v128_load(p1.add(i).cast::<v128>()),
                            v128_load(p2.add(i).cast::<v128>()),
                            v128_load(p3.add(i).cast::<v128>()),
                            v128_load(p4.add(i).cast::<v128>()),
                        ),
                        bias,
                    ),
                    8,
                );
                let hi = u16x8_shr(
                    i16x8_add(
                        wasm_pyr_down_5tap_u16x8(
                            v128_load(p0.add(i + 8).cast::<v128>()),
                            v128_load(p1.add(i + 8).cast::<v128>()),
                            v128_load(p2.add(i + 8).cast::<v128>()),
                            v128_load(p3.add(i + 8).cast::<v128>()),
                            v128_load(p4.add(i + 8).cast::<v128>()),
                        ),
                        bias,
                    ),
                    8,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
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

/// WASM SIMD128 1-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`).
pub(crate) fn pyr_up_horiz_row_ch1_wasm(src_row: &[u8], dst_u16: &mut [u16]) {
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

    // SAFETY: `c >= 1` and `c + 8 <= last_c` guarantee 8 readable bytes at `c-1, c, c+1`
    // and 16 writable `u16`s at `c * 2`.
    unsafe {
        while c + 8 <= last_c {
            let p = u16x8_extend_low_u8x16(v128_load64_zero(sp.add(c - 1).cast::<u64>()));
            let cur = u16x8_extend_low_u8x16(v128_load64_zero(sp.add(c).cast::<u64>()));
            let n = u16x8_extend_low_u8x16(v128_load64_zero(sp.add(c + 1).cast::<u64>()));

            let even = i16x8_add(
                i16x8_add(p, n),
                i16x8_add(i16x8_shl(cur, 2), i16x8_shl(cur, 1)),
            );
            let odd = i16x8_shl(i16x8_add(cur, n), 2);
            v128_store(
                dp.add(c * 2).cast::<v128>(),
                u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(even, odd),
            );
            v128_store(
                dp.add(c * 2 + 8).cast::<v128>(),
                u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(even, odd),
            );
            c += 8;
        }
    }

    pyr_up_horiz_tail_scalar::<1>(src_row, dst_u16, c);
}

/// WASM SIMD128 3-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`).
pub(crate) fn pyr_up_horiz_row_ch3_wasm(src_row: &[u8], dst_u16: &mut [u16]) {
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

    // SAFETY: `(c + 1) * 3 + 16 <= src_row.len()` guarantees 16 readable bytes at `(c-1)*3`,
    // `c*3`, `(c+1)*3`, and `even_buf`/`odd_buf` each hold 16 `u16` elements.
    unsafe {
        while c + 4 <= last_c && (c + 1) * 3 + 16 <= src_row.len() {
            let p = v128_load(sp.add((c - 1) * 3).cast::<v128>());
            let cur = v128_load(sp.add(c * 3).cast::<v128>());
            let n = v128_load(sp.add((c + 1) * 3).cast::<v128>());

            let p_lo = u16x8_extend_low_u8x16(p);
            let c_lo = u16x8_extend_low_u8x16(cur);
            let n_lo = u16x8_extend_low_u8x16(n);
            let e_lo = i16x8_add(
                i16x8_add(p_lo, n_lo),
                i16x8_add(i16x8_shl(c_lo, 2), i16x8_shl(c_lo, 1)),
            );
            let o_lo = i16x8_shl(i16x8_add(c_lo, n_lo), 2);

            let p_hi = u16x8_extend_high_u8x16(p);
            let c_hi = u16x8_extend_high_u8x16(cur);
            let n_hi = u16x8_extend_high_u8x16(n);
            let e_hi = i16x8_add(
                i16x8_add(p_hi, n_hi),
                i16x8_add(i16x8_shl(c_hi, 2), i16x8_shl(c_hi, 1)),
            );
            let o_hi = i16x8_shl(i16x8_add(c_hi, n_hi), 2);

            v128_store(even_buf.as_mut_ptr().cast::<v128>(), e_lo);
            v128_store(even_buf.as_mut_ptr().add(8).cast::<v128>(), e_hi);
            v128_store(odd_buf.as_mut_ptr().cast::<v128>(), o_lo);
            v128_store(odd_buf.as_mut_ptr().add(8).cast::<v128>(), o_hi);

            let base_out = c * 6;
            for px_i in 0..4 {
                let src_off = px_i * 3;
                let dst_off = base_out + px_i * 6;
                dst_u16[dst_off..dst_off + 3].copy_from_slice(&even_buf[src_off..src_off + 3]);
                dst_u16[dst_off + 3..dst_off + 6].copy_from_slice(&odd_buf[src_off..src_off + 3]);
            }
            c += 4;
        }
    }

    pyr_up_horiz_tail_scalar::<3>(src_row, dst_u16, c);
}

/// WASM SIMD128 4-channel horizontal polyphase `[1, 6, 1]` / `[4, 4]` upsample (`u8 -> u16`).
pub(crate) fn pyr_up_horiz_row_ch4_wasm(src_row: &[u8], dst_u16: &mut [u16]) {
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
            let p = v128_load(sp.add((c - 1) * 4).cast::<v128>());
            let cur = v128_load(sp.add(c * 4).cast::<v128>());
            let n = v128_load(sp.add((c + 1) * 4).cast::<v128>());

            let p_lo = u16x8_extend_low_u8x16(p);
            let c_lo = u16x8_extend_low_u8x16(cur);
            let n_lo = u16x8_extend_low_u8x16(n);
            let e_lo = i16x8_add(
                i16x8_add(p_lo, n_lo),
                i16x8_add(i16x8_shl(c_lo, 2), i16x8_shl(c_lo, 1)),
            );
            let o_lo = i16x8_shl(i16x8_add(c_lo, n_lo), 2);

            let p_hi = u16x8_extend_high_u8x16(p);
            let c_hi = u16x8_extend_high_u8x16(cur);
            let n_hi = u16x8_extend_high_u8x16(n);
            let e_hi = i16x8_add(
                i16x8_add(p_hi, n_hi),
                i16x8_add(i16x8_shl(c_hi, 2), i16x8_shl(c_hi, 1)),
            );
            let o_hi = i16x8_shl(i16x8_add(c_hi, n_hi), 2);

            let out_base = dp.add(c * 8);
            v128_store(out_base.cast::<v128>(), u64x2_shuffle::<0, 2>(e_lo, o_lo));
            v128_store(
                out_base.add(8).cast::<v128>(),
                u64x2_shuffle::<1, 3>(e_lo, o_lo),
            );
            v128_store(
                out_base.add(16).cast::<v128>(),
                u64x2_shuffle::<0, 2>(e_hi, o_hi),
            );
            v128_store(
                out_base.add(24).cast::<v128>(),
                u64x2_shuffle::<1, 3>(e_hi, o_hi),
            );
            c += 4;
        }
    }

    pyr_up_horiz_tail_scalar::<4>(src_row, dst_u16, c);
}

/// WASM SIMD128 vertical even-row polyphase `[1, 6, 1]` `u16 -> u8` (`(sum + 32) >> 6`).
pub(crate) fn pyr_up_vert_even_u16_row_wasm(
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
        let bias = u16x8_splat(32);
        let p0 = s_prev.as_ptr();
        let p1 = s_cur.as_ptr();
        let p2 = s_next.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s per input and 16 writable `u8`s.
        unsafe {
            while i + 16 <= n {
                let a0 = v128_load(p0.add(i).cast::<v128>());
                let b0 = v128_load(p1.add(i).cast::<v128>());
                let c0 = v128_load(p2.add(i).cast::<v128>());
                let a1 = v128_load(p0.add(i + 8).cast::<v128>());
                let b1 = v128_load(p1.add(i + 8).cast::<v128>());
                let c1 = v128_load(p2.add(i + 8).cast::<v128>());

                let lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(i16x8_add(a0, c0), bias),
                        i16x8_add(i16x8_shl(b0, 2), i16x8_shl(b0, 1)),
                    ),
                    6,
                );
                let hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(i16x8_add(a1, c1), bias),
                        i16x8_add(i16x8_shl(b1, 2), i16x8_shl(b1, 1)),
                    ),
                    6,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
                i += 16;
            }
        }
    }

    if i < n {
        pyr_up_vert_even_u16_row_scalar(&s_prev[i..n], &s_cur[i..n], &s_next[i..n], &mut dst[i..n]);
    }
}

/// WASM SIMD128 vertical odd-row polyphase `[4, 4]` `u16 -> u8` (`(b + c + 8) >> 4`).
pub(crate) fn pyr_up_vert_odd_u16_row_wasm(s_cur: &[u16], s_next: &[u16], dst: &mut [u8]) {
    let n = dst.len().min(s_cur.len()).min(s_next.len());
    let mut i = 0usize;

    if n >= 16 {
        let bias = u16x8_splat(8);
        let p1 = s_cur.as_ptr();
        let p2 = s_next.as_ptr();
        let dp = dst.as_mut_ptr();

        // SAFETY: `i + 16 <= n` guarantees 16 readable `u16`s per input and 16 writable `u8`s.
        unsafe {
            while i + 16 <= n {
                let lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            v128_load(p1.add(i).cast::<v128>()),
                            v128_load(p2.add(i).cast::<v128>()),
                        ),
                        bias,
                    ),
                    4,
                );
                let hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            v128_load(p1.add(i + 8).cast::<v128>()),
                            v128_load(p2.add(i + 8).cast::<v128>()),
                        ),
                        bias,
                    ),
                    4,
                );
                v128_store(dp.add(i).cast::<v128>(), u8x16_narrow_i16x8(lo, hi));
                i += 16;
            }
        }
    }

    if i < n {
        pyr_up_vert_odd_u16_row_scalar(&s_cur[i..n], &s_next[i..n], &mut dst[i..n]);
    }
}

/// WASM SIMD128 Q16 fixed-point affine interior bilinear kernel (1-channel, 8 pixels / iter).
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch1_wasm(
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
        let round64 = i16x8_splat(64);
        let zero = u8x16_splat(0);

        // SAFETY: `warp_affine_interior_bounds_valid::<1>` guarantees 2 readable bytes at `r0`
        // and `r1`, and `k + 8 <= count` guarantees 8 writable bytes at `dp.add(k)`.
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

                let p00 = i16x8_shl(
                    u16x8_extend_low_u8x16(v128_load64_zero(p00_buf.as_ptr().cast::<u64>())),
                    7,
                );
                let p01 = i16x8_shl(
                    u16x8_extend_low_u8x16(v128_load64_zero(p01_buf.as_ptr().cast::<u64>())),
                    7,
                );
                let p10 = i16x8_shl(
                    u16x8_extend_low_u8x16(v128_load64_zero(p10_buf.as_ptr().cast::<u64>())),
                    7,
                );
                let p11 = i16x8_shl(
                    u16x8_extend_low_u8x16(v128_load64_zero(p11_buf.as_ptr().cast::<u64>())),
                    7,
                );
                let wx = v128_load(wx_buf.as_ptr().cast::<v128>());
                let wy = v128_load(wy_buf.as_ptr().cast::<v128>());

                let top = i16x8_add(p00, i16x8_q15mulr_sat(i16x8_sub(p01, p00), wx));
                let bot = i16x8_add(p10, i16x8_q15mulr_sat(i16x8_sub(p11, p10), wx));
                let val = i16x8_add(top, i16x8_q15mulr_sat(i16x8_sub(bot, top), wy));
                let rounded = u16x8_shr(i16x8_add(val, round64), 7);
                let out = u8x16_narrow_i16x8(rounded, zero);
                v128_store64_lane::<0>(out, dp.add(k).cast::<u64>());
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

/// WASM SIMD128 Q16 fixed-point affine interior bilinear kernel (3-channel BGR, 4 pixels / iter).
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch3_wasm(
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
        let round64 = i16x8_splat(64);
        let pack_rgb = u8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0);

        // SAFETY: `warp_affine_interior_bounds_valid::<3>` guarantees 6 readable bytes at `r0`
        // and `r1`, and `k + 4 <= count` guarantees 12 writable bytes (`u64` + `u32`) at `k * 3`.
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

                let p00_v = v128_load(p00_u32.as_ptr().cast::<v128>());
                let p01_v = v128_load(p01_u32.as_ptr().cast::<v128>());
                let p10_v = v128_load(p10_u32.as_ptr().cast::<v128>());
                let p11_v = v128_load(p11_u32.as_ptr().cast::<v128>());

                let p00_lo = i16x8_shl(u16x8_extend_low_u8x16(p00_v), 7);
                let p01_lo = i16x8_shl(u16x8_extend_low_u8x16(p01_v), 7);
                let p10_lo = i16x8_shl(u16x8_extend_low_u8x16(p10_v), 7);
                let p11_lo = i16x8_shl(u16x8_extend_low_u8x16(p11_v), 7);
                let wx_lo = i16x8(
                    wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[1], wx_arr[1], wx_arr[1],
                    wx_arr[1],
                );
                let wy_lo = i16x8(
                    wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[1], wy_arr[1], wy_arr[1],
                    wy_arr[1],
                );
                let top_lo = i16x8_add(p00_lo, i16x8_q15mulr_sat(i16x8_sub(p01_lo, p00_lo), wx_lo));
                let bot_lo = i16x8_add(p10_lo, i16x8_q15mulr_sat(i16x8_sub(p11_lo, p10_lo), wx_lo));
                let val_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(top_lo, i16x8_q15mulr_sat(i16x8_sub(bot_lo, top_lo), wy_lo)),
                        round64,
                    ),
                    7,
                );

                let p00_hi = i16x8_shl(u16x8_extend_high_u8x16(p00_v), 7);
                let p01_hi = i16x8_shl(u16x8_extend_high_u8x16(p01_v), 7);
                let p10_hi = i16x8_shl(u16x8_extend_high_u8x16(p10_v), 7);
                let p11_hi = i16x8_shl(u16x8_extend_high_u8x16(p11_v), 7);
                let wx_hi = i16x8(
                    wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[3], wx_arr[3], wx_arr[3],
                    wx_arr[3],
                );
                let wy_hi = i16x8(
                    wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[3], wy_arr[3], wy_arr[3],
                    wy_arr[3],
                );
                let top_hi = i16x8_add(p00_hi, i16x8_q15mulr_sat(i16x8_sub(p01_hi, p00_hi), wx_hi));
                let bot_hi = i16x8_add(p10_hi, i16x8_q15mulr_sat(i16x8_sub(p11_hi, p10_hi), wx_hi));
                let val_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(top_hi, i16x8_q15mulr_sat(i16x8_sub(bot_hi, top_hi), wy_hi)),
                        round64,
                    ),
                    7,
                );

                let rgba_4px = u8x16_narrow_i16x8(val_lo, val_hi);
                let packed = u8x16_swizzle(rgba_4px, pack_rgb);
                let out_ptr = dp.add(k * 3);
                v128_store64_lane::<0>(packed, out_ptr.cast::<u64>());
                v128_store32_lane::<2>(packed, out_ptr.add(8).cast::<u32>());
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

/// WASM SIMD128 Q16 fixed-point affine interior bilinear kernel (4-channel BGRA, 4 pixels / iter).
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch4_wasm(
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
        let round64 = i16x8_splat(64);

        // SAFETY: `warp_affine_interior_bounds_valid::<4>` guarantees 8 readable bytes at `r0`
        // and `r1`, and `k + 4 <= count` guarantees 16 writable bytes at `dp.add(k * 4)`.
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

                let p00_v = v128_load(p00_u32.as_ptr().cast::<v128>());
                let p01_v = v128_load(p01_u32.as_ptr().cast::<v128>());
                let p10_v = v128_load(p10_u32.as_ptr().cast::<v128>());
                let p11_v = v128_load(p11_u32.as_ptr().cast::<v128>());

                let p00_lo = i16x8_shl(u16x8_extend_low_u8x16(p00_v), 7);
                let p01_lo = i16x8_shl(u16x8_extend_low_u8x16(p01_v), 7);
                let p10_lo = i16x8_shl(u16x8_extend_low_u8x16(p10_v), 7);
                let p11_lo = i16x8_shl(u16x8_extend_low_u8x16(p11_v), 7);
                let wx_lo = i16x8(
                    wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[0], wx_arr[1], wx_arr[1], wx_arr[1],
                    wx_arr[1],
                );
                let wy_lo = i16x8(
                    wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[0], wy_arr[1], wy_arr[1], wy_arr[1],
                    wy_arr[1],
                );
                let top_lo = i16x8_add(p00_lo, i16x8_q15mulr_sat(i16x8_sub(p01_lo, p00_lo), wx_lo));
                let bot_lo = i16x8_add(p10_lo, i16x8_q15mulr_sat(i16x8_sub(p11_lo, p10_lo), wx_lo));
                let val_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(top_lo, i16x8_q15mulr_sat(i16x8_sub(bot_lo, top_lo), wy_lo)),
                        round64,
                    ),
                    7,
                );

                let p00_hi = i16x8_shl(u16x8_extend_high_u8x16(p00_v), 7);
                let p01_hi = i16x8_shl(u16x8_extend_high_u8x16(p01_v), 7);
                let p10_hi = i16x8_shl(u16x8_extend_high_u8x16(p10_v), 7);
                let p11_hi = i16x8_shl(u16x8_extend_high_u8x16(p11_v), 7);
                let wx_hi = i16x8(
                    wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[2], wx_arr[3], wx_arr[3], wx_arr[3],
                    wx_arr[3],
                );
                let wy_hi = i16x8(
                    wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[2], wy_arr[3], wy_arr[3], wy_arr[3],
                    wy_arr[3],
                );
                let top_hi = i16x8_add(p00_hi, i16x8_q15mulr_sat(i16x8_sub(p01_hi, p00_hi), wx_hi));
                let bot_hi = i16x8_add(p10_hi, i16x8_q15mulr_sat(i16x8_sub(p11_hi, p10_hi), wx_hi));
                let val_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(top_hi, i16x8_q15mulr_sat(i16x8_sub(bot_hi, top_hi), wy_hi)),
                        round64,
                    ),
                    7,
                );

                v128_store(
                    dp.add(k * 4).cast::<v128>(),
                    u8x16_narrow_i16x8(val_lo, val_hi),
                );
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

/// WASM SIMD128 3-way unsigned byte minimum `dst[i] = min(a[i], b[i], c[i])`, 16 bytes / iter.
pub(crate) fn morph_min3_u8_row_wasm(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut i = 0usize;
    if n >= 16 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pc = c.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable bytes in `a, b, c` and 16 writable bytes in `dst`.
        unsafe {
            while i + 16 <= n {
                let va = v128_load(pa.add(i).cast::<v128>());
                let vb = v128_load(pb.add(i).cast::<v128>());
                let vc = v128_load(pc.add(i).cast::<v128>());
                v128_store(dp.add(i).cast::<v128>(), u8x16_min(u8x16_min(va, vb), vc));
                i += 16;
            }
        }
    }
    if i < n {
        morph_min3_u8_row_scalar(&a[i..n], &b[i..n], &c[i..n], &mut dst[i..n]);
    }
}

/// WASM SIMD128 3-way unsigned byte maximum `dst[i] = max(a[i], b[i], c[i])`, 16 bytes / iter.
pub(crate) fn morph_max3_u8_row_wasm(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut i = 0usize;
    if n >= 16 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pc = c.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable bytes in `a, b, c` and 16 writable bytes in `dst`.
        unsafe {
            while i + 16 <= n {
                let va = v128_load(pa.add(i).cast::<v128>());
                let vb = v128_load(pb.add(i).cast::<v128>());
                let vc = v128_load(pc.add(i).cast::<v128>());
                v128_store(dp.add(i).cast::<v128>(), u8x16_max(u8x16_max(va, vb), vc));
                i += 16;
            }
        }
    }
    if i < n {
        morph_max3_u8_row_scalar(&a[i..n], &b[i..n], &c[i..n], &mut dst[i..n]);
    }
}

/// WASM SIMD128 in-place unsigned byte minimum accumulate `dst[i] = dst[i].min(src[i])`, 16 bytes / iter.
pub(crate) fn morph_min_acc_u8_row_wasm(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    if n >= 16 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable/writable bytes in `dst` and `src`.
        unsafe {
            while i + 16 <= n {
                let vd = v128_load(dp.add(i).cast::<v128>());
                let vs = v128_load(sp.add(i).cast::<v128>());
                v128_store(dp.add(i).cast::<v128>(), u8x16_min(vd, vs));
                i += 16;
            }
        }
    }
    if i < n {
        morph_min_acc_u8_row_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// WASM SIMD128 in-place unsigned byte maximum accumulate `dst[i] = dst[i].max(src[i])`, 16 bytes / iter.
pub(crate) fn morph_max_acc_u8_row_wasm(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    if n >= 16 {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` guarantees 16 readable/writable bytes in `dst` and `src`.
        unsafe {
            while i + 16 <= n {
                let vd = v128_load(dp.add(i).cast::<v128>());
                let vs = v128_load(sp.add(i).cast::<v128>());
                v128_store(dp.add(i).cast::<v128>(), u8x16_max(vd, vs));
                i += 16;
            }
        }
    }
    if i < n {
        morph_max_acc_u8_row_scalar(&mut dst[i..n], &src[i..n]);
    }
}
