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
    gaussian_3tap_row_scalar, gaussian_5tap_row_scalar, resize_bilinear_vert_row_scalar,
    sobel_3x3_interior_row_scalar, swap_rb_row_scalar, HSV_HALF_I32, HSV_HDIV_LUT, HSV_SDIV_LUT,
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

/// WASM SIMD128 Q24 bilinear vertical blend, 4 elements / iter.
pub(crate) fn resize_bilinear_vert_row_wasm(
    top: &[u32],
    bot: &[u32],
    dst: &mut [u8],
    inv_wy: u32,
    wy: u32,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    let mut i = 0usize;

    if n >= 4 {
        let v_inv = u32x4_splat(inv_wy);
        let v_wy = u32x4_splat(wy);
        let v_bias = u32x4_splat(1 << 23);
        let tp = top.as_ptr();
        let bp = bot.as_ptr();

        // SAFETY: `i + 4 <= n` guarantees 4 readable `u32` elements in `top` and `bot`.
        unsafe {
            while i + 4 <= n {
                let t = v128_load(tp.add(i).cast::<v128>());
                let b = v128_load(bp.add(i).cast::<v128>());
                let acc = i32x4_add(i32x4_add(i32x4_mul(t, v_inv), i32x4_mul(b, v_wy)), v_bias);
                let res = u32x4_shr(acc, 24);
                dst[i] = u32x4_extract_lane::<0>(res) as u8;
                dst[i + 1] = u32x4_extract_lane::<1>(res) as u8;
                dst[i + 2] = u32x4_extract_lane::<2>(res) as u8;
                dst[i + 3] = u32x4_extract_lane::<3>(res) as u8;
                i += 4;
            }
        }
    }

    if i < n {
        resize_bilinear_vert_row_scalar(&top[i..n], &bot[i..n], &mut dst[i..n], inv_wy, wy);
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
