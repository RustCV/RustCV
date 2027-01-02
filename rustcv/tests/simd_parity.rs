//! End-to-end cross-architecture SIMD parity integration test suite.
//!
//! Validates that every SIMD-accelerated operator (`cvt_color_into`, `resize_into`,
//! `gaussian_blur_into`, `box_blur_into`, `sobel_into`) matches independent pure-scalar
//! reference implementations within strict rounding bounds (`max_abs_diff <= 1 LSB` vs `f64`,
//! and bit-exact `0 LSB` vs fixed-point integer reference) across SIMD lane boundaries
//! (`1..=257`), multi-channel layouts, and `0xA5`-padded strided source buffers.

use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::core::simd_backend;
use rustcv::core::types::Scalar;
use rustcv::imgproc::{
    box_blur_into, calc_hist_channel_into, calc_hist_into, cvt_color_into, equalize_hist_into,
    gaussian_blur_into, get_rotation_matrix_2d, pyr_down_into, pyr_up_into, resize_into,
    sobel_into, warp_affine_into, BlurKernel, BorderMode, ColorConversionCode, Interpolation,
};

const PAD_SENTINEL: u8 = 0xA5;

fn make_strided_pattern(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
    let ch = usize::from(channels);
    let packed = (cols as usize) * ch;
    let step = packed + extra_pad;
    let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for k in 0..ch {
                let v = ((r * 31 + c * 17 + k * 73 + (r ^ c) * 13) & 0xFF) as u8;
                data[r * step + c * ch + k] = v;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

fn max_abs_diff(a: &Mat, b: &Mat) -> u8 {
    assert_eq!((a.rows, a.cols, a.channels), (b.rows, b.cols, b.channels));
    let mut max_d = 0u8;
    for r in 0..a.rows {
        for (&x, &y) in a.row_bytes(r).iter().zip(b.row_bytes(r).iter()) {
            max_d = max_d.max(x.abs_diff(y));
        }
    }
    max_d
}

#[test]
fn simd_backend_is_well_formed() {
    let backend = simd_backend();
    assert!(matches!(
        backend,
        "avx2" | "neon" | "wasm-simd128" | "scalar" | "rvv"
    ));
}

#[test]
fn simd_parity_cvt_color_across_lane_boundaries_and_strides() {
    let mut dst = Mat::empty();
    for &cols in &[
        1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 131,
    ] {
        let bgr = make_strided_pattern(7, cols, 3, 11);
        let bgra = make_strided_pattern(7, cols, 4, 9);

        // BgrToRgb / RgbToBgr (0 LSB exact)
        for code in [ColorConversionCode::BgrToRgb, ColorConversionCode::RgbToBgr] {
            cvt_color_into(&bgr, &mut dst, code).unwrap();
            for r in 0..bgr.rows {
                let s = bgr.row_bytes(r);
                let d = dst.row_bytes(r);
                for c in 0..cols as usize {
                    assert_eq!(d[c * 3], s[c * 3 + 2]);
                    assert_eq!(d[c * 3 + 1], s[c * 3 + 1]);
                    assert_eq!(d[c * 3 + 2], s[c * 3]);
                }
            }
        }

        // BgrToGray (0 LSB exact against Q8 BT.601 formula)
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToGray).unwrap();
        for r in 0..bgr.rows {
            let s = bgr.row_bytes(r);
            let d = dst.row_bytes(r);
            for c in 0..cols as usize {
                let expected = ((29 * u32::from(s[c * 3])
                    + 150 * u32::from(s[c * 3 + 1])
                    + 77 * u32::from(s[c * 3 + 2])
                    + 128)
                    >> 8) as u8;
                assert_eq!(d[c], expected, "BgrToGray parity mismatch at cols={cols}");
            }
        }

        // BgraToBgr (0 LSB exact)
        cvt_color_into(&bgra, &mut dst, ColorConversionCode::BgraToBgr).unwrap();
        for r in 0..bgra.rows {
            let s = bgra.row_bytes(r);
            let d = dst.row_bytes(r);
            for c in 0..cols as usize {
                assert_eq!(&d[c * 3..c * 3 + 3], &s[c * 4..c * 4 + 3]);
            }
        }

        // BgrToBgra (0 LSB exact)
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToBgra).unwrap();
        for r in 0..bgr.rows {
            let s = bgr.row_bytes(r);
            let d = dst.row_bytes(r);
            for c in 0..cols as usize {
                assert_eq!(&d[c * 4..c * 4 + 3], &s[c * 3..c * 3 + 3]);
                assert_eq!(d[c * 4 + 3], 255);
            }
        }

        // BgrToHsv (0 LSB exact against exact integer reference)
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToHsv).unwrap();
        for r in 0..bgr.rows {
            let s = bgr.row_bytes(r);
            let d = dst.row_bytes(r);
            for c in 0..cols as usize {
                let b = s[c * 3];
                let g = s[c * 3 + 1];
                let r_ch = s[c * 3 + 2];
                let max_val = r_ch.max(g).max(b);
                let min_val = r_ch.min(g).min(b);
                let delta = max_val - min_val;
                let exp_s = (u32::from(delta) * 255 + u32::from(max_val) / 2)
                    .checked_div(u32::from(max_val))
                    .unwrap_or(0) as u8;
                let delta_i32 = i32::from(delta);
                let half_delta = delta_i32 / 2;
                let (base, diff) = if max_val == r_ch {
                    (0i32, i32::from(g) - i32::from(b))
                } else if max_val == g {
                    (60i32, i32::from(b) - i32::from(r_ch))
                } else {
                    (120i32, i32::from(r_ch) - i32::from(g))
                };
                let num = 30 * diff;
                let rounded = if num >= 0 {
                    num + half_delta
                } else {
                    num - half_delta
                };
                let exp_h = rounded
                    .checked_div(delta_i32)
                    .map_or(0, |q| (base + q).rem_euclid(180)) as u8;
                assert_eq!(
                    [d[c * 3], d[c * 3 + 1], d[c * 3 + 2]],
                    [exp_h, exp_s, max_val],
                    "BgrToHsv parity mismatch at cols={cols}, r={r}, c={c}"
                );
            }
        }
    }
}

#[test]
fn simd_parity_resize_bilinear_within_1_lsb_of_f64_reference() {
    let mut dst = Mat::empty();
    for channels in [1u8, 3u8, 4u8] {
        let ch = usize::from(channels);
        let src = make_strided_pattern(29, 37, channels, 13);

        // Cover 1:1 horizontal (dst_w == 37), 2:1 horizontal (src_w == 2 * dst_w via 64->32),
        // downscale, upscale (heavy 2-row cache reuse), prime sizes, and > X_TILE=128
        for &(dst_w, dst_h) in &[
            (1, 1),
            (15, 11),
            (16, 16),
            (33, 41),
            (37, 53),
            (37, 17),
            (71, 63),
            (145, 73),
        ] {
            resize_into(&src, &mut dst, dst_w, dst_h, Interpolation::Bilinear).unwrap();

            let mut ref_mat = Mat::try_new(dst_h, dst_w, channels).unwrap();
            let sx_scale = f64::from(src.cols) / f64::from(dst_w);
            let sy_scale = f64::from(src.rows) / f64::from(dst_h);
            for dy in 0..dst_h {
                let sy =
                    ((f64::from(dy) + 0.5) * sy_scale - 0.5).clamp(0.0, f64::from(src.rows - 1));
                let y0 = sy.floor() as i32;
                let y1 = (y0 + 1).min(src.rows - 1);
                let wy = sy - f64::from(y0);
                let r0 = src.row_bytes(y0);
                let r1 = src.row_bytes(y1);
                let drow = ref_mat.row_bytes_mut(dy);

                for dx in 0..dst_w {
                    let sx = ((f64::from(dx) + 0.5) * sx_scale - 0.5)
                        .clamp(0.0, f64::from(src.cols - 1));
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min((src.cols - 1) as usize);
                    let wx = sx - (x0 as f64);
                    for k in 0..ch {
                        let top = f64::from(r0[x0 * ch + k]) * (1.0 - wx)
                            + f64::from(r0[x1 * ch + k]) * wx;
                        let bot = f64::from(r1[x0 * ch + k]) * (1.0 - wx)
                            + f64::from(r1[x1 * ch + k]) * wx;
                        drow[(dx as usize) * ch + k] =
                            (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }

            let diff = max_abs_diff(&dst, &ref_mat);
            assert!(
                diff <= 1,
                "resize_bilinear parity diff={diff} > 1 LSB for {channels}ch -> {dst_w}x{dst_h}"
            );
        }

        // Exact 2:1 horizontal decimation fast path (`src.cols == 2 * dst_w`) across prime/SIMD widths
        for &(src_w, src_h, dst_w, dst_h) in
            &[(64, 29, 32, 41), (130, 31, 65, 19), (34, 17, 17, 23)]
        {
            let src2 = make_strided_pattern(src_h, src_w, channels, 11);
            resize_into(&src2, &mut dst, dst_w, dst_h, Interpolation::Bilinear).unwrap();

            let mut ref_mat = Mat::try_new(dst_h, dst_w, channels).unwrap();
            let sy_scale = f64::from(src_h) / f64::from(dst_h);
            for dy in 0..dst_h {
                let sy = ((f64::from(dy) + 0.5) * sy_scale - 0.5).clamp(0.0, f64::from(src_h - 1));
                let y0 = sy.floor() as i32;
                let y1 = (y0 + 1).min(src_h - 1);
                let wy = sy - f64::from(y0);
                let r0 = src2.row_bytes(y0);
                let r1 = src2.row_bytes(y1);
                let drow = ref_mat.row_bytes_mut(dy);
                for dx in 0..dst_w as usize {
                    for k in 0..ch {
                        let top = 0.5
                            * (f64::from(r0[(dx * 2) * ch + k])
                                + f64::from(r0[(dx * 2 + 1) * ch + k]));
                        let bot = 0.5
                            * (f64::from(r1[(dx * 2) * ch + k])
                                + f64::from(r1[(dx * 2 + 1) * ch + k]));
                        drow[dx * ch + k] =
                            (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            let diff = max_abs_diff(&dst, &ref_mat);
            assert!(
                diff <= 1,
                "resize_bilinear 2:1 parity diff={diff} > 1 LSB for {channels}ch {src_w}x{src_h}->{dst_w}x{dst_h}"
            );
        }

        // Ultra-wide `region_w > 2048` fallback (general & 2:1) + exact constant preservation
        let mut const_src = Mat::try_new(5, 2100, channels).unwrap();
        const_src.data.fill(173);
        resize_into(&const_src, &mut dst, 2105, 7, Interpolation::Bilinear).unwrap();
        assert!(
            dst.data.iter().all(|&v| v == 173),
            "constant image drifted on >2048 general resize"
        );
        resize_into(&const_src, &mut dst, 2100, 7, Interpolation::Bilinear).unwrap();
        assert!(
            dst.data.iter().all(|&v| v == 173),
            "constant image drifted on >2048 1:1 resize"
        );
        let mut const_2x = Mat::try_new(5, 4200, channels).unwrap();
        const_2x.data.fill(91);
        resize_into(&const_2x, &mut dst, 2100, 7, Interpolation::Bilinear).unwrap();
        assert!(
            dst.data.iter().all(|&v| v == 91),
            "constant image drifted on >2048 2:1 resize"
        );
    }
}

#[test]
fn simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference() {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for channels in [1u8, 3u8, 4u8] {
        let ch = usize::from(channels);
        for &(rows, cols) in &[
            (1, 1),
            (1, 19),
            (2, 33),
            (3, 31),
            (4, 32),
            (5, 63),
            (6, 64),
            (7, 65),
            (13, 1),
            (13, 2),
            (13, 3),
            (13, 4),
            (13, 5),
            (13, 16),
            (13, 19),
            (13, 35),
            (13, 67),
        ] {
            let src = make_strided_pattern(rows, cols, channels, 7);

            // 1. Gaussian 3x3 & 5x5 exact separable scalar reference
            for (kernel, weights, bias, shift) in [
                (BlurKernel::Size3, &[1u32, 2, 1][..], 2u32, 2u32),
                (BlurKernel::Size5, &[1u32, 4, 6, 4, 1][..], 8u32, 4u32),
            ] {
                let rad = (weights.len() / 2) as i32;
                gaussian_blur_into(&src, &mut dst, kernel, &mut scratch).unwrap();

                let mut tmp = Mat::try_new(src.rows, src.cols, channels).unwrap();
                for r in 0..src.rows {
                    let srow = src.row_bytes(r);
                    let trow = tmp.row_bytes_mut(r);
                    for c in 0..src.cols {
                        for k in 0..ch {
                            let mut acc = 0u32;
                            for (wi, &w) in weights.iter().enumerate() {
                                let sc = (c + wi as i32 - rad).clamp(0, src.cols - 1) as usize;
                                acc += w * u32::from(srow[sc * ch + k]);
                            }
                            trow[(c as usize) * ch + k] = ((acc + bias) >> shift) as u8;
                        }
                    }
                }
                let mut expected = Mat::try_new(src.rows, src.cols, channels).unwrap();
                for r in 0..src.rows {
                    let drow = expected.row_bytes_mut(r);
                    for c in 0..src.cols as usize {
                        for k in 0..ch {
                            let mut acc = 0u32;
                            for (wi, &w) in weights.iter().enumerate() {
                                let sr = (r + wi as i32 - rad).clamp(0, src.rows - 1);
                                acc += w * u32::from(tmp.row_bytes(sr)[c * ch + k]);
                            }
                            drow[c * ch + k] = ((acc + bias) >> shift) as u8;
                        }
                    }
                }
                assert_eq!(
                    max_abs_diff(&dst, &expected),
                    0,
                    "gaussian {kernel:?} parity mismatch for {channels}ch cols={cols}"
                );
            }

            // 2. Box blur: test both SIMD u32 fast path (ksize=5, 255) and u64 fallback (ksize=257)
            for &ksize in &[5i32, 255i32, 257i32] {
                box_blur_into(&src, &mut dst, ksize, &mut scratch).unwrap();
                let rad = ksize / 2;
                let k_u64 = ksize as u64;
                let half = (ksize / 2) as u64;

                let mut tmp = Mat::try_new(src.rows, src.cols, channels).unwrap();
                for r in 0..src.rows {
                    let srow = src.row_bytes(r);
                    let trow = tmp.row_bytes_mut(r);
                    for c in 0..src.cols {
                        for k in 0..ch {
                            let mut acc = 0u64;
                            for d in -rad..=rad {
                                let sc = (c + d).clamp(0, src.cols - 1) as usize;
                                acc += u64::from(srow[sc * ch + k]);
                            }
                            trow[(c as usize) * ch + k] = ((acc + half) / k_u64) as u8;
                        }
                    }
                }
                let mut expected = Mat::try_new(src.rows, src.cols, channels).unwrap();
                for r in 0..src.rows {
                    let drow = expected.row_bytes_mut(r);
                    for c in 0..src.cols as usize {
                        for k in 0..ch {
                            let mut acc = 0u64;
                            for d in -rad..=rad {
                                let sr = (r + d).clamp(0, src.rows - 1);
                                acc += u64::from(tmp.row_bytes(sr)[c * ch + k]);
                            }
                            drow[c * ch + k] = ((acc + half) / k_u64) as u8;
                        }
                    }
                }
                assert_eq!(
                    max_abs_diff(&dst, &expected),
                    0,
                    "box_blur ksize={ksize} parity mismatch for {channels}ch cols={cols}"
                );
            }
        }
    }

    // 3. Sobel 3x3 across SIMD lane edges
    for &cols in &[1, 2, 3, 17, 18, 19, 34, 65, 131] {
        let gray = make_strided_pattern(11, cols, 1, 13);
        sobel_into(&gray, &mut dst).unwrap();

        let mut expected = Mat::try_new(gray.rows, gray.cols, 1).unwrap();
        for r in 0..gray.rows {
            let t = gray.row_bytes((r - 1).max(0));
            let m = gray.row_bytes(r);
            let b = gray.row_bytes((r + 1).min(gray.rows - 1));
            let drow = expected.row_bytes_mut(r);
            for c in 0..gray.cols {
                let cl = (c - 1).max(0) as usize;
                let cc = c as usize;
                let cr = (c + 1).min(gray.cols - 1) as usize;
                let gx = (i32::from(t[cr]) + 2 * i32::from(m[cr]) + i32::from(b[cr]))
                    - (i32::from(t[cl]) + 2 * i32::from(m[cl]) + i32::from(b[cl]));
                let gy = (i32::from(b[cl]) + 2 * i32::from(b[cc]) + i32::from(b[cr]))
                    - (i32::from(t[cl]) + 2 * i32::from(t[cc]) + i32::from(t[cr]));
                drow[cc] = (gx.abs() + gy.abs()).min(255) as u8;
            }
        }
        assert_eq!(
            max_abs_diff(&dst, &expected),
            0,
            "sobel parity mismatch at cols={cols}"
        );
    }

    // 4. Ultra-wide gaussian_blur ScratchBuf fallback (`row_bytes = 3000 * 3 = 9000 > 8192`)
    let wide_bgr = make_strided_pattern(7, 3000, 3, 11);
    for (kernel, weights, bias, shift) in [
        (BlurKernel::Size3, &[1u32, 2, 1][..], 2u32, 2u32),
        (BlurKernel::Size5, &[1u32, 4, 6, 4, 1][..], 8u32, 4u32),
    ] {
        let rad = (weights.len() / 2) as i32;
        gaussian_blur_into(&wide_bgr, &mut dst, kernel, &mut scratch).unwrap();
        // Verify border + interior sample columns across all rows against exact 2-pass scalar ref
        let mut tmp_rows = vec![vec![0u8; 3000 * 3]; wide_bgr.rows as usize];
        for r in 0..wide_bgr.rows {
            let srow = wide_bgr.row_bytes(r);
            let trow = &mut tmp_rows[r as usize];
            for c in 0..wide_bgr.cols {
                for k in 0..3usize {
                    let mut acc = 0u32;
                    for (wi, &w) in weights.iter().enumerate() {
                        let sc = (c + wi as i32 - rad).clamp(0, wide_bgr.cols - 1) as usize;
                        acc += w * u32::from(srow[sc * 3 + k]);
                    }
                    trow[(c as usize) * 3 + k] = ((acc + bias) >> shift) as u8;
                }
            }
        }
        for r in 0..wide_bgr.rows {
            let drow = dst.row_bytes(r);
            for c in [0usize, 1, 2, 31, 32, 33, 64, 1500, 2997, 2998, 2999] {
                for k in 0..3usize {
                    let mut acc = 0u32;
                    for (wi, &w) in weights.iter().enumerate() {
                        let sr = (r + wi as i32 - rad).clamp(0, wide_bgr.rows - 1) as usize;
                        acc += w * u32::from(tmp_rows[sr][c * 3 + k]);
                    }
                    assert_eq!(
                        drow[c * 3 + k],
                        ((acc + bias) >> shift) as u8,
                        "wide gaussian {kernel:?} mismatch at ({r},{c},{k})"
                    );
                }
            }
        }
    }
}

#[test]
fn simd_parity_pyramid_down_and_up_exact_across_lane_boundaries_and_wide_fallback() {
    const W: [u32; 5] = [1, 4, 6, 4, 1];
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for channels in [1u8, 3u8, 4u8] {
        let ch = usize::from(channels);
        for &(rows, cols) in &[
            (1, 1),
            (1, 17),
            (7, 1),
            (5, 5),
            (7, 15),
            (8, 16),
            (9, 17),
            (11, 23),
            (13, 32),
            (13, 33),
            (11, 65),
            (9, 131),
        ] {
            let src = make_strided_pattern(rows, cols, channels, 11);

            // 1. pyr_down exact 0-LSB 2D reference
            pyr_down_into(&src, &mut dst, &mut scratch).unwrap();
            let dst_rows = (rows + 1) / 2;
            let dst_cols = (cols + 1) / 2;
            let mut expected_down = Mat::try_new(dst_rows, dst_cols, channels).unwrap();
            for dr in 0..dst_rows {
                for dc in 0..dst_cols {
                    let drow = expected_down.row_bytes_mut(dr);
                    for k in 0..ch {
                        let mut sum = 0u32;
                        for (ky, &wy) in W.iter().enumerate() {
                            let sr = (dr * 2 + ky as i32 - 2).clamp(0, rows - 1);
                            let srow = src.row_bytes(sr);
                            for (kx, &wx) in W.iter().enumerate() {
                                let sc = (dc * 2 + kx as i32 - 2).clamp(0, cols - 1) as usize;
                                sum += wy * wx * u32::from(srow[sc * ch + k]);
                            }
                        }
                        drow[(dc as usize) * ch + k] = ((sum + 128) >> 8) as u8;
                    }
                }
            }
            assert_eq!(
                max_abs_diff(&dst, &expected_down),
                0,
                "pyr_down parity mismatch for {channels}ch {rows}x{cols}"
            );

            // 2. pyr_up exact 0-LSB 2D reference
            pyr_up_into(&src, &mut dst, &mut scratch).unwrap();
            let up_rows = rows * 2;
            let up_cols = cols * 2;
            let mut expected_up = Mat::try_new(up_rows, up_cols, channels).unwrap();
            for dr in 0..up_rows {
                for dc in 0..up_cols {
                    let drow = expected_up.row_bytes_mut(dr);
                    for k in 0..ch {
                        let mut sum = 0u32;
                        for (ky, &wy) in W.iter().enumerate() {
                            let uy = dr + ky as i32 - 2;
                            if uy.rem_euclid(2) != 0 {
                                continue;
                            }
                            let sr = uy.div_euclid(2).clamp(0, rows - 1);
                            let srow = src.row_bytes(sr);
                            for (kx, &wx) in W.iter().enumerate() {
                                let ux = dc + kx as i32 - 2;
                                if ux.rem_euclid(2) != 0 {
                                    continue;
                                }
                                let sc = ux.div_euclid(2).clamp(0, cols - 1) as usize;
                                sum += wy * wx * u32::from(srow[sc * ch + k]);
                            }
                        }
                        drow[(dc as usize) * ch + k] = ((sum + 32) >> 6) as u8;
                    }
                }
            }
            assert_eq!(
                max_abs_diff(&dst, &expected_up),
                0,
                "pyr_up parity mismatch for {channels}ch {rows}x{cols}"
            );
        }
    }

    // 3. Ultra-wide ScratchBuf fallback (`row_elems > 4096`):
    //    - pyr_down: 5 x 2800 BGR -> dst_cols = 1400, row_elems = 4200 > 4096
    //    - pyr_up:   5 x 700  BGR -> dst_cols = 1400, row_elems = 4200 > 4096
    let wide_down = make_strided_pattern(5, 2800, 3, 13);
    pyr_down_into(&wide_down, &mut dst, &mut scratch).unwrap();
    assert_eq!((dst.rows, dst.cols, dst.channels), (3, 1400, 3));
    for dr in 0..dst.rows {
        for dc in [0i32, 1, 17, 699, 1398, 1399] {
            for k in 0..3usize {
                let mut sum = 0u32;
                for (ky, &wy) in W.iter().enumerate() {
                    let sr = (dr * 2 + ky as i32 - 2).clamp(0, wide_down.rows - 1);
                    let srow = wide_down.row_bytes(sr);
                    for (kx, &wx) in W.iter().enumerate() {
                        let sc = (dc * 2 + kx as i32 - 2).clamp(0, wide_down.cols - 1) as usize;
                        sum += wy * wx * u32::from(srow[sc * 3 + k]);
                    }
                }
                assert_eq!(
                    dst.row_bytes(dr)[(dc as usize) * 3 + k],
                    ((sum + 128) >> 8) as u8,
                    "wide pyr_down mismatch at ({dr},{dc},{k})"
                );
            }
        }
    }

    let wide_up = make_strided_pattern(5, 700, 3, 13);
    pyr_up_into(&wide_up, &mut dst, &mut scratch).unwrap();
    assert_eq!((dst.rows, dst.cols, dst.channels), (10, 1400, 3));
    for dr in 0..dst.rows {
        for dc in [0i32, 1, 2, 33, 699, 1398, 1399] {
            for k in 0..3usize {
                let mut sum = 0u32;
                for (ky, &wy) in W.iter().enumerate() {
                    let uy = dr + ky as i32 - 2;
                    if uy.rem_euclid(2) != 0 {
                        continue;
                    }
                    let sr = uy.div_euclid(2).clamp(0, wide_up.rows - 1);
                    let srow = wide_up.row_bytes(sr);
                    for (kx, &wx) in W.iter().enumerate() {
                        let ux = dc + kx as i32 - 2;
                        if ux.rem_euclid(2) != 0 {
                            continue;
                        }
                        let sc = ux.div_euclid(2).clamp(0, wide_up.cols - 1) as usize;
                        sum += wy * wx * u32::from(srow[sc * 3 + k]);
                    }
                }
                assert_eq!(
                    dst.row_bytes(dr)[(dc as usize) * 3 + k],
                    ((sum + 32) >> 6) as u8,
                    "wide pyr_up mismatch at ({dr},{dc},{k})"
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopeKind {
    UnsafeFn,
    SafeFn,
    UnsafeBlock,
    Other,
}

fn find_unwrapped_avx2_helper_calls(source: &str, helpers: &[&str]) -> Vec<(usize, String)> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut idx = 0usize;
    let mut line = 1usize;

    let mut scope_stack: Vec<ScopeKind> = Vec::new();
    let mut prev_ident: Option<String> = None;
    let mut pending_unsafe = false;
    let mut pending_fn: Option<ScopeKind> = None;
    let mut violations = Vec::new();

    while idx < len {
        let b = bytes[idx];

        // Track newlines.
        if b == b'\n' {
            line += 1;
            idx += 1;
            continue;
        }

        // Skip whitespace.
        if b.is_ascii_whitespace() {
            idx += 1;
            continue;
        }

        // Line comment `//...`
        if b == b'/' && idx + 1 < len && bytes[idx + 1] == b'/' {
            idx += 2;
            while idx < len && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }

        // Block comment `/* ... */` (supports nesting).
        if b == b'/' && idx + 1 < len && bytes[idx + 1] == b'*' {
            idx += 2;
            let mut depth = 1usize;
            while idx < len && depth > 0 {
                if bytes[idx] == b'\n' {
                    line += 1;
                    idx += 1;
                } else if bytes[idx] == b'/' && idx + 1 < len && bytes[idx + 1] == b'*' {
                    depth += 1;
                    idx += 2;
                } else if bytes[idx] == b'*' && idx + 1 < len && bytes[idx + 1] == b'/' {
                    depth -= 1;
                    idx += 2;
                } else {
                    idx += 1;
                }
            }
            continue;
        }

        // String literal `"..."` (and byte string `b"..."`).
        if b == b'"' {
            idx += 1;
            while idx < len {
                if bytes[idx] == b'\\' {
                    idx += 2;
                } else if bytes[idx] == b'"' {
                    idx += 1;
                    break;
                } else {
                    if bytes[idx] == b'\n' {
                        line += 1;
                    }
                    idx += 1;
                }
            }
            prev_ident = None;
            pending_unsafe = false;
            continue;
        }

        // Raw string literal `r"..."` or `r#"..."#`.
        if (b == b'r' || b == b'b')
            && idx + 1 < len
            && (bytes[idx + 1] == b'"' || bytes[idx + 1] == b'#')
        {
            let mut look = idx + 1;
            let mut hashes = 0usize;
            while look < len && bytes[look] == b'#' {
                hashes += 1;
                look += 1;
            }
            if look < len && bytes[look] == b'"' {
                idx = look + 1;
                while idx < len {
                    if bytes[idx] == b'\n' {
                        line += 1;
                        idx += 1;
                    } else if bytes[idx] == b'"' {
                        let mut h = 0usize;
                        while h < hashes && idx + 1 + h < len && bytes[idx + 1 + h] == b'#' {
                            h += 1;
                        }
                        if h == hashes {
                            idx += 1 + hashes;
                            break;
                        }
                        idx += 1;
                    } else {
                        idx += 1;
                    }
                }
                prev_ident = None;
                pending_unsafe = false;
                continue;
            }
        }

        // Char literal `'x'` or `'\x'` (distinguished from lifetime `'a`).
        if b == b'\'' && idx + 1 < len {
            if bytes[idx + 1] == b'\\' {
                idx += 2;
                while idx < len && bytes[idx] != b'\'' && bytes[idx] != b'\n' {
                    idx += 1;
                }
                if idx < len && bytes[idx] == b'\'' {
                    idx += 1;
                }
                prev_ident = None;
                pending_unsafe = false;
                continue;
            } else if idx + 2 < len && bytes[idx + 2] == b'\'' {
                idx += 3;
                prev_ident = None;
                pending_unsafe = false;
                continue;
            }
        }

        // Identifiers / keywords.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = idx;
            let ident_line = line;
            idx += 1;
            while idx < len && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_') {
                idx += 1;
            }
            let ident = &source[start..idx];

            if ident == "unsafe" {
                pending_unsafe = true;
                prev_ident = Some(ident.to_string());
                continue;
            }

            if ident == "fn" {
                pending_fn = Some(if pending_unsafe {
                    ScopeKind::UnsafeFn
                } else {
                    ScopeKind::SafeFn
                });
                pending_unsafe = false;
                prev_ident = Some(ident.to_string());
                continue;
            }

            pending_unsafe = false;

            if helpers.contains(&ident) && prev_ident.as_deref() != Some("fn") {
                // Confirm this is a call expression by checking next non-ws/non-comment token is `(`.
                let mut look = idx;
                while look < len {
                    let lb = bytes[look];
                    if lb.is_ascii_whitespace() {
                        look += 1;
                    } else if lb == b'/' && look + 1 < len && bytes[look + 1] == b'/' {
                        look += 2;
                        while look < len && bytes[look] != b'\n' {
                            look += 1;
                        }
                    } else if lb == b'/' && look + 1 < len && bytes[look + 1] == b'*' {
                        look += 2;
                        let mut depth = 1usize;
                        while look < len && depth > 0 {
                            if bytes[look] == b'/' && look + 1 < len && bytes[look + 1] == b'*' {
                                depth += 1;
                                look += 2;
                            } else if bytes[look] == b'*'
                                && look + 1 < len
                                && bytes[look + 1] == b'/'
                            {
                                depth -= 1;
                                look += 2;
                            } else {
                                look += 1;
                            }
                        }
                    } else {
                        break;
                    }
                }
                if look < len && bytes[look] == b'(' {
                    // Check if the innermost function scope is `UnsafeFn` and no `UnsafeBlock`
                    // wraps this call inside that `UnsafeFn`.
                    let mut inside_unsafe_block = false;
                    let mut bare_in_unsafe_fn = false;
                    for &kind in scope_stack.iter().rev() {
                        match kind {
                            ScopeKind::UnsafeBlock => {
                                inside_unsafe_block = true;
                            }
                            ScopeKind::UnsafeFn => {
                                bare_in_unsafe_fn = !inside_unsafe_block;
                                break;
                            }
                            ScopeKind::SafeFn => break,
                            ScopeKind::Other => {}
                        }
                    }
                    if bare_in_unsafe_fn {
                        violations.push((ident_line, ident.to_string()));
                    }
                }
            }

            prev_ident = Some(ident.to_string());
            continue;
        }

        // Braces track lexical scope nesting.
        if b == b'{' {
            let kind = if let Some(fn_kind) = pending_fn.take() {
                fn_kind
            } else if pending_unsafe {
                pending_unsafe = false;
                ScopeKind::UnsafeBlock
            } else {
                ScopeKind::Other
            };
            scope_stack.push(kind);
            prev_ident = None;
            idx += 1;
            continue;
        }

        if b == b'}' {
            scope_stack.pop();
            pending_unsafe = false;
            prev_ident = None;
            idx += 1;
            continue;
        }

        pending_unsafe = false;
        prev_ident = None;
        idx += 1;
    }

    violations
}

#[test]
fn avx2_helpers_wrapped_in_unsafe_blocks_for_edition_2024() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let targets = [
        manifest_dir.join("src/simd/avx2.rs"),
        manifest_dir.join("../rustcv-camera/src/simd/avx2.rs"),
    ];
    let helpers = [
        "pack_u32x8_to_u8x8",
        "pack_i32x8_to_u8x8",
        "yuv8_to_bgr24_store",
    ];

    let mut checked_any = false;
    let mut all_violations = Vec::new();

    for path in &targets {
        let Ok(source) = std::fs::read_to_string(path) else {
            // Skip cleanly when relative source paths are absent (e.g., packaged crate tarball).
            continue;
        };
        checked_any = true;
        for (line, ident) in find_unwrapped_avx2_helper_calls(&source, &helpers) {
            all_violations.push(format!(
                "{}:{line}: bare call to `{ident}` outside `unsafe {{ ... }}`",
                path.display()
            ));
        }
    }

    if !checked_any {
        return;
    }

    assert!(
        all_violations.is_empty(),
        "Edition 2024 `unsafe_op_in_unsafe_fn` violations found:\n{}",
        all_violations.join("\n")
    );
}

#[test]
fn simd_parity_warp_affine_interior_clipping_and_q16_matches_f64_reference() {
    fn ref_warp_affine_f64(
        src: &Mat,
        m: &[f64; 6],
        dst_w: i32,
        dst_h: i32,
        border: BorderMode,
    ) -> Mat {
        let ch = usize::from(src.channels);
        let det = m[0] * m[4] - m[1] * m[3];
        let inv00 = m[4] / det;
        let inv01 = -m[1] / det;
        let inv10 = -m[3] / det;
        let inv11 = m[0] / det;
        let inv_tx = -(inv00 * m[2] + inv01 * m[5]);
        let inv_ty = -(inv10 * m[2] + inv11 * m[5]);
        let bpx = match border {
            BorderMode::Constant(s) => [s.v0, s.v1, s.v2, 255],
            BorderMode::Replicate => [0, 0, 0, 0],
        };
        let mut out = Mat::try_new(dst_h, dst_w, src.channels).unwrap();
        for dy in 0..dst_h {
            let drow = out.row_bytes_mut(dy);
            for dx in 0..dst_w {
                let sx = inv00 * f64::from(dx) + inv01 * f64::from(dy) + inv_tx;
                let sy = inv10 * f64::from(dx) + inv11 * f64::from(dy) + inv_ty;
                let dst_px = &mut drow[(dx as usize) * ch..(dx as usize + 1) * ch];
                match border {
                    BorderMode::Replicate => {
                        let cx = sx.clamp(0.0, f64::from(src.cols - 1));
                        let cy = sy.clamp(0.0, f64::from(src.rows - 1));
                        let x0 = cx.floor() as i32;
                        let y0 = cy.floor() as i32;
                        let x1 = (x0 + 1).min(src.cols - 1);
                        let y1 = (y0 + 1).min(src.rows - 1);
                        let wx = cx - f64::from(x0);
                        let wy = cy - f64::from(y0);
                        let r0 = src.row_bytes(y0);
                        let r1 = src.row_bytes(y1);
                        for (c, o) in dst_px.iter_mut().enumerate() {
                            let v00 = f64::from(r0[(x0 as usize) * ch + c]);
                            let v01 = f64::from(r0[(x1 as usize) * ch + c]);
                            let v10 = f64::from(r1[(x0 as usize) * ch + c]);
                            let v11 = f64::from(r1[(x1 as usize) * ch + c]);
                            let top = v00 + (v01 - v00) * wx;
                            let bot = v10 + (v11 - v10) * wx;
                            *o = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                    BorderMode::Constant(_) => {
                        if sx <= -1.0
                            || sx >= f64::from(src.cols)
                            || sy <= -1.0
                            || sy >= f64::from(src.rows)
                        {
                            dst_px.copy_from_slice(&bpx[..ch]);
                            continue;
                        }
                        let x0 = sx.floor() as i32;
                        let y0 = sy.floor() as i32;
                        let x1 = x0 + 1;
                        let y1 = y0 + 1;
                        let wx = sx - f64::from(x0);
                        let wy = sy - f64::from(y0);
                        let tap = |y: i32, x: i32, c: usize| -> f64 {
                            if (0..src.rows).contains(&y) && (0..src.cols).contains(&x) {
                                f64::from(src.row_bytes(y)[(x as usize) * ch + c])
                            } else {
                                f64::from(bpx[c])
                            }
                        };
                        for (c, o) in dst_px.iter_mut().enumerate() {
                            let v00 = tap(y0, x0, c);
                            let v01 = tap(y0, x1, c);
                            let v10 = tap(y1, x0, c);
                            let v11 = tap(y1, x1, c);
                            let top = v00 + (v01 - v00) * wx;
                            let bot = v10 + (v11 - v10) * wx;
                            *o = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
        out
    }

    let mut dst = Mat::empty();
    let borders = [
        BorderMode::Constant(Scalar::new(19, 77, 211)),
        BorderMode::Replicate,
    ];

    for ch in [1u8, 3, 4] {
        let src = make_strided_pattern(67, 83, ch, 11);
        let transforms: &[(&str, [f64; 6], i32, i32)] = &[
            ("identity", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 83, 67),
            (
                "rot25_scale115",
                get_rotation_matrix_2d(41.5, 33.5, 25.0, 1.15),
                97,
                79,
            ),
            (
                "rot90",
                get_rotation_matrix_2d(41.5, 33.5, 90.0, 1.0),
                83,
                67,
            ),
            (
                "rot180",
                get_rotation_matrix_2d(41.5, 33.5, 180.0, 1.0),
                83,
                67,
            ),
            (
                "rot270",
                get_rotation_matrix_2d(41.5, 33.5, 270.0, 1.0),
                83,
                67,
            ),
            ("scale_down_02x", [0.2, 0.05, 5.0, -0.04, 0.2, 4.0], 45, 37),
            (
                "wide_reanchor_600px",
                [3.5, 0.12, -20.0, -0.08, 1.4, -5.0],
                600,
                19,
            ),
        ];

        for &(name, m, dw, dh) in transforms {
            for border in borders {
                warp_affine_into(&src, &mut dst, &m, dw, dh, Interpolation::Bilinear, border)
                    .unwrap();
                let expected = ref_warp_affine_f64(&src, &m, dw, dh, border);
                let diff = max_abs_diff(&dst, &expected);
                if name == "identity" {
                    assert_eq!(
                        diff, 0,
                        "identity warp_affine ch={ch} {border:?} must be 0 LSB"
                    );
                } else {
                    assert!(
                        diff <= 1,
                        "warp_affine {name} ch={ch} {border:?}: max_abs_diff={diff} > 1"
                    );
                }
            }
        }

        // Degenerate 1xN, Nx1, 1x1, 2x2 sources
        for &(sr, sc) in &[(1, 17), (17, 1), (1, 1), (2, 2)] {
            let small = make_strided_pattern(sr, sc, ch, 7);
            let m = get_rotation_matrix_2d(f64::from(sc) * 0.5, f64::from(sr) * 0.5, 19.0, 1.0);
            for border in borders {
                warp_affine_into(
                    &small,
                    &mut dst,
                    &m,
                    19,
                    13,
                    Interpolation::Bilinear,
                    border,
                )
                .unwrap();
                let expected = ref_warp_affine_f64(&small, &m, 19, 13, border);
                let diff = max_abs_diff(&dst, &expected);
                assert!(
                    diff <= 1,
                    "warp_affine small {sr}x{sc} ch={ch} {border:?}: max_abs_diff={diff} > 1"
                );
            }
        }
    }
}

#[test]
fn simd_parity_equalize_hist_and_calc_hist_across_lane_boundaries_and_strides() {
    let mut dst = Mat::empty();
    let mut hist = [0u32; 256];

    for &cols in &[1i32, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131] {
        for &pad in &[0usize, 13] {
            // 1. Grayscale `calc_hist_into` + `equalize_hist_into` exact 0-LSB reference
            let gray = make_strided_pattern(19, cols, 1, pad);
            calc_hist_into(&gray, &mut hist).unwrap();
            let mut ref_hist = [0u32; 256];
            for r in 0..gray.rows {
                for &px in gray.row_bytes(r) {
                    ref_hist[usize::from(px)] += 1;
                }
            }
            assert_eq!(hist, ref_hist, "calc_hist mismatch cols={cols} pad={pad}");

            equalize_hist_into(&gray, &mut dst).unwrap();
            let total = u64::from(gray.rows as u32) * u64::from(gray.cols as u32);
            let first = ref_hist.iter().position(|&c| c > 0).unwrap();
            let cdf_min = u64::from(ref_hist[first]);
            let mut ref_eq = Mat::try_new(gray.rows, gray.cols, 1).unwrap();
            if cdf_min == total {
                ref_eq.data.fill(first as u8);
            } else {
                let denom = u128::from(total - cdf_min);
                let half = denom / 2;
                let mut lut = [0u8; 256];
                let mut cdf = 0u64;
                for (bin, &cnt) in ref_hist.iter().enumerate().skip(first) {
                    cdf += u64::from(cnt);
                    lut[bin] = ((u128::from(cdf - cdf_min) * 255 + half) / denom).min(255) as u8;
                }
                for r in 0..gray.rows {
                    for (d, &s) in ref_eq
                        .row_bytes_mut(r)
                        .iter_mut()
                        .zip(gray.row_bytes(r).iter())
                    {
                        *d = lut[usize::from(s)];
                    }
                }
            }
            assert_eq!(
                max_abs_diff(&dst, &ref_eq),
                0,
                "equalize_hist parity mismatch cols={cols} pad={pad}"
            );

            // 2. Multi-channel 4-bank histogram parity across ch=3, 4
            for ch in [3u8, 4] {
                let img = make_strided_pattern(11, cols, ch, pad);
                for c_idx in 0..ch {
                    calc_hist_channel_into(&img, c_idx, &mut hist).unwrap();
                    let mut exp = [0u32; 256];
                    for r in 0..img.rows {
                        let row = img.row_bytes(r);
                        for x in 0..cols as usize {
                            exp[usize::from(row[x * usize::from(ch) + usize::from(c_idx)])] += 1;
                        }
                    }
                    assert_eq!(
                        hist, exp,
                        "calc_hist_channel mismatch {ch}ch c_idx={c_idx} cols={cols} pad={pad}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn dynamic_stripes_and_worker_ring_buffers_match_single_threaded_bit_exact() {
    use rustcv::core::parallel::{
        parallel_config, set_parallel_config, ParallelConfig, ParallelPool,
    };

    struct GlobalConfigRestore(ParallelConfig);
    impl Drop for GlobalConfigRestore {
        fn drop(&mut self) {
            let _ = set_parallel_config(self.0);
        }
    }

    let _restore = GlobalConfigRestore(parallel_config());
    let pool3 = ParallelPool::new(
        ParallelConfig::new()
            .with_num_threads(3)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(4),
    )
    .unwrap();
    let auto_cfg = ParallelConfig::new()
        .with_num_threads(0)
        .with_min_pixels(1)
        .with_min_rows_per_chunk(4);
    let seq_cfg = ParallelConfig::new().with_num_threads(1);

    let mut scratch = ScratchBuf::new();

    for &(rows, cols) in &[(73i32, 59i32), (241, 317), (480, 640), (720, 1280)] {
        let bgr = make_strided_pattern(rows, cols, 3, 11);
        let rot = get_rotation_matrix_2d(f64::from(cols) * 0.5, f64::from(rows) * 0.5, 25.0, 1.0);

        // 1. Sequential reference
        set_parallel_config(seq_cfg).unwrap();
        let mut hsv_seq = Mat::empty();
        let mut warp_seq = Mat::empty();
        let mut g3_seq = Mat::empty();
        let mut g5_seq = Mat::empty();
        let mut pdown_seq = Mat::empty();
        let mut pup_seq = Mat::empty();
        cvt_color_into(&bgr, &mut hsv_seq, ColorConversionCode::BgrToHsv).unwrap();
        warp_affine_into(
            &bgr,
            &mut warp_seq,
            &rot,
            cols,
            rows,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .unwrap();
        gaussian_blur_into(&bgr, &mut g3_seq, BlurKernel::Size3, &mut scratch).unwrap();
        gaussian_blur_into(&bgr, &mut g5_seq, BlurKernel::Size5, &mut scratch).unwrap();
        pyr_down_into(&bgr, &mut pdown_seq, &mut scratch).unwrap();
        pyr_up_into(&bgr, &mut pup_seq, &mut scratch).unwrap();

        // 2. Auto mode (macOS native GCD)
        set_parallel_config(auto_cfg).unwrap();
        let mut hsv_mt = Mat::empty();
        let mut warp_mt = Mat::empty();
        let mut g3_mt = Mat::empty();
        let mut g5_mt = Mat::empty();
        let mut pdown_mt = Mat::empty();
        let mut pup_mt = Mat::empty();
        cvt_color_into(&bgr, &mut hsv_mt, ColorConversionCode::BgrToHsv).unwrap();
        warp_affine_into(
            &bgr,
            &mut warp_mt,
            &rot,
            cols,
            rows,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .unwrap();
        gaussian_blur_into(&bgr, &mut g3_mt, BlurKernel::Size3, &mut scratch).unwrap();
        gaussian_blur_into(&bgr, &mut g5_mt, BlurKernel::Size5, &mut scratch).unwrap();
        pyr_down_into(&bgr, &mut pdown_mt, &mut scratch).unwrap();
        pyr_up_into(&bgr, &mut pup_mt, &mut scratch).unwrap();

        assert_eq!(hsv_mt.data, hsv_seq.data, "auto hsv mismatch {rows}x{cols}");
        assert_eq!(
            warp_mt.data, warp_seq.data,
            "auto warp_affine mismatch {rows}x{cols}"
        );
        assert_eq!(
            g3_mt.data, g3_seq.data,
            "auto gaussian3 mismatch {rows}x{cols}"
        );
        assert_eq!(
            g5_mt.data, g5_seq.data,
            "auto gaussian5 mismatch {rows}x{cols}"
        );
        assert_eq!(
            pdown_mt.data, pdown_seq.data,
            "auto pyr_down mismatch {rows}x{cols}"
        );
        assert_eq!(
            pup_mt.data, pup_seq.data,
            "auto pyr_up mismatch {rows}x{cols}"
        );

        // 3. Bounded `ParallelPool(3)` (exercises worker-persistent contiguous + non-contiguous claims).
        // Fill destination buffers with a sentinel byte first so any skipped row write is caught.
        for buf in [
            &mut hsv_mt.data,
            &mut warp_mt.data,
            &mut g3_mt.data,
            &mut g5_mt.data,
            &mut pdown_mt.data,
            &mut pup_mt.data,
        ] {
            buf.fill(0xA5);
        }
        pool3.install(|| {
            cvt_color_into(&bgr, &mut hsv_mt, ColorConversionCode::BgrToHsv).unwrap();
            warp_affine_into(
                &bgr,
                &mut warp_mt,
                &rot,
                cols,
                rows,
                Interpolation::Bilinear,
                BorderMode::Constant(Scalar::all(0)),
            )
            .unwrap();
            gaussian_blur_into(&bgr, &mut g3_mt, BlurKernel::Size3, &mut scratch).unwrap();
            gaussian_blur_into(&bgr, &mut g5_mt, BlurKernel::Size5, &mut scratch).unwrap();
            pyr_down_into(&bgr, &mut pdown_mt, &mut scratch).unwrap();
            pyr_up_into(&bgr, &mut pup_mt, &mut scratch).unwrap();
        });

        assert_eq!(
            hsv_mt.data, hsv_seq.data,
            "pool3 hsv mismatch {rows}x{cols}"
        );
        assert_eq!(
            warp_mt.data, warp_seq.data,
            "pool3 warp_affine mismatch {rows}x{cols}"
        );
        assert_eq!(
            g3_mt.data, g3_seq.data,
            "pool3 gaussian3 mismatch {rows}x{cols}"
        );
        assert_eq!(
            g5_mt.data, g5_seq.data,
            "pool3 gaussian5 mismatch {rows}x{cols}"
        );
        assert_eq!(
            pdown_mt.data, pdown_seq.data,
            "pool3 pyr_down mismatch {rows}x{cols}"
        );
        assert_eq!(
            pup_mt.data, pup_seq.data,
            "pool3 pyr_up mismatch {rows}x{cols}"
        );

        // 4. `warp_perspective_into` (also switched to dynamic stripes)
        let persp = [1.0, 0.08, -12.0, -0.05, 1.0, 8.0, 0.0002, -0.0001, 1.0];
        set_parallel_config(seq_cfg).unwrap();
        let mut persp_seq = Mat::empty();
        rustcv::imgproc::warp_perspective_into(
            &bgr,
            &mut persp_seq,
            &persp,
            cols,
            rows,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .unwrap();
        set_parallel_config(auto_cfg).unwrap();
        let mut persp_mt = Mat::empty();
        rustcv::imgproc::warp_perspective_into(
            &bgr,
            &mut persp_mt,
            &persp,
            cols,
            rows,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .unwrap();
        assert_eq!(
            persp_mt.data, persp_seq.data,
            "auto warp_perspective mismatch {rows}x{cols}"
        );
        persp_mt.data.fill(0xA5);
        pool3.install(|| {
            rustcv::imgproc::warp_perspective_into(
                &bgr,
                &mut persp_mt,
                &persp,
                cols,
                rows,
                Interpolation::Bilinear,
                BorderMode::Constant(Scalar::all(0)),
            )
            .unwrap();
        });
        assert_eq!(
            persp_mt.data, persp_seq.data,
            "pool3 warp_perspective mismatch {rows}x{cols}"
        );
    }
}
