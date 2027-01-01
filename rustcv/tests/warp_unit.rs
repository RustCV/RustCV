//! Public-API unit tests for `rustcv::imgproc::warp` (`warp_affine`, `warp_perspective`, `remap`).

use rustcv::core::mat::{ColorRange, ColorSpace, ElementType, Mat};
use rustcv::error::RustCvError;
use rustcv::imgproc::{
    get_rotation_matrix_2d, remap, remap_into, warp_affine, warp_affine_into,
    warp_perspective_into, BorderMode, Interpolation,
};
use rustcv::Scalar;

const PAD_SENTINEL: u8 = 0xA5;

fn make_strided_u8(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
    let ch = usize::from(channels);
    let packed_row = (cols as usize) * ch;
    let step = packed_row + extra_pad;
    let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for k in 0..ch {
                data[r * step + c * ch + k] = ((r * 17 + c * 11 + k * 47 + 5) % 256) as u8;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

fn make_strided_f32_map<F: Fn(i32, i32) -> f32>(
    rows: i32,
    cols: i32,
    extra_pad: usize,
    gen: F,
) -> Mat {
    let packed_row = (cols as usize) * 4;
    let step = packed_row + extra_pad;
    // Fill padding bytes with 0xFF (quiet NaN pattern in IEEE 754) to catch any stride bug.
    let mut data = vec![0xFFu8; (rows as usize) * step];
    for r in 0..rows {
        for c in 0..cols {
            let off = (r as usize) * step + (c as usize) * 4;
            data[off..off + 4].copy_from_slice(&gen(r, c).to_ne_bytes());
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::F32).unwrap()
}

fn get_px(mat: &Mat, r: i32, c: i32) -> &[u8] {
    let ch = usize::from(mat.channels);
    let off = (c as usize) * ch;
    &mat.row_bytes(r)[off..off + ch]
}

fn border_pixel(border: BorderMode) -> [u8; 4] {
    match border {
        BorderMode::Constant(s) => [s.v0, s.v1, s.v2, 255],
        BorderMode::Replicate => [0, 0, 0, 0],
    }
}

fn ref_sample_bilinear_f64(src: &Mat, sx: f64, sy: f64, border: BorderMode) -> Vec<u8> {
    let ch = usize::from(src.channels);
    let bpx = border_pixel(border);
    if !sx.is_finite() || !sy.is_finite() {
        return bpx[..ch].to_vec();
    }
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
            let p00 = get_px(src, y0, x0);
            let p01 = get_px(src, y0, x1);
            let p10 = get_px(src, y1, x0);
            let p11 = get_px(src, y1, x1);
            (0..ch)
                .map(|c| {
                    let top = f64::from(p00[c]) + (f64::from(p01[c]) - f64::from(p00[c])) * wx;
                    let bot = f64::from(p10[c]) + (f64::from(p11[c]) - f64::from(p10[c])) * wx;
                    (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8
                })
                .collect()
        }
        BorderMode::Constant(_) => {
            if sx <= -1.0 || sx >= f64::from(src.cols) || sy <= -1.0 || sy >= f64::from(src.rows) {
                return bpx[..ch].to_vec();
            }
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let wx = sx - f64::from(x0);
            let wy = sy - f64::from(y0);
            let tap = |y: i32, x: i32, c: usize| -> f64 {
                if (0..src.rows).contains(&y) && (0..src.cols).contains(&x) {
                    f64::from(get_px(src, y, x)[c])
                } else {
                    f64::from(bpx[c])
                }
            };
            (0..ch)
                .map(|c| {
                    let v00 = tap(y0, x0, c);
                    let v01 = tap(y0, x1, c);
                    let v10 = tap(y1, x0, c);
                    let v11 = tap(y1, x1, c);
                    let top = v00 + (v01 - v00) * wx;
                    let bot = v10 + (v11 - v10) * wx;
                    (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8
                })
                .collect()
        }
    }
}

#[test]
fn rotation_matrix_2d_conventions_and_fixed_point() {
    // 0 deg, scale 1.0 -> exact identity
    let id = get_rotation_matrix_2d(10.0, 20.0, 0.0, 1.0);
    let expected_id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for (a, b) in id.iter().zip(expected_id.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // +90 deg CCW around origin maps (1, 0) -> (0, -1) in top-left image coordinates
    let r90 = get_rotation_matrix_2d(0.0, 0.0, 90.0, 1.0);
    let x1 = r90[0] * 1.0 + r90[1] * 0.0 + r90[2];
    let y1 = r90[3] * 1.0 + r90[4] * 0.0 + r90[5];
    assert!(x1.abs() < 1e-12);
    assert!((y1 - (-1.0)).abs() < 1e-12);

    // Arbitrary center, angle, and scale keep center fixed and have det = scale^2
    let (cx, cy, scale) = (13.5, 9.25, 1.75);
    let m = get_rotation_matrix_2d(cx, cy, 37.0, scale);
    let fx = m[0] * cx + m[1] * cy + m[2];
    let fy = m[3] * cx + m[4] * cy + m[5];
    assert!((fx - cx).abs() < 1e-12);
    assert!((fy - cy).abs() < 1e-12);
    let det = m[0] * m[4] - m[1] * m[3];
    assert!((det - scale * scale).abs() < 1e-12);
}

#[test]
fn warp_affine_inversion_is_scale_invariant_and_rejects_invalid_results() {
    let src = Mat::try_new(1, 1, 1).unwrap();

    for scale in [1e-6, 1e-200, 1e200] {
        let matrix = [scale, 0.0, 0.0, 0.0, scale, 0.0];
        assert!(
            warp_affine(
                &src,
                &matrix,
                1,
                1,
                Interpolation::Nearest,
                BorderMode::Replicate,
            )
            .is_ok(),
            "well-conditioned scale {scale} should be invertible"
        );
    }

    for matrix in [
        [0.0; 6],
        [1.0, 2.0, 0.0, 2.0, 4.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1e-14, 0.0],
        [f64::from_bits(1), 0.0, 0.0, 0.0, f64::from_bits(1), 0.0],
        [f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
        [f64::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0],
    ] {
        assert!(
            warp_affine(
                &src,
                &matrix,
                1,
                1,
                Interpolation::Nearest,
                BorderMode::Replicate,
            )
            .is_err(),
            "invalid affine matrix {matrix:?} should be rejected"
        );
    }
}

#[test]
fn warp_affine_all_channels_strided_identity_translation_and_rotation() {
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let trans = [1.0, 0.0, 3.0, 0.0, 1.0, 2.0];
    let border_scalar = Scalar::new(11, 22, 33);
    let expected_border = [11u8, 22, 33, 255];

    for &ch in &[1u8, 3, 4] {
        let ch_usize = usize::from(ch);
        let src = make_strided_u8(12, 16, ch, 7);

        // Identity preserves every pixel bit-for-bit across all interpolation/border modes
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            for border in [BorderMode::Constant(border_scalar), BorderMode::Replicate] {
                let out = warp_affine(&src, &identity, 16, 12, interp, border).unwrap();
                assert_eq!((out.rows, out.cols, out.channels), (12, 16, ch));
                assert!(out.is_continuous());
                for r in 0..12 {
                    assert_eq!(out.row_bytes(r), src.row_bytes(r));
                }
            }
        }

        // Integer translation with Constant border fills margins with border color (alpha=255 for 4ch)
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            let out = warp_affine(
                &src,
                &trans,
                16,
                12,
                interp,
                BorderMode::Constant(border_scalar),
            )
            .unwrap();
            for r in 0..12 {
                for c in 0..16 {
                    if r < 2 || c < 3 {
                        assert_eq!(get_px(&out, r, c), &expected_border[..ch_usize]);
                    } else {
                        assert_eq!(get_px(&out, r, c), get_px(&src, r - 2, c - 3));
                    }
                }
            }
        }

        // Integer translation with Replicate border clamps margins to nearest source edge
        let rep = warp_affine(
            &src,
            &trans,
            16,
            12,
            Interpolation::Nearest,
            BorderMode::Replicate,
        )
        .unwrap();
        assert_eq!(get_px(&rep, 0, 0), get_px(&src, 0, 0));
        assert_eq!(get_px(&rep, 0, 5), get_px(&src, 0, 2));
        assert_eq!(get_px(&rep, 5, 0), get_px(&src, 3, 0));

        // 180-degree rotation matches exact pixel mirror
        let rot180 = get_rotation_matrix_2d(7.5, 5.5, 180.0, 1.0);
        let rotated = warp_affine(
            &src,
            &rot180,
            16,
            12,
            Interpolation::Bilinear,
            BorderMode::Replicate,
        )
        .unwrap();
        for r in 0..12 {
            for c in 0..16 {
                let a = get_px(&rotated, r, c);
                let b = get_px(&src, 11 - r, 15 - c);
                for k in 0..ch_usize {
                    assert!(a[k].abs_diff(b[k]) <= 1);
                }
            }
        }
    }
}

#[test]
fn warp_affine_subpixel_bilinear_and_1x1_boundary() {
    // 1x4 grayscale ramp [0, 100, 200, 250] shifted right by 0.5 px
    let mut src = Mat::try_new(1, 4, 1).unwrap();
    src.row_bytes_mut(0).copy_from_slice(&[0, 100, 200, 250]);

    let half_shift = [1.0, 0.0, 0.5, 0.0, 1.0, 0.0];
    let out_const = warp_affine(
        &src,
        &half_shift,
        5,
        1,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::all(40)),
    )
    .unwrap();
    assert_eq!(out_const.row_bytes(0), &[20, 50, 150, 225, 145]);

    let out_rep = warp_affine(
        &src,
        &half_shift,
        5,
        1,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    assert_eq!(out_rep.row_bytes(0), &[0, 50, 150, 225, 250]);

    // 1x1 source edge case across all interpolation & border modes
    let mut one = Mat::try_new(1, 1, 3).unwrap();
    one.at_bgr_mut(0, 0)
        .unwrap()
        .copy_from_slice(&[90, 120, 150]);
    let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        let c_out = warp_affine(
            &one,
            &id,
            3,
            3,
            interp,
            BorderMode::Constant(Scalar::new(1, 2, 3)),
        )
        .unwrap();
        assert_eq!(c_out.at_bgr(0, 0), Some([90, 120, 150]));
        assert_eq!(c_out.at_bgr(0, 2), Some([1, 2, 3]));
        assert_eq!(c_out.at_bgr(2, 2), Some([1, 2, 3]));

        let r_out = warp_affine(&one, &id, 3, 3, interp, BorderMode::Replicate).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(r_out.at_bgr(r, c), Some([90, 120, 150]));
            }
        }
    }
}

#[test]
fn remap_fractional_bilinear_matches_f64_reference() {
    for &ch in &[1u8, 3, 4] {
        let src = make_strided_u8(10, 12, ch, 9);
        // Fractional coordinates covering interior, boundary apron (-0.6..cols-0.4), and OOB.
        let map_x = make_strided_f32_map(8, 10, 12, |r, c| {
            -0.6_f32 + (c as f32) * 1.43 + (r as f32) * 0.17
        });
        let map_y = make_strided_f32_map(8, 10, 8, |r, c| {
            -0.45_f32 + (r as f32) * 1.37 + (c as f32) * 0.13
        });

        for border in [
            BorderMode::Constant(Scalar::new(21, 42, 63)),
            BorderMode::Replicate,
        ] {
            let out = remap(&src, &map_x, &map_y, Interpolation::Bilinear, border).unwrap();
            for dy in 0..8 {
                for dx in 0..10 {
                    let sx = f64::from(map_x.at_f32(dy, dx).unwrap());
                    let sy = f64::from(map_y.at_f32(dy, dx).unwrap());
                    let expected = ref_sample_bilinear_f64(&src, sx, sy, border);
                    assert_eq!(
                        get_px(&out, dy, dx),
                        expected.as_slice(),
                        "fractional bilinear remap mismatch ch={ch} border={border:?} at ({dy},{dx})"
                    );
                }
            }
        }
    }
}

#[test]
fn remap_padded_maps_non_finite_and_extreme_coords() {
    for &ch in &[1u8, 3, 4] {
        let ch_usize = usize::from(ch);
        let src = make_strided_u8(10, 12, ch, 11);
        let border = Scalar::new(77, 88, 99);
        let expected_border = [77u8, 88, 99, 255];

        let map_x = make_strided_f32_map(10, 12, 16, |r, c| match (r, c) {
            (0, 0) => f32::NAN,
            (0, 1) => f32::INFINITY,
            (0, 2) => f32::NEG_INFINITY,
            (0, 3) => 1e30_f32,
            (0, 4) => -1e30_f32,
            _ => (11 - c) as f32,
        });
        let map_y = make_strided_f32_map(10, 12, 12, |r, c| match (r, c) {
            (0, 5) => f32::NAN,
            _ => r as f32,
        });

        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            let out_const =
                remap(&src, &map_x, &map_y, interp, BorderMode::Constant(border)).unwrap();

            // Non-finite and far-out-of-bounds coordinates fall back cleanly to border color
            for c in 0..=5 {
                assert_eq!(
                    get_px(&out_const, 0, c),
                    &expected_border[..ch_usize],
                    "ch={ch} interp={interp:?} col={c}"
                );
            }
            // All valid coordinates match horizontal mirror exactly
            for r in 0..10 {
                for c in 0..12 {
                    if r == 0 && c <= 5 {
                        continue;
                    }
                    assert_eq!(get_px(&out_const, r, c), get_px(&src, r, 11 - c));
                }
            }

            // Under Replicate: NaN/Inf -> zero fallback; huge finite +/-1e30 clamp to edges
            let out_rep = remap(&src, &map_x, &map_y, interp, BorderMode::Replicate).unwrap();
            assert_eq!(get_px(&out_rep, 0, 0), &[0u8; 4][..ch_usize]);
            assert_eq!(get_px(&out_rep, 0, 1), &[0u8; 4][..ch_usize]);
            assert_eq!(get_px(&out_rep, 0, 2), &[0u8; 4][..ch_usize]);
            assert_eq!(get_px(&out_rep, 0, 5), &[0u8; 4][..ch_usize]);
            assert_eq!(get_px(&out_rep, 0, 3), get_px(&src, 0, 11));
            assert_eq!(get_px(&out_rep, 0, 4), get_px(&src, 0, 0));
        }
    }
}

#[test]
fn validation_errors_preserve_dst_strong_exception_safety() {
    let src = make_strided_u8(8, 8, 3, 4);
    let id_aff = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let id_persp = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    let mut dst = Mat::try_new(4, 5, 1).unwrap();
    dst.data.fill(0x5A);
    let sentinel_bytes = dst.data.clone();

    let assert_dst_untouched = |d: &Mat| {
        assert_eq!(
            (d.rows, d.cols, d.channels, d.elem_type),
            (4, 5, 1, ElementType::U8)
        );
        assert_eq!(d.data, sentinel_bytes);
    };

    // Empty source
    assert!(matches!(
        warp_affine_into(
            &Mat::empty(),
            &mut dst,
            &id_aff,
            8,
            8,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert_dst_untouched(&dst);

    // Wrong source element type
    let f32_src = Mat::try_new_with_type(8, 8, 1, ElementType::F32).unwrap();
    assert!(matches!(
        warp_affine_into(
            &f32_src,
            &mut dst,
            &id_aff,
            8,
            8,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert_dst_untouched(&dst);

    // Unsupported channel count (manually crafted)
    let mut bad_ch = Mat::try_new(4, 4, 1).unwrap();
    bad_ch.channels = 2;
    assert!(matches!(
        warp_perspective_into(
            &bad_ch,
            &mut dst,
            &id_persp,
            8,
            8,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::UnsupportedChannels { actual: 2, .. })
    ));
    assert_dst_untouched(&dst);

    // Truncated source backing buffer
    let mut trunc_src = Mat::try_new(4, 4, 3).unwrap();
    trunc_src.data.truncate(10);
    assert!(matches!(
        warp_affine_into(
            &trunc_src,
            &mut dst,
            &id_aff,
            4,
            4,
            Interpolation::Nearest,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert_dst_untouched(&dst);

    // Non-positive destination dims
    assert!(matches!(
        warp_affine_into(
            &src,
            &mut dst,
            &id_aff,
            0,
            8,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        warp_perspective_into(
            &src,
            &mut dst,
            &id_persp,
            8,
            -1,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert_dst_untouched(&dst);

    // Singular, near-singular, NaN, and Inf affine matrices
    for bad_m in [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 0.0, 2.0, 4.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1e-14, 0.0], // normalized det = 1e-14 < 1e-12
        [f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, f64::INFINITY, 0.0, 1.0, 0.0],
    ] {
        assert!(matches!(
            warp_affine_into(
                &src,
                &mut dst,
                &bad_m,
                8,
                8,
                Interpolation::Bilinear,
                BorderMode::Replicate
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert_dst_untouched(&dst);
    }

    // Singular, ill-conditioned, zero, NaN, and Inf homography matrices
    for bad_h in [
        [0.0; 9],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-13], // normalized det = 1e-13 < 1e-12
        [1.0, 0.0, 0.0, 0.0, f64::NAN, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, f64::NEG_INFINITY, 1.0],
    ] {
        assert!(matches!(
            warp_perspective_into(
                &src,
                &mut dst,
                &bad_h,
                8,
                8,
                Interpolation::Bilinear,
                BorderMode::Replicate
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert_dst_untouched(&dst);
    }

    // Remap validation failures
    let good_map = Mat::try_new_with_type(8, 8, 1, ElementType::F32).unwrap();
    let diff_map = Mat::try_new_with_type(6, 8, 1, ElementType::F32).unwrap();
    let u8_map = Mat::try_new(8, 8, 1).unwrap();
    let ch3_map = Mat::try_new_with_type(8, 8, 3, ElementType::F32).unwrap();

    assert!(matches!(
        remap_into(
            &src,
            &mut dst,
            &Mat::empty(),
            &good_map,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        remap_into(
            &src,
            &mut dst,
            &good_map,
            &diff_map,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        remap_into(
            &src,
            &mut dst,
            &u8_map,
            &good_map,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        remap_into(
            &src,
            &mut dst,
            &good_map,
            &u8_map,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        remap_into(
            &src,
            &mut dst,
            &ch3_map,
            &good_map,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
    assert!(matches!(
        remap_into(
            &src,
            &mut dst,
            &good_map,
            &ch3_map,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
    assert_dst_untouched(&dst);
}

#[test]
fn into_variants_reuse_allocation_and_propagate_color_metadata() {
    let mut src = make_strided_u8(16, 20, 3, 5);
    src.color_space = ColorSpace::Bt709;
    src.color_range = ColorRange::Limited;

    let map_x = make_strided_f32_map(12, 16, 8, |_, c| c as f32);
    let map_y = make_strided_f32_map(12, 16, 8, |r, _| r as f32);
    let rot = get_rotation_matrix_2d(10.0, 8.0, 20.0, 1.0);
    let persp = [1.0, 0.01, 0.0, -0.01, 1.0, 0.0, 0.0002, 0.0, 1.0];

    // Warm up dst to peak capacity (20x16x3 = 960 bytes)
    let mut dst = Mat::try_new(16, 20, 3).unwrap();
    let ptr = dst.data.as_ptr();
    let cap = dst.data.capacity();

    warp_affine_into(
        &src,
        &mut dst,
        &rot,
        20,
        16,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    assert_eq!(dst.data.as_ptr(), ptr);
    assert_eq!(dst.data.capacity(), cap);
    assert_eq!(dst.color_space, ColorSpace::Bt709);
    assert_eq!(dst.color_range, ColorRange::Limited);

    warp_perspective_into(
        &src,
        &mut dst,
        &persp,
        18,
        14,
        Interpolation::Nearest,
        BorderMode::default(),
    )
    .unwrap();
    assert_eq!(dst.data.as_ptr(), ptr);
    assert_eq!(dst.data.capacity(), cap);
    assert_eq!((dst.rows, dst.cols), (14, 18));
    assert_eq!(dst.color_space, ColorSpace::Bt709);
    assert_eq!(dst.color_range, ColorRange::Limited);

    remap_into(
        &src,
        &mut dst,
        &map_x,
        &map_y,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    assert_eq!(dst.data.as_ptr(), ptr);
    assert_eq!(dst.data.capacity(), cap);
    assert_eq!((dst.rows, dst.cols), (12, 16));
    assert_eq!(dst.color_space, ColorSpace::Bt709);
    assert_eq!(dst.color_range, ColorRange::Limited);
}
