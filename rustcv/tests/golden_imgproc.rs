//! Golden Reference & edge-case integration tests for Sprint 3.2 `rustcv::imgproc` operators.
//!
//! Validates numerical fidelity (`max_abs_diff <= 1`) against independent `f64` mathematical
//! reference implementations across synthetic ramps, step edges, checkerboards, odd dimensions,
//! `0x0`/`1x1` boundary matrices, invalid arguments, and padded row-stride buffers guarded by
//! `0xA5` sentinel bytes.

use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::core::types::{Rect, Scalar};
use rustcv::error::RustCvError;
use rustcv::imgproc::{
    apply_color_map, apply_color_map_into, approx_poly_dp, arc_length, bounding_rect, box_blur,
    box_blur_into, calc_hist, calc_hist_channel_into, calc_hist_into, calc_hist_view, canny,
    canny_into, clahe, clahe_into, connected_components, connected_components_with_stats,
    connected_components_with_stats_into, contour_area, contour_area_signed, convex_hull, dilate,
    dilate_into, distance_transform, distance_transform_into, draw_contours, equalize_hist,
    equalize_hist_into, erode, erode_into, find_contours, find_contours_into, find_homography,
    gaussian_blur, gaussian_blur_into, get_rotation_matrix_2d, get_structuring_element,
    init_undistort_rectify_map, init_undistort_rectify_map_into, letterbox, match_template,
    match_template_into, min_max_loc, morphology_ex, morphology_ex_into, pyr_down, pyr_down_into,
    pyr_up, pyr_up_into, remap, resize, sharpen, sobel, threshold, undistort, undistort_into,
    warp_affine, warp_perspective, warp_perspective_into, BlurKernel, BorderMode, CameraIntrinsics,
    ColorMap, ComponentStats, Connectivity, ContourApprox, ContourHierarchy, DistanceType,
    DistortionCoeffs, HomographyConfig, Interpolation, MorphOp, MorphShape, Point, RetrievalMode,
    TemplateMatchMethod, ThresholdType,
};

const PAD_SENTINEL: u8 = 0xA5;

/// Build a strided `Mat` whose trailing `extra_pad` bytes per row are filled with `0xA5`.
fn make_strided_u8(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
    let packed_row = (cols as usize) * (channels as usize);
    let step = packed_row + extra_pad;
    let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for ch in 0..channels as usize {
                data[r * step + c * channels as usize + ch] =
                    ((r * 13 + c * 7 + ch * 53) % 256) as u8;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

/// Independent `f64` reference bilinear resize with pixel-center alignment.
fn ref_resize_bilinear(src: &Mat, dst_w: i32, dst_h: i32) -> Mat {
    let ch = src.channels as usize;
    let mut out = Mat::try_new(dst_h, dst_w, src.channels).unwrap();
    let scale_x = src.cols as f64 / dst_w as f64;
    let scale_y = src.rows as f64 / dst_h as f64;

    for dy in 0..dst_h {
        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (src.rows - 1) as f64);
        let y0 = sy.floor() as i32;
        let y1 = (y0 + 1).min(src.rows - 1);
        let wy = sy - y0 as f64;
        let row0 = src.row_bytes(y0);
        let row1 = src.row_bytes(y1);
        let dst_row = out.row_bytes_mut(dy);

        for dx in 0..dst_w {
            let sx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (src.cols - 1) as f64);
            let x0 = sx.floor() as i32;
            let x1 = (x0 + 1).min(src.cols - 1);
            let wx = sx - x0 as f64;

            for c in 0..ch {
                let v00 = row0[x0 as usize * ch + c] as f64;
                let v01 = row0[x1 as usize * ch + c] as f64;
                let v10 = row1[x0 as usize * ch + c] as f64;
                let v11 = row1[x1 as usize * ch + c] as f64;
                let top = v00 + (v01 - v00) * wx;
                let bot = v10 + (v11 - v10) * wx;
                let val = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
                dst_row[dx as usize * ch + c] = val;
            }
        }
    }
    out
}

fn max_abs_diff(a: &Mat, b: &Mat) -> u8 {
    assert_eq!((a.rows, a.cols, a.channels), (b.rows, b.cols, b.channels));
    let mut max_d = 0u8;
    for r in 0..a.rows {
        for (&pa, &pb) in a.row_bytes(r).iter().zip(b.row_bytes(r).iter()) {
            max_d = max_d.max(pa.abs_diff(pb));
        }
    }
    max_d
}

// ============================================================================
// Resize & Letterbox Golden Reference Tests
// ============================================================================

#[test]
fn golden_resize_bilinear_matches_f64_reference_across_channels_and_strides() {
    for &ch in &[1u8, 3, 4] {
        // Odd dimensions + padded stride with 0xA5 sentinels
        let src = make_strided_u8(17, 23, ch, 11);
        for &(dw, dh) in &[(11, 9), (47, 35), (23, 17), (1, 1)] {
            let actual = resize(&src, dw, dh, Interpolation::Bilinear).unwrap();
            let expected = ref_resize_bilinear(&src, dw, dh);
            let diff = max_abs_diff(&actual, &expected);
            assert!(
                diff <= 1,
                "ch={ch} dst={dw}x{dh}: max_abs_diff={diff} exceeds 1"
            );
        }
    }
}

#[test]
fn golden_resize_nearest_identity_and_downscale() {
    let src = make_strided_u8(13, 19, 3, 7);
    let same = resize(&src, 19, 13, Interpolation::Nearest).unwrap();
    assert_eq!(max_abs_diff(&same, &src.clone_packed()), 0);

    let one = resize(&src, 1, 1, Interpolation::Nearest).unwrap();
    assert_eq!((one.rows, one.cols, one.channels), (1, 1, 3));
    // Center sample of 19x13 -> x=9, y=6
    assert_eq!(one.at_bgr(0, 0), src.at_bgr(6, 9));
}

#[test]
fn golden_resize_rejects_empty_and_non_positive_dims() {
    let empty = Mat::empty();
    assert!(matches!(
        resize(&empty, 10, 10, Interpolation::Bilinear),
        Err(RustCvError::InvalidDimensions(_))
    ));
    let src = Mat::try_new(8, 8, 3).unwrap();
    assert!(matches!(
        resize(&src, 0, 8, Interpolation::Bilinear),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        resize(&src, 8, -4, Interpolation::Nearest),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn golden_letterbox_padding_and_inverse_coordinate_mapping() {
    // 160x80 landscape image -> 64x64 square letterbox => scale = 0.4, resized = 64x32, pad_x = 0, pad_y = 16
    let mut src = Mat::try_new(80, 160, 3).unwrap();
    for r in 0..80 {
        for c in 0..160 {
            let px = src.at_bgr_mut(r, c).unwrap();
            px[0] = 200;
            px[1] = 100;
            px[2] = 50;
        }
    }

    let pad = Scalar::new(114, 114, 114);
    let (lb, info) = letterbox(&src, 64, 64, pad, Interpolation::Bilinear).unwrap();
    assert_eq!((lb.cols, lb.rows, lb.channels), (64, 64, 3));
    assert!((info.scale - 0.4).abs() < 1e-9);
    assert_eq!(
        (
            info.resized_width,
            info.resized_height,
            info.pad_x,
            info.pad_y
        ),
        (64, 32, 0, 16)
    );

    // Top and bottom padding bands must equal pad_color (114, 114, 114)
    assert_eq!(lb.at_bgr(0, 32), Some([114, 114, 114]));
    assert_eq!(lb.at_bgr(15, 32), Some([114, 114, 114]));
    assert_eq!(lb.at_bgr(48, 32), Some([114, 114, 114]));
    assert_eq!(lb.at_bgr(63, 32), Some([114, 114, 114]));
    // Active interior must equal source color
    assert_eq!(lb.at_bgr(32, 32), Some([200, 100, 50]));

    // Round-trip point & rect mapping back to source space
    let (sx, sy) = info.map_point_to_src(32.0, 32.0);
    assert!((sx - 80.0).abs() < 1e-6);
    assert!((sy - 40.0).abs() < 1e-6);

    let mapped_rect = info.map_rect_to_src(Rect::new(16, 20, 32, 16));
    assert_eq!(mapped_rect, Rect::new(40, 10, 80, 40));
}

// ============================================================================
// Warp Affine, Warp Perspective & Remap Golden Reference Tests
// ============================================================================

#[test]
fn golden_warp_affine_translation_and_rotation_roundtrip() {
    let src = make_strided_u8(24, 32, 3, 9);

    // Pure translation: shift right by 4, down by 3
    let trans = [1.0, 0.0, 4.0, 0.0, 1.0, 3.0];
    let border_col = Scalar::new(10, 20, 30);
    let shifted = warp_affine(
        &src,
        &trans,
        32,
        24,
        Interpolation::Nearest,
        BorderMode::Constant(border_col),
    )
    .unwrap();
    // Uncovered margin has constant border color
    assert_eq!(shifted.at_bgr(0, 0), Some([10, 20, 30]));
    assert_eq!(shifted.at_bgr(2, 3), Some([10, 20, 30]));
    // Shifted interior matches original shifted coordinates exactly
    for r in 3..24 {
        for c in 4..32 {
            assert_eq!(shifted.at_bgr(r, c), src.at_bgr(r - 3, c - 4));
        }
    }

    // 180-degree rotation around image center (15.5, 11.5) must match 180° pixel flip
    let rot180 = get_rotation_matrix_2d(15.5, 11.5, 180.0, 1.0);
    let rotated = warp_affine(
        &src,
        &rot180,
        32,
        24,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    for r in 0..24 {
        for c in 0..32 {
            let a = rotated.at_bgr(r, c).unwrap();
            let b = src.at_bgr(23 - r, 31 - c).unwrap();
            for ch in 0..3 {
                assert!(a[ch].abs_diff(b[ch]) <= 1);
            }
        }
    }

    // Singular matrix must return Err, never panic or produce NaNs
    let singular = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        warp_affine(
            &src,
            &singular,
            32,
            24,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn golden_warp_perspective_identity_and_scale_translation() {
    let src = make_strided_u8(21, 27, 3, 5);
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let out = warp_perspective(
        &src,
        &identity,
        27,
        21,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    assert_eq!(max_abs_diff(&out, &src.clone_packed()), 0);

    // Projective scaling by homogeneous w = 0.5 equals 2x uniform zoom around origin
    let zoom2x = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5];
    let zoomed = warp_perspective(
        &src,
        &zoom2x,
        20,
        20,
        Interpolation::Nearest,
        BorderMode::Constant(Scalar::all(0)),
    )
    .unwrap();
    assert_eq!(zoomed.at_bgr(0, 0), src.at_bgr(0, 0));
    assert_eq!(zoomed.at_bgr(10, 12), src.at_bgr(5, 6));

    // Singular homography returns Err
    let bad = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        warp_perspective(
            &src,
            &bad,
            20,
            20,
            Interpolation::Bilinear,
            BorderMode::Replicate
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn golden_remap_horizontal_flip_and_nan_safety() {
    let src = make_strided_u8(15, 19, 3, 8);
    let mut map_x = Mat::try_new_with_type(15, 19, 1, ElementType::F32).unwrap();
    let mut map_y = Mat::try_new_with_type(15, 19, 1, ElementType::F32).unwrap();
    for r in 0..15 {
        let rx = map_x.row_bytes_mut(r);
        let ry = map_y.row_bytes_mut(r);
        for c in 0..19 {
            let fx: f32 = if r == 0 && c == 0 {
                f32::NAN
            } else {
                (18 - c) as f32
            };
            let fy: f32 = r as f32;
            rx[c as usize * 4..(c as usize + 1) * 4].copy_from_slice(&fx.to_ne_bytes());
            ry[c as usize * 4..(c as usize + 1) * 4].copy_from_slice(&fy.to_ne_bytes());
        }
    }

    let out = remap(
        &src,
        &map_x,
        &map_y,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::new(7, 8, 9)),
    )
    .unwrap();

    // NaN coordinate falls back cleanly to BorderMode::Constant
    assert_eq!(out.at_bgr(0, 0), Some([7, 8, 9]));
    // All remaining pixels match horizontal mirror
    for r in 0..15 {
        for c in 0..19 {
            if r == 0 && c == 0 {
                continue;
            }
            assert_eq!(out.at_bgr(r, c), src.at_bgr(r, 18 - c));
        }
    }
}

// ============================================================================
// Spatial Filtering, Edge Detection, Thresholding, CLAHE & Colormap Tests
// ============================================================================

#[test]
fn golden_gaussian_blur_3x3_and_5x5_match_2d_reference() {
    let src = make_strided_u8(15, 17, 3, 6);
    let mut dst_into = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for (kernel, weights) in [
        (BlurKernel::Size3, vec![1.0, 2.0, 1.0]),
        (BlurKernel::Size5, vec![1.0, 4.0, 6.0, 4.0, 1.0]),
    ] {
        let actual = gaussian_blur(&src, kernel).unwrap();
        gaussian_blur_into(&src, &mut dst_into, kernel, &mut scratch).unwrap();
        assert_eq!(max_abs_diff(&actual, &dst_into), 0);
        let rad = (weights.len() / 2) as i32;
        let wsum: f64 = weights.iter().sum();
        let norm = wsum * wsum;

        let mut expected = Mat::try_new(src.rows, src.cols, 3).unwrap();
        for r in 0..src.rows {
            for c in 0..src.cols {
                for ch in 0..3 {
                    let mut acc = 0.0;
                    for ky in -rad..=rad {
                        let sy = (r + ky).clamp(0, src.rows - 1);
                        let wy = weights[(ky + rad) as usize];
                        let srow = src.row_bytes(sy);
                        for kx in -rad..=rad {
                            let sx = (c + kx).clamp(0, src.cols - 1);
                            let wx = weights[(kx + rad) as usize];
                            acc += srow[sx as usize * 3 + ch] as f64 * wy * wx;
                        }
                    }
                    expected.row_bytes_mut(r)[c as usize * 3 + ch] =
                        (acc / norm).round().clamp(0.0, 255.0) as u8;
                }
            }
        }

        let diff = max_abs_diff(&actual, &expected);
        assert!(
            diff <= 1,
            "gaussian {kernel:?}: max_abs_diff={diff} exceeds 1"
        );
    }

    // 1x1 edge case must not panic and must preserve pixel value
    let one = make_strided_u8(1, 1, 1, 3);
    assert_eq!(
        gaussian_blur(&one, BlurKernel::Size5).unwrap().row_bytes(0)[0],
        one.row_bytes(0)[0]
    );
}

#[test]
fn golden_box_blur_matches_reference_and_rejects_even_ksize() {
    let src = make_strided_u8(13, 15, 3, 5);
    let actual = box_blur(&src, 5).unwrap();
    let mut dst_into = Mat::empty();
    let mut scratch = ScratchBuf::new();
    box_blur_into(&src, &mut dst_into, 5, &mut scratch).unwrap();
    assert_eq!(max_abs_diff(&actual, &dst_into), 0);

    let mut expected = Mat::try_new(src.rows, src.cols, 3).unwrap();
    for r in 0..src.rows {
        for c in 0..src.cols {
            for ch in 0..3 {
                let mut acc = 0.0;
                for ky in -2..=2 {
                    let sy = (r + ky).clamp(0, src.rows - 1);
                    let srow = src.row_bytes(sy);
                    for kx in -2..=2 {
                        let sx = (c + kx).clamp(0, src.cols - 1);
                        acc += srow[sx as usize * 3 + ch] as f64;
                    }
                }
                expected.row_bytes_mut(r)[c as usize * 3 + ch] =
                    (acc / 25.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    assert!(max_abs_diff(&actual, &expected) <= 1);

    // Even or non-positive kernel size must error
    assert!(matches!(
        box_blur(&src, 4),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        box_blur(&src, 0),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn golden_sharpen_preserves_constant_and_enhances_impulse() {
    let mut img = Mat::try_new(9, 9, 1).unwrap();
    img.data.fill(100);
    let flat = sharpen(&img).unwrap();
    assert!(flat.data.iter().all(|&v| v == 100));

    // Raise center pixel by +20 => 5*120 - 4*100 = 200
    img.row_bytes_mut(4)[4] = 120;
    let sharp = sharpen(&img).unwrap();
    assert_eq!(sharp.row_bytes(4)[4], 200);
    // 4-connected neighbors: 5*100 - 3*100 - 120 = 80
    assert_eq!(sharp.row_bytes(4)[3], 80);
    assert_eq!(sharp.row_bytes(3)[4], 80);
}

#[test]
fn golden_sobel_and_canny_detect_sharp_step_edge() {
    // 32x32 image with vertical step edge at x = 16 (left=20, right=220)
    let mut step = Mat::try_new(32, 32, 1).unwrap();
    for r in 0..32 {
        let row = step.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            *px = if c < 16 { 20 } else { 220 };
        }
    }

    let grad = sobel(&step).unwrap();
    assert_eq!((grad.rows, grad.cols, grad.channels), (32, 32, 1));
    // Far from edge: gradient is zero
    assert_eq!(grad.row_bytes(16)[4], 0);
    assert_eq!(grad.row_bytes(16)[28], 0);
    // Directly at step boundary: saturated strong gradient (255)
    assert_eq!(grad.row_bytes(16)[15], 255);
    assert_eq!(grad.row_bytes(16)[16], 255);

    let edges = canny(&step, 40, 120).unwrap();
    let mut edges_into = Mat::empty();
    let mut scratch = ScratchBuf::new();
    canny_into(&step, &mut edges_into, 40, 120, &mut scratch).unwrap();
    assert_eq!(max_abs_diff(&edges, &edges_into), 0);
    // Output must be strictly binary {0, 255}
    assert!(edges.data.iter().all(|&v| v == 0 || v == 255));
    // Strong clean edge line near x=15..=16, zero far away
    assert_eq!(edges.row_bytes(16)[4], 0);
    assert_eq!(edges.row_bytes(16)[28], 0);
    let edge_hits: usize = (4..28)
        .filter(|&r| edges.row_bytes(r)[15] == 255 || edges.row_bytes(r)[16] == 255)
        .count();
    assert_eq!(edge_hits, 24, "Canny must detect continuous vertical edge");

    // Non-monotonic thresholds rejected
    assert!(matches!(
        canny(&step, 150, 50),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

/// Independent `f64` between-class variance `σ_B^2(split_t)` for background `<= split_t`
/// and foreground `> split_t`.
fn ref_otsu_between_var(hist: &[u64; 256], split_t: usize) -> f64 {
    let mut w_b = 0.0_f64;
    let mut s_b = 0.0_f64;
    let mut w_f = 0.0_f64;
    let mut s_f = 0.0_f64;
    for (i, &c) in hist.iter().enumerate() {
        let cf = c as f64;
        if i <= split_t {
            w_b += cf;
            s_b += (i as f64) * cf;
        } else {
            w_f += cf;
            s_f += (i as f64) * cf;
        }
    }
    if w_b == 0.0 || w_f == 0.0 {
        return 0.0;
    }
    let diff = (s_b / w_b) - (s_f / w_f);
    w_b * w_f * diff * diff
}

#[test]
fn golden_threshold_binary_mean_and_otsu_bimodal() {
    // Bimodal image: left half intensity 40, right half intensity 200
    let mut bimodal = Mat::try_new(16, 32, 1).unwrap();
    for r in 0..16 {
        let row = bimodal.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            *px = if c < 16 { 40 } else { 200 };
        }
    }

    let (bin, t_bin) = threshold(&bimodal, ThresholdType::Binary(100)).unwrap();
    assert_eq!(t_bin, 100);
    assert_eq!(bin.row_bytes(8)[4], 0);
    assert_eq!(bin.row_bytes(8)[24], 255);

    let (mean_img, t_mean) = threshold(&bimodal, ThresholdType::Mean).unwrap();
    assert_eq!(t_mean, 120);
    assert_eq!(mean_img.row_bytes(8)[4], 0);
    assert_eq!(mean_img.row_bytes(8)[24], 255);

    let (otsu_img, t_otsu) = threshold(&bimodal, ThresholdType::Otsu).unwrap();
    assert!(
        (40..200).contains(&t_otsu),
        "Otsu threshold {t_otsu} must separate bimodal peaks 40 and 200"
    );
    assert_eq!(otsu_img.row_bytes(8)[4], 0);
    assert_eq!(otsu_img.row_bytes(8)[24], 255);

    // Asymmetric multimodal & symmetric multimodal distributions verified against exact f64
    // between-class variance reference.
    let distributions: [&[(u8, usize)]; 2] = [
        &[(25, 180), (95, 70), (140, 40), (225, 110)],
        &[(0, 64), (96, 64), (100, 128), (104, 64), (200, 64)],
    ];
    for dist in distributions {
        let total: usize = dist.iter().map(|&(_, n)| n).sum();
        let mut img = Mat::try_new(1, total as i32, 1).unwrap();
        let mut hist = [0u64; 256];
        let mut off = 0usize;
        for &(val, count) in dist {
            img.row_bytes_mut(0)[off..off + count].fill(val);
            hist[usize::from(val)] += count as u64;
            off += count;
        }

        let max_var = (0..255)
            .map(|t| ref_otsu_between_var(&hist, t))
            .fold(0.0_f64, f64::max);

        let (_, thresh) = threshold(&img, ThresholdType::Otsu).unwrap();
        assert!(thresh >= 1, "multimodal Otsu threshold must be >= 1");
        let chosen_var = ref_otsu_between_var(&hist, usize::from(thresh - 1));
        assert!(
            chosen_var >= max_var * (1.0 - 1e-12),
            "Otsu threshold {thresh} achieved suboptimal between-class variance {chosen_var} vs max {max_var}"
        );
    }
}

#[test]
fn golden_clahe_expands_low_contrast_dynamic_range() {
    // 1. Low-contrast ramp compressed into [100, 130] expands notably under standard Zuiderveld
    //    CLAHE at clip_limit = 4.0 while remaining bounded.
    let mut low_contrast = Mat::try_new(64, 64, 1).unwrap();
    for r in 0..64 {
        let row = low_contrast.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            *px = 100 + ((c * 30) / 63) as u8;
        }
    }

    let enhanced = clahe(&low_contrast, 4.0, (4, 4)).unwrap();
    let mut enhanced_into = Mat::empty();
    let mut scratch = ScratchBuf::new();
    clahe_into(&low_contrast, &mut enhanced_into, 4.0, (4, 4), &mut scratch).unwrap();
    assert_eq!(max_abs_diff(&enhanced, &enhanced_into), 0);

    let min_v = *enhanced.data.iter().min().unwrap();
    let max_v = *enhanced.data.iter().max().unwrap();
    let span = max_v - min_v;
    assert!(
        span > 45 && span < 140,
        "Standard CLAHE at clip_limit=4.0 should expand [100,130] notably while staying bounded (got {min_v}..={max_v}, span={span})"
    );

    // 2. Flat noisy scene [127, 129] at clip_limit = 1.0 stays tightly bounded (no noise explosion).
    let mut flat_noisy = Mat::try_new(64, 64, 1).unwrap();
    for r in 0..64usize {
        let row = flat_noisy.row_bytes_mut(r as i32);
        for (c, px) in row.iter_mut().enumerate() {
            *px = 127 + ((r * 11 + c * 5) % 3) as u8;
        }
    }
    let noisy_out = clahe(&flat_noisy, 1.0, (4, 4)).unwrap();
    let noisy_span = *noisy_out.data.iter().max().unwrap() - *noisy_out.data.iter().min().unwrap();
    assert!(
        noisy_span < 25,
        "CLAHE at clip_limit=1.0 must bound noise on [127,129], got span={noisy_span}"
    );

    // 3. Adding single 0 and 255 outliers does NOT collapse interior contrast (zero outlier flicker).
    //    Pixels inside 24..40 x 24..40 lie strictly between inner tile centers (23.5..40.5) with
    //    zero bilinear weight from corner tiles (0, 0) and (3, 3), so they stay bit-exact.
    let mut with_outliers = low_contrast.clone();
    with_outliers.row_bytes_mut(0)[0] = 0;
    with_outliers.row_bytes_mut(63)[63] = 255;
    let outlier_out = clahe(&with_outliers, 4.0, (4, 4)).unwrap();
    for r in 24..40 {
        assert_eq!(
            &enhanced.row_bytes(r)[24..40],
            &outlier_out.row_bytes(r)[24..40],
            "distant corner outliers must not shift interior row {r}"
        );
    }

    // Invalid tile grid or negative clip limit returns Err
    assert!(matches!(
        clahe(&low_contrast, 2.0, (0, 4)),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        clahe(&low_contrast, -1.0, (4, 4)),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn golden_apply_color_map_jet_and_inferno_endpoints() {
    let mut ramp = Mat::try_new(1, 256, 1).unwrap();
    for (i, px) in ramp.data.iter_mut().enumerate() {
        *px = i as u8;
    }

    let jet = apply_color_map(&ramp, ColorMap::Jet).unwrap();
    let mut jet_into = Mat::empty();
    apply_color_map_into(&ramp, &mut jet_into, ColorMap::Jet).unwrap();
    assert_eq!(max_abs_diff(&jet, &jet_into), 0);
    assert_eq!((jet.rows, jet.cols, jet.channels), (1, 256, 3));

    // Verify every Jet entry against the exact piecewise-linear trapezoidal definition in f64.
    let ref_jet = |v: usize, center: f64| -> u8 {
        let t = (v as f64) / 255.0;
        let val = (1.5 - (4.0 * t - center).abs()).clamp(0.0, 1.0) * 255.0;
        val.round() as u8
    };
    for v in 0..256usize {
        let px = jet.at_bgr(0, v as i32).unwrap();
        let expected = [ref_jet(v, 1.0), ref_jet(v, 2.0), ref_jet(v, 3.0)];
        for ch in 0..3 {
            assert!(
                px[ch].abs_diff(expected[ch]) <= 1,
                "Jet({v}) ch={ch}: got {px:?}, expected {expected:?}"
            );
        }
    }

    // Verify all 9 official Matplotlib Inferno control stops (BGR order) and luminance rise.
    let inferno = apply_color_map(&ramp, ColorMap::Inferno).unwrap();
    let mut inferno_into = Mat::empty();
    apply_color_map_into(&ramp, &mut inferno_into, ColorMap::Inferno).unwrap();
    assert_eq!(max_abs_diff(&inferno, &inferno_into), 0);

    let inferno_stops: [(i32, [u8; 3]); 9] = [
        (0, [4, 0, 0]),
        (32, [72, 12, 31]),
        (64, [109, 15, 85]),
        (96, [106, 34, 136]),
        (128, [85, 54, 186]),
        (160, [51, 89, 227]),
        (192, [10, 140, 249]),
        (224, [50, 201, 249]),
        (255, [164, 255, 252]),
    ];
    let mut prev_luma = -1.0_f64;
    for &(idx, expected_bgr) in &inferno_stops {
        let actual_bgr = inferno.at_bgr(0, idx).unwrap();
        assert_eq!(
            actual_bgr, expected_bgr,
            "Inferno control stop at {idx} mismatched"
        );
        let luma = 0.114 * f64::from(actual_bgr[0])
            + 0.587 * f64::from(actual_bgr[1])
            + 0.299 * f64::from(actual_bgr[2]);
        assert!(
            luma > prev_luma,
            "Inferno control stop luminance must rise monotonically at {idx}"
        );
        prev_luma = luma;
    }
}

#[test]
fn golden_pyr_down_and_pyr_up_match_f64_reference_and_energy_conservation() {
    // Independent floating-point 2D reference for 5x5 binomial Gaussian pyramid downsampling
    // (`[1, 4, 6, 4, 1] / 16` separable, sampled at `(2y, 2x)`) and 4x-scaled zero-insertion
    // upsampling (`(1/64) * [1, 4, 6, 4, 1]^T [1, 4, 6, 4, 1]`).
    const K: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];

    for channels in [1u8, 3u8, 4u8] {
        let ch = usize::from(channels);
        let src = make_strided_u8(15, 21, channels, 13);

        // Verify pyr_down & pyr_down_into against f64 2D convolution
        let down = pyr_down(&src).unwrap();
        let mut down_into = Mat::empty();
        let mut scratch = ScratchBuf::new();
        pyr_down_into(&src, &mut down_into, &mut scratch).unwrap();
        assert_eq!(max_abs_diff(&down, &down_into), 0);
        assert_eq!((down.rows, down.cols, down.channels), (8, 11, channels));

        for dr in 0..down.rows {
            let drow = down.row_bytes(dr);
            for dc in 0..down.cols {
                for k in 0..ch {
                    let mut sum = 0.0_f64;
                    for (ky, &wy) in K.iter().enumerate() {
                        let sr = (dr * 2 + ky as i32 - 2).clamp(0, src.rows - 1);
                        let srow = src.row_bytes(sr);
                        for (kx, &wx) in K.iter().enumerate() {
                            let sc = (dc * 2 + kx as i32 - 2).clamp(0, src.cols - 1);
                            sum += wy * wx * f64::from(srow[(sc as usize) * ch + k]);
                        }
                    }
                    let expected = (sum / 256.0).round().clamp(0.0, 255.0) as u8;
                    let actual = drow[(dc as usize) * ch + k];
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "pyr_down golden mismatch at ({dr},{dc},ch={k}): got {actual}, expected {expected}"
                    );
                }
            }
        }

        // Verify pyr_up & pyr_up_into against f64 4x-scaled zero-inserted 2D convolution
        let up = pyr_up(&down).unwrap();
        let mut up_into = Mat::empty();
        pyr_up_into(&down, &mut up_into, &mut scratch).unwrap();
        assert_eq!(max_abs_diff(&up, &up_into), 0);
        assert_eq!(
            (up.rows, up.cols, up.channels),
            (down.rows * 2, down.cols * 2, channels)
        );

        for dr in 0..up.rows {
            let drow = up.row_bytes(dr);
            for dc in 0..up.cols {
                for k in 0..ch {
                    let mut sum = 0.0_f64;
                    for (ky, &wy) in K.iter().enumerate() {
                        let uy = dr + ky as i32 - 2;
                        if uy.rem_euclid(2) != 0 {
                            continue;
                        }
                        let sr = uy.div_euclid(2).clamp(0, down.rows - 1);
                        let srow = down.row_bytes(sr);
                        for (kx, &wx) in K.iter().enumerate() {
                            let ux = dc + kx as i32 - 2;
                            if ux.rem_euclid(2) != 0 {
                                continue;
                            }
                            let sc = ux.div_euclid(2).clamp(0, down.cols - 1);
                            sum += wy * wx * f64::from(srow[(sc as usize) * ch + k]);
                        }
                    }
                    let expected = (sum / 64.0).round().clamp(0.0, 255.0) as u8;
                    let actual = drow[(dc as usize) * ch + k];
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "pyr_up golden mismatch at ({dr},{dc},ch={k}): got {actual}, expected {expected}"
                    );
                }
            }
        }
    }

    // Impulse energy conservation: 255 impulse at interior (4, 4) in 9x9 gray upsamples to
    // peak 4*(6*6/256)*255 ≈ 143 at (8, 8) with average intensity conserved (total sum ≈ 4*255).
    let mut impulse = Mat::try_new(9, 9, 1).unwrap();
    impulse.row_bytes_mut(4)[4] = 255;
    let up_imp = pyr_up(&impulse).unwrap();
    assert_eq!(up_imp.row_bytes(8)[8], 143);
    let total_energy: u32 = up_imp.data.iter().map(|&v| u32::from(v)).sum();
    assert!(
        total_energy.abs_diff(4 * 255) <= 10,
        "pyr_up impulse energy should be ~1020, got {total_energy}"
    );
}

#[test]
fn golden_calc_hist_and_equalize_hist_match_f64_cdf_reference() {
    // Low-contrast strided image compressed into [80, 140] with 0xA5 stride sentinel padding.
    let mut src = make_strided_u8(32, 48, 1, 17);
    for r in 0..src.rows {
        let row = src.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            *px = 80 + (((r as usize) * 7 + c * 3) % 61) as u8;
        }
    }

    // Verify calc_hist / calc_hist_into / calc_hist_view exact counts
    let hist = calc_hist(&src).unwrap();
    let mut hist_into = [55u32; 256];
    calc_hist_into(&src, &mut hist_into).unwrap();
    assert_eq!(hist, hist_into);
    assert_eq!(hist.iter().sum::<u32>(), (32 * 48) as u32);
    assert!(hist[..80].iter().all(|&c| c == 0));
    assert!(hist[141..].iter().all(|&c| c == 0));

    let roi_rect = Rect::new(8, 4, 16, 12);
    let roi = src.roi(roi_rect).unwrap();
    let roi_hist = calc_hist_view(&roi).unwrap();
    let mut exp_roi_hist = [0u32; 256];
    for r in 0..roi_rect.height {
        let row = src.row_bytes(roi_rect.y + r);
        for c in 0..roi_rect.width {
            exp_roi_hist[usize::from(row[(roi_rect.x + c) as usize])] += 1;
        }
    }
    assert_eq!(roi_hist, exp_roi_hist);

    // Multi-channel strided histogram channel selection
    let bgr = make_strided_u8(16, 24, 3, 11);
    let mut ch_hist = [0u32; 256];
    calc_hist_channel_into(&bgr, 2, &mut ch_hist).unwrap();
    let mut exp_ch_hist = [0u32; 256];
    for r in 0..bgr.rows {
        let row = bgr.row_bytes(r);
        for c in 0..bgr.cols as usize {
            exp_ch_hist[usize::from(row[c * 3 + 2])] += 1;
        }
    }
    assert_eq!(ch_hist, exp_ch_hist);

    // Verify equalize_hist & equalize_hist_into against independent f64 CDF formula
    let eq = equalize_hist(&src).unwrap();
    let mut eq_into = Mat::empty();
    equalize_hist_into(&src, &mut eq_into).unwrap();
    assert_eq!(max_abs_diff(&eq, &eq_into), 0);
    assert_eq!(*eq.data.iter().min().unwrap(), 0);
    assert_eq!(*eq.data.iter().max().unwrap(), 255);

    let total = (src.rows as f64) * (src.cols as f64);
    let first_idx = hist.iter().position(|&c| c > 0).unwrap();
    let cdf_min = f64::from(hist[first_idx]);
    let mut ref_lut = [0u8; 256];
    let mut cdf = 0.0_f64;
    for i in first_idx..256 {
        cdf += f64::from(hist[i]);
        ref_lut[i] = (((cdf - cdf_min) * 255.0) / (total - cdf_min))
            .round()
            .clamp(0.0, 255.0) as u8;
    }

    for r in 0..src.rows {
        let srow = src.row_bytes(r);
        let drow = eq.row_bytes(r);
        for c in 0..src.cols as usize {
            let expected = ref_lut[usize::from(srow[c])];
            assert!(
                drow[c].abs_diff(expected) <= 1,
                "equalize_hist golden mismatch at ({r},{c}): got {}, expected {expected}",
                drow[c]
            );
        }
    }
}

#[test]
fn golden_morphology_erode_dilate_and_morphology_ex_match_bruteforce_reference() {
    fn ref_erode_or_dilate_once(src: &Mat, kernel: &Mat, is_dilate: bool) -> Mat {
        let ch = usize::from(src.channels);
        let ax = kernel.cols / 2;
        let ay = kernel.rows / 2;
        let mut out = Mat::try_new(src.rows, src.cols, src.channels).unwrap();
        for r in 0..src.rows {
            let drow = out.row_bytes_mut(r);
            for c in 0..src.cols {
                for k in 0..ch {
                    let mut best = if is_dilate { 0u8 } else { 255u8 };
                    for ky in 0..kernel.rows {
                        let krow = kernel.row_bytes(ky);
                        let sr = (r + ky - ay).clamp(0, src.rows - 1);
                        let srow = src.row_bytes(sr);
                        for kx in 0..kernel.cols {
                            if krow[kx as usize] != 0 {
                                let sc = (c + kx - ax).clamp(0, src.cols - 1) as usize;
                                let v = srow[sc * ch + k];
                                best = if is_dilate { best.max(v) } else { best.min(v) };
                            }
                        }
                    }
                    drow[(c as usize) * ch + k] = best;
                }
            }
        }
        out
    }

    fn ref_iterate(src: &Mat, kernel: &Mat, is_dilate: bool, iterations: usize) -> Mat {
        let mut cur = src.clone_packed();
        for _ in 0..iterations {
            cur = ref_erode_or_dilate_once(&cur, kernel, is_dilate);
        }
        cur
    }

    fn ref_sub(a: &Mat, b: &Mat) -> Mat {
        let mut out = Mat::try_new(a.rows, a.cols, a.channels).unwrap();
        for r in 0..a.rows {
            for ((d, &pa), &pb) in out
                .row_bytes_mut(r)
                .iter_mut()
                .zip(a.row_bytes(r))
                .zip(b.row_bytes(r))
            {
                *d = pa.saturating_sub(pb);
            }
        }
        out
    }

    // 1. Exact OpenCV structuring element masks
    let rect3 = get_structuring_element(MorphShape::Rect, 3, 3).unwrap();
    assert_eq!(rect3.data, vec![1u8; 9]);

    let cross3 = get_structuring_element(MorphShape::Cross, 3, 3).unwrap();
    assert_eq!(cross3.data, vec![0, 1, 0, 1, 1, 1, 0, 1, 0]);

    let ellipse5 = get_structuring_element(MorphShape::Ellipse, 5, 5).unwrap();
    assert_eq!(
        ellipse5.data,
        vec![
            0, 0, 1, 0, 0, //
            1, 1, 1, 1, 1, //
            1, 1, 1, 1, 1, //
            1, 1, 1, 1, 1, //
            0, 0, 1, 0, 0,
        ]
    );
    assert!(matches!(
        get_structuring_element(MorphShape::Rect, 0, 3),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // 2. Verify erode/dilate/morphology_ex across 1/3/4ch, strided inputs, Rect/Cross/Ellipse/asymmetric
    let kernels = [
        ("rect3", rect3),
        (
            "rect5",
            get_structuring_element(MorphShape::Rect, 5, 5).unwrap(),
        ),
        (
            "rect2x4",
            get_structuring_element(MorphShape::Rect, 2, 4).unwrap(),
        ),
        ("cross3", cross3),
        ("ellipse5", ellipse5),
    ];

    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for &ch in &[1u8, 3, 4] {
        let src = make_strided_u8(19, 27, ch, 11);
        for (kname, kernel) in &kernels {
            for &iters in &[0usize, 1, 2] {
                // Erode & Dilate
                let e = erode(&src, kernel, iters).unwrap();
                erode_into(&src, &mut dst, kernel, iters, &mut scratch).unwrap();
                assert_eq!(max_abs_diff(&e, &dst), 0);
                let ref_e = ref_iterate(&src, kernel, false, iters);
                assert_eq!(
                    max_abs_diff(&e, &ref_e),
                    0,
                    "erode mismatch ch={ch} {kname} iters={iters}"
                );

                let d = dilate(&src, kernel, iters).unwrap();
                dilate_into(&src, &mut dst, kernel, iters, &mut scratch).unwrap();
                assert_eq!(max_abs_diff(&d, &dst), 0);
                let ref_d = ref_iterate(&src, kernel, true, iters);
                assert_eq!(
                    max_abs_diff(&d, &ref_d),
                    0,
                    "dilate mismatch ch={ch} {kname} iters={iters}"
                );

                // All 7 MorphOp variants
                let ref_open = ref_iterate(&ref_e, kernel, true, iters);
                let ref_close = ref_iterate(&ref_d, kernel, false, iters);
                let ref_grad = ref_sub(&ref_d, &ref_e);
                let ref_tophat = ref_sub(&src, &ref_open);
                let ref_blackhat = ref_sub(&ref_close, &src);

                for (op, expected) in [
                    (MorphOp::Erode, &ref_e),
                    (MorphOp::Dilate, &ref_d),
                    (MorphOp::Open, &ref_open),
                    (MorphOp::Close, &ref_close),
                    (MorphOp::Gradient, &ref_grad),
                    (MorphOp::TopHat, &ref_tophat),
                    (MorphOp::BlackHat, &ref_blackhat),
                ] {
                    let actual = morphology_ex(&src, op, kernel, iters).unwrap();
                    morphology_ex_into(&src, &mut dst, op, kernel, iters, &mut scratch).unwrap();
                    assert_eq!(max_abs_diff(&actual, &dst), 0);
                    assert_eq!(
                        max_abs_diff(&actual, expected),
                        0,
                        "morphology_ex {op:?} mismatch ch={ch} {kname} iters={iters}"
                    );
                }
            }
        }
    }

    // 3. Strong exception safety on invalid kernels (all-zero, 3ch, empty)
    let src = make_strided_u8(8, 8, 3, 4);
    let mut guarded = Mat::try_new(4, 4, 1).unwrap();
    guarded.data.fill(0x5B);
    let snap = guarded.data.clone();
    let zero_k = Mat::try_new(3, 3, 1).unwrap();
    let ch3_k = Mat::try_new(3, 3, 3).unwrap();
    assert!(erode_into(&src, &mut guarded, &zero_k, 1, &mut scratch).is_err());
    assert!(dilate_into(&src, &mut guarded, &ch3_k, 1, &mut scratch).is_err());
    assert!(morphology_ex_into(
        &src,
        &mut guarded,
        MorphOp::Open,
        &Mat::empty(),
        1,
        &mut scratch
    )
    .is_err());
    assert_eq!(guarded.data, snap);
}

#[test]
fn golden_connected_components_and_distance_transform_match_bruteforce_reference() {
    use std::collections::VecDeque;

    fn make_strided_binary(rows: i32, cols: i32, extra_pad: usize, mask: &[u8]) -> Mat {
        assert_eq!(mask.len(), (rows * cols) as usize);
        let step = cols as usize + extra_pad;
        let mut data = vec![PAD_SENTINEL; rows as usize * step];
        for r in 0..rows as usize {
            data[r * step..r * step + cols as usize]
                .copy_from_slice(&mask[r * cols as usize..(r + 1) * cols as usize]);
        }
        Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8).unwrap()
    }

    // Independent BFS brute-force Golden Reference for canonical row-major connected components.
    fn ref_ccl(src: &Mat, conn: Connectivity) -> (Vec<u32>, u32, Vec<ComponentStats>) {
        let rows = src.rows as usize;
        let cols = src.cols as usize;
        let mut labels = vec![0u32; rows * cols];
        let mut next_label = 1u32;
        let mut queue = VecDeque::new();
        let dirs4: &[(isize, isize)] = &[(-1, 0), (1, 0), (0, -1), (0, 1)];
        let dirs8: &[(isize, isize)] = &[
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ];
        let dirs = match conn {
            Connectivity::Four => dirs4,
            Connectivity::Eight => dirs8,
        };

        for r in 0..rows {
            for c in 0..cols {
                if src.row_bytes(r as i32)[c] != 0 && labels[r * cols + c] == 0 {
                    let lbl = next_label;
                    next_label += 1;
                    labels[r * cols + c] = lbl;
                    queue.push_back((r, c));
                    while let Some((cr, cc)) = queue.pop_front() {
                        for &(dr, dc) in dirs {
                            let nr = cr as isize + dr;
                            let nc = cc as isize + dc;
                            if nr >= 0 && nc >= 0 && (nr as usize) < rows && (nc as usize) < cols {
                                let (nr, nc) = (nr as usize, nc as usize);
                                if src.row_bytes(nr as i32)[nc] != 0 && labels[nr * cols + nc] == 0
                                {
                                    labels[nr * cols + nc] = lbl;
                                    queue.push_back((nr, nc));
                                }
                            }
                        }
                    }
                }
            }
        }

        let num_labels = next_label;
        let mut stats = vec![
            ComponentStats {
                left: i32::MAX,
                top: i32::MAX,
                width: 0,
                height: 0,
                area: 0,
                centroid_x: 0.0,
                centroid_y: 0.0,
            };
            num_labels as usize
        ];
        let mut max_x = vec![i32::MIN; num_labels as usize];
        let mut max_y = vec![i32::MIN; num_labels as usize];
        let mut sum_x = vec![0u64; num_labels as usize];
        let mut sum_y = vec![0u64; num_labels as usize];

        for r in 0..rows {
            for c in 0..cols {
                let l = labels[r * cols + c] as usize;
                let st = &mut stats[l];
                st.left = st.left.min(c as i32);
                st.top = st.top.min(r as i32);
                max_x[l] = max_x[l].max(c as i32);
                max_y[l] = max_y[l].max(r as i32);
                st.area += 1;
                sum_x[l] += c as u64;
                sum_y[l] += r as u64;
            }
        }
        for l in 0..num_labels as usize {
            let st = &mut stats[l];
            if st.area == 0 {
                st.left = 0;
                st.top = 0;
                st.width = 0;
                st.height = 0;
                st.centroid_x = 0.0;
                st.centroid_y = 0.0;
            } else {
                st.width = max_x[l] - st.left + 1;
                st.height = max_y[l] - st.top + 1;
                st.centroid_x = sum_x[l] as f64 / st.area as f64;
                st.centroid_y = sum_y[l] as f64 / st.area as f64;
            }
        }
        (labels, num_labels, stats)
    }

    // Independent O((W*H)^2) brute-force Golden Reference for exact L1/L2/C distance transforms.
    fn ref_dt(src: &Mat, dt: DistanceType) -> Vec<f32> {
        let rows = src.rows as usize;
        let cols = src.cols as usize;
        let mut zeros = Vec::new();
        for r in 0..rows {
            let row = src.row_bytes(r as i32);
            for (c, &v) in row.iter().enumerate() {
                if v == 0 {
                    zeros.push((r as i64, c as i64));
                }
            }
        }
        if zeros.is_empty() {
            return vec![f32::INFINITY; rows * cols];
        }
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = src.row_bytes(r as i32);
            for (c, &v) in row.iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let best = match dt {
                    DistanceType::L1 => {
                        let mut m = i64::MAX;
                        for &(zr, zc) in &zeros {
                            m = m.min((r as i64 - zr).abs() + (c as i64 - zc).abs());
                        }
                        m as f32
                    }
                    DistanceType::C => {
                        let mut m = i64::MAX;
                        for &(zr, zc) in &zeros {
                            m = m.min((r as i64 - zr).abs().max((c as i64 - zc).abs()));
                        }
                        m as f32
                    }
                    DistanceType::L2 => {
                        let mut m = i64::MAX;
                        for &(zr, zc) in &zeros {
                            let dr = r as i64 - zr;
                            let dc = c as i64 - zc;
                            m = m.min(dr * dr + dc * dc);
                        }
                        (m as f64).sqrt() as f32
                    }
                };
                out[r * cols + c] = best;
            }
        }
        out
    }

    // Build diverse synthetic binary test shapes:
    // 1. Checkerboard (maximizes provisional label count; distinguishes 4-conn vs 8-conn)
    let checkerboard: Vec<u8> = (0..11 * 13)
        .map(|i| {
            if ((i / 13) + (i % 13)) % 2 == 0 {
                255
            } else {
                0
            }
        })
        .collect();
    // 2. U-shape + nested island (tests DSU merge ordering & canonical row-major renumbering)
    let mut u_shape = vec![0u8; 10 * 12];
    for r in 1..9 {
        u_shape[r * 12 + 1] = 1;
        u_shape[r * 12 + 9] = 1;
    }
    for c in 1..=9 {
        u_shape[8 * 12 + c] = 1;
    }
    // Separate higher-row island inside the U-shape (must get label 2 while U-shape is label 1!)
    u_shape[2 * 12 + 5] = 42;
    u_shape[3 * 12 + 5] = 42;
    // 3. Spiral (multi-turn merge chain)
    let mut spiral = vec![0u8; 15 * 15];
    let (mut top, mut bottom, mut left, mut right) = (1usize, 13usize, 1usize, 13usize);
    while top <= bottom && left <= right {
        for c in left..=right {
            spiral[top * 15 + c] = 200;
        }
        for r in top..=bottom {
            spiral[r * 15 + right] = 200;
        }
        if bottom > top + 1 {
            for c in (left..=right).rev() {
                spiral[bottom * 15 + c] = 200;
            }
        }
        if right > left + 1 {
            for r in (top + 2..=bottom).rev() {
                spiral[r * 15 + left] = 200;
            }
        }
        top += 2;
        left += 2;
        if bottom < 2 || right < 2 {
            break;
        }
        bottom -= 2;
        right -= 2;
    }
    // 4. Hollow ring + single-pixel corners
    let mut ring = vec![0u8; 13 * 17];
    for r in 2..11 {
        for c in 3..14 {
            let dr = (r as i32 - 6).abs();
            let dc = (c as i32 - 8).abs();
            if dr.max(dc) == 4 || dr.max(dc) == 3 {
                ring[r * 17 + c] = 7;
            }
        }
    }
    ring[0] = 1;
    ring[16] = 1;
    ring[12 * 17] = 1;
    ring[12 * 17 + 16] = 1;

    let cases = vec![
        (
            "checkerboard",
            make_strided_binary(11, 13, 7, &checkerboard),
        ),
        ("u_shape", make_strided_binary(10, 12, 5, &u_shape)),
        ("spiral", make_strided_binary(15, 15, 9, &spiral)),
        ("ring", make_strided_binary(13, 17, 3, &ring)),
        ("all_zero", make_strided_binary(7, 9, 4, &[0u8; 63])),
        ("all_fg", make_strided_binary(7, 9, 4, &[255u8; 63])),
        ("1x1_zero", make_strided_binary(1, 1, 2, &[0])),
        ("1x1_fg", make_strided_binary(1, 1, 2, &[1])),
        (
            "1x17_alt",
            make_strided_binary(
                1,
                17,
                5,
                &[1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1],
            ),
        ),
        (
            "17x1_alt",
            make_strided_binary(
                17,
                1,
                5,
                &[1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1],
            ),
        ),
    ];

    let mut reuse_labels = Vec::new();
    let mut reuse_stats = Vec::new();
    let mut reuse_dt = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for (name, mat) in &cases {
        for &conn in &[Connectivity::Four, Connectivity::Eight] {
            let (ref_labels, ref_num, ref_stats) = ref_ccl(mat, conn);

            let cc_only = connected_components(mat, conn).unwrap();
            assert_eq!(cc_only.num_labels, ref_num, "{name} {conn:?} num_labels");
            assert_eq!(cc_only.labels, ref_labels, "{name} {conn:?} labels");
            assert!(cc_only.stats.is_empty());
            assert_eq!(cc_only.label_at(0, 0), Some(ref_labels[0]));
            assert_eq!(cc_only.label_at(-1, 0), None);
            assert_eq!(cc_only.label_at(mat.rows, 0), None);
            assert_eq!(cc_only.label_at(0, mat.cols), None);

            let cc_stats = connected_components_with_stats(mat, conn).unwrap();
            assert_eq!(cc_stats.num_labels, ref_num);
            assert_eq!(cc_stats.labels, ref_labels);
            assert_eq!(cc_stats.stats.len(), ref_stats.len());
            for (idx, (a, b)) in cc_stats.stats.iter().zip(&ref_stats).enumerate() {
                assert_eq!(a.left, b.left, "{name} {conn:?} label {idx} left");
                assert_eq!(a.top, b.top, "{name} {conn:?} label {idx} top");
                assert_eq!(a.width, b.width, "{name} {conn:?} label {idx} width");
                assert_eq!(a.height, b.height, "{name} {conn:?} label {idx} height");
                assert_eq!(a.area, b.area, "{name} {conn:?} label {idx} area");
                assert!(
                    (a.centroid_x - b.centroid_x).abs() < 1e-12,
                    "{name} {conn:?} label {idx} centroid_x: {} vs {}",
                    a.centroid_x,
                    b.centroid_x
                );
                assert!(
                    (a.centroid_y - b.centroid_y).abs() < 1e-12,
                    "{name} {conn:?} label {idx} centroid_y: {} vs {}",
                    a.centroid_y,
                    b.centroid_y
                );
            }

            let into_num = connected_components_with_stats_into(
                mat,
                conn,
                &mut reuse_labels,
                &mut reuse_stats,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(into_num, ref_num);
            assert_eq!(reuse_labels, ref_labels);
            assert_eq!(reuse_stats, cc_stats.stats);
        }

        for &dt in &[DistanceType::L1, DistanceType::L2, DistanceType::C] {
            let expected = ref_dt(mat, dt);
            let actual = distance_transform(mat, dt).unwrap();
            distance_transform_into(mat, &mut reuse_dt, dt, &mut scratch).unwrap();
            assert_eq!(actual.elem_type, ElementType::F32);
            assert_eq!(actual.channels, 1);
            assert_eq!(actual.rows, mat.rows);
            assert_eq!(actual.cols, mat.cols);
            assert_eq!(actual.data, reuse_dt.data);

            for r in 0..mat.rows as usize {
                for c in 0..mat.cols as usize {
                    let got = actual.at_f32(r as i32, c as i32).unwrap();
                    let exp = expected[r * mat.cols as usize + c];
                    if exp.is_infinite() {
                        assert!(
                            got.is_infinite() && got.is_sign_positive(),
                            "{name} {dt:?} ({r},{c}) expected +inf, got {got}"
                        );
                    } else {
                        assert!(
                            (got - exp).abs() <= 1e-5,
                            "{name} {dt:?} ({r},{c}) expected {exp}, got {got}"
                        );
                    }
                }
            }
        }
    }

    // Strong exception safety: invalid inputs must leave outputs untouched.
    let mut guarded_labels = vec![77u32; 5];
    let mut guarded_stats = vec![ComponentStats {
        left: 1,
        top: 2,
        width: 3,
        height: 4,
        area: 5,
        centroid_x: 6.0,
        centroid_y: 7.0,
    }];
    let mut guarded_dt = Mat::try_new_with_type(3, 3, 1, ElementType::F32).unwrap();
    guarded_dt.data.fill(0x3F);
    let snap_dt = guarded_dt.data.clone();
    let ch3 = make_strided_u8(4, 4, 3, 2);
    let f32_mat = Mat::try_new_with_type(4, 4, 1, ElementType::F32).unwrap();

    for bad in [&Mat::empty(), &ch3, &f32_mat] {
        assert!(connected_components_with_stats_into(
            bad,
            Connectivity::Eight,
            &mut guarded_labels,
            &mut guarded_stats,
            &mut scratch
        )
        .is_err());
        assert!(
            distance_transform_into(bad, &mut guarded_dt, DistanceType::L2, &mut scratch).is_err()
        );
    }
    assert_eq!(guarded_labels, vec![77u32; 5]);
    assert_eq!(guarded_stats.len(), 1);
    assert_eq!(guarded_stats[0].area, 5);
    assert_eq!(guarded_dt.data, snap_dt);
}

#[test]
fn golden_contours_hierarchy_and_geometry_utilities() {
    fn make_strided_binary(rows: i32, cols: i32, extra_pad: usize, mask: &[u8]) -> Mat {
        assert_eq!(mask.len(), (rows * cols) as usize);
        let step = cols as usize + extra_pad;
        let mut data = vec![PAD_SENTINEL; rows as usize * step];
        for r in 0..rows as usize {
            data[r * step..r * step + cols as usize]
                .copy_from_slice(&mask[r * cols as usize..(r + 1) * cols as usize]);
        }
        Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8).unwrap()
    }

    // 1. Nested concentric rectangles + separate 1-pixel dot + border-touching rectangle:
    //    Canvas 16x20:
    //    - Outer box: rows 1..=13, cols 1..=13 (width 13, height 13)
    //    - Hole inside outer box: rows 3..=11, cols 3..=11
    //    - Inner island inside hole: rows 5..=9, cols 5..=9
    //    - Separate 1-pixel dot at (x=17, y=2)
    //    - Border-touching 3x3 square at rows 13..=15, cols 17..=19
    let mut canvas = vec![0u8; 16 * 20];
    for r in 1..=13 {
        for c in 1..=13 {
            canvas[r * 20 + c] = 255;
        }
    }
    for r in 3..=11 {
        for c in 3..=11 {
            canvas[r * 20 + c] = 0;
        }
    }
    for r in 5..=9 {
        for c in 5..=9 {
            canvas[r * 20 + c] = 255;
        }
    }
    canvas[2 * 20 + 17] = 1; // 1-pixel isolated dot
    for r in 13..=15 {
        for c in 17..=19 {
            canvas[r * 20 + c] = 255;
        }
    }
    let img = make_strided_binary(16, 20, 7, &canvas);

    // RetrievalMode::Tree must discover all 5 contours with exact parent/child/sibling links:
    //   0: outer box (parent=-1, next=1, prev=-1, first_child=2)
    //   1: 1-pixel dot at (17, 2) (parent=-1, next=4, prev=0, first_child=-1)
    //   2: hole inside outer box (parent=0, next=-1, prev=-1, first_child=3)
    //   3: inner island (parent=2, next=-1, prev=-1, first_child=-1)
    //   4: border-touching 3x3 square (parent=-1, next=-1, prev=1, first_child=-1)
    let tree_simple = find_contours(&img, RetrievalMode::Tree, ContourApprox::Simple).unwrap();
    assert_eq!(tree_simple.contours.len(), 5);
    assert_eq!(tree_simple.hierarchy.len(), 5);
    assert_eq!(
        tree_simple.hierarchy[0],
        ContourHierarchy {
            next: 1,
            prev: -1,
            first_child: 2,
            parent: -1
        }
    );
    assert_eq!(
        tree_simple.hierarchy[1],
        ContourHierarchy {
            next: 4,
            prev: 0,
            first_child: -1,
            parent: -1
        }
    );
    assert_eq!(
        tree_simple.hierarchy[2],
        ContourHierarchy {
            next: -1,
            prev: -1,
            first_child: 3,
            parent: 0
        }
    );
    assert_eq!(
        tree_simple.hierarchy[3],
        ContourHierarchy {
            next: -1,
            prev: -1,
            first_child: -1,
            parent: 2
        }
    );
    assert_eq!(
        tree_simple.hierarchy[4],
        ContourHierarchy {
            next: -1,
            prev: 1,
            first_child: -1,
            parent: -1
        }
    );

    // Outer box Simple contour has 4 corners, area = 12 * 12 = 144.0, perimeter = 48.0, bbox (1,1,13,13)
    assert_eq!(tree_simple.contours[0].len(), 4);
    assert!((contour_area(&tree_simple.contours[0]) - 144.0).abs() < 1e-9);
    assert!((arc_length(&tree_simple.contours[0], true) - 48.0).abs() < 1e-9);
    assert_eq!(
        bounding_rect(&tree_simple.contours[0]),
        Some(Rect::new(1, 1, 13, 13))
    );
    // 1-pixel dot
    assert_eq!(tree_simple.contours[1], vec![Point::new(17, 2)]);
    assert_eq!(contour_area(&tree_simple.contours[1]), 0.0);
    assert_eq!(
        bounding_rect(&tree_simple.contours[1]),
        Some(Rect::new(17, 2, 1, 1))
    );
    // Inner island: 5x5 square -> Simple has 4 corners, area = 4*4 = 16.0, bbox (5,5,5,5)
    assert_eq!(tree_simple.contours[3].len(), 4);
    assert!((contour_area(&tree_simple.contours[3]) - 16.0).abs() < 1e-9);
    assert_eq!(
        bounding_rect(&tree_simple.contours[3]),
        Some(Rect::new(5, 5, 5, 5))
    );
    // Border-touching 3x3 square at (17..=19, 13..=15) -> area = 2*2 = 4.0, bbox (17,13,3,3)
    assert_eq!(tree_simple.contours[4].len(), 4);
    assert!((contour_area(&tree_simple.contours[4]) - 4.0).abs() < 1e-9);
    assert_eq!(
        bounding_rect(&tree_simple.contours[4]),
        Some(Rect::new(17, 13, 3, 3))
    );

    // RetrievalMode::External must return ONLY the 3 top-level outer contours (0, 1, 4),
    // excluding BOTH the hole AND the inner island nested inside the hole!
    let ext = find_contours(&img, RetrievalMode::External, ContourApprox::Simple).unwrap();
    assert_eq!(ext.contours.len(), 3);
    assert_eq!(ext.contours[0], tree_simple.contours[0]);
    assert_eq!(ext.contours[1], tree_simple.contours[1]);
    assert_eq!(ext.contours[2], tree_simple.contours[4]);
    assert!(ext
        .hierarchy
        .iter()
        .all(|h| h.parent == -1 && h.first_child == -1));

    // RetrievalMode::List returns all 5 contours in flat sibling list
    let list = find_contours(&img, RetrievalMode::List, ContourApprox::None).unwrap();
    assert_eq!(list.contours.len(), 5);
    assert_eq!(list.contours[0].len(), 48); // Full boundary of 13x13 box = 4 * 12 = 48 pixels
    assert!(list
        .hierarchy
        .iter()
        .all(|h| h.parent == -1 && h.first_child == -1));

    // Verify `find_contours_into` matches `find_contours` bit-for-bit across reuse
    let mut reuse_c = Vec::new();
    let mut reuse_h = Vec::new();
    let mut scratch = ScratchBuf::new();
    find_contours_into(
        &img,
        RetrievalMode::Tree,
        ContourApprox::Simple,
        &mut reuse_c,
        &mut reuse_h,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(reuse_c, tree_simple.contours);
    assert_eq!(reuse_h, tree_simple.hierarchy);

    // 2. Geometry utilities: signed area, approx_poly_dp, convex_hull, draw_contours
    let ccw_sq = [
        Point::new(0, 0),
        Point::new(10, 0),
        Point::new(10, 10),
        Point::new(0, 10),
    ];
    let cw_sq = [
        Point::new(0, 0),
        Point::new(0, 10),
        Point::new(10, 10),
        Point::new(10, 0),
    ];
    assert!((contour_area_signed(&ccw_sq) - 100.0).abs() < 1e-12);
    assert!((contour_area_signed(&cw_sq) + 100.0).abs() < 1e-12);
    assert!((arc_length(&ccw_sq, false) - 30.0).abs() < 1e-12);
    assert!((arc_length(&ccw_sq, true) - 40.0).abs() < 1e-12);

    // Ramer-Douglas-Peucker simplifies the 48-point box boundary back to 4 corners
    let approx = approx_poly_dp(&list.contours[0], 0.5, true);
    assert_eq!(approx.len(), 4);
    assert!((contour_area(&approx) - 144.0).abs() < 1e-9);

    // Open polyline RDP keeps sharp kink and drops collinear/near-collinear points
    let open_line = [
        Point::new(0, 0),
        Point::new(5, 0),
        Point::new(10, 1),
        Point::new(15, 0),
        Point::new(20, 0),
    ];
    assert_eq!(
        approx_poly_dp(&open_line, 0.5, false),
        vec![Point::new(0, 0), Point::new(10, 1), Point::new(20, 0)]
    );
    assert_eq!(
        approx_poly_dp(&open_line, 2.0, false),
        vec![Point::new(0, 0), Point::new(20, 0)]
    );

    // Convex hull with duplicates, interior points, and collinear edge points
    let cloud = [
        Point::new(0, 0),
        Point::new(5, 0),
        Point::new(10, 0),
        Point::new(10, 0), // duplicate
        Point::new(5, 5),  // interior
        Point::new(10, 10),
        Point::new(0, 10),
        Point::new(0, 5), // collinear on edge
    ];
    let hull = convex_hull(&cloud);
    assert_eq!(hull.len(), 4);
    assert!((contour_area(&hull) - 100.0).abs() < 1e-12);
    // Collinear-only set reduces to its 2 endpoints
    assert_eq!(
        convex_hull(&[Point::new(0, 0), Point::new(3, 3), Point::new(6, 6)]),
        vec![Point::new(0, 0), Point::new(6, 6)]
    );

    // draw_contours filled (`thickness = -1`) and outline (`thickness = 1`)
    let mut draw_dst = Mat::try_new(16, 20, 1).unwrap();
    draw_contours(
        &mut draw_dst,
        &tree_simple.contours,
        Some(3),
        Scalar::all(200),
        -1,
    )
    .unwrap();
    assert_eq!(draw_dst.row_bytes(7)[7], 200); // interior of 5x5 inner island
    assert_eq!(draw_dst.row_bytes(0)[0], 0); // outside
    assert!(draw_contours(
        &mut draw_dst,
        &tree_simple.contours,
        Some(99),
        Scalar::all(1),
        1
    )
    .is_err());

    // Strong exception safety on invalid input
    let snap_c = reuse_c.clone();
    let snap_h = reuse_h.clone();
    assert!(find_contours_into(
        &Mat::empty(),
        RetrievalMode::Tree,
        ContourApprox::Simple,
        &mut reuse_c,
        &mut reuse_h,
        &mut scratch,
    )
    .is_err());
    assert_eq!(reuse_c, snap_c);
    assert_eq!(reuse_h, snap_h);
}

#[test]
fn golden_match_template_and_min_max_loc_match_f64_reference() {
    use rustcv::core::f16::F16;

    // Independent O(H*W*h*w) f64 Golden Reference for all 6 template matching methods.
    fn ref_match_template(image: &Mat, tmpl: &Mat, method: TemplateMatchMethod) -> Vec<f32> {
        let ch = image.channels as usize;
        let res_h = (image.rows - tmpl.rows + 1) as usize;
        let res_w = (image.cols - tmpl.cols + 1) as usize;
        let th = tmpl.rows as usize;
        let tw = tmpl.cols as usize;
        let n = (th * tw) as f64;

        let mut t_mean = [0.0f64; 3];
        let mut t_sq_total = 0.0f64;
        for ty in 0..th {
            let row = tmpl.row_bytes(ty as i32);
            for tx in 0..tw {
                for c in 0..ch {
                    let v = f64::from(row[tx * ch + c]);
                    t_mean[c] += v;
                    t_sq_total += v * v;
                }
            }
        }
        for m in t_mean.iter_mut().take(ch) {
            *m /= n;
        }
        let mut t_var_total = 0.0f64;
        for ty in 0..th {
            let row = tmpl.row_bytes(ty as i32);
            for tx in 0..tw {
                for c in 0..ch {
                    let d = f64::from(row[tx * ch + c]) - t_mean[c];
                    t_var_total += d * d;
                }
            }
        }

        let mut out = vec![0.0f32; res_h * res_w];
        for y in 0..res_h {
            for x in 0..res_w {
                let mut i_mean = [0.0f64; 3];
                let mut sq_diff = 0.0f64;
                let mut ccorr = 0.0f64;
                let mut i_sq_total = 0.0f64;
                for ty in 0..th {
                    let i_row = image.row_bytes((y + ty) as i32);
                    let t_row = tmpl.row_bytes(ty as i32);
                    for tx in 0..tw {
                        for c in 0..ch {
                            let iv = f64::from(i_row[(x + tx) * ch + c]);
                            let tv = f64::from(t_row[tx * ch + c]);
                            let diff = tv - iv;
                            sq_diff += diff * diff;
                            ccorr += tv * iv;
                            i_sq_total += iv * iv;
                            i_mean[c] += iv;
                        }
                    }
                }
                for m in i_mean.iter_mut().take(ch) {
                    *m /= n;
                }
                let mut ccoeff = 0.0f64;
                let mut i_var_total = 0.0f64;
                for ty in 0..th {
                    let i_row = image.row_bytes((y + ty) as i32);
                    let t_row = tmpl.row_bytes(ty as i32);
                    for tx in 0..tw {
                        for c in 0..ch {
                            let id = f64::from(i_row[(x + tx) * ch + c]) - i_mean[c];
                            let td = f64::from(t_row[tx * ch + c]) - t_mean[c];
                            ccoeff += td * id;
                            i_var_total += id * id;
                        }
                    }
                }

                let val = match method {
                    TemplateMatchMethod::SqDiff => sq_diff,
                    TemplateMatchMethod::SqDiffNormed => {
                        let denom = (t_sq_total * i_sq_total).sqrt();
                        if denom == 0.0 {
                            if sq_diff == 0.0 {
                                0.0
                            } else {
                                1.0
                            }
                        } else {
                            sq_diff / denom
                        }
                    }
                    TemplateMatchMethod::CCorr => ccorr,
                    TemplateMatchMethod::CCorrNormed => {
                        let denom = (t_sq_total * i_sq_total).sqrt();
                        if denom == 0.0 {
                            0.0
                        } else {
                            (ccorr / denom).clamp(0.0, 1.0)
                        }
                    }
                    TemplateMatchMethod::CCoeff => ccoeff,
                    TemplateMatchMethod::CCoeffNormed => {
                        let denom = (t_var_total * i_var_total).sqrt();
                        if denom <= 1e-12 {
                            0.0
                        } else {
                            (ccoeff / denom).clamp(-1.0, 1.0)
                        }
                    }
                };
                out[y * res_w + x] = val as f32;
            }
        }
        out
    }

    let methods = [
        TemplateMatchMethod::SqDiff,
        TemplateMatchMethod::SqDiffNormed,
        TemplateMatchMethod::CCorr,
        TemplateMatchMethod::CCorrNormed,
        TemplateMatchMethod::CCoeff,
        TemplateMatchMethod::CCoeffNormed,
    ];

    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for &ch in &[1u8, 3] {
        // Build strided image (23x29) and embed an exact non-repeating 5x7 template at (x=13, y=9)
        let mut img = make_strided_u8(23, 29, ch, 9);
        let mut tmpl_data = vec![PAD_SENTINEL; 5 * (7 * ch as usize + 5)];
        let t_step = 7 * ch as usize + 5;
        for ty in 0..5usize {
            for tx in 0..7usize {
                for c in 0..ch as usize {
                    let v = ((ty * 47 + tx * 29 + c * 73 + 17) % 256) as u8;
                    tmpl_data[ty * t_step + tx * ch as usize + c] = v;
                    img.row_bytes_mut((9 + ty) as i32)[(13 + tx) * ch as usize + c] = v;
                }
            }
        }
        let tmpl = Mat::from_raw_parts(tmpl_data, 5, 7, t_step, ch, ElementType::U8).unwrap();

        for &method in &methods {
            let expected = ref_match_template(&img, &tmpl, method);
            let actual = match_template(&img, &tmpl, method).unwrap();
            match_template_into(&img, &tmpl, &mut dst, method, &mut scratch).unwrap();
            assert_eq!(actual.rows, 23 - 5 + 1);
            assert_eq!(actual.cols, 29 - 7 + 1);
            assert_eq!(actual.channels, 1);
            assert_eq!(actual.elem_type, ElementType::F32);
            assert_eq!(actual.data, dst.data);

            for r in 0..actual.rows as usize {
                for c in 0..actual.cols as usize {
                    let got = actual.at_f32(r as i32, c as i32).unwrap();
                    let exp = expected[r * actual.cols as usize + c];
                    assert!(
                        got.is_finite(),
                        "ch={ch} {method:?} non-finite at ({r},{c})"
                    );
                    let tol = 1e-4 * exp.abs().max(1.0);
                    assert!(
                        (got - exp).abs() <= tol,
                        "ch={ch} {method:?} ({r},{c}): got {got}, expected {exp} (tol {tol})"
                    );
                }
            }

            // Peak localization via `min_max_loc`
            let mm = min_max_loc(&actual).unwrap();
            match method {
                TemplateMatchMethod::SqDiff | TemplateMatchMethod::SqDiffNormed => {
                    assert_eq!(mm.min_loc, Point::new(13, 9), "ch={ch} {method:?}");
                    assert!(mm.min_val.abs() <= 1e-6);
                }
                TemplateMatchMethod::CCorrNormed | TemplateMatchMethod::CCoeffNormed => {
                    assert_eq!(mm.max_loc, Point::new(13, 9), "ch={ch} {method:?}");
                    assert!((mm.max_val - 1.0).abs() <= 1e-5);
                }
                TemplateMatchMethod::CCorr | TemplateMatchMethod::CCoeff => {
                    // Unnormalized correlation/covariance peak must match the f64 reference peak.
                    let (ref_max_idx, _) = expected
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    let ref_max_loc = Point::new(
                        (ref_max_idx % actual.cols as usize) as i32,
                        (ref_max_idx / actual.cols as usize) as i32,
                    );
                    assert_eq!(mm.max_loc, ref_max_loc, "ch={ch} {method:?}");
                }
            }
        }
    }

    // Constant-zero & constant-nonzero edge cases (must NEVER produce NaN/Inf!)
    let const_img = Mat::try_new(8, 8, 1).unwrap(); // all zeros
    let mut const_nz = Mat::try_new(4, 4, 1).unwrap();
    const_nz.data.fill(77);
    for &method in &methods {
        for (im, tm) in [(&const_img, &const_nz), (&const_nz, &const_nz)] {
            let out = match_template(im, tm, method).unwrap();
            for r in 0..out.rows {
                for c in 0..out.cols {
                    let v = out.at_f32(r, c).unwrap();
                    assert!(v.is_finite(), "constant edge case {method:?} emitted {v}");
                }
            }
        }
    }

    // Verify `min_max_loc` across U8, U16, I16, F16, F32 + NaN skipping + all-NaN rejection
    let mut f32_m = Mat::try_new_with_type(2, 3, 1, ElementType::F32).unwrap();
    let vals = [f32::NAN, -2.5f32, 9.0, -2.5, 9.0, f32::NAN];
    for (i, &v) in vals.iter().enumerate() {
        f32_m.data[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
    }
    let mm_f32 = min_max_loc(&f32_m).unwrap();
    assert_eq!(mm_f32.min_val, -2.5);
    assert_eq!(mm_f32.min_loc, Point::new(1, 0)); // first occurrence wins tie
    assert_eq!(mm_f32.max_val, 9.0);
    assert_eq!(mm_f32.max_loc, Point::new(2, 0));

    let mut f16_m = Mat::try_new_with_type(1, 3, 1, ElementType::F16).unwrap();
    for (i, v) in [F16::from_f32(1.5), F16::NAN, F16::from_f32(-3.25)]
        .iter()
        .enumerate()
    {
        f16_m.data[i * 2..(i + 1) * 2].copy_from_slice(&v.to_bits().to_ne_bytes());
    }
    let mm_f16 = min_max_loc(&f16_m).unwrap();
    assert!((mm_f16.min_val - (-3.25)).abs() < 1e-6);
    assert_eq!(mm_f16.min_loc, Point::new(2, 0));
    assert!((mm_f16.max_val - 1.5).abs() < 1e-6);
    assert_eq!(mm_f16.max_loc, Point::new(0, 0));

    let mut all_nan = Mat::try_new_with_type(2, 2, 1, ElementType::F32).unwrap();
    for chunk in all_nan.data.as_chunks_mut::<4>().0 {
        *chunk = f32::NAN.to_ne_bytes();
    }
    assert!(min_max_loc(&all_nan).is_err());

    // Strong exception safety: template > image or channel mismatch leaves `dst` untouched
    let snap = dst.data.clone();
    let small = Mat::try_new(3, 3, 1).unwrap();
    let big = Mat::try_new(5, 5, 1).unwrap();
    let ch3 = Mat::try_new(5, 5, 3).unwrap();
    assert!(match_template_into(
        &small,
        &big,
        &mut dst,
        TemplateMatchMethod::SqDiff,
        &mut scratch
    )
    .is_err());
    assert!(match_template_into(
        &big,
        &ch3,
        &mut dst,
        TemplateMatchMethod::SqDiff,
        &mut scratch
    )
    .is_err());
    assert_eq!(dst.data, snap);
}

#[test]
fn golden_find_homography_ransac_and_undistort_roundtrip() {
    fn apply_h(h: &[f64; 9], (x, y): (f64, f64)) -> (f64, f64) {
        let w = h[6] * x + h[7] * y + h[8];
        (
            (h[0] * x + h[1] * y + h[2]) / w,
            (h[3] * x + h[4] * y + h[5]) / w,
        )
    }

    // 1. Exact 4-point homography recovery
    let h_gt = [
        1.15, -0.18, 14.5, //
        0.12, 0.92, -6.25, //
        0.0004, -0.0003, 1.0,
    ];
    let quad_src = [(10.0, 12.0), (110.0, 15.0), (105.0, 95.0), (14.0, 90.0)];
    let quad_dst: Vec<(f64, f64)> = quad_src.iter().map(|&p| apply_h(&h_gt, p)).collect();
    let res4 = find_homography(&quad_src, &quad_dst, None).unwrap();
    assert_eq!(res4.inliers, 4);
    assert_eq!(res4.inlier_mask, vec![true; 4]);
    for (i, (&got, &exp)) in res4.matrix.iter().zip(&h_gt).enumerate() {
        assert!(
            (got - exp).abs() < 1e-6,
            "4-pt H[{i}] mismatch: got {got}, expected {exp}"
        );
    }

    // 2. RANSAC recovery under 30% gross outliers (14 inliers + 6 gross outliers)
    let mut src_20 = Vec::with_capacity(20);
    let mut dst_20 = Vec::with_capacity(20);
    let mut expected_mask = Vec::with_capacity(20);
    for i in 0..20usize {
        let x = 8.0 + ((i % 5) as f64) * 24.0 + ((i / 5) as f64) * 3.0;
        let y = 10.0 + ((i / 5) as f64) * 22.0 + ((i % 3) as f64) * 2.5;
        src_20.push((x, y));
        let mapped = apply_h(&h_gt, (x, y));
        if matches!(i, 2 | 5 | 9 | 12 | 16 | 19) {
            dst_20.push((mapped.0 + 45.0, mapped.1 - 52.0));
            expected_mask.push(false);
        } else {
            dst_20.push(mapped);
            expected_mask.push(true);
        }
    }
    let ransac_res = find_homography(&src_20, &dst_20, Some(HomographyConfig::default())).unwrap();
    assert_eq!(ransac_res.inliers, 14);
    assert_eq!(ransac_res.inlier_mask, expected_mask);
    for (i, (&got, &exp)) in ransac_res.matrix.iter().zip(&h_gt).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "RANSAC H[{i}] mismatch: got {got}, expected {exp}"
        );
    }

    // 3. End-to-end `find_homography -> warp_perspective_into` alignment check
    let src_img = make_strided_u8(48, 64, 3, 7);
    let mut warped_gt = Mat::empty();
    let mut warped_est = Mat::empty();
    warp_perspective_into(
        &src_img,
        &mut warped_gt,
        &h_gt,
        64,
        48,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::all(0)),
    )
    .unwrap();
    warp_perspective_into(
        &src_img,
        &mut warped_est,
        &ransac_res.matrix,
        64,
        48,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::all(0)),
    )
    .unwrap();
    assert_eq!(max_abs_diff(&warped_gt, &warped_est), 0);

    // 4. Degenerate / collinear / invalid homography inputs cleanly rejected
    let collinear = [(0.0, 0.0), (1.0, 2.0), (2.0, 4.0), (3.0, 6.0)];
    assert!(matches!(
        find_homography(&collinear, &quad_dst, None),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        find_homography(&quad_src[..3], &quad_dst[..3], None),
        Err(RustCvError::InvalidDimensions(_))
    ));
    let nan_pts = [(f64::NAN, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    assert!(find_homography(&nan_pts, &quad_dst, None).is_err());

    // 5. Lens undistortion: zero distortion is 0-LSB identity on strided 3ch Mat
    let k = CameraIntrinsics {
        fx: 80.0,
        fy: 80.0,
        cx: 32.0,
        cy: 24.0,
    };
    let zero_dist = DistortionCoeffs::default();
    let ident = undistort(
        &src_img,
        k,
        zero_dist,
        None,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::all(0)),
    )
    .unwrap();
    assert_eq!(max_abs_diff(&src_img, &ident), 0);

    // 6. Synthetic barrel & pincushion + tangential distortion roundtrip
    for dist in [
        DistortionCoeffs {
            k1: -0.25,
            k2: 0.05,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        },
        DistortionCoeffs {
            k1: 0.22,
            k2: -0.04,
            p1: 0.01,
            p2: -0.015,
            k3: 0.005,
        },
    ] {
        let (mx, my) = init_undistort_rectify_map(k, dist, None, 64, 48).unwrap();
        let mut distorted = Mat::try_new(48, 64, 1).unwrap();
        for v in 8..40i32 {
            for u in 10..54i32 {
                if v == 24 || u == 32 {
                    let su = mx.at_f32(v, u).unwrap().round() as i32;
                    let sv = my.at_f32(v, u).unwrap().round() as i32;
                    if (0..64).contains(&su) && (0..48).contains(&sv) {
                        distorted.row_bytes_mut(sv)[su as usize] = 255;
                    }
                }
            }
        }
        let mut map_x = Mat::empty();
        let mut map_y = Mat::empty();
        let mut restored = Mat::empty();
        undistort_into(
            &distorted,
            &mut restored,
            k,
            dist,
            None,
            Interpolation::Nearest,
            BorderMode::Constant(Scalar::all(0)),
            &mut map_x,
            &mut map_y,
        )
        .unwrap();
        assert_eq!(map_x.data, mx.data);
        assert_eq!(map_y.data, my.data);
        for u in 14..50i32 {
            assert_eq!(restored.row_bytes(24)[u as usize], 255);
        }
        for v in 12..36i32 {
            assert_eq!(restored.row_bytes(v)[32], 255);
        }
    }

    // 7. Strong exception safety on invalid intrinsics/dimensions
    let mut map_x = Mat::try_new_with_type(2, 2, 1, ElementType::F32).unwrap();
    let mut map_y = Mat::try_new_with_type(2, 2, 1, ElementType::F32).unwrap();
    map_x.data.fill(0x2A);
    map_y.data.fill(0x2B);
    let snap_x = map_x.data.clone();
    let snap_y = map_y.data.clone();
    let bad_k = CameraIntrinsics {
        fx: 0.0,
        fy: 80.0,
        cx: 32.0,
        cy: 24.0,
    };
    assert!(init_undistort_rectify_map_into(
        bad_k, zero_dist, None, 64, 48, &mut map_x, &mut map_y
    )
    .is_err());
    assert_eq!(map_x.data, snap_x);
    assert_eq!(map_y.data, snap_y);
}
