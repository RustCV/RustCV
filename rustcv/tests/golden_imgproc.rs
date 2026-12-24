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
    apply_color_map, box_blur, canny, clahe, gaussian_blur, get_rotation_matrix_2d, letterbox,
    remap, resize, sharpen, sobel, threshold, warp_affine, warp_perspective, BlurKernel,
    BorderMode, ColorMap, Interpolation, ThresholdType,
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

    for (kernel, weights) in [
        (BlurKernel::Size3, vec![1.0, 2.0, 1.0]),
        (BlurKernel::Size5, vec![1.0, 4.0, 6.0, 4.0, 1.0]),
    ] {
        let actual = gaussian_blur(&src, kernel).unwrap();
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
}

#[test]
fn golden_clahe_expands_low_contrast_dynamic_range() {
    // Low-contrast ramp compressed into [100, 130]
    let mut low_contrast = Mat::try_new(64, 64, 1).unwrap();
    for r in 0..64 {
        let row = low_contrast.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            *px = 100 + ((c * 30) / 63) as u8;
        }
    }

    let enhanced = clahe(&low_contrast, 3.0, (4, 4)).unwrap();
    let min_v = *enhanced.data.iter().min().unwrap();
    let max_v = *enhanced.data.iter().max().unwrap();
    assert!(
        max_v - min_v > 120,
        "CLAHE should substantially expand dynamic range (got {min_v}..={max_v})"
    );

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
    assert_eq!((jet.rows, jet.cols, jet.channels), (1, 256, 3));
    // Jet(0) is deep blue (B > R, G == 0); Jet(128) is green-dominant; Jet(255) is deep red (R > B)
    let j0 = jet.at_bgr(0, 0).unwrap();
    let j128 = jet.at_bgr(0, 128).unwrap();
    let j255 = jet.at_bgr(0, 255).unwrap();
    assert!(j0[0] >= 120 && j0[1] == 0 && j0[2] == 0, "Jet(0)={j0:?}");
    assert!(j128[1] >= 240, "Jet(128)={j128:?}");
    assert!(
        j255[2] >= 120 && j255[1] == 0 && j255[0] == 0,
        "Jet(255)={j255:?}"
    );

    let inferno = apply_color_map(&ramp, ColorMap::Inferno).unwrap();
    let i0 = inferno.at_bgr(0, 0).unwrap();
    let i255 = inferno.at_bgr(0, 255).unwrap();
    // Inferno(0) is near-black; Inferno(255) is bright warm yellow-white
    assert!(i0[0] < 15 && i0[1] < 15 && i0[2] < 15, "Inferno(0)={i0:?}");
    assert!(
        i255[2] >= 240 && i255[1] >= 240 && i255[0] >= 140,
        "Inferno(255)={i255:?}"
    );

    // ScratchBuf smoke check (ensures import stays used for filter scratch APIs)
    let mut _scratch = ScratchBuf::new();
}
