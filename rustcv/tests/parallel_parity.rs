//! Bit-exact parity verification between single-threaded (`num_threads = 1`) and multi-core
//! row-striped (`num_threads = 4`) execution across all parallelized `rustcv::imgproc` operators.

use rustcv::core::mat::{ElementType, Mat, ScratchBuf, TensorLayout};
use rustcv::core::parallel::{ParallelConfig, ParallelPool};
use rustcv::core::types::Scalar;
use rustcv::imgproc::{
    blob_from_image_into, canny_into, clahe_into, cvt_color_into, dilate_into, equalize_hist_into,
    erode_into, gaussian_blur_into, get_rotation_matrix_2d, get_structuring_element,
    init_undistort_rectify_map_into, letterbox_into, match_template_into, morphology_ex_into,
    pyr_down_into, pyr_up_into, remap_into, resize_into, sobel_into, undistort_into,
    warp_affine_into, warp_perspective_into, BlobConfig, BlobResizeMode, BlurKernel, BorderMode,
    CameraIntrinsics, ColorConversionCode, DistortionCoeffs, Interpolation, MorphOp, MorphShape,
    TemplateMatchMethod,
};

fn make_strided(rows: i32, cols: i32, channels: u8, pad: usize) -> Mat {
    let ch = usize::from(channels);
    let step = (cols as usize) * ch + pad;
    let mut data = vec![0xA5u8; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for k in 0..ch {
                data[r * step + c * ch + k] =
                    ((r * 37 + c * 19 + k * 71 + (r ^ c) * 13) & 0xFF) as u8;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

#[test]
fn multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators() {
    let seq_pool = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();
    let par_pool = ParallelPool::new(
        ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(7),
    )
    .unwrap();

    // Non-multiple-of-chunk dimensions (131 x 163) with padded row strides.
    let bgr = make_strided(131, 163, 3, 19);
    let bgra = make_strided(131, 163, 4, 15);
    let gray = make_strided(131, 163, 1, 17);

    let mut d_seq = Mat::empty();
    let mut d_par = Mat::empty();
    let mut s_seq = ScratchBuf::new();
    let mut s_par = ScratchBuf::new();

    // 1. cvt_color_into (all conversion codes)
    for (src, code) in [
        (&bgr, ColorConversionCode::BgrToRgb),
        (&bgr, ColorConversionCode::RgbToBgr),
        (&bgr, ColorConversionCode::BgrToGray),
        (&gray, ColorConversionCode::GrayToBgr),
        (&bgr, ColorConversionCode::BgrToHsv),
        (&bgra, ColorConversionCode::BgraToBgr),
        (&bgr, ColorConversionCode::BgrToBgra),
    ] {
        seq_pool.install(|| cvt_color_into(src, &mut d_seq, code).unwrap());
        par_pool.install(|| cvt_color_into(src, &mut d_par, code).unwrap());
        assert_eq!(d_par.data, d_seq.data, "cvt_color {code:?} mismatch");
    }

    // 2. resize_into (Nearest & Bilinear, 1:1, 2:1, arbitrary, >2048 fallback) & letterbox_into
    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        for &(w, h) in &[(73, 59), (163, 197), (263, 197)] {
            for src in [&gray, &bgr, &bgra] {
                seq_pool.install(|| resize_into(src, &mut d_seq, w, h, interp).unwrap());
                par_pool.install(|| resize_into(src, &mut d_par, w, h, interp).unwrap());
                assert_eq!(
                    d_par.data, d_seq.data,
                    "resize {interp:?} {}ch -> {w}x{h} mismatch",
                    src.channels
                );
            }
        }
    }
    let bgr_even = make_strided(97, 164, 3, 11);
    for &(w, h) in &[(164, 131), (82, 131), (82, 49)] {
        seq_pool
            .install(|| resize_into(&bgr_even, &mut d_seq, w, h, Interpolation::Bilinear).unwrap());
        par_pool
            .install(|| resize_into(&bgr_even, &mut d_par, w, h, Interpolation::Bilinear).unwrap());
        assert_eq!(d_par.data, d_seq.data, "resize 1:1/2:1 -> {w}x{h} mismatch");
    }
    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        for src in [&gray, &bgr, &bgra] {
            // Vertical padding (`pad_y > 0`) AND horizontal padding (`pad_x > 0`, non-zero `dst_x0`)
            for &(dst_w, dst_h) in &[(224, 224), (320, 120)] {
                let fill = Scalar::new(17, 114, 203);
                let info_seq = seq_pool.install(|| {
                    letterbox_into(src, &mut d_seq, dst_w, dst_h, fill, interp).unwrap()
                });
                let info_par = par_pool.install(|| {
                    letterbox_into(src, &mut d_par, dst_w, dst_h, fill, interp).unwrap()
                });
                assert_eq!(info_par, info_seq);
                if dst_w == 320 {
                    assert!(info_par.pad_x > 0, "expected horizontal padding case");
                }
                assert_eq!(
                    d_par.data, d_seq.data,
                    "letterbox {interp:?} {}ch -> {dst_w}x{dst_h} mismatch",
                    src.channels
                );
            }
        }
    }

    // 3. warp_affine_into, warp_perspective_into & remap_into (1/3/4ch + non-uniform constant border)
    let affine_list = [
        get_rotation_matrix_2d(81.5, 65.5, 23.0, 1.15),
        get_rotation_matrix_2d(81.5, 65.5, 90.0, 1.0),
        get_rotation_matrix_2d(81.5, 65.5, 180.0, 1.0),
        [-1.3, 0.25, 140.0, -0.15, 0.9, 10.0],
    ];
    let homography = [1.02, 0.03, -4.0, -0.02, 0.98, 3.0, 0.0002, -0.0001, 1.0];
    let map_x_step = 173 * 4 + 12;
    let map_y_step = 173 * 4 + 8;
    let mut map_x_raw = vec![0xFFu8; 139 * map_x_step];
    let mut map_y_raw = vec![0xFFu8; 139 * map_y_step];
    for r in 0..139usize {
        for c in 0..173usize {
            let fx = if r == 0 && c == 0 {
                f32::NAN
            } else {
                -1.5_f32 + (c as f32) * 0.97 + (r as f32) * 0.04
            };
            let fy = -1.2_f32 + (r as f32) * 0.95 - (c as f32) * 0.03;
            map_x_raw[r * map_x_step + c * 4..r * map_x_step + c * 4 + 4]
                .copy_from_slice(&fx.to_ne_bytes());
            map_y_raw[r * map_y_step + c * 4..r * map_y_step + c * 4 + 4]
                .copy_from_slice(&fy.to_ne_bytes());
        }
    }
    let map_x = Mat::from_raw_parts(map_x_raw, 139, 173, map_x_step, 1, ElementType::F32).unwrap();
    let map_y = Mat::from_raw_parts(map_y_raw, 139, 173, map_y_step, 1, ElementType::F32).unwrap();

    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        for border in [
            BorderMode::Replicate,
            BorderMode::Constant(Scalar::new(19, 77, 211)),
        ] {
            for src in [&gray, &bgr, &bgra] {
                for (ai, affine) in affine_list.iter().enumerate() {
                    seq_pool.install(|| {
                        warp_affine_into(src, &mut d_seq, affine, 173, 139, interp, border).unwrap()
                    });
                    par_pool.install(|| {
                        warp_affine_into(src, &mut d_par, affine, 173, 139, interp, border).unwrap()
                    });
                    assert_eq!(
                        d_par.data, d_seq.data,
                        "warp_affine[{ai}] {}ch {interp:?} {border:?} mismatch",
                        src.channels
                    );
                }

                seq_pool.install(|| {
                    warp_perspective_into(src, &mut d_seq, &homography, 173, 139, interp, border)
                        .unwrap()
                });
                par_pool.install(|| {
                    warp_perspective_into(src, &mut d_par, &homography, 173, 139, interp, border)
                        .unwrap()
                });
                assert_eq!(
                    d_par.data, d_seq.data,
                    "warp_perspective {}ch {interp:?} {border:?} mismatch",
                    src.channels
                );

                seq_pool.install(|| {
                    remap_into(src, &mut d_seq, &map_x, &map_y, interp, border).unwrap()
                });
                par_pool.install(|| {
                    remap_into(src, &mut d_par, &map_x, &map_y, interp, border).unwrap()
                });
                assert_eq!(
                    d_par.data, d_seq.data,
                    "remap {}ch {interp:?} {border:?} mismatch",
                    src.channels
                );
            }
        }
    }

    // 4. gaussian_blur_into (Size3 & Size5 across 1/3/4ch, thin heights & ultra-wide fallback)
    for kernel in [BlurKernel::Size3, BlurKernel::Size5] {
        for src in [&gray, &bgr, &bgra] {
            seq_pool.install(|| gaussian_blur_into(src, &mut d_seq, kernel, &mut s_seq).unwrap());
            par_pool.install(|| gaussian_blur_into(src, &mut d_par, kernel, &mut s_par).unwrap());
            assert_eq!(
                d_par.data, d_seq.data,
                "gaussian {kernel:?} {}ch mismatch",
                src.channels
            );
        }
    }
    let wide_gauss = make_strided(25, 3000, 3, 13);
    for kernel in [BlurKernel::Size3, BlurKernel::Size5] {
        seq_pool
            .install(|| gaussian_blur_into(&wide_gauss, &mut d_seq, kernel, &mut s_seq).unwrap());
        par_pool
            .install(|| gaussian_blur_into(&wide_gauss, &mut d_par, kernel, &mut s_par).unwrap());
        assert_eq!(d_par.data, d_seq.data, "wide gaussian {kernel:?} mismatch");
    }

    // 5. sobel_into, canny_into (all stages parallelized) & clahe_into (tiles + interp parallelized)
    seq_pool.install(|| sobel_into(&gray, &mut d_seq).unwrap());
    par_pool.install(|| sobel_into(&gray, &mut d_par).unwrap());
    assert_eq!(d_par.data, d_seq.data, "sobel_into mismatch");

    for &(low, high) in &[(20u8, 60u8), (35, 95), (80, 180)] {
        seq_pool.install(|| canny_into(&gray, &mut d_seq, low, high, &mut s_seq).unwrap());
        par_pool.install(|| canny_into(&gray, &mut d_par, low, high, &mut s_par).unwrap());
        assert_eq!(
            d_par.data, d_seq.data,
            "canny_into ({low}, {high}) parallel mismatch"
        );
    }
    for &(r, c) in &[(3, 131), (131, 3)] {
        let thin_gray = make_strided(r, c, 1, 7);
        seq_pool.install(|| canny_into(&thin_gray, &mut d_seq, 30, 90, &mut s_seq).unwrap());
        par_pool.install(|| canny_into(&thin_gray, &mut d_par, 30, 90, &mut s_par).unwrap());
        assert_eq!(
            d_par.data, d_seq.data,
            "canny_into thin {r}x{c} parallel mismatch"
        );
    }

    for &grid in &[(8, 8), (4, 4), (3, 5), (1, 1), (1, 8), (8, 1)] {
        for &clip in &[0.0f32, 2.5, 4.0] {
            seq_pool.install(|| clahe_into(&gray, &mut d_seq, clip, grid, &mut s_seq).unwrap());
            par_pool.install(|| clahe_into(&gray, &mut d_par, clip, grid, &mut s_par).unwrap());
            assert_eq!(
                d_par.data, d_seq.data,
                "clahe_into grid={grid:?} clip={clip} parallel mismatch"
            );
        }
    }
    let wide_clahe = make_strided(37, 2200, 1, 11);
    seq_pool.install(|| clahe_into(&wide_clahe, &mut d_seq, 2.5, (8, 4), &mut s_seq).unwrap());
    par_pool.install(|| clahe_into(&wide_clahe, &mut d_par, 2.5, (8, 4), &mut s_par).unwrap());
    assert_eq!(d_par.data, d_seq.data, "clahe_into wide 2200px mismatch");

    // 6. Thin strips & 1x1 edge dimensions with `min_rows_per_chunk = 1`
    let fine_par_pool = ParallelPool::new(
        ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(1),
    )
    .unwrap();
    for &(r, c) in &[(65, 1), (1, 65), (1, 1)] {
        let strip_bgr = make_strided(r, c, 3, 5);
        let strip_gray = make_strided(r, c, 1, 5);

        seq_pool.install(|| {
            cvt_color_into(&strip_bgr, &mut d_seq, ColorConversionCode::BgrToGray).unwrap()
        });
        fine_par_pool.install(|| {
            cvt_color_into(&strip_bgr, &mut d_par, ColorConversionCode::BgrToGray).unwrap()
        });
        assert_eq!(
            d_par.data, d_seq.data,
            "strip {r}x{c} cvt_color gray mismatch"
        );

        seq_pool.install(|| {
            cvt_color_into(&strip_bgr, &mut d_seq, ColorConversionCode::BgrToHsv).unwrap()
        });
        fine_par_pool.install(|| {
            cvt_color_into(&strip_bgr, &mut d_par, ColorConversionCode::BgrToHsv).unwrap()
        });
        assert_eq!(
            d_par.data, d_seq.data,
            "strip {r}x{c} cvt_color hsv mismatch"
        );

        seq_pool.install(|| {
            resize_into(
                &strip_bgr,
                &mut d_seq,
                c * 2,
                r * 2,
                Interpolation::Bilinear,
            )
            .unwrap()
        });
        fine_par_pool.install(|| {
            resize_into(
                &strip_bgr,
                &mut d_par,
                c * 2,
                r * 2,
                Interpolation::Bilinear,
            )
            .unwrap()
        });
        assert_eq!(d_par.data, d_seq.data, "strip {r}x{c} resize mismatch");

        seq_pool.install(|| {
            gaussian_blur_into(&strip_bgr, &mut d_seq, BlurKernel::Size5, &mut s_seq).unwrap()
        });
        fine_par_pool.install(|| {
            gaussian_blur_into(&strip_bgr, &mut d_par, BlurKernel::Size5, &mut s_par).unwrap()
        });
        assert_eq!(d_par.data, d_seq.data, "strip {r}x{c} gaussian mismatch");

        seq_pool.install(|| sobel_into(&strip_gray, &mut d_seq).unwrap());
        fine_par_pool.install(|| sobel_into(&strip_gray, &mut d_par).unwrap());
        assert_eq!(d_par.data, d_seq.data, "strip {r}x{c} sobel mismatch");
    }

    // 7. Fused blob_from_image_into (CHW/HWC, F32/F16, Letterbox/Resize, 1:1, 2:1, arbitrary, swap_rb)
    for cfg in [
        BlobConfig::yolov8(224, 224),
        BlobConfig::yolov8(164, 164),
        BlobConfig::yolov8(82, 82).with_swap_rb(false),
        BlobConfig::yolov8(82, 131).with_resize_mode(BlobResizeMode::Resize),
        BlobConfig::yolov8(164, 131).with_resize_mode(BlobResizeMode::Resize),
        BlobConfig::yolov8(320, 120)
            .with_resize_mode(BlobResizeMode::Letterbox {
                pad_color: Scalar::new(13, 114, 219),
            })
            .with_elem_type(ElementType::F16),
        BlobConfig::imagenet(224, 173).with_layout(TensorLayout::Hwc),
        BlobConfig::vla_clip(197, 163)
            .with_interpolation(Interpolation::Nearest)
            .with_elem_type(ElementType::F16),
    ] {
        for src in [&bgr_even, &gray] {
            let info_seq =
                seq_pool.install(|| blob_from_image_into(src, &mut d_seq, &cfg).unwrap());
            let info_par =
                par_pool.install(|| blob_from_image_into(src, &mut d_par, &cfg).unwrap());
            assert_eq!(info_par, info_seq);
            assert_eq!(
                d_par.data, d_seq.data,
                "blob_from_image {}ch {cfg:?} mismatch",
                src.channels
            );
        }
    }

    // 8. pyr_down_into & pyr_up_into (1/3/4ch, odd/strided & ultra-wide fallback)
    for src in [&gray, &bgr, &bgra] {
        seq_pool.install(|| pyr_down_into(src, &mut d_seq, &mut s_seq).unwrap());
        par_pool.install(|| pyr_down_into(src, &mut d_par, &mut s_par).unwrap());
        assert_eq!(
            d_par.data, d_seq.data,
            "pyr_down {}ch mismatch",
            src.channels
        );

        seq_pool.install(|| pyr_up_into(src, &mut d_seq, &mut s_seq).unwrap());
        par_pool.install(|| pyr_up_into(src, &mut d_par, &mut s_par).unwrap());
        assert_eq!(d_par.data, d_seq.data, "pyr_up {}ch mismatch", src.channels);
    }
    let wide_pyr_down = make_strided(37, 2800, 3, 13);
    seq_pool.install(|| pyr_down_into(&wide_pyr_down, &mut d_seq, &mut s_seq).unwrap());
    par_pool.install(|| pyr_down_into(&wide_pyr_down, &mut d_par, &mut s_par).unwrap());
    assert_eq!(d_par.data, d_seq.data, "wide pyr_down mismatch");

    let wide_pyr_up = make_strided(37, 700, 3, 13);
    seq_pool.install(|| pyr_up_into(&wide_pyr_up, &mut d_seq, &mut s_seq).unwrap());
    par_pool.install(|| pyr_up_into(&wide_pyr_up, &mut d_par, &mut s_par).unwrap());
    assert_eq!(d_par.data, d_seq.data, "wide pyr_up mismatch");

    // 9. equalize_hist_into (packed, strided, constant, skewed, 1xN, Nx1, 1x1)
    let packed_gray = gray.clone_packed();
    let mut const_gray = Mat::try_new(97, 131, 1).unwrap();
    const_gray.data.fill(117);
    let mut skewed_gray = make_strided(131, 163, 1, 19);
    for r in 0..skewed_gray.rows {
        for (c, px) in skewed_gray.row_bytes_mut(r).iter_mut().enumerate() {
            *px = if (r + c as i32) % 7 == 0 {
                240
            } else {
                12 + ((c % 5) as u8)
            };
        }
    }
    for (label, src) in [
        ("strided", &gray),
        ("packed", &packed_gray),
        ("constant", &const_gray),
        ("skewed", &skewed_gray),
    ] {
        seq_pool.install(|| equalize_hist_into(src, &mut d_seq).unwrap());
        par_pool.install(|| equalize_hist_into(src, &mut d_par).unwrap());
        assert_eq!(
            d_par.data, d_seq.data,
            "equalize_hist ({label}) parallel mismatch"
        );
    }
    for &(r, c) in &[(65, 1), (1, 65), (1, 1)] {
        let strip_gray = make_strided(r, c, 1, 5);
        seq_pool.install(|| equalize_hist_into(&strip_gray, &mut d_seq).unwrap());
        fine_par_pool.install(|| equalize_hist_into(&strip_gray, &mut d_par).unwrap());
        assert_eq!(
            d_par.data, d_seq.data,
            "equalize_hist strip {r}x{c} mismatch"
        );
    }

    // 10. morphology (erode/dilate/morphology_ex across Rect & Ellipse kernels, 1/3/4ch)
    let k_rect3 = get_structuring_element(MorphShape::Rect, 3, 3).unwrap();
    let k_rect5 = get_structuring_element(MorphShape::Rect, 5, 5).unwrap();
    let k_ellipse5 = get_structuring_element(MorphShape::Ellipse, 5, 5).unwrap();
    for src in [&gray, &bgr, &bgra] {
        for (kname, kernel) in [
            ("rect3", &k_rect3),
            ("rect5", &k_rect5),
            ("ellipse5", &k_ellipse5),
        ] {
            seq_pool.install(|| erode_into(src, &mut d_seq, kernel, 2, &mut s_seq).unwrap());
            par_pool.install(|| erode_into(src, &mut d_par, kernel, 2, &mut s_par).unwrap());
            assert_eq!(
                d_par.data, d_seq.data,
                "erode {}ch {kname} mismatch",
                src.channels
            );

            seq_pool.install(|| dilate_into(src, &mut d_seq, kernel, 1, &mut s_seq).unwrap());
            par_pool.install(|| dilate_into(src, &mut d_par, kernel, 1, &mut s_par).unwrap());
            assert_eq!(
                d_par.data, d_seq.data,
                "dilate {}ch {kname} mismatch",
                src.channels
            );
        }
        for op in [
            MorphOp::Open,
            MorphOp::Close,
            MorphOp::Gradient,
            MorphOp::TopHat,
            MorphOp::BlackHat,
        ] {
            seq_pool.install(|| {
                morphology_ex_into(src, &mut d_seq, op, &k_rect5, 1, &mut s_seq).unwrap()
            });
            par_pool.install(|| {
                morphology_ex_into(src, &mut d_par, op, &k_rect5, 1, &mut s_par).unwrap()
            });
            assert_eq!(
                d_par.data, d_seq.data,
                "morphology_ex {op:?} {}ch mismatch",
                src.channels
            );
        }
    }

    // 11. match_template_into (all 6 methods across 1ch & 3ch strided inputs)
    let tmpl_gray = make_strided(11, 13, 1, 7);
    let tmpl_bgr = make_strided(11, 13, 3, 5);
    for (src, tmpl) in [(&gray, &tmpl_gray), (&bgr, &tmpl_bgr)] {
        for method in [
            TemplateMatchMethod::SqDiff,
            TemplateMatchMethod::SqDiffNormed,
            TemplateMatchMethod::CCorr,
            TemplateMatchMethod::CCorrNormed,
            TemplateMatchMethod::CCoeff,
            TemplateMatchMethod::CCoeffNormed,
        ] {
            seq_pool.install(|| {
                match_template_into(src, tmpl, &mut d_seq, method, &mut s_seq).unwrap()
            });
            par_pool.install(|| {
                match_template_into(src, tmpl, &mut d_par, method, &mut s_par).unwrap()
            });
            assert_eq!(
                d_par.data, d_seq.data,
                "match_template {}ch {method:?} parallel mismatch",
                src.channels
            );
        }
    }

    // 12. init_undistort_rectify_map_into & undistort_into (1/3/4ch strided)
    let intrinsics = CameraIntrinsics {
        fx: 140.0,
        fy: 138.0,
        cx: 81.5,
        cy: 65.5,
    };
    let dist = DistortionCoeffs {
        k1: -0.22,
        k2: 0.06,
        p1: 0.005,
        p2: -0.004,
        k3: -0.01,
    };
    let mut mx_seq = Mat::empty();
    let mut my_seq = Mat::empty();
    let mut mx_par = Mat::empty();
    let mut my_par = Mat::empty();
    seq_pool.install(|| {
        init_undistort_rectify_map_into(intrinsics, dist, None, 163, 131, &mut mx_seq, &mut my_seq)
            .unwrap()
    });
    par_pool.install(|| {
        init_undistort_rectify_map_into(intrinsics, dist, None, 163, 131, &mut mx_par, &mut my_par)
            .unwrap()
    });
    assert_eq!(
        mx_par.data, mx_seq.data,
        "undistort map_x parallel mismatch"
    );
    assert_eq!(
        my_par.data, my_seq.data,
        "undistort map_y parallel mismatch"
    );
    for src in [&gray, &bgr, &bgra] {
        seq_pool.install(|| {
            undistort_into(
                src,
                &mut d_seq,
                intrinsics,
                dist,
                None,
                Interpolation::Bilinear,
                BorderMode::Replicate,
                &mut mx_seq,
                &mut my_seq,
            )
            .unwrap()
        });
        par_pool.install(|| {
            undistort_into(
                src,
                &mut d_par,
                intrinsics,
                dist,
                None,
                Interpolation::Bilinear,
                BorderMode::Replicate,
                &mut mx_par,
                &mut my_par,
            )
            .unwrap()
        });
        assert_eq!(
            d_par.data, d_seq.data,
            "undistort {}ch parallel mismatch",
            src.channels
        );
    }

    // 13. Verify uniform stripe sizing helper matches coarse ~num_threads partitioning.
    let uniform_cfg = ParallelConfig::new()
        .with_num_threads(4)
        .with_min_pixels(1)
        .with_min_rows_per_chunk(16);
    assert_eq!(uniform_cfg.chunk_rows_uniform(1080), 270);
    assert_eq!(uniform_cfg.chunk_rows_uniform(131), 33);
    assert_eq!(uniform_cfg.chunk_rows_uniform(40), 16);
}
