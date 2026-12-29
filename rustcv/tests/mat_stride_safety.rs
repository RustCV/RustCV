//! Black-box acceptance tests for Issue #32:
//! Reject undersized or aliased row strides (`step < row_byte_width()`, including `step == 0`)
//! across `Mat` accessors, `imgproc`, `drawing`, and `imgcodecs`, while preserving padded-stride
//! (`step > row_byte_width()`) compatibility.

use rustcv::core::mat::{ElementType, Mat, TensorLayout};
use rustcv::core::types::{Point, Rect, Scalar};
use rustcv::error::RustCvError;
use rustcv::imgproc::{
    self, BlurKernel, BorderMode, ColorConversionCode, FlipCode, Interpolation, RotateCode,
};

#[cfg(feature = "imgcodecs")]
use rustcv::imgcodecs::{imencode, ImageFormat};

/// Construct a valid HWC `U8` matrix filled with deterministic non-zero bytes, then mutate `step`.
fn make_hwc_with_step(rows: i32, cols: i32, channels: u8, step: usize) -> Mat {
    let mut mat = Mat::try_new(rows, cols, channels).expect("valid HWC Mat");
    for (i, b) in mat.data.iter_mut().enumerate() {
        *b = ((i * 37 + 13) & 0xFF) as u8;
    }
    mat.step = step;
    mat
}

/// Construct a valid CHW `U8` matrix filled with deterministic non-zero bytes, then mutate `step`.
fn make_chw_with_step(rows: i32, cols: i32, channels: u8, step: usize) -> Mat {
    let mut mat = Mat::try_new_chw(rows, cols, channels, ElementType::U8).expect("valid CHW Mat");
    for (i, b) in mat.data.iter_mut().enumerate() {
        *b = ((i * 29 + 7) & 0xFF) as u8;
    }
    mat.step = step;
    mat
}

/// Construct a valid 1-channel `F32` matrix for `remap` coordinate maps, then mutate `step`.
fn make_f32_map_with_step(rows: i32, cols: i32, step: usize) -> Mat {
    let mut mat = Mat::try_new_with_type(rows, cols, 1, ElementType::F32).expect("valid F32 Mat");
    for r in 0..rows {
        let row = mat.try_row_bytes_mut(r).expect("valid F32 row");
        for c in 0..cols {
            let off = (c as usize) * 4;
            let val = (c as f32).to_ne_bytes();
            row[off..off + 4].copy_from_slice(&val);
        }
    }
    mat.step = step;
    mat
}

#[test]
fn mat_accessors_reject_zero_and_undersized_stride_hwc() {
    // Multi-row HWC: cols=4, channels=3 => row_byte_width() == 12.
    for bad_step in [0usize, 1, 3, 11] {
        let mut mat = make_hwc_with_step(4, 4, 3, bad_step);
        assert!(
            matches!(mat.try_row_bytes(0), Err(RustCvError::InvalidDimensions(_))),
            "try_row_bytes(0) must reject HWC step={bad_step}"
        );
        assert!(
            matches!(mat.try_row_bytes(3), Err(RustCvError::InvalidDimensions(_))),
            "try_row_bytes(3) must reject HWC step={bad_step}"
        );
        assert!(
            matches!(
                mat.try_row_bytes_mut(0),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "try_row_bytes_mut(0) must reject HWC step={bad_step}"
        );
        assert!(
            matches!(
                mat.roi(Rect::new(0, 0, 4, 4)),
                Err(RustCvError::InvalidRoi(_))
            ),
            "roi(full) must reject HWC step={bad_step}"
        );
        assert!(
            matches!(
                mat.roi(Rect::new(0, 0, 1, 1)),
                Err(RustCvError::InvalidRoi(_))
            ),
            "roi(1x1) must reject HWC step={bad_step}"
        );
        assert!(
            matches!(
                mat.roi_mut(Rect::new(0, 0, 2, 2)),
                Err(RustCvError::InvalidRoi(_))
            ),
            "roi_mut must reject HWC step={bad_step}"
        );
    }

    // Single-row HWC (`rows == 1`): cols=4, channels=3 => row_byte_width() == 12.
    for bad_step in [0usize, 3, 11] {
        let mut single = make_hwc_with_step(1, 4, 3, bad_step);
        assert!(
            matches!(
                single.try_row_bytes(0),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "single-row try_row_bytes must reject step={bad_step}"
        );
        assert!(
            matches!(
                single.try_row_bytes_mut(0),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "single-row try_row_bytes_mut must reject step={bad_step}"
        );
        assert!(
            matches!(
                single.roi(Rect::new(0, 0, 4, 1)),
                Err(RustCvError::InvalidRoi(_))
            ),
            "single-row roi must reject step={bad_step}"
        );
        assert!(
            matches!(
                single.roi_mut(Rect::new(0, 0, 4, 1)),
                Err(RustCvError::InvalidRoi(_))
            ),
            "single-row roi_mut must reject step={bad_step}"
        );
    }

    // Tiny-buffer bypass reproducer: 1-row backing buffer mutated to rows=10_000, step=0.
    let mut tiny = Mat::try_new(1, 16, 1).unwrap();
    tiny.rows = 10_000;
    tiny.step = 0;
    assert!(matches!(
        tiny.try_row_bytes(9_999),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        tiny.try_row_bytes_mut(9_999),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        tiny.roi(Rect::new(0, 0, 16, 10_000)),
        Err(RustCvError::InvalidRoi(_))
    ));
    assert!(matches!(
        tiny.roi_mut(Rect::new(0, 0, 16, 10_000)),
        Err(RustCvError::InvalidRoi(_))
    ));
}

#[test]
fn mat_accessors_reject_zero_and_undersized_stride_chw() {
    // Multi-row CHW: cols=4, elem=U8 => row_byte_width() == 4.
    for bad_step in [0usize, 1, 3] {
        let mut chw = make_chw_with_step(4, 4, 3, bad_step);
        assert!(
            matches!(
                chw.try_plane_row_bytes(0, 0),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "try_plane_row_bytes must reject CHW step={bad_step}"
        );
        assert!(
            matches!(
                chw.try_plane_row_bytes_mut(1, 2),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "try_plane_row_bytes_mut must reject CHW step={bad_step}"
        );
    }

    // Single-row CHW (`rows == 1`): cols=4, elem=U8 => row_byte_width() == 4.
    for bad_step in [0usize, 2, 3] {
        let mut chw_single = make_chw_with_step(1, 4, 3, bad_step);
        assert!(
            matches!(
                chw_single.try_plane_row_bytes(0, 0),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "single-row try_plane_row_bytes must reject CHW step={bad_step}"
        );
        assert!(
            matches!(
                chw_single.try_plane_row_bytes_mut(2, 0),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "single-row try_plane_row_bytes_mut must reject CHW step={bad_step}"
        );
    }
}

#[test]
fn imgproc_rejects_zero_and_undersized_stride() {
    let affine_id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let homography_id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let valid_map_x = make_f32_map_with_step(4, 4, 16);
    let valid_map_y = make_f32_map_with_step(4, 4, 16);

    // 3-channel BGR (cols=4, channels=3 => row_byte_width() == 12).
    for bad_step in [0usize, 3, 11] {
        let bad_bgr = make_hwc_with_step(4, 4, 3, bad_step);

        assert!(
            matches!(
                imgproc::cvt_color(&bad_bgr, ColorConversionCode::BgrToRgb),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "cvt_color must reject step={bad_step}"
        );

        // cvt_color_into must fail with InvalidDimensions and leave `dst` completely untouched.
        let mut dst = make_hwc_with_step(2, 2, 1, 2);
        dst.data.fill(0xA5);
        let dst_before_data = dst.data.clone();
        assert!(
            matches!(
                imgproc::cvt_color_into(&bad_bgr, &mut dst, ColorConversionCode::BgrToRgb),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "cvt_color_into must reject step={bad_step}"
        );
        assert_eq!(dst.rows, 2);
        assert_eq!(dst.cols, 2);
        assert_eq!(dst.channels, 1);
        assert_eq!(dst.step, 2);
        assert_eq!(dst.data, dst_before_data);

        assert!(
            matches!(
                imgproc::gaussian_blur(&bad_bgr, BlurKernel::Size3),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "gaussian_blur must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::resize(&bad_bgr, 4, 4, Interpolation::Bilinear),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "resize must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::letterbox(&bad_bgr, 8, 8, Scalar::all(114), Interpolation::Bilinear),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "letterbox must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::flip(&bad_bgr, FlipCode::Horizontal),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "flip must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::rotate(&bad_bgr, RotateCode::Rotate90Cw),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "rotate must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::warp_affine(
                    &bad_bgr,
                    &affine_id,
                    4,
                    4,
                    Interpolation::Bilinear,
                    BorderMode::default(),
                ),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "warp_affine must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::warp_perspective(
                    &bad_bgr,
                    &homography_id,
                    4,
                    4,
                    Interpolation::Bilinear,
                    BorderMode::default(),
                ),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "warp_perspective must reject step={bad_step}"
        );
        assert!(
            matches!(
                imgproc::remap(
                    &bad_bgr,
                    &valid_map_x,
                    &valid_map_y,
                    Interpolation::Bilinear,
                    BorderMode::default(),
                ),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "remap must reject invalid src step={bad_step}"
        );
    }

    // 1-channel Sobel: undersized stride + tiny-buffer bypass reproducer.
    for bad_step in [0usize, 3] {
        let bad_gray = make_hwc_with_step(4, 4, 1, bad_step);
        assert!(
            matches!(
                imgproc::sobel(&bad_gray),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "sobel must reject step={bad_step}"
        );
    }
    let mut tiny = Mat::try_new(1, 16, 1).unwrap();
    tiny.rows = 10_000;
    tiny.step = 0;
    assert!(matches!(
        imgproc::sobel(&tiny),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // remap with valid src but invalid map_x or map_y (`F32` 1ch, cols=4 => row_byte_width() == 16).
    let valid_src = make_hwc_with_step(4, 4, 3, 12);
    for bad_map_step in [0usize, 4, 15] {
        let bad_map_x = make_f32_map_with_step(4, 4, bad_map_step);
        assert!(
            matches!(
                imgproc::remap(
                    &valid_src,
                    &bad_map_x,
                    &valid_map_y,
                    Interpolation::Bilinear,
                    BorderMode::default(),
                ),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "remap must reject invalid map_x step={bad_map_step}"
        );

        let bad_map_y = make_f32_map_with_step(4, 4, bad_map_step);
        assert!(
            matches!(
                imgproc::remap(
                    &valid_src,
                    &valid_map_x,
                    &bad_map_y,
                    Interpolation::Bilinear,
                    BorderMode::default(),
                ),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "remap must reject invalid map_y step={bad_map_step}"
        );
    }
}

#[test]
fn drawing_is_noop_on_zero_and_undersized_stride() {
    for bad_step in [0usize, 3] {
        let mut mat = make_hwc_with_step(4, 4, 3, bad_step);
        mat.data.fill(0x5A);
        let before = mat.data.clone();

        imgproc::rectangle(&mut mat, Rect::new(0, 1, 4, 1), Scalar::all(255), -1);
        assert_eq!(
            mat.data, before,
            "rectangle modified data with step={bad_step}"
        );

        imgproc::line(
            &mut mat,
            Point::new(0, 0),
            Point::new(3, 3),
            Scalar::all(255),
            1,
        );
        assert_eq!(mat.data, before, "line modified data with step={bad_step}");

        imgproc::circle(&mut mat, Point::new(2, 2), 2, Scalar::all(255), -1);
        assert_eq!(
            mat.data, before,
            "circle modified data with step={bad_step}"
        );

        imgproc::polylines(
            &mut mat,
            &[Point::new(0, 0), Point::new(3, 0), Point::new(3, 3)],
            true,
            Scalar::all(255),
            1,
        );
        assert_eq!(
            mat.data, before,
            "polylines modified data with step={bad_step}"
        );

        imgproc::put_text(&mut mat, "#", Point::new(0, 7), 0.5, Scalar::all(255));
        assert_eq!(
            mat.data, before,
            "put_text modified data with step={bad_step}"
        );
    }
}

#[cfg(feature = "imgcodecs")]
#[test]
fn imgcodecs_imencode_rejects_zero_and_undersized_stride() {
    for bad_step in [0usize, 3, 11] {
        let bad_bgr = make_hwc_with_step(4, 4, 3, bad_step);
        assert!(
            matches!(
                imencode(ImageFormat::Png, &bad_bgr),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "imencode(Png) must reject step={bad_step}"
        );
    }
}

#[test]
fn padded_stride_positive_controls_succeed() {
    // HWC 4x4 BGR with row_byte_width = 12, padded step = 20.
    let rows = 4;
    let cols = 4;
    let channels = 3;
    let padded_step = 20;
    let mut data = vec![0xEEu8; (rows as usize) * padded_step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            let off = r * padded_step + c * (channels as usize);
            data[off] = (r * 30 + c * 10 + 5) as u8;
            data[off + 1] = (r * 20 + c * 15 + 10) as u8;
            data[off + 2] = (r * 10 + c * 25 + 15) as u8;
        }
    }
    let mut mat =
        Mat::from_raw_parts(data, rows, cols, padded_step, channels, ElementType::U8).unwrap();
    assert!(!mat.is_continuous());

    let roi = mat.roi(Rect::new(1, 1, 2, 2)).expect("padded roi");
    assert_eq!(roi.rows(), 2);
    assert_eq!(roi.cols(), 2);
    assert_eq!(roi.row_bytes(0), &mat.row_bytes(1)[3..9]);

    let rgb = imgproc::cvt_color(&mat, ColorConversionCode::BgrToRgb).expect("padded cvt_color");
    assert_eq!(rgb.rows, rows);
    assert_eq!(rgb.cols, cols);

    let blurred = imgproc::gaussian_blur(&mat, BlurKernel::Size3).expect("padded gaussian_blur");
    assert_eq!(blurred.rows, rows);

    let resized = imgproc::resize(&mat, 6, 6, Interpolation::Bilinear).expect("padded resize");
    assert_eq!(resized.rows, 6);
    assert_eq!(resized.cols, 6);

    let flipped = imgproc::flip(&mat, FlipCode::Horizontal).expect("padded flip");
    assert_eq!(flipped.rows, rows);

    let warped = imgproc::warp_affine(
        &mat,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        cols,
        rows,
        Interpolation::Bilinear,
        BorderMode::default(),
    )
    .expect("padded warp_affine");
    assert_eq!(warped.rows, rows);

    // Drawing on padded-stride Mat must modify target pixels while leaving trailing padding untouched.
    let before_pad = mat.data[12..20].to_vec();
    imgproc::rectangle(&mut mat, Rect::new(0, 0, 2, 1), Scalar::new(1, 2, 3), -1);
    assert_eq!(&mat.row_bytes(0)[..6], &[1, 2, 3, 1, 2, 3]);
    assert_eq!(&mat.data[12..20], before_pad.as_slice());

    // CHW padded stride positive control.
    let chw = Mat::try_new_aligned(4, 4, 3, ElementType::U8, TensorLayout::Chw, 16).unwrap();
    assert!(chw.step > chw.row_byte_width());
    assert_eq!(chw.try_plane_row_bytes(1, 2).unwrap().len(), 4);

    #[cfg(feature = "imgcodecs")]
    {
        let encoded = imencode(ImageFormat::Png, &mat).expect("padded imencode(Png)");
        assert!(!encoded.is_empty());
    }
}

#[test]
fn empty_strided_chw_accessors_return_empty_slices() {
    for (label, data) in [
        ("empty_vec", Vec::new()),
        ("non_empty_vec", vec![0xAAu8; 1024]),
    ] {
        let mut mat =
            Mat::from_raw_parts_with_layout(data, 4, 0, 64, 3, ElementType::U8, TensorLayout::Chw)
                .unwrap_or_else(|e| {
                    panic!("{label}: failed to construct empty strided CHW Mat: {e:?}")
                });

        assert!(mat.is_empty(), "{label}: CHW 4x0 must report is_empty()");
        assert_eq!(
            mat.plane_bytes(),
            0,
            "{label}: CHW 4x0 plane_bytes() must be 0"
        );
        assert_eq!(
            mat.row_byte_width(),
            0,
            "{label}: CHW 4x0 row_byte_width() must be 0"
        );

        for c in 0..3u8 {
            let plane = mat
                .try_plane_bytes(c)
                .unwrap_or_else(|e| panic!("{label}: try_plane_bytes({c}) failed: {e:?}"));
            assert!(
                plane.is_empty(),
                "{label}: try_plane_bytes({c}) must be empty, got len={}",
                plane.len()
            );

            let plane_mut = mat
                .try_plane_bytes_mut(c)
                .unwrap_or_else(|e| panic!("{label}: try_plane_bytes_mut({c}) failed: {e:?}"));
            assert!(
                plane_mut.is_empty(),
                "{label}: try_plane_bytes_mut({c}) must be empty, got len={}",
                plane_mut.len()
            );

            for r in 0..4 {
                let row = mat.try_plane_row_bytes(c, r).unwrap_or_else(|e| {
                    panic!("{label}: try_plane_row_bytes({c}, {r}) failed: {e:?}")
                });
                assert!(
                    row.is_empty(),
                    "{label}: try_plane_row_bytes({c}, {r}) must be empty, got len={}",
                    row.len()
                );

                let row_mut = mat.try_plane_row_bytes_mut(c, r).unwrap_or_else(|e| {
                    panic!("{label}: try_plane_row_bytes_mut({c}, {r}) failed: {e:?}")
                });
                assert!(
                    row_mut.is_empty(),
                    "{label}: try_plane_row_bytes_mut({c}, {r}) must be empty, got len={}",
                    row_mut.len()
                );
            }
        }
    }
}

#[test]
fn empty_strided_hwc_accessors_return_empty_slices() {
    for (label, data) in [
        ("empty_vec", Vec::new()),
        ("non_empty_vec", vec![0xBBu8; 1024]),
    ] {
        let mut mat = Mat::from_raw_parts(data, 4, 0, 64, 3, ElementType::U8).unwrap_or_else(|e| {
            panic!("{label}: failed to construct empty strided HWC Mat: {e:?}")
        });

        assert!(mat.is_empty(), "{label}: HWC 4x0 must report is_empty()");
        assert_eq!(
            mat.row_byte_width(),
            0,
            "{label}: HWC 4x0 row_byte_width() must be 0"
        );

        for r in 0..4 {
            let row = mat
                .try_row_bytes(r)
                .unwrap_or_else(|e| panic!("{label}: try_row_bytes({r}) failed: {e:?}"));
            assert!(
                row.is_empty(),
                "{label}: try_row_bytes({r}) must be empty, got len={}",
                row.len()
            );

            let row_mut = mat
                .try_row_bytes_mut(r)
                .unwrap_or_else(|e| panic!("{label}: try_row_bytes_mut({r}) failed: {e:?}"));
            assert!(
                row_mut.is_empty(),
                "{label}: try_row_bytes_mut({r}) must be empty, got len={}",
                row_mut.len()
            );

            assert!(
                mat.row_bytes(r).is_empty(),
                "{label}: row_bytes({r}) must be empty"
            );
            assert!(
                mat.row_bytes_mut(r).is_empty(),
                "{label}: row_bytes_mut({r}) must be empty"
            );
        }
    }
}

#[test]
fn empty_strided_preserves_error_paths_and_truncated_non_empty() {
    // CHW 4x0 error paths (both empty and non-empty backing buffers).
    for (label, data) in [
        ("chw_empty_vec", Vec::new()),
        ("chw_non_empty_vec", vec![0xAAu8; 1024]),
    ] {
        let mut chw =
            Mat::from_raw_parts_with_layout(data, 4, 0, 64, 3, ElementType::U8, TensorLayout::Chw)
                .unwrap();

        assert!(
            matches!(chw.try_row_bytes(0), Err(RustCvError::UnsupportedFormat(_))),
            "{label}: try_row_bytes must reject CHW"
        );
        assert!(
            matches!(
                chw.try_row_bytes_mut(0),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "{label}: try_row_bytes_mut must reject CHW"
        );

        for bad_c in [3u8, 255] {
            assert!(
                matches!(
                    chw.try_plane_bytes(bad_c),
                    Err(RustCvError::UnsupportedChannels { .. })
                ),
                "{label}: try_plane_bytes({bad_c}) must fail with UnsupportedChannels"
            );
            assert!(
                matches!(
                    chw.try_plane_bytes_mut(bad_c),
                    Err(RustCvError::UnsupportedChannels { .. })
                ),
                "{label}: try_plane_bytes_mut({bad_c}) must fail with UnsupportedChannels"
            );
            assert!(
                matches!(
                    chw.try_plane_row_bytes(bad_c, 0),
                    Err(RustCvError::UnsupportedChannels { .. })
                ),
                "{label}: try_plane_row_bytes({bad_c}, 0) must fail with UnsupportedChannels"
            );
            assert!(
                matches!(
                    chw.try_plane_row_bytes_mut(bad_c, 0),
                    Err(RustCvError::UnsupportedChannels { .. })
                ),
                "{label}: try_plane_row_bytes_mut({bad_c}, 0) must fail with UnsupportedChannels"
            );
        }

        for bad_r in [-1, 4] {
            assert!(
                matches!(
                    chw.try_plane_row_bytes(0, bad_r),
                    Err(RustCvError::InvalidDimensions(_))
                ),
                "{label}: try_plane_row_bytes(0, {bad_r}) must fail with InvalidDimensions"
            );
            assert!(
                matches!(
                    chw.try_plane_row_bytes_mut(0, bad_r),
                    Err(RustCvError::InvalidDimensions(_))
                ),
                "{label}: try_plane_row_bytes_mut(0, {bad_r}) must fail with InvalidDimensions"
            );
        }

        for rect in [Rect::new(0, 0, 0, 1), Rect::new(0, 0, 1, 1)] {
            assert!(
                matches!(chw.roi(rect), Err(RustCvError::InvalidRoi(_))),
                "{label}: roi({rect:?}) must fail with InvalidRoi"
            );
            assert!(
                matches!(chw.roi_mut(rect), Err(RustCvError::InvalidRoi(_))),
                "{label}: roi_mut({rect:?}) must fail with InvalidRoi"
            );
        }
    }

    // HWC 4x0 error paths (both empty and non-empty backing buffers).
    for (label, data) in [
        ("hwc_empty_vec", Vec::new()),
        ("hwc_non_empty_vec", vec![0xBBu8; 1024]),
    ] {
        let mut hwc = Mat::from_raw_parts(data, 4, 0, 64, 3, ElementType::U8).unwrap();

        assert!(
            matches!(
                hwc.try_plane_bytes(0),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "{label}: try_plane_bytes must reject HWC"
        );
        assert!(
            matches!(
                hwc.try_plane_bytes_mut(0),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "{label}: try_plane_bytes_mut must reject HWC"
        );
        assert!(
            matches!(
                hwc.try_plane_row_bytes(0, 0),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "{label}: try_plane_row_bytes must reject HWC"
        );
        assert!(
            matches!(
                hwc.try_plane_row_bytes_mut(0, 0),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "{label}: try_plane_row_bytes_mut must reject HWC"
        );

        for bad_r in [-1, 4] {
            assert!(
                matches!(
                    hwc.try_row_bytes(bad_r),
                    Err(RustCvError::InvalidDimensions(_))
                ),
                "{label}: try_row_bytes({bad_r}) must fail with InvalidDimensions"
            );
            assert!(
                matches!(
                    hwc.try_row_bytes_mut(bad_r),
                    Err(RustCvError::InvalidDimensions(_))
                ),
                "{label}: try_row_bytes_mut({bad_r}) must fail with InvalidDimensions"
            );
        }

        for rect in [Rect::new(0, 0, 0, 1), Rect::new(0, 0, 1, 1)] {
            assert!(
                matches!(hwc.roi(rect), Err(RustCvError::InvalidRoi(_))),
                "{label}: roi({rect:?}) must fail with InvalidRoi"
            );
            assert!(
                matches!(hwc.roi_mut(rect), Err(RustCvError::InvalidRoi(_))),
                "{label}: roi_mut({rect:?}) must fail with InvalidRoi"
            );
        }
    }

    // Non-empty (cols > 0) truncated buffer error paths remain preserved.
    assert!(matches!(
        Mat::from_raw_parts(vec![0u8; 10], 4, 4, 64, 3, ElementType::U8),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        Mat::from_raw_parts_with_layout(
            vec![0u8; 100],
            4,
            4,
            64,
            3,
            ElementType::U8,
            TensorLayout::Chw
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));

    let mut trunc_hwc =
        Mat::from_raw_parts(vec![0u8; 4 * 64], 4, 4, 64, 3, ElementType::U8).unwrap();
    trunc_hwc.data.truncate(3 * 64 + 4);
    assert!(matches!(
        trunc_hwc.try_row_bytes(3),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        trunc_hwc.try_row_bytes_mut(3),
        Err(RustCvError::InvalidDimensions(_))
    ));

    let mut trunc_chw = Mat::from_raw_parts_with_layout(
        vec![0u8; 3 * 4 * 64],
        4,
        4,
        64,
        3,
        ElementType::U8,
        TensorLayout::Chw,
    )
    .unwrap();
    trunc_chw.data.truncate(100);
    assert!(matches!(
        trunc_chw.try_plane_bytes(1),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        trunc_chw.try_plane_bytes_mut(1),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        trunc_chw.try_plane_row_bytes(1, 0),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        trunc_chw.try_plane_row_bytes_mut(1, 0),
        Err(RustCvError::InvalidDimensions(_))
    ));
}
