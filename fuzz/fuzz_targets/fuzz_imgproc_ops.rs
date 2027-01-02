#![no_main]

use libfuzzer_sys::fuzz_target;
use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::core::types::Scalar;
use rustcv::imgproc::{
    approx_poly_dp, arc_length, blob_from_image_into, bounding_rect, box_blur_into, canny_into,
    clahe_into, connected_components_with_stats_into, contour_area, convex_hull, cvt_color_into,
    dilate_into, distance_transform_into, equalize_hist_into, erode_into, find_contours_into,
    find_homography, gaussian_blur_into, get_rotation_matrix_2d, get_structuring_element,
    letterbox_into, match_template_into, min_max_loc, morphology_ex_into, pyr_down_into,
    pyr_up_into, resize_into, sobel_into, undistort_into, warp_affine_into, BlobConfig, BlurKernel,
    BorderMode, CameraIntrinsics, ColorConversionCode, Connectivity, ContourApprox, DistanceType,
    DistortionCoeffs, HomographyConfig, Interpolation, MorphOp, MorphShape, RetrievalMode,
    TemplateMatchMethod,
};

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }

    let rows = (i32::from(data[0]) % 32) + 1;
    let cols = (i32::from(data[1]) % 32) + 1;
    let channels = match data[2] % 3 {
        0 => 1u8,
        1 => 3u8,
        _ => 4u8,
    };
    let pad = usize::from(data[3] % 16);
    let dst_w = (i32::from(data[4]) % 48) + 1;
    let dst_h = (i32::from(data[5]) % 48) + 1;
    let interp = if (data[6] & 1) == 0 {
        Interpolation::Nearest
    } else {
        Interpolation::Bilinear
    };
    let ksize = (i32::from(data[7] % 5) * 2) + 1; // 1, 3, 5, 7, 9
    let low = data[8];
    let high = data[9];
    let angle = f64::from(data[10]) - 128.0;
    let tiles = (
        i32::from(data[11] % 6) + 1,
        i32::from((data[11] >> 3) % 6) + 1,
    );
    let morph_shape = match data[12] % 3 {
        0 => MorphShape::Rect,
        1 => MorphShape::Cross,
        _ => MorphShape::Ellipse,
    };
    let morph_op = match data[13] % 7 {
        0 => MorphOp::Erode,
        1 => MorphOp::Dilate,
        2 => MorphOp::Open,
        3 => MorphOp::Close,
        4 => MorphOp::Gradient,
        5 => MorphOp::TopHat,
        _ => MorphOp::BlackHat,
    };
    let dist_type = match data[14] % 3 {
        0 => DistanceType::L1,
        1 => DistanceType::L2,
        _ => DistanceType::C,
    };
    let tmpl_method = match data[15] % 6 {
        0 => TemplateMatchMethod::SqDiff,
        1 => TemplateMatchMethod::SqDiffNormed,
        2 => TemplateMatchMethod::CCorr,
        3 => TemplateMatchMethod::CCorrNormed,
        4 => TemplateMatchMethod::CCoeff,
        _ => TemplateMatchMethod::CCoeffNormed,
    };
    let pixels_in = &data[16..];

    let step = (cols as usize) * usize::from(channels) + pad;
    let mut raw = vec![0xA5u8; (rows as usize) * step];
    for r in 0..rows as usize {
        for x in 0..(cols as usize * usize::from(channels)) {
            if !pixels_in.is_empty() {
                raw[r * step + x] = pixels_in[(r * cols as usize + x) % pixels_in.len()];
            }
        }
    }

    let Ok(src) = Mat::from_raw_parts(raw, rows, cols, step, channels, ElementType::U8) else {
        return;
    };

    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    // Core geometry & spatial filtering
    let _ = resize_into(&src, &mut dst, dst_w, dst_h, interp);
    let _ = letterbox_into(&src, &mut dst, dst_w, dst_h, Scalar::all(114), interp);

    let mat = get_rotation_matrix_2d(f64::from(cols) * 0.5, f64::from(rows) * 0.5, angle, 1.0);
    let _ = warp_affine_into(
        &src,
        &mut dst,
        &mat,
        dst_w,
        dst_h,
        interp,
        BorderMode::Replicate,
    );

    let _ = gaussian_blur_into(&src, &mut dst, BlurKernel::Size3, &mut scratch);
    let _ = gaussian_blur_into(&src, &mut dst, BlurKernel::Size5, &mut scratch);
    let _ = box_blur_into(&src, &mut dst, ksize, &mut scratch);
    let _ = pyr_down_into(&src, &mut dst, &mut scratch);
    let _ = pyr_up_into(&src, &mut dst, &mut scratch);

    // Wave 1 & Wave 2: Color HSV, Morphology, CCL, Distance Transform, Contours, Template Matching, Undistort
    if channels == 3 {
        let _ = cvt_color_into(&src, &mut dst, ColorConversionCode::BgrToHsv);
    }

    let kw = (i32::from(data[12] >> 2) % 5) + 1;
    let kh = (i32::from(data[13] >> 3) % 5) + 1;
    let morph_iters = usize::from(data[14] % 3);
    if let Ok(kernel) = get_structuring_element(morph_shape, kw, kh) {
        let _ = erode_into(&src, &mut dst, &kernel, morph_iters, &mut scratch);
        let _ = dilate_into(&src, &mut dst, &kernel, morph_iters, &mut scratch);
        let _ = morphology_ex_into(&src, &mut dst, morph_op, &kernel, morph_iters, &mut scratch);
    }

    if channels == 1 {
        let _ = sobel_into(&src, &mut dst);
        let _ = canny_into(&src, &mut dst, low, high, &mut scratch);
        let _ = clahe_into(&src, &mut dst, 2.0, tiles, &mut scratch);
        let _ = equalize_hist_into(&src, &mut dst);

        let conn = if (data[6] & 2) == 0 {
            Connectivity::Four
        } else {
            Connectivity::Eight
        };
        let mut labels = Vec::new();
        let mut stats = Vec::new();
        let _ =
            connected_components_with_stats_into(&src, conn, &mut labels, &mut stats, &mut scratch);
        let _ = distance_transform_into(&src, &mut dst, dist_type, &mut scratch);
        let _ = min_max_loc(&dst);

        let mode = match data[14] >> 4 {
            0..=5 => RetrievalMode::External,
            6..=10 => RetrievalMode::List,
            _ => RetrievalMode::Tree,
        };
        let approx = if (data[6] & 4) == 0 {
            ContourApprox::None
        } else {
            ContourApprox::Simple
        };
        let mut contours = Vec::new();
        let mut hierarchy = Vec::new();
        if find_contours_into(
            &src,
            mode,
            approx,
            &mut contours,
            &mut hierarchy,
            &mut scratch,
        )
        .is_ok()
        {
            for c in contours.iter().take(4) {
                let _ = contour_area(c);
                let _ = arc_length(c, true);
                let _ = bounding_rect(c);
                let _ = approx_poly_dp(c, 1.5, true);
                let _ = convex_hull(c);
            }
        }
    }

    if channels == 1 || channels == 3 {
        let th = ((i32::from(data[15] >> 3) % rows) + 1).min(5);
        let tw = ((i32::from(data[15] & 7) % cols) + 1).min(5);
        if let Ok(mut tmpl) = Mat::try_new(th, tw, channels) {
            for r in 0..th {
                let len = (tw as usize) * usize::from(channels);
                tmpl.row_bytes_mut(r)
                    .copy_from_slice(&src.row_bytes(r)[..len]);
            }
            if match_template_into(&src, &tmpl, &mut dst, tmpl_method, &mut scratch).is_ok() {
                let _ = min_max_loc(&dst);
            }
        }
    }

    // Brown-Conrady lens undistortion
    let intrinsics = CameraIntrinsics {
        fx: f64::from(cols).max(1.0) * 1.5,
        fy: f64::from(rows).max(1.0) * 1.5,
        cx: f64::from(cols) * 0.5,
        cy: f64::from(rows) * 0.5,
    };
    let dist = DistortionCoeffs {
        k1: (f64::from(data[8]) - 128.0) / 512.0,
        k2: (f64::from(data[9]) - 128.0) / 2048.0,
        p1: (f64::from(data[10]) - 128.0) / 4096.0,
        p2: (f64::from(data[11]) - 128.0) / 4096.0,
        k3: 0.0,
    };
    let mut map_x = Mat::empty();
    let mut map_y = Mat::empty();
    let _ = undistort_into(
        &src,
        &mut dst,
        intrinsics,
        dist,
        None,
        interp,
        BorderMode::Constant(Scalar::all(0)),
        &mut map_x,
        &mut map_y,
    );

    // RANSAC find_homography on up to 10 fuzzed point correspondences (bounded max_iters for throughput)
    if pixels_in.len() >= 16 {
        let count = (pixels_in.len() / 4).clamp(4, 10);
        let mut s_pts = Vec::with_capacity(count);
        let mut d_pts = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * 4;
            s_pts.push((f64::from(pixels_in[base]), f64::from(pixels_in[base + 1])));
            d_pts.push((
                f64::from(pixels_in[base + 2]),
                f64::from(pixels_in[base + 3]),
            ));
        }
        let cfg = HomographyConfig {
            ransac_reproj_threshold: 3.0,
            max_iters: 64,
            confidence: 0.99,
            seed: u64::from(data[0]) ^ 0xA5A5,
        };
        let _ = find_homography(&s_pts, &d_pts, Some(cfg));
    }

    let cfg = BlobConfig::yolov8(dst_w, dst_h);
    let _ = blob_from_image_into(&src, &mut dst, &cfg);
});
