//! Integration test proving steady-state zero heap allocations across ALL `*_into` operators,
//! drawing primitives, and [`ScratchBuf`] reuse using a custom `#[global_allocator]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rustcv::core::aligned::{AlignedBuf, SIMD_ALIGN};
use rustcv::core::f16::F16;
use rustcv::core::mat::{ElementType, Mat, ScratchBuf, TensorLayout};
use rustcv::core::pool::{AlignedMatPool, MatPool};
use rustcv::imgproc::{
    apply_color_map_into, blob_from_image_into, box_blur_into, calc_hist_channel_into,
    calc_hist_into, calc_hist_view_channel_into, calc_hist_view_into, canny_into, circle,
    clahe_into, connected_components_with_stats_into, cvt_color_into, dilate_into,
    distance_transform_into, equalize_hist_into, erode_into, find_contours_into, flip_into,
    gaussian_blur_into, get_rotation_matrix_2d, get_structuring_element,
    init_undistort_rectify_map_into, letterbox_into, line, match_template_into, min_max_loc,
    morphology_ex_into, polylines, put_text, pyr_down_into, pyr_up_into, rectangle, remap_into,
    resize_into, rotate_into, sharpen_into, sobel_into, threshold_into, undistort_into,
    warp_affine_into, warp_perspective_into, BlobConfig, BlurKernel, BorderMode, CameraIntrinsics,
    ColorConversionCode, ColorMap, Connectivity, ContourApprox, DistanceType, DistortionCoeffs,
    FlipCode, Interpolation, MorphOp, MorphShape, Point, Rect, RetrievalMode, RotateCode, Scalar,
    TemplateMatchMethod, ThresholdType,
};

struct CountingAllocator;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while atomically incrementing a counter
// when `COUNTING_ENABLED` is active on this single-threaded integration test binary.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);
    f();
    COUNTING_ENABLED.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

#[test]
fn steady_state_into_operators_and_drawing_perform_zero_heap_allocations() {
    // Self-check: verify `CountingAllocator` genuinely intercepts heap allocations so a `0`
    // count below cannot be a false positive from an inactive allocator or dead-code elimination.
    let probe_allocs = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(1);
        std::hint::black_box(v);
        let aligned_probe = AlignedBuf::simd_zeroed(64).unwrap();
        std::hint::black_box(aligned_probe);
    });
    assert!(
        probe_allocs >= 2,
        "CountingAllocator self-check failed: expected >= 2 allocations (Vec + AlignedBuf), observed {probe_allocs}"
    );

    let mut bgr = Mat::try_new(64, 96, 3).unwrap();
    for (i, b) in bgr.data.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let mut gray = Mat::try_new(64, 96, 1).unwrap();
    for (i, g) in gray.data.iter_mut().enumerate() {
        *g = ((i * 7) % 256) as u8;
    }
    let bgra = Mat::try_new(64, 96, 4).unwrap();

    // Strided inputs with trailing row padding (`step > cols * channels`) to prove strided paths
    // never fall back to temporary packing allocations.
    let strided_bgr_step = 96 * 3 + 16;
    let mut strided_bgr_raw = vec![0xA5u8; 64 * strided_bgr_step];
    for r in 0..64usize {
        for c in 0..(96 * 3) {
            strided_bgr_raw[r * strided_bgr_step + c] = ((r * 13 + c * 7) % 256) as u8;
        }
    }
    let strided_bgr = Mat::from_raw_parts(
        strided_bgr_raw,
        64,
        96,
        strided_bgr_step,
        3,
        ElementType::U8,
    )
    .unwrap();

    let strided_gray_step = 96 + 16;
    let mut strided_gray_raw = vec![0xA5u8; 64 * strided_gray_step];
    for r in 0..64usize {
        for c in 0..96usize {
            strided_gray_raw[r * strided_gray_step + c] = ((r * 17 + c * 11) % 256) as u8;
        }
    }
    let strided_gray = Mat::from_raw_parts(
        strided_gray_raw,
        64,
        96,
        strided_gray_step,
        1,
        ElementType::U8,
    )
    .unwrap();

    // Prepare F32 remap lookup tables
    let mut map_x = Mat::try_new_with_type(64, 96, 1, ElementType::F32).unwrap();
    let mut map_y = Mat::try_new_with_type(64, 96, 1, ElementType::F32).unwrap();
    for r in 0..64 {
        let rx = map_x.row_bytes_mut(r);
        let ry = map_y.row_bytes_mut(r);
        for c in 0..96 {
            rx[c as usize * 4..(c as usize + 1) * 4].copy_from_slice(&(c as f32).to_ne_bytes());
            ry[c as usize * 4..(c as usize + 1) * 4].copy_from_slice(&(r as f32).to_ne_bytes());
        }
    }

    let affine = get_rotation_matrix_2d(48.0, 32.0, 15.0, 1.0);
    let homography = [1.0, 0.02, 0.0, -0.01, 1.0, 0.0, 0.0001, 0.0, 1.0];
    let morph_rect5 = get_structuring_element(MorphShape::Rect, 5, 5).unwrap();
    let morph_ellipse5 = get_structuring_element(MorphShape::Ellipse, 5, 5).unwrap();
    let tmpl_gray = Mat::try_new(9, 11, 1).unwrap();
    let tmpl_bgr = Mat::try_new(9, 11, 3).unwrap();
    let cam_intrinsics = CameraIntrinsics {
        fx: 80.0,
        fy: 80.0,
        cx: 48.0,
        cy: 32.0,
    };
    let cam_dist = DistortionCoeffs {
        k1: -0.2,
        k2: 0.05,
        p1: 0.002,
        p2: -0.003,
        k3: 0.0,
    };
    let mut undist_map_x = Mat::empty();
    let mut undist_map_y = Mat::empty();
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    let y16_strided_bytes = vec![0x34u8; 64 * (96 * 2 + 10)];

    // Warm up destination buffer to cover 280x280x4 (exceeding resize X_TILE=128 & Y_TILE=256)
    // and scratch workspace to peak byte capacity.
    let mut dst = Mat::try_new(280, 280, 4).unwrap();
    let mut scratch = ScratchBuf::with_capacity(64 * 96 * 12);

    // Warm up one call of each operator family so internal ScratchBuf capacities settle.
    cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToBgra).unwrap();
    flip_into(&bgr, &mut dst, FlipCode::Horizontal).unwrap();
    rotate_into(&bgr, &mut dst, RotateCode::Rotate90Cw).unwrap();
    resize_into(&strided_bgr, &mut dst, 280, 280, Interpolation::Bilinear).unwrap();
    letterbox_into(
        &strided_bgr,
        &mut dst,
        280,
        280,
        Scalar::all(114),
        Interpolation::Bilinear,
    )
    .unwrap();
    warp_affine_into(
        &bgr,
        &mut dst,
        &affine,
        96,
        64,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    warp_perspective_into(
        &bgr,
        &mut dst,
        &homography,
        96,
        64,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::all(0)),
    )
    .unwrap();
    remap_into(
        &bgr,
        &mut dst,
        &map_x,
        &map_y,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )
    .unwrap();
    gaussian_blur_into(&bgr, &mut dst, BlurKernel::Size5, &mut scratch).unwrap();
    box_blur_into(&bgr, &mut dst, 5, &mut scratch).unwrap();
    sharpen_into(&bgr, &mut dst).unwrap();
    sobel_into(&gray, &mut dst).unwrap();
    canny_into(&gray, &mut dst, 30, 90, &mut scratch).unwrap();
    threshold_into(&gray, &mut dst, ThresholdType::Otsu).unwrap();
    clahe_into(&gray, &mut dst, 2.5, (4, 4), &mut scratch).unwrap();
    apply_color_map_into(&gray, &mut dst, ColorMap::Inferno).unwrap();
    pyr_down_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
    pyr_up_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
    equalize_hist_into(&strided_gray, &mut dst).unwrap();
    morphology_ex_into(
        &strided_bgr,
        &mut dst,
        MorphOp::Gradient,
        &morph_rect5,
        2,
        &mut scratch,
    )
    .unwrap();
    morphology_ex_into(
        &strided_bgr,
        &mut dst,
        MorphOp::Open,
        &morph_ellipse5,
        1,
        &mut scratch,
    )
    .unwrap();
    // Warm up binary mask (64x96 packed & strided) + connected_components_with_stats_into + distance_transform_into
    let mut binary_mask = Mat::empty();
    threshold_into(&strided_gray, &mut binary_mask, ThresholdType::Otsu).unwrap();
    let mut strided_binary_data = vec![0xA5u8; 64 * (96 + 13)];
    for r in 0..64 {
        strided_binary_data[r * (96 + 13)..r * (96 + 13) + 96]
            .copy_from_slice(binary_mask.row_bytes(r as i32));
    }
    let strided_binary =
        Mat::from_raw_parts(strided_binary_data, 64, 96, 96 + 13, 1, ElementType::U8).unwrap();
    let mut cc_labels = Vec::new();
    let mut cc_stats = Vec::new();
    connected_components_with_stats_into(
        &strided_binary,
        Connectivity::Four,
        &mut cc_labels,
        &mut cc_stats,
        &mut scratch,
    )
    .unwrap();
    connected_components_with_stats_into(
        &strided_binary,
        Connectivity::Eight,
        &mut cc_labels,
        &mut cc_stats,
        &mut scratch,
    )
    .unwrap();
    distance_transform_into(&strided_binary, &mut dst, DistanceType::L2, &mut scratch).unwrap();
    distance_transform_into(&strided_binary, &mut dst, DistanceType::L1, &mut scratch).unwrap();
    distance_transform_into(&strided_binary, &mut dst, DistanceType::C, &mut scratch).unwrap();
    let mut contours_buf = Vec::new();
    let mut hierarchy_buf = Vec::new();
    find_contours_into(
        &strided_binary,
        RetrievalMode::Tree,
        ContourApprox::None,
        &mut contours_buf,
        &mut hierarchy_buf,
        &mut scratch,
    )
    .unwrap();
    find_contours_into(
        &strided_binary,
        RetrievalMode::Tree,
        ContourApprox::Simple,
        &mut contours_buf,
        &mut hierarchy_buf,
        &mut scratch,
    )
    .unwrap();
    match_template_into(
        &strided_bgr,
        &tmpl_bgr,
        &mut dst,
        TemplateMatchMethod::CCoeffNormed,
        &mut scratch,
    )
    .unwrap();
    match_template_into(
        &strided_gray,
        &tmpl_gray,
        &mut dst,
        TemplateMatchMethod::CCoeffNormed,
        &mut scratch,
    )
    .unwrap();
    undistort_into(
        &strided_bgr,
        &mut dst,
        cam_intrinsics,
        cam_dist,
        None,
        Interpolation::Bilinear,
        BorderMode::Replicate,
        &mut undist_map_x,
        &mut undist_map_y,
    )
    .unwrap();
    // Warm up fused AI blob dst buffer (160x160x3xF32 = 307_200 B)
    let mut blob_dst = Mat::empty();
    let yolov8_cfg = BlobConfig::yolov8(160, 160);
    let clip_f16_cfg = BlobConfig::vla_clip(160, 120).with_elem_type(ElementType::F16);
    blob_from_image_into(&strided_bgr, &mut blob_dst, &yolov8_cfg).unwrap();
    blob_from_image_into(&strided_bgr, &mut blob_dst, &clip_f16_cfg).unwrap();

    let gray_roi = strided_gray.roi(Rect::new(4, 4, 32, 24)).unwrap();
    let bgr_roi = strided_bgr.roi(Rect::new(4, 4, 32, 24)).unwrap();
    let mut hist = [0u32; 256];

    let allocs = measure_allocs(|| {
        // Sprint 3.1: All 7 color conversions
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToRgb).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::RgbToBgr).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToGray).unwrap();
        cvt_color_into(&gray, &mut dst, ColorConversionCode::GrayToBgr).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToHsv).unwrap();
        cvt_color_into(&bgra, &mut dst, ColorConversionCode::BgraToBgr).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToBgra).unwrap();

        // Sprint 3.1: All flip & rotation variants
        flip_into(&bgr, &mut dst, FlipCode::Horizontal).unwrap();
        flip_into(&bgr, &mut dst, FlipCode::Vertical).unwrap();
        flip_into(&bgr, &mut dst, FlipCode::Both).unwrap();
        rotate_into(&bgr, &mut dst, RotateCode::Rotate90Cw).unwrap();
        rotate_into(&bgr, &mut dst, RotateCode::Rotate180).unwrap();
        rotate_into(&bgr, &mut dst, RotateCode::Rotate90Ccw).unwrap();

        // Sprint 3.2: Resize (including 1:1, 2:1, and > X_TILE=128 / Y_TILE=256 strided 280x280),
        // letterbox, affine, perspective, remap
        resize_into(&bgr, &mut dst, 48, 32, Interpolation::Nearest).unwrap();
        resize_into(&bgr, &mut dst, 64, 48, Interpolation::Bilinear).unwrap();
        resize_into(&strided_bgr, &mut dst, 96, 48, Interpolation::Bilinear).unwrap();
        resize_into(&strided_bgr, &mut dst, 48, 48, Interpolation::Bilinear).unwrap();
        resize_into(&strided_bgr, &mut dst, 280, 280, Interpolation::Nearest).unwrap();
        resize_into(&strided_bgr, &mut dst, 280, 280, Interpolation::Bilinear).unwrap();
        letterbox_into(
            &strided_bgr,
            &mut dst,
            280,
            280,
            Scalar::all(114),
            Interpolation::Bilinear,
        )
        .unwrap();
        warp_affine_into(
            &strided_bgr,
            &mut dst,
            &affine,
            96,
            64,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .unwrap();
        warp_perspective_into(
            &strided_bgr,
            &mut dst,
            &homography,
            96,
            64,
            Interpolation::Nearest,
            BorderMode::Replicate,
        )
        .unwrap();
        remap_into(
            &strided_bgr,
            &mut dst,
            &map_x,
            &map_y,
            Interpolation::Bilinear,
            BorderMode::Replicate,
        )
        .unwrap();

        // Sprint 3.2: Spatial filtering, edge detection, thresholding, CLAHE, colormaps
        // (exercising both packed and strided inputs)
        gaussian_blur_into(&strided_bgr, &mut dst, BlurKernel::Size3, &mut scratch).unwrap();
        gaussian_blur_into(&strided_bgr, &mut dst, BlurKernel::Size5, &mut scratch).unwrap();
        box_blur_into(&strided_bgr, &mut dst, 5, &mut scratch).unwrap();
        sharpen_into(&strided_bgr, &mut dst).unwrap();
        sobel_into(&strided_gray, &mut dst).unwrap();
        canny_into(&strided_gray, &mut dst, 30, 90, &mut scratch).unwrap();
        threshold_into(&strided_gray, &mut dst, ThresholdType::Binary(128)).unwrap();
        threshold_into(&strided_gray, &mut dst, ThresholdType::Mean).unwrap();
        threshold_into(&strided_gray, &mut dst, ThresholdType::Otsu).unwrap();
        clahe_into(&strided_gray, &mut dst, 2.5, (4, 4), &mut scratch).unwrap();
        apply_color_map_into(&strided_gray, &mut dst, ColorMap::Jet).unwrap();
        apply_color_map_into(&strided_gray, &mut dst, ColorMap::Inferno).unwrap();

        // v0.5.0 Stage 2: Gaussian image pyramids & histograms / equalization
        pyr_down_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
        pyr_up_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
        pyr_down_into(&strided_gray, &mut dst, &mut scratch).unwrap();
        pyr_up_into(&strided_gray, &mut dst, &mut scratch).unwrap();
        calc_hist_into(&strided_gray, &mut hist).unwrap();
        calc_hist_channel_into(&strided_bgr, 1, &mut hist).unwrap();
        calc_hist_view_into(&gray_roi, &mut hist).unwrap();
        calc_hist_view_channel_into(&bgr_roi, 2, &mut hist).unwrap();
        std::hint::black_box(&hist);
        equalize_hist_into(&strided_gray, &mut dst).unwrap();

        // v0.6.0 Wave 2: Morphology (separable Rect + arbitrary Ellipse, multi-iteration & compound ops)
        erode_into(&strided_bgr, &mut dst, &morph_rect5, 2, &mut scratch).unwrap();
        dilate_into(&strided_bgr, &mut dst, &morph_ellipse5, 1, &mut scratch).unwrap();
        for op in [
            MorphOp::Open,
            MorphOp::Close,
            MorphOp::Gradient,
            MorphOp::TopHat,
            MorphOp::BlackHat,
        ] {
            morphology_ex_into(&strided_bgr, &mut dst, op, &morph_rect5, 1, &mut scratch).unwrap();
        }
        morphology_ex_into(
            &strided_gray,
            &mut dst,
            MorphOp::Gradient,
            &morph_ellipse5,
            1,
            &mut scratch,
        )
        .unwrap();

        // v0.6.0 Wave 2: Connected Components with Stats & Exact Distance Transform (L1, L2, C)
        connected_components_with_stats_into(
            &strided_binary,
            Connectivity::Four,
            &mut cc_labels,
            &mut cc_stats,
            &mut scratch,
        )
        .unwrap();
        connected_components_with_stats_into(
            &strided_binary,
            Connectivity::Eight,
            &mut cc_labels,
            &mut cc_stats,
            &mut scratch,
        )
        .unwrap();
        distance_transform_into(&strided_binary, &mut dst, DistanceType::L1, &mut scratch).unwrap();
        distance_transform_into(&strided_binary, &mut dst, DistanceType::L2, &mut scratch).unwrap();
        distance_transform_into(&strided_binary, &mut dst, DistanceType::C, &mut scratch).unwrap();
        find_contours_into(
            &strided_binary,
            RetrievalMode::Tree,
            ContourApprox::Simple,
            &mut contours_buf,
            &mut hierarchy_buf,
            &mut scratch,
        )
        .unwrap();
        find_contours_into(
            &strided_binary,
            RetrievalMode::Tree,
            ContourApprox::None,
            &mut contours_buf,
            &mut hierarchy_buf,
            &mut scratch,
        )
        .unwrap();
        find_contours_into(
            &strided_binary,
            RetrievalMode::External,
            ContourApprox::Simple,
            &mut contours_buf,
            &mut hierarchy_buf,
            &mut scratch,
        )
        .unwrap();

        // v0.6.0 Wave 2: Template Matching (all 6 methods, 1ch & 3ch strided) + min_max_loc
        for method in [
            TemplateMatchMethod::SqDiff,
            TemplateMatchMethod::SqDiffNormed,
            TemplateMatchMethod::CCorr,
            TemplateMatchMethod::CCorrNormed,
            TemplateMatchMethod::CCoeff,
            TemplateMatchMethod::CCoeffNormed,
        ] {
            match_template_into(&strided_gray, &tmpl_gray, &mut dst, method, &mut scratch).unwrap();
            std::hint::black_box(min_max_loc(&dst).unwrap());
            match_template_into(&strided_bgr, &tmpl_bgr, &mut dst, method, &mut scratch).unwrap();
        }

        // v0.6.0 Wave 2: Lens Undistortion (`init_undistort_rectify_map_into` + `undistort_into`)
        init_undistort_rectify_map_into(
            cam_intrinsics,
            cam_dist,
            None,
            96,
            64,
            &mut undist_map_x,
            &mut undist_map_y,
        )
        .unwrap();
        undistort_into(
            &strided_bgr,
            &mut dst,
            cam_intrinsics,
            cam_dist,
            None,
            Interpolation::Bilinear,
            BorderMode::Replicate,
            &mut undist_map_x,
            &mut undist_map_y,
        )
        .unwrap();

        // v0.6.0 Wave 3: Direct Y16 camera Frame decode into U16 Mat (ADR-0001)
        #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
        {
            use rustcv::videoio::FrameDecodeExt;
            let y16_frame = rustcv::Frame::from_slice(
                &y16_strided_bytes,
                96,
                64,
                96 * 2 + 10,
                rustcv::PixelFormat::Y16,
                1,
                1000,
            );
            y16_frame.decode_into_u16_mat(&mut dst).unwrap();
        }

        // v0.5.0 Stage 5: Fused AI / VLA blob preprocessing (CHW F32 + F16, Letterbox + Resize)
        blob_from_image_into(&strided_bgr, &mut blob_dst, &yolov8_cfg).unwrap();
        let dl_view = blob_dst.as_dlpack_view(true).unwrap();
        std::hint::black_box(dl_view.as_dl_tensor());
        #[cfg(feature = "ndarray")]
        {
            let arr4 = blob_dst.as_array_view4::<f32>().unwrap();
            std::hint::black_box(arr4[[0, 0, 0, 0]]);
        }
        blob_from_image_into(&strided_bgr, &mut blob_dst, &clip_f16_cfg).unwrap();
        blob_from_image_into(&strided_gray, &mut blob_dst, &yolov8_cfg).unwrap();

        // In-place drawing primitives + 5x7 bitmap text rendering
        let poly = [Point::new(4, 4), Point::new(40, 4), Point::new(20, 40)];
        rectangle(&mut bgr, Rect::new(8, 8, 32, 24), Scalar::new(0, 255, 0), 2);
        rectangle(
            &mut bgr,
            Rect::new(44, 8, 16, 16),
            Scalar::new(255, 0, 0),
            -1,
        );
        line(
            &mut bgr,
            Point::new(0, 0),
            Point::new(95, 63),
            Scalar::new(0, 0, 255),
            2,
        );
        circle(
            &mut bgr,
            Point::new(48, 32),
            14,
            Scalar::new(255, 255, 0),
            2,
        );
        circle(
            &mut bgr,
            Point::new(16, 48),
            6,
            Scalar::new(0, 255, 255),
            -1,
        );
        polylines(&mut bgr, &poly, true, Scalar::all(200), 1);
        put_text(
            &mut bgr,
            "ZERO ALLOC 60.0 FPS!",
            Point::new(4, 56),
            0.5,
            Scalar::all(255),
        );

        // Verify `parallel_config()` lock-free fast path & `chunk_rows_uniform` allocate 0 bytes.
        let active_cfg = rustcv::core::parallel::parallel_config();
        std::hint::black_box(active_cfg.with_num_threads(4).chunk_rows_uniform(1080));

        // Verify `ensure_size` switching element types and layouts within capacity also allocates 0 bytes
        dst.ensure_size(64, 96, 1, ElementType::F32).unwrap();
        dst.ensure_size(64, 96, 1, ElementType::U16).unwrap();
        dst.ensure_size(64, 96, 1, ElementType::I16).unwrap();
        dst.ensure_size(64, 96, 1, ElementType::F16).unwrap();
        dst.ensure_size_with_layout(64, 96, 3, ElementType::F16, TensorLayout::Chw)
            .unwrap();
        dst.ensure_size_aligned(64, 96, 3, ElementType::U8, TensorLayout::Hwc, SIMD_ALIGN)
            .unwrap();
    });

    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in steady-state hot loop, observed {allocs}"
    );

    // Verify `AlignedBuf` resize-within-capacity and `MatPool` steady-state checkout/return
    // (including padded `SIMD_ALIGN` CHW stride and `I16`/`F16` accessors) perform 0 allocations.
    let mut aligned = AlignedBuf::simd_zeroed(4096).unwrap();
    let pool = MatPool::new(4);
    // `cols = 100` with `F16` (200 B/row) rounds up to `256` B under 64-byte `SIMD_ALIGN` (56 B pad).
    pool.prewarm(2, 64, 128, 3, ElementType::F32).unwrap();

    let pool_allocs = measure_allocs(|| {
        for _ in 0..8 {
            aligned.try_resize(1024).unwrap();
            aligned.try_resize(4096).unwrap();
            std::hint::black_box(aligned.as_slice());

            let mut m1 = pool.acquire(64, 96, 1, ElementType::I16).unwrap();
            assert!(m1.set_i16(0, 0, -512));
            std::hint::black_box(m1.at_i16(0, 0));

            let mut m2 = pool
                .acquire_aligned(64, 100, 3, ElementType::F16, TensorLayout::Chw, SIMD_ALIGN)
                .unwrap();
            assert_eq!(m2.step, 256);
            m2.try_plane_row_bytes_mut(2, 0).unwrap()[0..2]
                .copy_from_slice(&F16::ONE.to_ne_bytes());
            std::hint::black_box(m2.try_plane_row_bytes(2, 0).unwrap());

            drop(m1);
            drop(m2);
        }
    });

    assert_eq!(
        pool_allocs, 0,
        "expected 0 heap allocations in steady-state AlignedBuf + MatPool loop, observed {pool_allocs}"
    );

    // Issue #130: a full pool must retain an alignment upgrade rather than repeatedly
    // allocating F32 buffers while its only idle slot still holds a U8 allocation.
    let aligned_pool = AlignedMatPool::new(1, 1).unwrap();
    drop(
        aligned_pool
            .acquire_aligned(64, 128, 3, ElementType::U8, TensorLayout::Hwc, 1)
            .unwrap(),
    );
    // Allow the initial allocation that upgrades the guaranteed alignment from 1 to 4.
    drop(
        aligned_pool
            .acquire_aligned(64, 128, 3, ElementType::F32, TensorLayout::Hwc, SIMD_ALIGN)
            .unwrap(),
    );
    let aligned_pool_allocs = measure_allocs(|| {
        for _ in 0..8 {
            for elem_type in [ElementType::U8, ElementType::U16, ElementType::F32] {
                for layout in [TensorLayout::Hwc, TensorLayout::Chw] {
                    let mat = aligned_pool
                        .acquire_aligned(64, 96, 3, elem_type, layout, SIMD_ALIGN)
                        .unwrap();
                    assert!(mat.alignment() >= elem_type.byte_size());
                    assert_eq!(mat.as_ptr() as usize % elem_type.byte_size(), 0);
                    assert_eq!(mat.step() % SIMD_ALIGN, 0);
                    std::hint::black_box(mat.as_slice());
                }
            }
        }
    });
    assert_eq!(
        aligned_pool_allocs, 0,
        "expected 0 heap allocations after AlignedMatPool alignment upgrade, observed {aligned_pool_allocs}"
    );

    // Under `--features video-io`, verify 0 steady-state heap allocations for `VideoCapture::from_file`
    // (`RawBgr24` `read(&mut mat)` + `Mjpeg`/`RawBgr24` `read_packet_into(&mut buf)`) and in-memory
    // `AviDemuxer`/`Mp4Demuxer` packet reads!
    #[cfg(all(feature = "video-io", not(target_arch = "wasm32")))]
    {
        use rustcv::videoio::{VideoCapture, VideoCodec, VideoWriter};

        let tmp_dir = std::env::temp_dir().join(format!("rustcv_za_vio_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let raw_avi = tmp_dir.join("raw.avi");
        let mjpg_avi = tmp_dir.join("mjpg.avi");
        {
            let mut w = VideoWriter::new(&raw_avi, VideoCodec::RawBgr24, 30.0, 96, 64).unwrap();
            w.write(&bgr).unwrap();
            w.write(&bgr).unwrap();
            w.finish().unwrap();
        }
        {
            let mut w = VideoWriter::new(&mjpg_avi, VideoCodec::Mjpeg, 30.0, 96, 64).unwrap();
            w.write(&bgr).unwrap();
            w.write(&bgr).unwrap();
            w.finish().unwrap();
        }

        let mut raw_cap = VideoCapture::from_file(&raw_avi).unwrap();
        let mut mjpg_cap = VideoCapture::from_file(&mjpg_avi).unwrap();
        let mut vio_mat = Mat::empty();
        let mut vio_pkt_buf = Vec::new();

        // Warm up frame + peak packet capacities once before measuring.
        assert!(raw_cap.read(&mut vio_mat).unwrap());
        assert!(raw_cap
            .read_packet_into(&mut vio_pkt_buf)
            .unwrap()
            .is_some());
        assert!(mjpg_cap
            .read_packet_into(&mut vio_pkt_buf)
            .unwrap()
            .is_some());
        raw_cap.seek_frame(0).unwrap();
        mjpg_cap.seek_frame(0).unwrap();

        let vio_allocs = measure_allocs(|| {
            for _ in 0..2 {
                assert!(raw_cap.read(&mut vio_mat).unwrap());
                let pkt = mjpg_cap
                    .read_packet_into(&mut vio_pkt_buf)
                    .unwrap()
                    .unwrap();
                std::hint::black_box(pkt.data.len());
            }
            raw_cap.seek_frame(0).unwrap();
            assert!(raw_cap
                .read_packet_into(&mut vio_pkt_buf)
                .unwrap()
                .is_some());
        });

        drop(raw_cap);
        drop(mjpg_cap);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        assert_eq!(
            vio_allocs, 0,
            "expected 0 heap allocations in steady-state video-io read/read_packet_into loop, observed {vio_allocs}"
        );
    }

    // Under `--features parallel`, verify that row-striped multi-core operators inside a warmed
    // bounded `ParallelPool` perform 0 steady-state heap allocations.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        use rustcv::core::parallel::{ParallelConfig, ParallelPool};

        let par_pool = ParallelPool::new(
            ParallelConfig::new()
                .with_num_threads(2)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(8),
        )
        .unwrap();

        // Verify that parallel dispatch is genuinely active inside `par_pool.install`
        // (and not silently falling back to sequential execution).
        par_pool.install(|| {
            assert!(
                rustcv::core::parallel::parallel_config().should_parallelize(64, 96),
                "parallel zero_alloc test must exercise multi-core dispatch"
            );
            cvt_color_into(&strided_bgr, &mut dst, ColorConversionCode::BgrToRgb).unwrap();
            cvt_color_into(&strided_bgr, &mut dst, ColorConversionCode::BgrToGray).unwrap();
            cvt_color_into(&strided_bgr, &mut dst, ColorConversionCode::BgrToHsv).unwrap();
            resize_into(&strided_bgr, &mut dst, 160, 120, Interpolation::Bilinear).unwrap();
            letterbox_into(
                &strided_bgr,
                &mut dst,
                160,
                120,
                Scalar::all(114),
                Interpolation::Bilinear,
            )
            .unwrap();
            // Also warm portrait / horizontal-padding (`pad_x > 0`) letterbox path
            letterbox_into(
                &strided_bgr,
                &mut dst,
                240,
                96,
                Scalar::all(114),
                Interpolation::Bilinear,
            )
            .unwrap();
            warp_affine_into(
                &strided_bgr,
                &mut dst,
                &affine,
                96,
                64,
                Interpolation::Bilinear,
                BorderMode::Replicate,
            )
            .unwrap();
            warp_perspective_into(
                &strided_bgr,
                &mut dst,
                &homography,
                96,
                64,
                Interpolation::Bilinear,
                BorderMode::Constant(Scalar::all(0)),
            )
            .unwrap();
            remap_into(
                &strided_bgr,
                &mut dst,
                &map_x,
                &map_y,
                Interpolation::Bilinear,
                BorderMode::Replicate,
            )
            .unwrap();
            gaussian_blur_into(&strided_bgr, &mut dst, BlurKernel::Size5, &mut scratch).unwrap();
            sobel_into(&strided_gray, &mut dst).unwrap();
            canny_into(&strided_gray, &mut dst, 30, 90, &mut scratch).unwrap();
            clahe_into(&strided_gray, &mut dst, 2.5, (8, 8), &mut scratch).unwrap();
            equalize_hist_into(&strided_gray, &mut dst).unwrap();
            equalize_hist_into(&gray, &mut dst).unwrap();
            pyr_down_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
            pyr_up_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
            erode_into(&strided_bgr, &mut dst, &morph_rect5, 2, &mut scratch).unwrap();
            morphology_ex_into(
                &strided_bgr,
                &mut dst,
                MorphOp::Gradient,
                &morph_rect5,
                1,
                &mut scratch,
            )
            .unwrap();
            morphology_ex_into(
                &strided_bgr,
                &mut dst,
                MorphOp::Open,
                &morph_ellipse5,
                1,
                &mut scratch,
            )
            .unwrap();
            match_template_into(
                &strided_bgr,
                &tmpl_bgr,
                &mut dst,
                TemplateMatchMethod::CCoeffNormed,
                &mut scratch,
            )
            .unwrap();
            undistort_into(
                &strided_bgr,
                &mut dst,
                cam_intrinsics,
                cam_dist,
                None,
                Interpolation::Bilinear,
                BorderMode::Replicate,
                &mut undist_map_x,
                &mut undist_map_y,
            )
            .unwrap();
            blob_from_image_into(&strided_bgr, &mut blob_dst, &yolov8_cfg).unwrap();
            blob_from_image_into(&strided_bgr, &mut blob_dst, &clip_f16_cfg).unwrap();
        });

        // Allow idle Rayon workers to complete their brief spin phase and enter `Sleep::sleep`
        // once before measuring. On macOS (`pthread`), `std::sync::Mutex` and `Condvar` lazily
        // box their OS primitives (`OnceBox<pthread_mutex_t>` / `OnceBox<pthread_cond_t>`) on
        // the very first park; priming that one-time transition keeps steady-state 0-alloc.
        std::thread::sleep(std::time::Duration::from_millis(25));

        let par_allocs = measure_allocs(|| {
            par_pool.install(|| {
                cvt_color_into(&strided_bgr, &mut dst, ColorConversionCode::BgrToRgb).unwrap();
                cvt_color_into(&strided_bgr, &mut dst, ColorConversionCode::BgrToGray).unwrap();
                cvt_color_into(&strided_bgr, &mut dst, ColorConversionCode::BgrToHsv).unwrap();
                resize_into(&strided_bgr, &mut dst, 96, 48, Interpolation::Bilinear).unwrap();
                resize_into(&strided_bgr, &mut dst, 48, 48, Interpolation::Bilinear).unwrap();
                resize_into(&strided_bgr, &mut dst, 160, 120, Interpolation::Bilinear).unwrap();
                resize_into(&strided_bgr, &mut dst, 160, 120, Interpolation::Nearest).unwrap();
                letterbox_into(
                    &strided_bgr,
                    &mut dst,
                    160,
                    120,
                    Scalar::all(114),
                    Interpolation::Bilinear,
                )
                .unwrap();
                letterbox_into(
                    &strided_bgr,
                    &mut dst,
                    240,
                    96,
                    Scalar::all(114),
                    Interpolation::Bilinear,
                )
                .unwrap();
                warp_affine_into(
                    &strided_bgr,
                    &mut dst,
                    &affine,
                    280,
                    64,
                    Interpolation::Bilinear,
                    BorderMode::Replicate,
                )
                .unwrap();
                warp_affine_into(
                    &strided_bgr,
                    &mut dst,
                    &affine,
                    280,
                    64,
                    Interpolation::Bilinear,
                    BorderMode::Constant(Scalar::new(11, 22, 33)),
                )
                .unwrap();
                warp_perspective_into(
                    &strided_bgr,
                    &mut dst,
                    &homography,
                    96,
                    64,
                    Interpolation::Bilinear,
                    BorderMode::Constant(Scalar::all(0)),
                )
                .unwrap();
                remap_into(
                    &strided_bgr,
                    &mut dst,
                    &map_x,
                    &map_y,
                    Interpolation::Bilinear,
                    BorderMode::Replicate,
                )
                .unwrap();
                gaussian_blur_into(&strided_bgr, &mut dst, BlurKernel::Size3, &mut scratch)
                    .unwrap();
                gaussian_blur_into(&strided_bgr, &mut dst, BlurKernel::Size5, &mut scratch)
                    .unwrap();
                sobel_into(&strided_gray, &mut dst).unwrap();
                canny_into(&strided_gray, &mut dst, 30, 90, &mut scratch).unwrap();
                clahe_into(&strided_gray, &mut dst, 2.5, (4, 4), &mut scratch).unwrap();
                clahe_into(&strided_gray, &mut dst, 2.5, (8, 8), &mut scratch).unwrap();
                equalize_hist_into(&strided_gray, &mut dst).unwrap();
                equalize_hist_into(&gray, &mut dst).unwrap();
                pyr_down_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
                pyr_up_into(&strided_bgr, &mut dst, &mut scratch).unwrap();
                erode_into(&strided_bgr, &mut dst, &morph_rect5, 2, &mut scratch).unwrap();
                dilate_into(&strided_bgr, &mut dst, &morph_ellipse5, 1, &mut scratch).unwrap();
                morphology_ex_into(
                    &strided_bgr,
                    &mut dst,
                    MorphOp::Gradient,
                    &morph_rect5,
                    1,
                    &mut scratch,
                )
                .unwrap();
                morphology_ex_into(
                    &strided_bgr,
                    &mut dst,
                    MorphOp::TopHat,
                    &morph_rect5,
                    1,
                    &mut scratch,
                )
                .unwrap();
                morphology_ex_into(
                    &strided_bgr,
                    &mut dst,
                    MorphOp::BlackHat,
                    &morph_ellipse5,
                    1,
                    &mut scratch,
                )
                .unwrap();
                for method in [
                    TemplateMatchMethod::SqDiffNormed,
                    TemplateMatchMethod::CCorrNormed,
                    TemplateMatchMethod::CCoeffNormed,
                ] {
                    match_template_into(&strided_gray, &tmpl_gray, &mut dst, method, &mut scratch)
                        .unwrap();
                    match_template_into(&strided_bgr, &tmpl_bgr, &mut dst, method, &mut scratch)
                        .unwrap();
                }
                init_undistort_rectify_map_into(
                    cam_intrinsics,
                    cam_dist,
                    None,
                    96,
                    64,
                    &mut undist_map_x,
                    &mut undist_map_y,
                )
                .unwrap();
                undistort_into(
                    &strided_bgr,
                    &mut dst,
                    cam_intrinsics,
                    cam_dist,
                    None,
                    Interpolation::Bilinear,
                    BorderMode::Replicate,
                    &mut undist_map_x,
                    &mut undist_map_y,
                )
                .unwrap();
                blob_from_image_into(&strided_bgr, &mut blob_dst, &yolov8_cfg).unwrap();
                blob_from_image_into(&strided_bgr, &mut blob_dst, &clip_f16_cfg).unwrap();
            });
        });

        assert_eq!(
            par_allocs, 0,
            "expected 0 heap allocations in steady-state parallel pipeline, observed {par_allocs}"
        );

        // Verify ultra-wide `ScratchBuf` fallback (`row_elems > 4096` / `row_bytes > 8192`) for
        // `pyr_down_into`, `pyr_up_into`, and `gaussian_blur_into` performs 0 steady-state allocs.
        let wide_down_src = Mat::try_new(8, 2800, 3).unwrap();
        let wide_up_src = Mat::try_new(8, 700, 3).unwrap();
        let wide_gauss_src = Mat::try_new(8, 3000, 3).unwrap();
        let mut wide_dst = Mat::empty();
        let mut wide_scratch = ScratchBuf::new();
        par_pool.install(|| {
            pyr_down_into(&wide_down_src, &mut wide_dst, &mut wide_scratch).unwrap();
            pyr_up_into(&wide_up_src, &mut wide_dst, &mut wide_scratch).unwrap();
            gaussian_blur_into(
                &wide_gauss_src,
                &mut wide_dst,
                BlurKernel::Size5,
                &mut wide_scratch,
            )
            .unwrap();
        });
        let wide_allocs = measure_allocs(|| {
            par_pool.install(|| {
                pyr_down_into(&wide_down_src, &mut wide_dst, &mut wide_scratch).unwrap();
                pyr_up_into(&wide_up_src, &mut wide_dst, &mut wide_scratch).unwrap();
                gaussian_blur_into(
                    &wide_gauss_src,
                    &mut wide_dst,
                    BlurKernel::Size3,
                    &mut wide_scratch,
                )
                .unwrap();
                gaussian_blur_into(
                    &wide_gauss_src,
                    &mut wide_dst,
                    BlurKernel::Size5,
                    &mut wide_scratch,
                )
                .unwrap();
            });
        });
        assert_eq!(
            wide_allocs, 0,
            "expected 0 heap allocations in ultra-wide pyramid/gaussian fallback, observed {wide_allocs}"
        );
    }
}
