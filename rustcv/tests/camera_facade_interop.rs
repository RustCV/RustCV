//! Black-box integration tests for the `rustcv` public camera facade API (Issue #24).
//!
//! Uses ONLY `use rustcv::*;` (no direct `rustcv_camera` dependency/imports) to verify that
//! all camera, frame, colorimetry, and matrix types compose seamlessly with `rustcv::Mat` and
//! `rustcv::imgproc`.

#![cfg(all(feature = "camera", not(target_arch = "wasm32")))]

use std::collections::VecDeque;

use rustcv::*;

/// Build a minimal valid 8x8 grayscale baseline JPEG (SOI + DQT + SOF0 + SOS + EOI).
fn minimal_8x8_jpeg() -> Vec<u8> {
    let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    jpeg.extend([1u8; 64]);
    jpeg.extend([
        0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, // SOF0 (8x8, 1 component)
        0xFF, 0xDA, 0x00, 8, 1, 1, 0, 0, 63, 0,    // SOS
        0x2B, // DC diff 0, EOB, bit padding
        0xFF, 0xD9, // EOI
    ]);
    jpeg
}

/// Build tightly packed YUYV bytes for an even-width image with deterministic luma/chroma.
fn sample_yuyv_bytes(width: u32, height: u32) -> Vec<u8> {
    let row_bytes = (width as usize) * 2;
    let mut data = vec![0u8; row_bytes * (height as usize)];
    for y in 0..height as usize {
        for x_pair in 0..(width as usize / 2) {
            let off = y * row_bytes + x_pair * 4;
            data[off] = 80; // Y0
            data[off + 1] = 110; // U
            data[off + 2] = 180; // Y1
            data[off + 3] = 150; // V
        }
    }
    data
}

/// Build tightly packed BGRA32 bytes with deterministic `[B, G, R, A]` pixels.
fn sample_bgra32_bytes(width: u32, height: u32, b: u8, g: u8, r: u8) -> Vec<u8> {
    let pixels = (width as usize) * (height as usize);
    let mut data = Vec::with_capacity(pixels * 4);
    for _ in 0..pixels {
        data.extend_from_slice(&[b, g, r, 255]);
    }
    data
}

enum MockStep {
    Frame {
        data: Vec<u8>,
        width: u32,
        height: u32,
        stride: usize,
        pixel_format: PixelFormat,
        color_space: CameraColorSpace,
        color_range: CameraColorRange,
    },
    Error(CameraError),
}

struct MockFacadeBackend {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    steps: VecDeque<MockStep>,
    active_buf: Vec<u8>,
    sequence: u64,
    started: bool,
}

impl MockFacadeBackend {
    fn new(width: u32, height: u32, pixel_format: PixelFormat, steps: Vec<MockStep>) -> Self {
        Self {
            width,
            height,
            pixel_format,
            steps: steps.into(),
            active_buf: Vec::new(),
            sequence: 0,
            started: false,
        }
    }
}

impl CameraBackend for MockFacadeBackend {
    fn open(
        &mut self,
        _device: &str,
        config: &CameraConfig,
    ) -> std::result::Result<ResolvedConfig, CameraError> {
        let width = config.requested_width().unwrap_or(self.width);
        let height = config.requested_height().unwrap_or(self.height);
        self.width = width;
        self.height = height;
        Ok(ResolvedConfig {
            width,
            height,
            fps: config.target_fps().unwrap_or(30),
            pixel_format: self.pixel_format,
            buffer_count: config.requested_buffer_count(),
        })
    }

    fn start(&mut self) -> std::result::Result<(), CameraError> {
        self.started = true;
        Ok(())
    }

    fn stop(&mut self) -> std::result::Result<(), CameraError> {
        self.started = false;
        Ok(())
    }

    fn dequeue(&mut self) -> std::result::Result<RawFrame<'_>, CameraError> {
        if !self.started {
            return Err(CameraError::StreamNotStarted);
        }
        let Some(step) = self.steps.pop_front() else {
            return Err(CameraError::EndOfStream);
        };
        match step {
            MockStep::Error(err) => Err(err),
            MockStep::Frame {
                data,
                width,
                height,
                stride,
                pixel_format,
                color_space,
                color_range,
            } => {
                self.active_buf = data;
                self.sequence += 1;
                Ok(RawFrame {
                    index: 0,
                    data: &self.active_buf,
                    width,
                    height,
                    stride,
                    pixel_format,
                    sequence: self.sequence,
                    sensor_timestamp_us: self.sequence * 33_333,
                    host_arrival_timestamp_us: self.sequence * 33_333 + 100,
                    clock_domain: ClockDomain::Monotonic,
                    color_space,
                    color_range,
                    metadata: None,
                })
            }
        }
    }
}

#[test]
fn colorimetry_and_camera_mat_conversions() {
    // 1. ColorSpace & ColorRange conversions for every variant.
    let color_spaces = [
        (CameraColorSpace::Bt601, ColorSpace::Bt601),
        (CameraColorSpace::Bt709, ColorSpace::Bt709),
        (CameraColorSpace::Bt2020, ColorSpace::Bt2020),
        (CameraColorSpace::Srgb, ColorSpace::Srgb),
        (CameraColorSpace::Unknown, ColorSpace::Srgb),
    ];
    for (cam_cs, expected) in color_spaces {
        assert_eq!(ColorSpace::from(cam_cs), expected);
    }

    let color_ranges = [
        (CameraColorRange::Limited, ColorRange::Limited),
        (CameraColorRange::Full, ColorRange::Full),
        (CameraColorRange::Unknown, ColorRange::Full),
    ];
    for (cam_cr, expected) in color_ranges {
        assert_eq!(ColorRange::from(cam_cr), expected);
    }

    // 2. Empty CameraMat::new() -> Mat::try_from preserves colorimetry and produces empty Mat.
    let empty_default = CameraMat::new();
    let mat_empty_default = Mat::try_from(empty_default).unwrap();
    assert!(mat_empty_default.is_empty());
    assert_eq!(mat_empty_default.color_space, ColorSpace::Srgb);
    assert_eq!(mat_empty_default.color_range, ColorRange::Full);

    let mut empty_bt709 = CameraMat::new();
    empty_bt709.set_colorimetry(CameraColorSpace::Bt709, CameraColorRange::Limited);
    let mat_empty_bt709 = Mat::try_from(empty_bt709).unwrap();
    assert!(mat_empty_bt709.is_empty());
    assert_eq!(mat_empty_bt709.color_space, ColorSpace::Bt709);
    assert_eq!(mat_empty_bt709.color_range, ColorRange::Limited);

    // 3. Non-empty CameraMat -> Mat::try_from zero-copy pointer & metadata preservation.
    let raw_bgra = sample_bgra32_bytes(16, 12, 20, 40, 210);
    let frame = Frame::from_slice(&raw_bgra, 16, 12, 16 * 4, PixelFormat::Bgra32, 1, 1000)
        .with_colorimetry(CameraColorSpace::Bt709, CameraColorRange::Limited);
    let cam_mat: CameraMat = frame.decode_bgr().unwrap();

    let cam_ptr = cam_mat.data().as_ptr();
    let cam_rows = cam_mat.rows();
    let cam_cols = cam_mat.cols();
    let cam_channels = cam_mat.channels();
    let cam_step = cam_mat.step();
    let cam_cs = cam_mat.color_space();
    let cam_cr = cam_mat.color_range();

    let mut mat = Mat::try_from(cam_mat).unwrap();
    assert_eq!(mat.data.as_ptr(), cam_ptr);
    assert_eq!(mat.rows, cam_rows as i32);
    assert_eq!(mat.cols, cam_cols as i32);
    assert_eq!(mat.channels, cam_channels as u8);
    assert_eq!(mat.step, cam_step);
    assert_eq!(mat.elem_type, ElementType::U8);
    assert_eq!(mat.layout, TensorLayout::Hwc);
    assert_eq!(mat.color_space, ColorSpace::from(cam_cs));
    assert_eq!(mat.color_range, ColorRange::from(cam_cr));
    assert_eq!(mat.at_bgr(0, 0), Some([20, 40, 210]));

    // Pass directly into rustcv::imgproc::rectangle & cvt_color_into.
    rustcv::imgproc::rectangle(&mut mat, Rect::new(2, 2, 6, 4), Scalar::new(0, 255, 0), -1);
    assert_eq!(mat.at_bgr(3, 3), Some([0, 255, 0]));

    let mut gray = Mat::empty();
    rustcv::imgproc::cvt_color_into(
        &mat,
        &mut gray,
        rustcv::imgproc::ColorConversionCode::BgrToGray,
    )
    .unwrap();
    assert_eq!((gray.rows, gray.cols, gray.channels), (12, 16, 1));

    // 4. Error case: decode_into_mat_with_limits returns Err(RustCvError::Camera(_)) when exceeded.
    let err = frame
        .decode_into_mat_with_limits(
            &mut mat,
            FrameDecodeLimits::default().with_max_dimensions(8, 8),
        )
        .unwrap_err();
    assert!(matches!(err, RustCvError::Camera(_)));
}

#[test]
fn camera_ext_read_decoded_mat_reuses_buffer_and_preserves_state_on_errors() {
    let backend = MockFacadeBackend::new(
        16,
        12,
        PixelFormat::Yuyv,
        vec![
            MockStep::Frame {
                data: sample_yuyv_bytes(16, 12),
                width: 16,
                height: 12,
                stride: 16 * 2,
                pixel_format: PixelFormat::Yuyv,
                color_space: CameraColorSpace::Bt709,
                color_range: CameraColorRange::Limited,
            },
            MockStep::Frame {
                data: sample_bgra32_bytes(16, 12, 11, 22, 33),
                width: 16,
                height: 12,
                stride: 16 * 4,
                pixel_format: PixelFormat::Bgra32,
                color_space: CameraColorSpace::Bt709,
                color_range: CameraColorRange::Limited,
            },
            MockStep::Frame {
                data: minimal_8x8_jpeg(),
                width: 8,
                height: 8,
                stride: 0,
                pixel_format: PixelFormat::Mjpeg,
                color_space: CameraColorSpace::Srgb,
                color_range: CameraColorRange::Full,
            },
            MockStep::Error(CameraError::Timeout),
            MockStep::Frame {
                data: vec![0xFF, 0xD8, 0x00, 0x11],
                width: 8,
                height: 8,
                stride: 0,
                pixel_format: PixelFormat::Mjpeg,
                color_space: CameraColorSpace::Srgb,
                color_range: CameraColorRange::Full,
            },
            MockStep::Frame {
                data: sample_bgra32_bytes(16, 12, 55, 66, 77),
                width: 16,
                height: 12,
                stride: 16 * 4,
                pixel_format: PixelFormat::Bgra32,
                color_space: CameraColorSpace::Bt709,
                color_range: CameraColorRange::Limited,
            },
        ],
    );

    let mut cam = Camera::from_backend(
        backend,
        "mock-facade",
        CameraConfig::new().resolution(16, 12),
    )
    .unwrap();
    let mut mat = Mat::empty();

    // Frame 0 (YUYV BT.709 Limited -> decoded BGR24 sRGB Full).
    assert!(cam.read_decoded_mat(&mut mat).unwrap());
    assert_eq!((mat.rows, mat.cols, mat.channels), (12, 16, 3));
    assert_eq!(mat.color_space, ColorSpace::Srgb);
    assert_eq!(mat.color_range, ColorRange::Full);
    let steady_ptr = mat.data.as_ptr();
    let steady_cap = mat.data.capacity();
    assert!(steady_cap >= 16 * 12 * 3);

    // Frame 1 (BGRA32 BT.709 Limited -> reuses buffer with 0 reallocations and preserves colorimetry).
    assert!(cam.read_decoded_mat(&mut mat).unwrap());
    assert_eq!(mat.data.as_ptr(), steady_ptr);
    assert_eq!(mat.data.capacity(), steady_cap);
    assert_eq!((mat.rows, mat.cols, mat.channels), (12, 16, 3));
    assert_eq!(mat.color_space, ColorSpace::Bt709);
    assert_eq!(mat.color_range, ColorRange::Limited);
    assert_eq!(mat.at_bgr(0, 0), Some([11, 22, 33]));

    // Frame 2 (MJPEG 8x8 -> shrinks within existing capacity, 0 reallocations).
    assert!(cam.read_decoded_mat(&mut mat).unwrap());
    assert_eq!(mat.data.as_ptr(), steady_ptr);
    assert_eq!(mat.data.capacity(), steady_cap);
    assert_eq!((mat.rows, mat.cols, mat.channels), (8, 8, 3));
    assert_eq!(mat.data, vec![128u8; 8 * 8 * 3]);
    let saved_valid_data = mat.data.clone();

    // Error 1: CameraError::Timeout preserves mat capacity & previous valid frame.
    let timeout_err = cam.read_decoded_mat(&mut mat).unwrap_err();
    assert!(matches!(
        timeout_err,
        RustCvError::Camera(CameraError::Timeout)
    ));
    assert_eq!(mat.data.as_ptr(), steady_ptr);
    assert_eq!(mat.data.capacity(), steady_cap);
    assert_eq!((mat.rows, mat.cols, mat.channels), (8, 8, 3));
    assert_eq!(mat.data, saved_valid_data);

    // Error 2: Corrupt MJPEG frame returns Err(RustCvError::Camera(_)) & preserves previous frame.
    let decode_err = cam.read_decoded_mat(&mut mat).unwrap_err();
    assert!(matches!(
        decode_err,
        RustCvError::Camera(CameraError::DecodeError(_))
    ));
    assert_eq!(mat.data.as_ptr(), steady_ptr);
    assert_eq!(mat.data.capacity(), steady_cap);
    assert_eq!((mat.rows, mat.cols, mat.channels), (8, 8, 3));
    assert_eq!(mat.data, saved_valid_data);

    // Frame 5 (BGRA32 16x12): still reuses the original steady_ptr!
    assert!(cam.read_decoded_mat(&mut mat).unwrap());
    assert_eq!(mat.data.as_ptr(), steady_ptr);
    assert_eq!(mat.data.capacity(), steady_cap);
    assert_eq!((mat.rows, mat.cols, mat.channels), (12, 16, 3));
    assert_eq!(mat.at_bgr(0, 0), Some([55, 66, 77]));

    // Pass directly to rustcv::imgproc::cvt_color_into & resize_into.
    let mut rgb = Mat::empty();
    rustcv::imgproc::cvt_color_into(
        &mat,
        &mut rgb,
        rustcv::imgproc::ColorConversionCode::BgrToRgb,
    )
    .unwrap();
    assert_eq!(rgb.at_bgr(0, 0), Some([77, 66, 55]));

    let mut resized = Mat::empty();
    rustcv::imgproc::resize_into(
        &mat,
        &mut resized,
        8,
        6,
        rustcv::imgproc::Interpolation::Bilinear,
    )
    .unwrap();
    assert_eq!((resized.rows, resized.cols, resized.channels), (6, 8, 3));

    // End of stream -> Ok(false).
    assert!(!cam.read_decoded_mat(&mut mat).unwrap());
}

#[test]
fn frame_decode_ext_on_borrowed_and_owned_frames_and_issue_08_reproducer() {
    let backend = MockFacadeBackend::new(
        16,
        12,
        PixelFormat::Bgra32,
        vec![
            MockStep::Frame {
                data: sample_bgra32_bytes(16, 12, 9, 80, 170),
                width: 16,
                height: 12,
                stride: 16 * 4,
                pixel_format: PixelFormat::Bgra32,
                color_space: CameraColorSpace::Bt709,
                color_range: CameraColorRange::Limited,
            },
            MockStep::Frame {
                data: sample_yuyv_bytes(16, 12),
                width: 16,
                height: 12,
                stride: 16 * 2,
                pixel_format: PixelFormat::Yuyv,
                color_space: CameraColorSpace::Bt601,
                color_range: CameraColorRange::Limited,
            },
        ],
    );

    let mut cam = Camera::from_backend(
        backend,
        "mock-frame",
        CameraConfig::new().resolution(16, 12),
    )
    .unwrap();
    let mut mat = Mat::empty();
    let mut blurred = Mat::empty();
    let mut scratch = ScratchBuf::new();

    // Borrowed Frame<'_>
    let owned: OwnedFrame = {
        let frame = cam.next_frame().unwrap();
        assert_eq!(frame.rustcv_color_space(), ColorSpace::Bt709);
        assert_eq!(frame.rustcv_color_range(), ColorRange::Limited);

        // Minimal Reproducer from issue_08.md: decode_bgr() -> Mat::try_from(...)
        let cam_decoded = frame.decode_bgr().unwrap();
        let mat_from_cam = Mat::try_from(cam_decoded).unwrap();
        assert_eq!(
            (mat_from_cam.rows, mat_from_cam.cols, mat_from_cam.channels),
            (12, 16, 3)
        );
        assert_eq!(mat_from_cam.color_space, ColorSpace::Bt709);
        assert_eq!(mat_from_cam.color_range, ColorRange::Limited);

        #[cfg(feature = "imgcodecs")]
        {
            let encoded =
                rustcv::imgcodecs::imencode(rustcv::imgcodecs::ImageFormat::Png, &mat_from_cam)
                    .unwrap();
            assert!(!encoded.is_empty());
        }

        // Frame::decode_into_mat steady-state pointer reuse
        frame.decode_into_mat(&mut mat).unwrap();
        let ptr = mat.data.as_ptr();
        let cap = mat.data.capacity();
        let snapshot = mat.data.clone();
        assert_eq!(mat.at_bgr(0, 0), Some([9, 80, 170]));

        frame.decode_into_mat(&mut mat).unwrap();
        assert_eq!(mat.data.as_ptr(), ptr);
        assert_eq!(mat.data.capacity(), cap);

        // decode_into_mat_with_limits failure preserves mat buffer and previous valid frame
        let limit_err = frame
            .decode_into_mat_with_limits(
                &mut mat,
                FrameDecodeLimits::default().with_max_dimensions(4, 4),
            )
            .unwrap_err();
        assert!(matches!(limit_err, RustCvError::Camera(_)));
        assert_eq!(mat.data.as_ptr(), ptr);
        assert_eq!(mat.data.capacity(), cap);
        assert_eq!((mat.rows, mat.cols, mat.channels), (12, 16, 3));
        assert_eq!(mat.data, snapshot);

        // Frame::decode_bgr_mat -> imgproc::gaussian_blur_into
        let bgr_mat = frame.decode_bgr_mat().unwrap();
        rustcv::imgproc::gaussian_blur_into(
            &bgr_mat,
            &mut blurred,
            rustcv::imgproc::BlurKernel::Size3,
            &mut scratch,
        )
        .unwrap();
        assert_eq!((blurred.rows, blurred.cols, blurred.channels), (12, 16, 3));
        assert_eq!(blurred.data, mat_from_cam.data);

        frame.to_owned()
    };

    // OwnedFrame outlives the camera borrow
    assert_eq!(owned.rustcv_color_space(), ColorSpace::Bt709);
    assert_eq!(owned.rustcv_color_range(), ColorRange::Limited);

    let ptr_before_owned = mat.data.as_ptr();
    owned.decode_into_mat(&mut mat).unwrap();
    assert_eq!(mat.data.as_ptr(), ptr_before_owned);
    assert_eq!(mat.at_bgr(0, 0), Some([9, 80, 170]));

    let owned_limit_err = owned
        .decode_into_mat_with_limits(
            &mut mat,
            FrameDecodeLimits::default().with_max_output_bytes(10),
        )
        .unwrap_err();
    assert!(matches!(owned_limit_err, RustCvError::Camera(_)));
    assert_eq!(mat.data.as_ptr(), ptr_before_owned);
    assert_eq!(mat.at_bgr(0, 0), Some([9, 80, 170]));

    let owned_bgr = owned.decode_bgr_mat().unwrap();
    rustcv::imgproc::gaussian_blur_into(
        &owned_bgr,
        &mut blurred,
        rustcv::imgproc::BlurKernel::Size5,
        &mut scratch,
    )
    .unwrap();
    assert_eq!((blurred.rows, blurred.cols, blurred.channels), (12, 16, 3));

    // Verify second frame (YUYV BT.601 Limited) reports raw colorimetry via FrameDecodeExt
    let frame2 = cam.next_frame().unwrap();
    assert_eq!(frame2.rustcv_color_space(), ColorSpace::Bt601);
    assert_eq!(frame2.rustcv_color_range(), ColorRange::Limited);
    let owned2 = frame2.to_owned();
    assert_eq!(owned2.rustcv_color_space(), ColorSpace::Bt601);
    assert_eq!(owned2.rustcv_color_range(), ColorRange::Limited);
}

#[test]
fn prelude_exports_camera_and_frame_decode_ext_traits() {
    fn assert_camera_ext<T: rustcv::prelude::CameraExt>() {}
    fn assert_frame_decode_ext<T: rustcv::prelude::FrameDecodeExt>() {}

    assert_camera_ext::<Camera>();
    assert_frame_decode_ext::<Frame<'_>>();
    assert_frame_decode_ext::<OwnedFrame>();
}
