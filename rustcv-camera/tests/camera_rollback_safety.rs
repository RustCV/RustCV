//! Black-box acceptance and regression tests for `Camera::set_resolution()` atomic rollback
//! safety (Issue #36).

use std::io;

use rustcv_camera::hal::monotonic_now_us;
use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraError, ClockDomain, ColorRange, ColorSpace,
    PixelFormat, RawFrame, ResolvedConfig, Result,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpenCall {
    requested_width: Option<u32>,
    requested_height: Option<u32>,
    is_max_fps: bool,
    target_fps: Option<u32>,
    requested_pixel_format: Option<PixelFormat>,
    applied_width: u32,
    applied_height: u32,
    applied_fps: u32,
    applied_pixel_format: PixelFormat,
}

/// Stateful mock backend simulating drivers whose "default" when `CameraConfig` fields are `None`
/// is whatever configuration was most recently applied to the device.
struct StatefulMockBackend {
    width: u32,
    height: u32,
    fps: u32,
    max_fps_value: u32,
    pixel_format: PixelFormat,
    started: bool,
    sequence: u64,
    buf: Vec<u8>,
    fail_open_dims: Option<(u32, u32)>,
    fail_start_dims: Option<(u32, u32)>,
    fail_open_on_call: Option<usize>,
    fail_start_on_call: Option<usize>,
    open_count: usize,
    start_count: usize,
    open_history: Vec<OpenCall>,
    initial_resolved: Option<ResolvedConfig>,
}

impl StatefulMockBackend {
    fn new(width: u32, height: u32, fps: u32, pixel_format: PixelFormat) -> Self {
        Self {
            width,
            height,
            fps,
            max_fps_value: 60,
            pixel_format,
            started: false,
            sequence: 0,
            buf: vec![0x80; (width as usize) * (height as usize) * 2],
            fail_open_dims: None,
            fail_start_dims: None,
            fail_open_on_call: None,
            fail_start_on_call: None,
            open_count: 0,
            start_count: 0,
            open_history: Vec::new(),
            initial_resolved: None,
        }
    }
}

impl CameraBackend for StatefulMockBackend {
    fn open(&mut self, _device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        self.open_count += 1;
        if self.fail_open_on_call == Some(self.open_count) {
            return Err(CameraError::DeviceBusy);
        }

        let initial = if self.open_count == 1 {
            self.initial_resolved.take()
        } else {
            None
        };
        let w = initial.as_ref().map_or_else(
            || config.requested_width().unwrap_or(self.width),
            |resolved| resolved.width,
        );
        let h = initial.as_ref().map_or_else(
            || config.requested_height().unwrap_or(self.height),
            |resolved| resolved.height,
        );
        if self.fail_open_dims == Some((w, h)) {
            return Err(CameraError::ResolutionNotSupported(w, h));
        }

        let fps = if let Some(resolved) = &initial {
            resolved.fps
        } else if config.is_max_fps() {
            self.max_fps_value
        } else if let Some(explicit) = config.target_fps() {
            explicit
        } else {
            self.fps
        };
        let pixel_format = initial.as_ref().map_or_else(
            || config.requested_pixel_format().unwrap_or(self.pixel_format),
            |resolved| resolved.pixel_format,
        );

        self.open_history.push(OpenCall {
            requested_width: config.requested_width(),
            requested_height: config.requested_height(),
            is_max_fps: config.is_max_fps(),
            target_fps: config.target_fps(),
            requested_pixel_format: config.requested_pixel_format(),
            applied_width: w,
            applied_height: h,
            applied_fps: fps,
            applied_pixel_format: pixel_format,
        });

        self.width = w;
        self.height = h;
        self.fps = fps;
        self.pixel_format = pixel_format;
        self.buf.resize((w as usize) * (h as usize) * 2, 0x80);

        Ok(ResolvedConfig {
            width: w,
            height: h,
            fps,
            pixel_format,
            buffer_count: config.requested_buffer_count(),
        })
    }

    fn start(&mut self) -> Result<()> {
        self.start_count += 1;
        if self.fail_start_on_call == Some(self.start_count) {
            return Err(CameraError::Io(io::Error::other(
                "simulated rollback start failure",
            )));
        }
        if self.fail_start_dims == Some((self.width, self.height)) {
            return Err(CameraError::Io(io::Error::other(format!(
                "simulated start failure at {}x{}",
                self.width, self.height
            ))));
        }
        self.started = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.started = false;
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        if !self.started {
            return Err(CameraError::StreamNotStarted);
        }
        self.sequence += 1;
        Ok(RawFrame {
            index: 0,
            data: &self.buf,
            width: self.width,
            height: self.height,
            stride: (self.width as usize) * 2,
            pixel_format: self.pixel_format,
            sequence: self.sequence,
            sensor_timestamp_us: self.sequence * 33_333,
            host_arrival_timestamp_us: monotonic_now_us(),
            clock_domain: ClockDomain::Monotonic,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            metadata: None,
        })
    }
}

#[test]
fn set_resolution_preserves_stopped_state_on_success_and_rollback() {
    for fail_open in [false, true] {
        let mut backend = StatefulMockBackend::new(64, 48, 30, PixelFormat::Yuyv);
        if fail_open {
            backend.fail_open_dims = Some((32, 24));
        }
        // A stopped camera must never try to start, on either the new mode or rollback.
        backend.fail_start_on_call = Some(2);
        let mut cam = Camera::from_backend(backend, "mock", CameraConfig::new()).unwrap();
        cam.stop().unwrap();

        let result = cam.set_resolution(32, 24);
        if fail_open {
            assert!(matches!(
                result,
                Err(CameraError::ResolutionNotSupported(32, 24))
            ));
            assert_eq!((cam.width(), cam.height()), (64, 48));
        } else {
            result.unwrap();
            assert_eq!((cam.width(), cam.height()), (32, 24));
            // Repeated reconfiguration must also preserve the stopped state.
            cam.set_resolution(16, 12).unwrap();
            assert_eq!((cam.width(), cam.height()), (16, 12));
        }
        assert!(!cam.is_streaming());
        assert!(!cam.backend().started);
        assert_eq!(cam.backend().start_count, 1);
        assert!(matches!(
            cam.next_frame(),
            Err(CameraError::StreamNotStarted)
        ));
    }
}

#[test]
fn stopped_resolution_change_reports_rollback_open_failure_without_starting() {
    let mut backend = StatefulMockBackend::new(64, 48, 30, PixelFormat::Yuyv);
    backend.fail_open_dims = Some((32, 24));
    backend.fail_open_on_call = Some(3);
    let mut cam = Camera::from_backend(backend, "mock", CameraConfig::new()).unwrap();
    cam.stop().unwrap();

    assert!(matches!(
        cam.set_resolution(32, 24),
        Err(CameraError::Disconnected(_))
    ));
    assert!(!cam.is_streaming());
    assert!(!cam.backend().started);
    assert_eq!(cam.backend().start_count, 1);
}

#[test]
fn rollback_restores_negotiated_mode_without_replacing_caller_preferences() {
    for stopped in [false, true] {
        let mut backend = StatefulMockBackend::new(64, 48, 30, PixelFormat::Yuyv);
        backend.initial_resolved = Some(ResolvedConfig {
            width: 64,
            height: 48,
            fps: 30,
            pixel_format: PixelFormat::Yuyv,
            buffer_count: 5,
        });
        backend.fail_open_dims = Some((32, 24));
        let requested = CameraConfig::new()
            .resolution(128, 96)
            .fps(60)
            .pixel_format(PixelFormat::Mjpeg);
        let mut cam = Camera::from_backend(backend, "mock", requested).unwrap();
        let previous = cam.config().clone();
        if stopped {
            cam.stop().unwrap();
        }

        assert!(matches!(
            cam.set_resolution(32, 24),
            Err(CameraError::ResolutionNotSupported(32, 24))
        ));
        assert_eq!(cam.config(), &previous);
        assert_eq!(cam.is_streaming(), !stopped);
        let rollback = cam.backend().open_history.last().unwrap();
        assert_eq!(rollback.requested_width, Some(64));
        assert_eq!(rollback.requested_height, Some(48));
        assert_eq!(rollback.target_fps, Some(30));
        assert_eq!(rollback.requested_pixel_format, Some(PixelFormat::Yuyv));

        cam.set_resolution(16, 12).unwrap();
        let next = cam.backend().open_history.last().unwrap();
        assert_eq!(next.target_fps, Some(60));
        assert_eq!(next.requested_pixel_format, Some(PixelFormat::Mjpeg));
        assert_eq!(cam.is_streaming(), !stopped);
    }
}

#[test]
fn rollback_does_not_request_zero_when_negotiated_fps_is_unknown() {
    for requested in [CameraConfig::new(), CameraConfig::new().fps(60)] {
        let mut backend = StatefulMockBackend::new(64, 48, 0, PixelFormat::Yuyv);
        backend.initial_resolved = Some(ResolvedConfig {
            width: 64,
            height: 48,
            fps: 0,
            pixel_format: PixelFormat::Yuyv,
            buffer_count: 5,
        });
        backend.fail_open_dims = Some((32, 24));
        let mut cam = Camera::from_backend(backend, "mock", requested).unwrap();
        assert!(cam.set_resolution(32, 24).is_err());
        assert_eq!(cam.backend().open_history.last().unwrap().target_fps, None);
        assert!(cam.is_streaming());
    }
}

#[test]
fn set_resolution_rolls_back_to_prior_resolved_config_when_initial_config_was_implicit_on_start_failure(
) {
    let mut backend = StatefulMockBackend::new(1280, 720, 30, PixelFormat::Yuyv);
    backend.fail_start_dims = Some((640, 480));

    let mut cam = Camera::from_backend(backend, "mock0", CameraConfig::new())
        .expect("initial implicit open must succeed");

    assert!(cam.is_streaming());
    assert_eq!((cam.width(), cam.height()), (1280, 720));
    assert_eq!(cam.config().fps, 30);
    assert_eq!(cam.pixel_format(), PixelFormat::Yuyv);

    let err = cam
        .set_resolution(640, 480)
        .expect_err("start() failure at 640x480 must return Err");
    assert!(
        matches!(err, CameraError::Io(_)),
        "expected original Io start failure error after successful rollback, got: {err:?}"
    );

    assert!(
        cam.is_streaming(),
        "camera must remain streaming after successful rollback"
    );
    assert_eq!(
        (cam.width(), cam.height()),
        (1280, 720),
        "camera must roll back to prior 1280x720 instead of getting stuck at 640x480"
    );
    assert_eq!(cam.config().fps, 30);
    assert_eq!(cam.pixel_format(), PixelFormat::Yuyv);
    assert_eq!(cam.config().pixel_format, PixelFormat::Yuyv);

    let frame = cam
        .next_frame()
        .expect("next_frame() must succeed on rolled-back stream");
    assert_eq!((frame.width(), frame.height()), (1280, 720));
    assert_eq!(frame.pixel_format(), PixelFormat::Yuyv);
}

#[test]
fn set_resolution_rollback_preserves_max_fps_and_surfaces_double_failure() {
    // 1. Verify max_fps() is preserved during rollback and subsequent set_resolution() calls.
    let mut backend = StatefulMockBackend::new(1920, 1080, 30, PixelFormat::Yuyv);
    backend.max_fps_value = 60;
    backend.fail_start_dims = Some((3840, 2160));

    let mut cam = Camera::from_backend(backend, "mock0", CameraConfig::new().max_fps())
        .expect("initial max_fps open must succeed");
    assert_eq!((cam.width(), cam.height()), (1920, 1080));
    assert_eq!(cam.config().fps, 60);

    let err = cam
        .set_resolution(3840, 2160)
        .expect_err("start() failure at 3840x2160 must fail set_resolution");
    assert!(
        matches!(err, CameraError::Io(_)),
        "expected original Io error when rollback succeeds, got: {err:?}"
    );
    assert!(cam.is_streaming());
    assert_eq!((cam.width(), cam.height()), (1920, 1080));
    assert_eq!(cam.config().fps, 60);

    let rollback_open = cam
        .backend()
        .open_history
        .last()
        .expect("rollback must have called backend.open()");
    assert!(
        rollback_open.is_max_fps,
        "rollback open must preserve CameraConfig::max_fps()"
    );
    assert_eq!(rollback_open.requested_width, Some(1920));
    assert_eq!(rollback_open.requested_height, Some(1080));
    assert_eq!(rollback_open.applied_fps, 60);

    let frame = cam
        .next_frame()
        .expect("stream must remain usable after max_fps rollback");
    assert_eq!((frame.width(), frame.height()), (1920, 1080));

    // Subsequent successful set_resolution() should still retain the caller's max_fps() preference.
    cam.set_resolution(1280, 720)
        .expect("subsequent set_resolution to supported mode must succeed");
    assert_eq!((cam.width(), cam.height()), (1280, 720));
    assert_eq!(cam.config().fps, 60);
    assert!(cam.backend().open_history.last().unwrap().is_max_fps);

    // 2. Rollback open() failure -> CameraError::Disconnected & !cam.is_streaming().
    let mut rb_open_fail_backend = StatefulMockBackend::new(1280, 720, 30, PixelFormat::Yuyv);
    rb_open_fail_backend.fail_open_dims = Some((640, 480));
    rb_open_fail_backend.fail_open_on_call = Some(3); // 1: initial open, 2: 640x480 open, 3: rollback open

    let mut cam_open_fail =
        Camera::from_backend(rb_open_fail_backend, "mock1", CameraConfig::new())
            .expect("initial open must succeed");
    let err = cam_open_fail
        .set_resolution(640, 480)
        .expect_err("rollback open failure must return Err");
    assert!(
        matches!(err, CameraError::Disconnected(_)),
        "expected CameraError::Disconnected on rollback open failure, got: {err:?}"
    );
    assert!(
        !cam_open_fail.is_streaming(),
        "is_streaming() must be false after rollback open failure"
    );

    // 3. Rollback start() failure -> CameraError::Disconnected & !cam.is_streaming().
    let mut rb_start_fail_backend = StatefulMockBackend::new(1280, 720, 30, PixelFormat::Yuyv);
    rb_start_fail_backend.fail_start_dims = Some((640, 480));
    rb_start_fail_backend.fail_start_on_call = Some(3); // 1: initial start, 2: 640x480 start, 3: rollback start

    let mut cam_start_fail =
        Camera::from_backend(rb_start_fail_backend, "mock2", CameraConfig::new())
            .expect("initial open must succeed");
    let err = cam_start_fail
        .set_resolution(640, 480)
        .expect_err("rollback start failure must return Err");
    assert!(
        matches!(err, CameraError::Disconnected(_)),
        "expected CameraError::Disconnected on rollback start failure, got: {err:?}"
    );
    assert!(
        !cam_start_fail.is_streaming(),
        "is_streaming() must be false after rollback start failure"
    );
}
