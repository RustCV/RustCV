//! Black-box acceptance and regression tests for `Camera<B>` `Drop`/`stop()` lifecycle
//! symmetry and dynamic mid-stream frame metadata synchronization (Issue #37).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rustcv_camera::hal::monotonic_now_us;
use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraError, ClockDomain, ColorRange, ColorSpace, Mat,
    PixelFormat, RawFrame, ResolvedConfig, Result,
};

enum DequeueStep {
    Frame {
        width: u32,
        height: u32,
        stride: usize,
        pixel_format: PixelFormat,
        payload: Vec<u8>,
        sequence: Option<u64>,
        host_arrival_timestamp_us: Option<u64>,
    },
    Error(CameraError),
}

struct LifecycleMockBackend {
    initial_width: u32,
    initial_height: u32,
    initial_fps: u32,
    initial_pixel_format: PixelFormat,
    started: bool,
    sequence: u64,
    start_count: Arc<AtomicUsize>,
    stop_count: Arc<AtomicUsize>,
    steps: VecDeque<DequeueStep>,
    current_buf: Vec<u8>,
}

impl LifecycleMockBackend {
    fn new(
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        start_count: Arc<AtomicUsize>,
        stop_count: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            initial_width: width,
            initial_height: height,
            initial_fps: 30,
            initial_pixel_format: pixel_format,
            started: false,
            sequence: 0,
            start_count,
            stop_count,
            steps: VecDeque::new(),
            current_buf: vec![0x7F; (width as usize) * (height as usize) * 3],
        }
    }

    fn push_frame(&mut self, width: u32, height: u32, pixel_format: PixelFormat, payload: Vec<u8>) {
        self.push_frame_with_meta(width, height, pixel_format, payload, None, None);
    }

    fn push_frame_with_meta(
        &mut self,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        payload: Vec<u8>,
        sequence: Option<u64>,
        host_arrival_timestamp_us: Option<u64>,
    ) {
        let stride = match pixel_format {
            PixelFormat::Bgr24 | PixelFormat::Rgb24 => (width as usize) * 3,
            PixelFormat::Yuyv => (width as usize) * 2,
            PixelFormat::Bgra32 => (width as usize) * 4,
            PixelFormat::Mjpeg => 0,
            _ => 0,
        };
        self.steps.push_back(DequeueStep::Frame {
            width,
            height,
            stride,
            pixel_format,
            payload,
            sequence,
            host_arrival_timestamp_us,
        });
    }

    fn push_error(&mut self, err: CameraError) {
        self.steps.push_back(DequeueStep::Error(err));
    }
}

impl CameraBackend for LifecycleMockBackend {
    fn open(&mut self, _device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        let width = config.requested_width().unwrap_or(self.initial_width);
        let height = config.requested_height().unwrap_or(self.initial_height);
        let fps = config.target_fps().unwrap_or(self.initial_fps);
        let pixel_format = config
            .requested_pixel_format()
            .unwrap_or(self.initial_pixel_format);
        Ok(ResolvedConfig {
            width,
            height,
            fps,
            pixel_format,
            buffer_count: config.requested_buffer_count(),
        })
    }

    fn start(&mut self) -> Result<()> {
        self.start_count.fetch_add(1, Ordering::SeqCst);
        self.started = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.stop_count.fetch_add(1, Ordering::SeqCst);
        self.started = false;
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        if !self.started {
            return Err(CameraError::StreamNotStarted);
        }
        self.sequence += 1;
        if let Some(step) = self.steps.pop_front() {
            match step {
                DequeueStep::Frame {
                    width,
                    height,
                    stride,
                    pixel_format,
                    payload,
                    sequence,
                    host_arrival_timestamp_us,
                } => {
                    let seq = sequence.unwrap_or(self.sequence);
                    let arrival_us = host_arrival_timestamp_us.unwrap_or_else(monotonic_now_us);
                    self.current_buf = payload;
                    return Ok(RawFrame {
                        index: 0,
                        data: &self.current_buf,
                        width,
                        height,
                        stride,
                        pixel_format,
                        sequence: seq,
                        sensor_timestamp_us: seq.saturating_mul(33_333),
                        host_arrival_timestamp_us: arrival_us,
                        clock_domain: ClockDomain::Monotonic,
                        color_space: ColorSpace::Srgb,
                        color_range: ColorRange::Full,
                        metadata: None,
                    });
                }
                DequeueStep::Error(err) => return Err(err),
            }
        }

        let bpp = match self.initial_pixel_format {
            PixelFormat::Bgr24 | PixelFormat::Rgb24 => 3,
            PixelFormat::Yuyv => 2,
            _ => 3,
        };
        let len = (self.initial_width as usize) * (self.initial_height as usize) * bpp;
        self.current_buf.resize(len, 0x7F);
        Ok(RawFrame {
            index: 0,
            data: &self.current_buf,
            width: self.initial_width,
            height: self.initial_height,
            stride: (self.initial_width as usize) * bpp,
            pixel_format: self.initial_pixel_format,
            sequence: self.sequence,
            sensor_timestamp_us: self.sequence * 33_333,
            host_arrival_timestamp_us: monotonic_now_us(),
            clock_domain: ClockDomain::Monotonic,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            metadata: None,
        })
    }
}

#[test]
fn camera_drop_invokes_backend_stop_when_streaming_and_skips_when_already_stopped() {
    // 1. Concrete Camera<LifecycleMockBackend>: drop invokes backend.stop() once.
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let cam = Camera::from_backend(
        LifecycleMockBackend::new(
            4,
            4,
            PixelFormat::Bgr24,
            Arc::clone(&starts),
            Arc::clone(&stops),
        ),
        "mock0",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open concrete mock");
    assert_eq!(starts.load(Ordering::SeqCst), 1);
    assert_eq!(stops.load(Ordering::SeqCst), 0);
    assert!(cam.is_streaming());
    drop(cam);
    assert_eq!(
        stops.load(Ordering::SeqCst),
        1,
        "dropping an active Camera<Mock> must invoke backend.stop() once"
    );

    // 2. Dynamic Camera<Box<dyn CameraBackend>>: drop invokes backend.stop() once.
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let boxed: Box<dyn CameraBackend> = Box::new(LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    ));
    let cam = Camera::from_backend(boxed, "mock-dyn", CameraConfig::new().resolution(4, 4))
        .expect("open boxed mock");
    assert_eq!(starts.load(Ordering::SeqCst), 1);
    assert_eq!(stops.load(Ordering::SeqCst), 0);
    drop(cam);
    assert_eq!(
        stops.load(Ordering::SeqCst),
        1,
        "dropping an active Camera<Box<dyn CameraBackend>> must invoke backend.stop() once"
    );

    // 3. Explicit stop(): calls backend.stop() once, sets is_streaming() == false,
    //    and subsequent stop() + drop() do NOT call backend.stop() again.
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let mut cam = Camera::from_backend(
        LifecycleMockBackend::new(
            4,
            4,
            PixelFormat::Bgr24,
            Arc::clone(&starts),
            Arc::clone(&stops),
        ),
        "mock-explicit-stop",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open mock");
    cam.stop().expect("first explicit stop() must succeed");
    assert!(!cam.is_streaming());
    assert_eq!(stops.load(Ordering::SeqCst), 1);

    cam.stop()
        .expect("second stop() must be an idempotent no-op");
    assert!(!cam.is_streaming());
    assert_eq!(stops.load(Ordering::SeqCst), 1);

    drop(cam);
    assert_eq!(
        stops.load(Ordering::SeqCst),
        1,
        "drop() after explicit stop() must not invoke backend.stop() redundantly"
    );

    // 4. EndOfStream on read_decoded() sets is_streaming() == false so drop() skips stop().
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let mut backend = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    backend.push_error(CameraError::EndOfStream);
    let mut cam = Camera::from_backend(backend, "mock-eos", CameraConfig::new().resolution(4, 4))
        .expect("open eos mock");
    let mut mat = Mat::new();
    let got = cam
        .read_decoded(&mut mat)
        .expect("EndOfStream should return Ok(false)");
    assert!(!got);
    assert!(!cam.is_streaming());
    assert_eq!(stops.load(Ordering::SeqCst), 0);
    drop(cam);
    assert_eq!(
        stops.load(Ordering::SeqCst),
        0,
        "drop() after EndOfStream must not invoke backend.stop() redundantly"
    );
}

#[test]
fn next_frame_and_read_decoded_sync_mid_stream_format_and_resolution_changes() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let mut backend = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );

    // Frame 1 (via next_frame): 6x4 Rgb24
    backend.push_frame(6, 4, PixelFormat::Rgb24, vec![0xAA; 6 * 4 * 3]);
    // Frame 2 (via read_decoded): 8x6 Yuyv
    backend.push_frame(8, 6, PixelFormat::Yuyv, vec![0x80; 8 * 6 * 2]);
    // Frame 3 (via read_decoded): 10x8 corrupt Mjpeg
    backend.push_frame(10, 8, PixelFormat::Mjpeg, vec![0xFF, 0xD8, 0x00, 0xFF]);

    let mut cam = Camera::from_backend(
        backend,
        "mock-dynamic",
        CameraConfig::new()
            .resolution(4, 4)
            .pixel_format(PixelFormat::Bgr24),
    )
    .expect("open dynamic mock");

    assert_eq!((cam.width(), cam.height()), (4, 4));
    assert_eq!(cam.pixel_format(), PixelFormat::Bgr24);
    assert_eq!(cam.config().width, 4);
    assert_eq!(cam.config().height, 4);
    assert_eq!(cam.config().pixel_format, PixelFormat::Bgr24);

    // Step 1: next_frame() switches to 6x4 Rgb24
    {
        let frame = cam.next_frame().expect("6x4 Rgb24 next_frame()");
        assert_eq!((frame.width(), frame.height()), (6, 4));
        assert_eq!(frame.pixel_format(), PixelFormat::Rgb24);
    }
    assert_eq!((cam.width(), cam.height()), (6, 4));
    assert_eq!(cam.pixel_format(), PixelFormat::Rgb24);
    assert_eq!(cam.config().width, 6);
    assert_eq!(cam.config().height, 4);
    assert_eq!(cam.config().pixel_format, PixelFormat::Rgb24);

    // Step 2: read_decoded() switches to 8x6 Yuyv
    let mut mat = Mat::new();
    let ok = cam
        .read_decoded(&mut mat)
        .expect("8x6 Yuyv read_decoded() must succeed");
    assert!(ok);
    assert_eq!((mat.cols(), mat.rows()), (8, 6));
    assert_eq!((cam.width(), cam.height()), (8, 6));
    assert_eq!(cam.pixel_format(), PixelFormat::Yuyv);
    assert_eq!(cam.config().width, 8);
    assert_eq!(cam.config().height, 6);
    assert_eq!(cam.config().pixel_format, PixelFormat::Yuyv);

    // Step 3: read_decoded() receives corrupt 10x8 Mjpeg -> returns Err, yet still updates metadata
    let err = cam
        .read_decoded(&mut mat)
        .expect_err("corrupt Mjpeg payload must fail decoding");
    assert!(
        matches!(err, CameraError::DecodeError(_)),
        "expected DecodeError for corrupt Mjpeg, got: {err:?}"
    );
    assert_eq!((cam.width(), cam.height()), (10, 8));
    assert_eq!(cam.pixel_format(), PixelFormat::Mjpeg);
    assert_eq!(cam.config().width, 10);
    assert_eq!(cam.config().height, 8);
    assert_eq!(cam.config().pixel_format, PixelFormat::Mjpeg);
}

#[test]
fn backend_mut_restart_resyncs_streaming_flag_on_dequeue() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let mut cam = Camera::from_backend(
        LifecycleMockBackend::new(
            4,
            4,
            PixelFormat::Bgr24,
            Arc::clone(&starts),
            Arc::clone(&stops),
        ),
        "mock-restart",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open mock");

    assert_eq!(starts.load(Ordering::SeqCst), 1);
    assert_eq!(stops.load(Ordering::SeqCst), 0);
    assert!(cam.is_streaming());

    // Stop explicitly via Camera::stop().
    cam.stop().expect("stop() must succeed");
    assert!(!cam.is_streaming());
    assert_eq!(stops.load(Ordering::SeqCst), 1);

    // Restart directly through backend_mut().
    cam.backend_mut()
        .start()
        .expect("backend_mut().start() must succeed");
    assert_eq!(starts.load(Ordering::SeqCst), 2);
    assert!(
        !cam.is_streaming(),
        "before dequeue, Camera has not observed the direct backend_mut().start()"
    );

    // Successful dequeue via next_frame() resynchronizes streaming = true.
    let frame = cam
        .next_frame()
        .expect("next_frame() must succeed after backend_mut().start()");
    assert_eq!((frame.width(), frame.height()), (4, 4));
    assert!(
        cam.is_streaming(),
        "next_frame() must resync is_streaming() to true after backend_mut().start()"
    );

    // Dropping cam must now invoke backend.stop() cleanly for the restarted stream.
    drop(cam);
    assert_eq!(
        stops.load(Ordering::SeqCst),
        2,
        "drop() after resynced streaming must call backend.stop()"
    );
}

#[test]
fn dequeue_decode_error_increments_decode_errors_without_affecting_delivery_or_other_errors() {
    // 1. read_decoded(): DecodeError increments decode_errors while preserving frames_delivered,
    //    last_host_arrival_us, streaming state, and mat contents; non-decode errors do not.
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let mut backend = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    backend.push_frame_with_meta(
        4,
        4,
        PixelFormat::Bgr24,
        vec![0xAB; 4 * 4 * 3],
        Some(1),
        Some(12_345),
    );
    backend.push_error(CameraError::DecodeError("V4L2_BUF_FLAG_ERROR".into()));
    backend.push_error(CameraError::Timeout);
    backend.push_error(CameraError::Cancelled);
    backend.push_error(CameraError::EndOfStream);

    let mut cam = Camera::from_backend(
        backend,
        "mock-dequeue-read-decoded",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open mock");
    let mut mat = Mat::new();

    assert!(cam.read_decoded(&mut mat).expect("frame 1 must succeed"));
    assert_eq!(cam.stats().frames_delivered, 1);
    assert_eq!(cam.stats().last_host_arrival_us, 12_345);
    assert_eq!(cam.stats().decode_errors, 0);

    // Dequeue returns DecodeError -> decode_errors increments; delivery stats & mat stay intact.
    let err = cam
        .read_decoded(&mut mat)
        .expect_err("dequeue DecodeError must propagate");
    assert!(matches!(err, CameraError::DecodeError(_)));
    assert!(cam.is_streaming());
    assert_eq!(cam.stats().decode_errors, 1);
    assert_eq!(cam.stats().frames_delivered, 1);
    assert_eq!(cam.stats().frames_dropped, 0);
    assert_eq!(cam.stats().last_sequence, Some(1));
    assert_eq!(cam.stats().last_host_arrival_us, 12_345);
    assert_eq!((mat.cols(), mat.rows()), (4, 4));
    assert!(mat.data().iter().all(|&b| b == 0xAB));

    // Timeout and Cancelled must NOT increment decode_errors and keep streaming == true.
    assert!(matches!(
        cam.read_decoded(&mut mat),
        Err(CameraError::Timeout)
    ));
    assert!(cam.is_streaming());
    assert_eq!(cam.stats().decode_errors, 1);

    assert!(matches!(
        cam.read_decoded(&mut mat),
        Err(CameraError::Cancelled)
    ));
    assert!(cam.is_streaming());
    assert_eq!(cam.stats().decode_errors, 1);

    // EndOfStream must NOT increment decode_errors and marks streaming == false.
    assert!(!cam
        .read_decoded(&mut mat)
        .expect("EndOfStream returns Ok(false)"));
    assert!(!cam.is_streaming());
    assert_eq!(cam.stats().decode_errors, 1);
    assert_eq!(cam.stats().frames_delivered, 1);
    assert_eq!(cam.stats().last_host_arrival_us, 12_345);

    // 2. read_decoded(): Disconnected error sets streaming == false and does NOT increment decode_errors.
    let mut backend_disc = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    backend_disc.push_error(CameraError::Disconnected("unplugged".into()));
    let mut cam_disc = Camera::from_backend(
        backend_disc,
        "mock-dequeue-disc-read",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open disc mock");
    assert!(matches!(
        cam_disc.read_decoded(&mut mat),
        Err(CameraError::Disconnected(_))
    ));
    assert!(!cam_disc.is_streaming());
    assert_eq!(cam_disc.stats().decode_errors, 0);
    assert_eq!(cam_disc.stats().frames_delivered, 0);
    assert_eq!(cam_disc.stats().last_host_arrival_us, 0);

    // 3. next_frame(): DecodeError increments decode_errors while preserving frames_delivered,
    //    last_host_arrival_us, and streaming state; Timeout/Cancelled/EndOfStream/Disconnected do not.
    let mut backend_nf = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    backend_nf.push_frame_with_meta(
        4,
        4,
        PixelFormat::Bgr24,
        vec![0xCD; 4 * 4 * 3],
        Some(1),
        Some(50_000),
    );
    backend_nf.push_error(CameraError::DecodeError("invalid bytesused".into()));
    backend_nf.push_error(CameraError::Timeout);
    backend_nf.push_error(CameraError::Cancelled);
    backend_nf.push_error(CameraError::EndOfStream);

    let mut cam_nf = Camera::from_backend(
        backend_nf,
        "mock-dequeue-next-frame",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open next_frame mock");

    {
        let frame = cam_nf.next_frame().expect("frame 1 must succeed");
        assert_eq!(frame.sequence(), 1);
    }
    assert_eq!(cam_nf.stats().frames_delivered, 1);
    assert_eq!(cam_nf.stats().last_host_arrival_us, 50_000);
    assert_eq!(cam_nf.stats().decode_errors, 0);

    assert!(matches!(
        cam_nf.next_frame(),
        Err(CameraError::DecodeError(_))
    ));
    assert!(cam_nf.is_streaming());
    assert_eq!(cam_nf.stats().decode_errors, 1);
    assert_eq!(cam_nf.stats().frames_delivered, 1);
    assert_eq!(cam_nf.stats().last_host_arrival_us, 50_000);
    assert_eq!(cam_nf.stats().last_sequence, Some(1));

    assert!(matches!(cam_nf.next_frame(), Err(CameraError::Timeout)));
    assert!(cam_nf.is_streaming());
    assert_eq!(cam_nf.stats().decode_errors, 1);

    assert!(matches!(cam_nf.next_frame(), Err(CameraError::Cancelled)));
    assert!(cam_nf.is_streaming());
    assert_eq!(cam_nf.stats().decode_errors, 1);

    assert!(matches!(cam_nf.next_frame(), Err(CameraError::EndOfStream)));
    assert!(!cam_nf.is_streaming());
    assert_eq!(cam_nf.stats().decode_errors, 1);

    let mut backend_nf_disc = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    backend_nf_disc.push_error(CameraError::Disconnected("unplugged".into()));
    let mut cam_nf_disc = Camera::from_backend(
        backend_nf_disc,
        "mock-dequeue-disc-nf",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open next_frame disc mock");
    assert!(matches!(
        cam_nf_disc.next_frame(),
        Err(CameraError::Disconnected(_))
    ));
    assert!(!cam_nf_disc.is_streaming());
    assert_eq!(cam_nf_disc.stats().decode_errors, 0);
}

#[test]
fn read_decoded_failure_preserves_last_host_arrival_us_across_first_and_mid_stream_frames() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));

    let bad_payloads: &[(&str, PixelFormat, Vec<u8>)] = &[
        (
            "corrupt_mjpeg",
            PixelFormat::Mjpeg,
            vec![0xFF, 0xD8, 0x00, 0xFF],
        ),
        ("undersized_bgr24", PixelFormat::Bgr24, vec![0x11; 10]),
        ("undersized_yuyv", PixelFormat::Yuyv, vec![0x80; 8]),
    ];

    // 1. First frame fails decode -> last_host_arrival_us == 0, frames_delivered == 0, decode_errors == 1.
    for (label, fmt, bad_bytes) in bad_payloads {
        let mut backend = LifecycleMockBackend::new(
            4,
            4,
            PixelFormat::Bgr24,
            Arc::clone(&starts),
            Arc::clone(&stops),
        );
        backend.push_frame_with_meta(4, 4, *fmt, bad_bytes.clone(), Some(1), Some(99_999));
        let mut cam = Camera::from_backend(
            backend,
            &format!("mock-first-fail-{label}"),
            CameraConfig::new().resolution(4, 4),
        )
        .expect("open mock");
        let mut mat = Mat::new();

        let err = cam
            .read_decoded(&mut mat)
            .expect_err("corrupt/undersized first frame must fail decode");
        assert!(
            matches!(err, CameraError::DecodeError(_)),
            "{label}: expected DecodeError, got {err:?}"
        );
        let stats = cam.stats();
        assert_eq!(
            stats.last_host_arrival_us, 0,
            "{label}: arrival must stay 0"
        );
        assert_eq!(
            stats.frames_delivered, 0,
            "{label}: frames_delivered must stay 0"
        );
        assert_eq!(stats.decode_errors, 1, "{label}: decode_errors must be 1");
        assert_eq!(stats.frames_dropped, 0, "{label}: frames_dropped must be 0");
        assert_eq!(
            stats.last_sequence,
            Some(1),
            "{label}: last_sequence must advance"
        );
        assert!(cam.is_streaming());
    }

    // 2. Frame 1 succeeds (arrival=10_000, seq=1) -> Frame 2 fails (arrival=20_000, seq=2) ->
    //    Frame 3 succeeds (arrival=30_000, seq=3).
    for (label, fmt, bad_bytes) in bad_payloads {
        let mut backend = LifecycleMockBackend::new(
            4,
            4,
            PixelFormat::Bgr24,
            Arc::clone(&starts),
            Arc::clone(&stops),
        );
        backend.push_frame_with_meta(
            4,
            4,
            PixelFormat::Bgr24,
            vec![0x22; 4 * 4 * 3],
            Some(1),
            Some(10_000),
        );
        backend.push_frame_with_meta(4, 4, *fmt, bad_bytes.clone(), Some(2), Some(20_000));
        backend.push_frame_with_meta(
            4,
            4,
            PixelFormat::Bgr24,
            vec![0x33; 4 * 4 * 3],
            Some(3),
            Some(30_000),
        );

        let mut cam = Camera::from_backend(
            backend,
            &format!("mock-mid-fail-{label}"),
            CameraConfig::new().resolution(4, 4),
        )
        .expect("open mock");
        let mut mat = Mat::new();

        assert!(cam.read_decoded(&mut mat).expect("frame 1 must succeed"));
        let s1 = cam.stats();
        assert_eq!(s1.last_host_arrival_us, 10_000, "{label}");
        assert_eq!(s1.frames_delivered, 1, "{label}");
        assert_eq!(s1.decode_errors, 0, "{label}");
        assert_eq!(s1.frames_dropped, 0, "{label}");

        let err = cam
            .read_decoded(&mut mat)
            .expect_err("frame 2 must fail decode");
        assert!(matches!(err, CameraError::DecodeError(_)), "{label}");
        let s2 = cam.stats();
        assert_eq!(
            s2.last_host_arrival_us, 10_000,
            "{label}: failed frame 2 must NOT overwrite last_host_arrival_us with 20_000"
        );
        assert_eq!(s2.frames_delivered, 1, "{label}");
        assert_eq!(s2.decode_errors, 1, "{label}");
        assert_eq!(s2.frames_dropped, 0, "{label}");
        assert_eq!(s2.last_sequence, Some(2), "{label}");

        assert!(cam.read_decoded(&mut mat).expect("frame 3 must succeed"));
        let s3 = cam.stats();
        assert_eq!(s3.last_host_arrival_us, 30_000, "{label}");
        assert_eq!(s3.frames_delivered, 2, "{label}");
        assert_eq!(s3.decode_errors, 1, "{label}");
        assert_eq!(s3.frames_dropped, 0, "{label}");
        assert_eq!(s3.last_sequence, Some(3), "{label}");
    }

    // 3. Sequence gap after a pixel decode failure only counts missed sequence numbers (not double-counted).
    let mut backend = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    backend.push_frame_with_meta(
        4,
        4,
        PixelFormat::Bgr24,
        vec![0x44; 4 * 4 * 3],
        Some(1),
        Some(10_000),
    );
    backend.push_frame_with_meta(
        4,
        4,
        PixelFormat::Mjpeg,
        vec![0xFF, 0xD8, 0x00, 0xFF],
        Some(2),
        Some(20_000),
    );
    backend.push_frame_with_meta(
        4,
        4,
        PixelFormat::Bgr24,
        vec![0x55; 4 * 4 * 3],
        Some(5),
        Some(50_000),
    );

    let mut cam = Camera::from_backend(
        backend,
        "mock-gap-after-decode-error",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open mock");
    let mut mat = Mat::new();

    assert!(cam.read_decoded(&mut mat).expect("seq 1"));
    assert!(matches!(
        cam.read_decoded(&mut mat),
        Err(CameraError::DecodeError(_))
    ));
    assert_eq!(cam.stats().last_host_arrival_us, 10_000);
    assert!(cam.read_decoded(&mut mat).expect("seq 5"));

    let stats = cam.stats();
    assert_eq!(stats.frames_delivered, 2);
    assert_eq!(stats.decode_errors, 1);
    assert_eq!(stats.frames_dropped, 2); // seq 3 and 4 missed
    assert_eq!(stats.last_host_arrival_us, 50_000);
    assert_eq!(stats.last_sequence, Some(5));
}

fn strip_rust_line_comments(src: &str) -> String {
    src.lines()
        .map(|line| match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn compact_whitespace(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

#[test]
fn build_rs_and_cargo_toml_support_cross_compilation_to_macos() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let build_rs_path = manifest_dir.join("build.rs");
    let cargo_toml_path = manifest_dir.join("Cargo.toml");
    if !build_rs_path.exists() || !cargo_toml_path.exists() {
        return;
    }

    let build_rs = std::fs::read_to_string(&build_rs_path).expect("read rustcv-camera/build.rs");
    let build_rs_code = strip_rust_line_comments(&build_rs);
    let build_rs_compact = compact_whitespace(&build_rs_code);

    assert!(
        !build_rs_compact.contains("#[cfg(target_os"),
        "build.rs must not gate macOS bridge compilation on host #[cfg(target_os = ...)]; \
         use CARGO_CFG_TARGET_OS so Linux/Windows cross-compilation to macOS compiles bridge.m"
    );
    assert!(
        build_rs_code.contains("CARGO_CFG_TARGET_OS")
            && build_rs_code.contains("\"macos\"")
            && build_rs_code.contains("bridge.m")
            && build_rs_code.contains("bridge_internal.h")
            && build_rs_code.contains("bridge_pixel.m")
            && build_rs_code.contains("bridge_discovery.m")
            && build_rs_code.contains("bridge_controls.m"),
        "build.rs must inspect CARGO_CFG_TARGET_OS for \"macos\" and compile all AVFoundation bridge units"
    );

    let cargo_toml =
        std::fs::read_to_string(&cargo_toml_path).expect("read rustcv-camera/Cargo.toml");
    let mut current_section = String::new();
    let mut cc_in_unconditional_build_deps = false;
    let mut cc_in_target_build_deps = false;

    for raw_line in cargo_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            current_section = line.to_string();
            continue;
        }
        let is_cc_entry =
            line.starts_with("cc") && line["cc".len()..].trim_start().starts_with('=');
        if is_cc_entry {
            if current_section == "[build-dependencies]" {
                cc_in_unconditional_build_deps = true;
            } else if current_section.starts_with("[target.")
                && current_section.ends_with(".build-dependencies]")
            {
                cc_in_target_build_deps = true;
            }
        }
    }

    assert!(
        !cc_in_target_build_deps,
        "Cargo.toml must not place `cc` under a target-specific `[target.*.build-dependencies]` table"
    );
    assert!(
        cc_in_unconditional_build_deps,
        "Cargo.toml must declare `cc` under unconditional `[build-dependencies]`"
    );
}

#[test]
fn backend_mod_defines_unsupported_target_fallback_for_platform_backend_and_hooks() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let backend_mod_path = manifest_dir.join("src/backend/mod.rs");
    if !backend_mod_path.exists() {
        return;
    }

    let backend_mod =
        std::fs::read_to_string(&backend_mod_path).expect("read rustcv-camera/src/backend/mod.rs");
    let code = strip_rust_line_comments(&backend_mod);
    let compact = compact_whitespace(&code);

    let fallback_cfg =
        "#[cfg(not(any(target_os=\"linux\",target_os=\"macos\",target_os=\"windows\",target_os=\"android\")))]";
    assert!(
        compact.contains(fallback_cfg),
        "src/backend/mod.rs must define an explicit fallback under {fallback_cfg}"
    );

    let has_fallback_platform_backend = compact.match_indices(fallback_cfg).any(|(idx, _)| {
        let after = &compact[idx + fallback_cfg.len()..];
        let stmt = after.split(';').next().unwrap_or("");
        (stmt.starts_with("pubuse") && stmt.ends_with("asPlatformBackend"))
            || stmt.starts_with("pubstructPlatformBackend")
            || stmt.starts_with("pubtypePlatformBackend")
    });
    assert!(
        has_fallback_platform_backend,
        "src/backend/mod.rs must export a fallback `PlatformBackend` under {fallback_cfg}"
    );

    for fn_sig in [
        "pub(crate)fnlist_devices()",
        "pub(crate)fnpermission_status()",
        "pub(crate)fnrequest_permission()",
    ] {
        let fn_start = compact
            .find(fn_sig)
            .unwrap_or_else(|| panic!("missing `{fn_sig}` in src/backend/mod.rs"));
        let fn_tail = &compact[fn_start..];
        let next_fn = fn_tail[fn_sig.len()..]
            .find("pub(crate)fn")
            .map(|offset| fn_sig.len() + offset)
            .unwrap_or(fn_tail.len());
        let fn_body = &fn_tail[..next_fn];

        let cfg_pos = fn_body.find(fallback_cfg).unwrap_or_else(|| {
            panic!("`{fn_sig}` in src/backend/mod.rs is missing fallback arm `{fallback_cfg}`")
        });
        let after_cfg = &fn_body[cfg_pos + fallback_cfg.len()..];
        assert!(
            after_cfg.starts_with('{') && !after_cfg.starts_with("{}"),
            "`{fn_sig}` fallback arm under `{fallback_cfg}` must have a non-empty body"
        );
    }
}

#[test]
fn failed_decode_with_invalid_metadata_preserves_config_and_stats() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let mut backend = LifecycleMockBackend::new(
        4,
        4,
        PixelFormat::Bgr24,
        Arc::clone(&starts),
        Arc::clone(&stops),
    );
    // 1. Valid 4x4 BGR24 frame (seq = 1).
    backend.push_frame_with_meta(
        4,
        4,
        PixelFormat::Bgr24,
        vec![0x11; 4 * 4 * 3],
        Some(1),
        Some(10_000),
    );
    // 2. Corrupt frame with bogus 0x0 dims, unsupported PixelFormat::Other, and seq = u64::MAX.
    backend.push_frame_with_meta(
        0,
        0,
        PixelFormat::Other(0xDEAD_BEEF),
        vec![0xFF; 16],
        Some(u64::MAX),
        Some(20_000),
    );
    // 3. Subsequent valid 4x4 BGR24 frame (seq = 2).
    backend.push_frame_with_meta(
        4,
        4,
        PixelFormat::Bgr24,
        vec![0x22; 4 * 4 * 3],
        Some(2),
        Some(30_000),
    );

    let mut cam = Camera::from_backend(
        backend,
        "mock-issue88",
        CameraConfig::new().resolution(4, 4),
    )
    .expect("open mock");
    let mut mat = Mat::new();

    assert!(cam.read_decoded(&mut mat).expect("frame 1 succeeds"));
    assert_eq!(
        (cam.width(), cam.height(), cam.pixel_format()),
        (4, 4, PixelFormat::Bgr24)
    );
    assert_eq!(cam.stats().last_sequence, Some(1));
    assert_eq!(cam.stats().frames_dropped, 0);

    // Frame 2 must fail without polluting config, last_sequence, or frames_dropped.
    let err = cam
        .read_decoded(&mut mat)
        .expect_err("bogus frame 2 must fail");
    assert!(matches!(err, CameraError::DecodeError(_)));
    assert_eq!(
        (cam.width(), cam.height(), cam.pixel_format()),
        (4, 4, PixelFormat::Bgr24),
        "failed decode must not overwrite resolved config"
    );
    assert_eq!(cam.stats().decode_errors, 1);
    assert_eq!(cam.stats().last_sequence, Some(1));
    assert_eq!(cam.stats().frames_dropped, 0);

    // Frame 3 continues cleanly with zero false drop count.
    assert!(cam.read_decoded(&mut mat).expect("frame 3 succeeds"));
    assert_eq!(cam.stats().frames_delivered, 2);
    assert_eq!(cam.stats().frames_dropped, 0);
    assert_eq!(cam.stats().last_sequence, Some(2));
}
