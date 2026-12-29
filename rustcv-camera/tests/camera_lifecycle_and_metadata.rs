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
                } => {
                    self.current_buf = payload;
                    return Ok(RawFrame {
                        index: 0,
                        data: &self.current_buf,
                        width,
                        height,
                        stride,
                        pixel_format,
                        sequence: self.sequence,
                        sensor_timestamp_us: self.sequence * 33_333,
                        host_arrival_timestamp_us: monotonic_now_us(),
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
