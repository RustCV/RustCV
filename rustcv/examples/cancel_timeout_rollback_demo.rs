//! Demonstrates `CameraConfig::timeout()`, cross-thread `CancelHandle` wakeup,
//! `StreamStats` drop telemetry, and atomic `set_resolution()` rollback on failure.
//!
//! Hardware-free: runs deterministically in headless CI with zero physical camera hardware.
//!
//! Run with:
//! ```bash
//! cargo run --example cancel_timeout_rollback_demo -p rustcv
//! ```

use std::thread;
use std::time::Duration;

use rustcv::prelude::*;
use rustcv::{
    CameraBackend, CameraConfig, CameraError, CancelHandle, ClockDomain, FrameSlot, PixelFormat,
    RawFrame, ResolvedConfig,
};
use rustcv_camera::hal::{
    monotonic_now_us, ColorRange as CamColorRange, ColorSpace as CamColorSpace,
};

/// Minimal mock backend backed by [`FrameSlot`] that supports configurable timeouts,
/// cross-thread cancellation, sequence-gap simulation, and rejects widths > 1920.
struct ControllableMockBackend {
    width: u32,
    height: u32,
    timeout: Option<Duration>,
    slot: FrameSlot<(Vec<u8>, u64)>,
    cancel: CancelHandle,
    staging: Vec<u8>,
}

impl ControllableMockBackend {
    fn new(slot: FrameSlot<(Vec<u8>, u64)>) -> Self {
        let cancel = slot.cancel_handle();
        Self {
            width: 64,
            height: 48,
            timeout: None,
            slot,
            cancel,
            staging: Vec::new(),
        }
    }
}

impl CameraBackend for ControllableMockBackend {
    fn open(
        &mut self,
        _device: &str,
        config: &CameraConfig,
    ) -> rustcv_camera::Result<ResolvedConfig> {
        let w = config.requested_width().unwrap_or(self.width);
        let h = config.requested_height().unwrap_or(self.height);
        // Reject unsupported ultra-high resolutions to trigger atomic rollback.
        if w > 1920 || h > 1080 {
            return Err(CameraError::ResolutionNotSupported(w, h));
        }
        self.width = w;
        self.height = h;
        self.timeout = config.timeout_duration();
        self.staging.resize((w * h * 3) as usize, 0);

        Ok(ResolvedConfig {
            width: w,
            height: h,
            fps: config.target_fps().unwrap_or(30),
            pixel_format: PixelFormat::Bgr24,
            buffer_count: 1,
        })
    }

    fn start(&mut self) -> rustcv_camera::Result<()> {
        self.slot.reset();
        Ok(())
    }

    fn stop(&mut self) -> rustcv_camera::Result<()> {
        self.slot.close();
        Ok(())
    }

    fn dequeue(&mut self) -> rustcv_camera::Result<RawFrame<'_>> {
        let (data, seq) = self.slot.take_timeout(self.timeout)?;
        self.staging = data;
        let now = monotonic_now_us();
        Ok(RawFrame {
            index: 0,
            data: &self.staging,
            width: self.width,
            height: self.height,
            stride: (self.width as usize) * 3,
            pixel_format: PixelFormat::Bgr24,
            sequence: seq,
            sensor_timestamp_us: now,
            host_arrival_timestamp_us: now,
            clock_domain: ClockDomain::Monotonic,
            color_space: CamColorSpace::Srgb,
            color_range: CamColorRange::Full,
            metadata: None,
        })
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.cancel.clone())
    }
}

fn main() -> Result<()> {
    println!("=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===");

    let slot = FrameSlot::new();
    let producer_slot = slot.clone();
    let cfg = CameraConfig::new()
        .resolution(64, 48)
        .timeout(Duration::from_millis(25));
    let mut cap = VideoCapture::from_backend(ControllableMockBackend::new(slot), "mock0", cfg)?;
    let mut mat = Mat::empty();

    // 1. Timeout: no frame pushed within 25 ms -> CameraError::Timeout.
    let err = cap.read(&mut mat).unwrap_err();
    println!("[1/4 Timeout]  Returned expected error: {err}");
    assert!(matches!(err, RustCvError::Camera(CameraError::Timeout)));

    // 2. StreamStats: push seq=1 then seq=5 (3 skipped frames) and inspect telemetry.
    let _ = producer_slot.push_latest((vec![42u8; 64 * 48 * 3], 1));
    assert!(cap.read(&mut mat)?);
    let _ = producer_slot.push_latest((vec![99u8; 64 * 48 * 3], 5));
    assert!(cap.read(&mut mat)?);
    let stats = cap.stats().expect("HAL-backed VideoCapture exposes stats");
    println!(
        "[2/4 Stats]    delivered={}, dropped={}, decode_errors={}, last_seq={:?}",
        stats.frames_delivered, stats.frames_dropped, stats.decode_errors, stats.last_sequence
    );
    assert_eq!(stats.frames_delivered, 2);
    assert_eq!(stats.frames_dropped, 3);

    // 3. Atomic Rollback: request unsupported 9999x9999 -> error, but 64x48 stream stays alive!
    let rb_err = cap.set_resolution(9999, 9999).unwrap_err();
    println!(
        "[3/4 Rollback] Rejected 9999x9999 ({rb_err}); active size rolled back to {}x{} (opened={})",
        cap.get_width(),
        cap.get_height(),
        cap.is_opened()
    );
    assert_eq!((cap.get_width(), cap.get_height()), (64, 48));
    assert!(cap.is_opened());
    let _ = producer_slot.push_latest((vec![77u8; 64 * 48 * 3], 6));
    assert!(cap.read(&mut mat)?);

    // 4. Cross-thread CancelHandle: unblock a waiting read() immediately from another thread.
    let cancel = cap.cancel_handle().expect("backend provides CancelHandle");
    let canceller = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        cancel.cancel();
    });
    let cancel_err = cap.read(&mut mat).unwrap_err();
    canceller.join().unwrap();
    println!("[4/4 Cancel]   Unblocked read() cleanly: {cancel_err}");
    assert!(matches!(
        cancel_err,
        RustCvError::Camera(CameraError::Cancelled)
    ));

    println!("All timeout, cancellation, telemetry, and rollback checks passed!");
    Ok(())
}
