//! Custom [`CameraBackend`] HAL plugin + [`FrameSlot`] push-to-pull + heterogeneous
//! `Vec<Camera<Box<dyn CameraBackend>>>` multi-camera container demo.
//!
//! Hardware-free: runs cleanly in headless CI with zero physical camera hardware.
//!
//! Run with:
//! ```bash
//! cargo run --example custom_backend_demo -p rustcv
//! ```

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rustcv::prelude::*;
use rustcv::{
    Camera, CameraBackend, CameraConfig, CameraError, CancelHandle, ClockDomain, FrameMetadata,
    FrameSlot, PixelFormat, RawFrame, ResolvedConfig,
};
use rustcv_camera::hal::{
    monotonic_now_us, ColorRange as CamColorRange, ColorSpace as CamColorSpace,
};
use rustcv_simulation::{Pattern, SimulatedCamera};

/// Synthetic frame produced on a background capture thread and handed off via [`FrameSlot`].
struct SensorPacket {
    data: Vec<u8>,
    width: u32,
    height: u32,
    sequence: u64,
    sensor_ts_us: u64,
    host_arrival_us: u64,
    exposure_us: u64,
}

/// Example third-party / custom [`CameraBackend`] using a callback/worker thread + [`FrameSlot`].
///
/// Mirrors how external vendor SDKs (RealSense, Orbbec, ZED, GigE/GenICam) plug into RustCV.
struct PushThreadBackend {
    width: u32,
    height: u32,
    fps: u32,
    timeout: Option<Duration>,
    slot: FrameSlot<SensorPacket>,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    /// Reusable staging buffer borrowed zero-copy by [`RawFrame`] returned from `dequeue()`.
    staging: Vec<u8>,
    max_frames: u64,
}

impl PushThreadBackend {
    fn new(max_frames: u64) -> Self {
        Self {
            width: 64,
            height: 48,
            fps: 60,
            timeout: Some(Duration::from_secs(1)),
            slot: FrameSlot::new(),
            running: Arc::new(AtomicBool::new(false)),
            worker: None,
            staging: Vec::new(),
            max_frames,
        }
    }
}

impl CameraBackend for PushThreadBackend {
    fn open(
        &mut self,
        _device: &str,
        config: &CameraConfig,
    ) -> rustcv_camera::Result<ResolvedConfig> {
        let _ = self.stop();
        self.width = config.requested_width().unwrap_or(self.width);
        self.height = config.requested_height().unwrap_or(self.height);
        self.fps = config.target_fps().unwrap_or(self.fps).max(1);
        self.timeout = config.timeout_duration();
        self.staging
            .resize((self.width * self.height * 3) as usize, 0);

        Ok(ResolvedConfig {
            width: self.width,
            height: self.height,
            fps: self.fps,
            pixel_format: PixelFormat::Bgr24,
            buffer_count: 1,
        })
    }

    fn start(&mut self) -> rustcv_camera::Result<()> {
        let _ = self.stop();
        self.slot.reset();
        self.running.store(true, Ordering::Release);

        let slot = self.slot.clone();
        let running = Arc::clone(&self.running);
        let width = self.width;
        let height = self.height;
        let max_frames = self.max_frames;

        self.worker = Some(thread::spawn(move || {
            for seq in 1..=max_frames {
                if !running.load(Ordering::Acquire) {
                    break;
                }
                let mut data = vec![0u8; (width * height * 3) as usize];
                // Fill a distinct BGR gradient per sequence number.
                let shade = ((seq * 40) % 255) as u8;
                for px in data.as_chunks_mut::<3>().0 {
                    px[0] = shade;
                    px[1] = 255u8.saturating_sub(shade);
                    px[2] = 128;
                }
                let now_us = monotonic_now_us();
                let _ = slot.push_latest(SensorPacket {
                    data,
                    width,
                    height,
                    sequence: seq,
                    sensor_ts_us: now_us.saturating_sub(250),
                    host_arrival_us: now_us,
                    exposure_us: 8_333,
                });
                thread::sleep(Duration::from_millis(5));
            }
            slot.close();
        }));
        Ok(())
    }

    fn stop(&mut self) -> rustcv_camera::Result<()> {
        self.running.store(false, Ordering::Release);
        self.slot.close();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        Ok(())
    }

    fn dequeue(&mut self) -> rustcv_camera::Result<RawFrame<'_>> {
        let pkt = match self.slot.take_timeout(self.timeout) {
            Ok(pkt) => pkt,
            Err(CameraError::StreamNotStarted) => return Err(CameraError::EndOfStream),
            Err(e) => return Err(e),
        };
        self.staging.clear();
        self.staging.extend_from_slice(&pkt.data);

        Ok(RawFrame {
            index: 0,
            data: &self.staging,
            width: pkt.width,
            height: pkt.height,
            stride: (pkt.width as usize) * 3,
            pixel_format: PixelFormat::Bgr24,
            sequence: pkt.sequence,
            sensor_timestamp_us: pkt.sensor_ts_us,
            host_arrival_timestamp_us: pkt.host_arrival_us,
            clock_domain: ClockDomain::HardwareSync,
            color_space: CamColorSpace::Srgb,
            color_range: CamColorRange::Full,
            metadata: Some(FrameMetadata {
                exposure_time_us: Some(pkt.exposure_us),
                gain: Some(1.5),
                rolling_shutter_readout_us: Some(4_200),
            }),
        })
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.slot.cancel_handle())
    }
}

impl Drop for PushThreadBackend {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn main() -> Result<()> {
    println!("=== RustCV: Custom CameraBackend HAL & Heterogeneous Multi-Camera Demo ===");

    // 1. Static dispatch (zero virtual-call overhead): `Camera<PushThreadBackend>`.
    let cfg = CameraConfig::new()
        .resolution(64, 48)
        .fps(60)
        .timeout(Duration::from_secs(1));
    let mut static_cam = Camera::from_backend(PushThreadBackend::new(3), "custom-sensor-0", cfg)?;
    let frame = static_cam.next_frame()?;
    let meta = frame
        .metadata()
        .expect("custom backend attaches FrameMetadata");
    println!(
        "[Static HAL]  {}x{} {:?} seq={} clock={:?} sensor_ts={}us host_ts={}us exp={:?}us gain={:?}",
        frame.width(),
        frame.height(),
        frame.pixel_format(),
        frame.sequence(),
        frame.clock_domain(),
        frame.sensor_timestamp_us(),
        frame.host_arrival_timestamp_us(),
        meta.exposure_time_us,
        meta.gain,
    );
    assert_eq!(frame.clock_domain(), ClockDomain::HardwareSync);
    assert_eq!(meta.exposure_time_us, Some(8_333));

    // 2. Dynamic erasure: mix two completely different backends in one `Vec<Camera<Box<dyn CameraBackend>>>`.
    let sim = SimulatedCamera::new(32, 24)
        .with_pixel_format(PixelFormat::Yuyv)
        .with_pattern(Pattern::ColorBars)
        .with_max_frames(2);

    let mut rig: Vec<Camera<Box<dyn CameraBackend>>> = vec![
        Camera::from_backend(
            Box::new(PushThreadBackend::new(2)) as Box<dyn CameraBackend>,
            "sensor-left",
            CameraConfig::new()
                .resolution(32, 24)
                .timeout(Duration::from_secs(1)),
        )?,
        Camera::from_backend(
            Box::new(sim) as Box<dyn CameraBackend>,
            "sim-right",
            CameraConfig::new().resolution(32, 24),
        )?,
    ];

    for (idx, cam) in rig.iter_mut().enumerate() {
        let f = cam.next_frame()?;
        println!(
            "[Dynamic #{idx}]  {}x{} {:?} clock={:?} bytes={}",
            f.width(),
            f.height(),
            f.pixel_format(),
            f.clock_domain(),
            f.data().len(),
        );
    }

    println!("All custom CameraBackend HAL checks passed!");
    Ok(())
}
