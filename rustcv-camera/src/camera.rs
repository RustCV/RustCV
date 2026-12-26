//! Rust-idiomatic zero-copy camera API ([`Camera`]) parameterized over any [`CameraBackend`].

use crate::backend::{self, PlatformBackend};
use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::Result;
use crate::frame::Frame;
use crate::hal::{
    CameraBackend, CameraControls, CancelHandle, DeviceInfo, PermissionStatus, StreamStats,
};
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;

/// A camera capture device with zero-copy frame access backed by any [`CameraBackend`].
///
/// Defaults to the native OS [`PlatformBackend`] with zero-cost static monomorphization,
/// while supporting custom backends (such as `rustcv-simulation`, external vendor SDKs, or
/// heterogeneous `Box<dyn CameraBackend>` containers) via [`Camera::from_backend`].
///
/// # Examples
///
/// ```no_run
/// use rustcv_camera::Camera;
///
/// let mut cam = Camera::open(0).unwrap();
/// for _ in 0..100 {
///     let frame = cam.next_frame().unwrap();
///     println!(
///         "{}x{} {:?} {} bytes",
///         frame.width(),
///         frame.height(),
///         frame.pixel_format(),
///         frame.data().len()
///     );
/// }
/// ```
pub struct Camera<B: CameraBackend = PlatformBackend> {
    /// Device identifier passed to `backend.open()` (retained for hot-reloading & rollback).
    device_id: String,

    /// Last requested configuration (retained for hot-reloading & rollback).
    requested_config: CameraConfig,

    /// Active capture backend.
    backend: B,

    /// Actual configuration negotiated with the backend/driver.
    config: ResolvedConfig,

    /// Cumulative stream health statistics.
    stats: StreamStats,

    /// Reusable TurboJPEG decompressor (avoids per-frame initialization overhead).
    #[cfg(feature = "turbojpeg")]
    decompressor: Option<turbojpeg::Decompressor>,
}

impl Camera<PlatformBackend> {
    /// Enumerate all capture-capable cameras attached to the host system.
    pub fn list_devices() -> Result<Vec<DeviceInfo>> {
        backend::list_devices()
    }

    /// Query the OS camera privacy permission status without prompting the user.
    pub fn permission_status() -> PermissionStatus {
        backend::permission_status()
    }

    /// Request camera permission from the OS if currently [`PermissionStatus::NotDetermined`],
    /// returning the resulting status.
    pub fn request_permission() -> PermissionStatus {
        backend::request_permission()
    }

    /// Open a native camera by zero-based device index (`0` = first camera).
    ///
    /// Uses safe default configuration: `640x480 @ 30fps`, auto format selection.
    pub fn open(index: u32) -> Result<Self> {
        Self::open_with(index, CameraConfig::new().resolution(640, 480).fps(30))
    }

    /// Open a native camera by index with custom [`CameraConfig`].
    pub fn open_with(index: u32, config: CameraConfig) -> Result<Self> {
        let device_id = Self::device_path_for(index);
        Self::from_backend(PlatformBackend::new(), &device_id, config)
    }

    /// Open a native camera by its stable platform identifier ([`DeviceInfo::id`]).
    ///
    /// - **Linux**: `/dev/videoN` or stable `/dev/v4l/by-id/...` / `/dev/v4l/by-path/...` path.
    /// - **macOS**: `AVCaptureDevice.uniqueID` string.
    /// - **Windows**: Media Foundation device symbolic link (`MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK`).
    pub fn open_by_id(id: &str, config: CameraConfig) -> Result<Self> {
        Self::from_backend(PlatformBackend::new(), id, config)
    }

    fn device_path_for(index: u32) -> String {
        #[cfg(target_os = "linux")]
        {
            format!("/dev/video{}", index)
        }
        #[cfg(not(target_os = "linux"))]
        {
            format!("{}", index)
        }
    }
}

impl<B: CameraBackend> Camera<B> {
    /// Construct a [`Camera`] from any [`CameraBackend`] implementation, opening `device`
    /// with `config` and starting the stream.
    pub fn from_backend(mut backend: B, device: &str, config: CameraConfig) -> Result<Self> {
        #[cfg(feature = "tracing")]
        tracing::info!(device, ?config, "opening camera backend");

        let resolved = backend.open(device, &config)?;
        if let Err(err) = backend.start() {
            let _ = backend.stop();
            return Err(err);
        }

        #[cfg(feature = "tracing")]
        tracing::info!(
            device,
            width = resolved.width,
            height = resolved.height,
            fps = resolved.fps,
            format = %resolved.pixel_format,
            "camera stream started"
        );

        Ok(Self {
            device_id: device.to_string(),
            requested_config: config,
            backend,
            config: resolved,
            stats: StreamStats::default(),
            #[cfg(feature = "turbojpeg")]
            decompressor: None,
        })
    }

    /// Dynamically change the capture resolution (hot-reloading) with **atomic rollback**.
    ///
    /// If opening or starting the stream at `(width, height)` fails, `Camera` automatically
    /// attempts to restore the previous working configuration so the camera handle remains usable.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        let prev_config = self.requested_config.clone();
        let new_config = prev_config.clone().resolution(width, height);

        #[cfg(feature = "tracing")]
        tracing::info!(
            device = %self.device_id,
            width,
            height,
            "hot-reloading camera resolution"
        );

        let _ = self.backend.stop();

        match self.backend.open(&self.device_id, &new_config) {
            Ok(resolved) => match self.backend.start() {
                Ok(()) => {
                    self.requested_config = new_config;
                    self.config = resolved;
                    self.stats.last_sequence = None;
                    Ok(())
                }
                Err(start_err) => {
                    let _ = self.backend.stop();
                    self.rollback_to(&prev_config);
                    Err(start_err)
                }
            },
            Err(open_err) => {
                self.rollback_to(&prev_config);
                Err(open_err)
            }
        }
    }

    /// Best-effort rollback helper restoring `prev_config` after a failed `set_resolution`.
    fn rollback_to(&mut self, prev_config: &CameraConfig) {
        if let Ok(restored) = self.backend.open(&self.device_id, prev_config) {
            if self.backend.start().is_ok() {
                self.config = restored;
                self.stats.last_sequence = None;
            }
        }
    }

    /// Capture the next raw frame (zero-copy).
    ///
    /// The returned [`Frame`] borrows directly from the backend's buffer pool and carries
    /// dual timestamps (`sensor_timestamp_us`, `host_arrival_timestamp_us`), `ClockDomain`,
    /// colorimetry, and optional [`crate::hal::FrameMetadata`].
    pub fn next_frame(&mut self) -> Result<Frame<'_>> {
        let raw = self.backend.dequeue()?;
        let frame = Frame::from_raw(raw);
        record_frame_stats(
            &mut self.stats,
            frame.sequence(),
            frame.host_arrival_timestamp_us(),
        );
        Ok(frame)
    }

    /// Capture and decode the next frame into a reusable BGR24 [`Mat`].
    ///
    /// Enforces [`CameraConfig::decode_limits`] and reuses `mat`'s allocation across calls.
    pub fn read_decoded(&mut self, mat: &mut Mat) -> Result<bool> {
        let limits = self.requested_config.decode_limits_config();
        let raw = self.backend.dequeue()?;
        let frame = Frame::from_raw(raw);
        record_frame_stats(
            &mut self.stats,
            frame.sequence(),
            frame.host_arrival_timestamp_us(),
        );

        #[cfg(feature = "turbojpeg")]
        let decode_res = {
            if frame.pixel_format() == PixelFormat::Mjpeg && self.decompressor.is_none() {
                self.decompressor = Some(turbojpeg::Decompressor::new().map_err(|e| {
                    crate::error::CameraError::DecodeError(format!("turbojpeg init: {}", e))
                })?);
            }
            crate::decode::decode_frame_with_limits(&frame, mat, limits, self.decompressor.as_mut())
        };

        #[cfg(not(feature = "turbojpeg"))]
        let decode_res = crate::decode::decode_frame_with_limits(&frame, mat, limits, None);

        if let Err(err) = decode_res {
            self.stats.decode_errors = self.stats.decode_errors.saturating_add(1);
            return Err(err);
        }

        Ok(true)
    }

    /// Return a cloneable [`CancelHandle`] to unblock `next_frame()` / `read_decoded()` from
    /// another thread, if supported by the backend.
    pub fn cancel_handle(&self) -> Option<CancelHandle> {
        self.backend.cancel_handle()
    }

    /// Access synchronous hardware camera controls, if supported by the backend.
    pub fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        self.backend.controls()
    }

    /// Return cumulative capture statistics for this stream.
    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    /// Return the negotiated configuration applied by the backend.
    pub fn config(&self) -> &ResolvedConfig {
        &self.config
    }

    /// Return the active negotiated image width in pixels.
    pub fn width(&self) -> u32 {
        self.config.width
    }

    /// Return the active negotiated image height in pixels.
    pub fn height(&self) -> u32 {
        self.config.height
    }

    /// Return the active negotiated pixel format.
    pub fn pixel_format(&self) -> PixelFormat {
        self.config.pixel_format
    }

    /// Borrow the underlying [`CameraBackend`].
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrow the underlying [`CameraBackend`].
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

/// Update cumulative delivery/drop counters from a newly dequeued frame.
fn record_frame_stats(stats: &mut StreamStats, sequence: u64, host_arrival_us: u64) {
    if let Some(prev_seq) = stats.last_sequence {
        if sequence > prev_seq + 1 {
            stats.frames_dropped = stats.frames_dropped.saturating_add(sequence - prev_seq - 1);
        }
    }
    stats.frames_delivered = stats.frames_delivered.saturating_add(1);
    stats.last_sequence = Some(sequence);
    stats.last_host_arrival_us = host_arrival_us;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::CameraError;
    use crate::hal::{monotonic_now_us, ClockDomain, ColorRange, ColorSpace, RawFrame};

    struct MockBackend {
        width: u32,
        height: u32,
        fail_width: Option<u32>,
        sequences: Vec<u64>,
        cursor: usize,
        buf: Vec<u8>,
        started: bool,
        cancel: CancelHandle,
    }

    impl MockBackend {
        fn new(sequences: Vec<u64>) -> Self {
            Self {
                width: 4,
                height: 4,
                fail_width: None,
                sequences,
                cursor: 0,
                buf: vec![128u8; 4 * 4 * 3],
                started: false,
                cancel: CancelHandle::new(),
            }
        }
    }

    impl CameraBackend for MockBackend {
        fn open(&mut self, _device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
            let w = config.requested_width().unwrap_or(4);
            let h = config.requested_height().unwrap_or(4);
            if self.fail_width == Some(w) {
                return Err(CameraError::ResolutionNotSupported(w, h));
            }
            self.width = w;
            self.height = h;
            self.buf.resize((w * h * 3) as usize, 42);
            Ok(ResolvedConfig {
                width: w,
                height: h,
                fps: config.target_fps().unwrap_or(30),
                pixel_format: PixelFormat::Bgr24,
                buffer_count: config.requested_buffer_count(),
            })
        }

        fn start(&mut self) -> Result<()> {
            self.started = true;
            Ok(())
        }

        fn stop(&mut self) -> Result<()> {
            self.started = false;
            Ok(())
        }

        fn dequeue(&mut self) -> Result<RawFrame<'_>> {
            if self.cancel.is_cancelled() {
                return Err(CameraError::Cancelled);
            }
            if !self.started {
                return Err(CameraError::StreamNotStarted);
            }
            let seq = *self.sequences.get(self.cursor).unwrap_or(&0);
            self.cursor += 1;
            let now = monotonic_now_us();
            Ok(RawFrame {
                index: 0,
                data: &self.buf,
                width: self.width,
                height: self.height,
                stride: (self.width * 3) as usize,
                pixel_format: PixelFormat::Bgr24,
                sequence: seq,
                sensor_timestamp_us: seq * 33_333,
                host_arrival_timestamp_us: now,
                clock_domain: ClockDomain::Monotonic,
                color_space: ColorSpace::Srgb,
                color_range: ColorRange::Full,
                metadata: None,
            })
        }

        fn cancel_handle(&self) -> Option<CancelHandle> {
            Some(self.cancel.clone())
        }
    }

    #[test]
    fn stats_track_delivered_and_dropped_frames_and_dynamic_dispatch_works() {
        let mock = MockBackend::new(vec![10, 11, 15]);
        let boxed: Box<dyn CameraBackend> = Box::new(mock);
        let mut cam = Camera::from_backend(boxed, "mock0", CameraConfig::new().resolution(4, 4))
            .expect("open mock");

        let mut mat = Mat::new();
        cam.read_decoded(&mut mat).unwrap();
        cam.read_decoded(&mut mat).unwrap();
        cam.read_decoded(&mut mat).unwrap();

        let stats = cam.stats();
        assert_eq!(stats.frames_delivered, 3);
        // Sequence jumped from 11 to 15 -> 3 dropped frames (12, 13, 14).
        assert_eq!(stats.frames_dropped, 3);
        assert_eq!(stats.decode_errors, 0);
        assert_eq!(stats.last_sequence, Some(15));
    }

    #[test]
    fn set_resolution_rolls_back_cleanly_on_failure() {
        let mut mock = MockBackend::new(vec![1, 2, 3]);
        mock.fail_width = Some(9999);

        let mut cam = Camera::from_backend(mock, "mock0", CameraConfig::new().resolution(8, 6))
            .expect("open mock");
        assert_eq!((cam.width(), cam.height()), (8, 6));

        let err = cam.set_resolution(9999, 9999).unwrap_err();
        assert!(matches!(
            err,
            CameraError::ResolutionNotSupported(9999, 9999)
        ));

        // Camera must have rolled back cleanly to 8x6 and remain streaming!
        assert_eq!((cam.width(), cam.height()), (8, 6));
        let frame = cam
            .next_frame()
            .expect("stream still active after rollback");
        assert_eq!((frame.width(), frame.height()), (8, 6));
    }
}
