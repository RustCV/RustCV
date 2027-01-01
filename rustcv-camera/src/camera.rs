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

    /// Whether the backend stream is currently open and running.
    streaming: bool,

    /// Reusable TurboJPEG decompressor (avoids per-frame initialization overhead).
    #[cfg(feature = "turbojpeg")]
    decompressor: Option<turbojpeg::Decompressor>,

    /// Reusable staging buffer for MJPEG decode (`zune-jpeg` and `turbojpeg`) so `Mat::from_buf` callers
    /// avoid per-frame allocations in steady state.
    mjpeg_scratch: Vec<u8>,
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
            streaming: true,
            #[cfg(feature = "turbojpeg")]
            decompressor: None,
            mjpeg_scratch: Vec::new(),
        })
    }

    /// Returns `true` if the underlying backend stream is currently active.
    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    /// Explicitly stop the active backend stream, if currently streaming.
    ///
    /// Calling `stop()` when [`Self::is_streaming`] is already `false` is an idempotent no-op
    /// returning `Ok(())`. Active streams are also stopped automatically on [`Drop`].
    pub fn stop(&mut self) -> Result<()> {
        if self.streaming {
            let res = self.backend.stop();
            self.streaming = false;
            return res;
        }
        Ok(())
    }

    /// Dynamically change the capture resolution (hot-reloading) with **atomic rollback**.
    ///
    /// Preserves the stream state: a stopped or exhausted camera remains stopped on both
    /// success and rollback. Only a previously active stream is restarted.
    ///
    /// If opening or starting the stream at `(width, height)` fails, `Camera` automatically
    /// attempts to restore the previous working configuration so the camera handle remains usable.
    /// If the rollback itself fails, [`Self::is_streaming`] becomes `false` and a
    /// [`crate::error::CameraError::Disconnected`] error describing both failures is returned.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        let was_streaming = self.streaming;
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
        self.streaming = false;

        match self.backend.open(&self.device_id, &new_config) {
            Ok(resolved) => match if was_streaming {
                self.backend.start()
            } else {
                Ok(())
            } {
                Ok(()) => {
                    self.requested_config = new_config;
                    self.config = resolved;
                    self.stats.last_sequence = None;
                    self.streaming = was_streaming;
                    Ok(())
                }
                Err(start_err) => {
                    let _ = self.backend.stop();
                    self.handle_rollback(&prev_config, was_streaming, start_err)
                }
            },
            Err(open_err) => self.handle_rollback(&prev_config, was_streaming, open_err),
        }
    }

    /// Restore `prev_config` after a failed `set_resolution`; surfaces rollback failures explicitly.
    fn handle_rollback(
        &mut self,
        prev_config: &CameraConfig,
        was_streaming: bool,
        orig_err: crate::error::CameraError,
    ) -> Result<()> {
        // Restore the working mode, which may differ from the caller's original request.
        // Keep requested_config unchanged so future changes still use caller preferences.
        let mut rollback_config = prev_config
            .clone()
            .resolution(self.config.width, self.config.height)
            .pixel_format(self.config.pixel_format);
        if !rollback_config.is_max_fps() {
            rollback_config.fps = None;
            if self.config.fps > 0 {
                rollback_config = rollback_config.fps(self.config.fps);
            }
        }

        match self.backend.open(&self.device_id, &rollback_config) {
            Ok(restored) => match if was_streaming {
                self.backend.start()
            } else {
                Ok(())
            } {
                Ok(()) => {
                    self.config = restored;
                    self.stats.last_sequence = None;
                    self.streaming = was_streaming;
                    Err(orig_err)
                }
                Err(rb_start_err) => {
                    let _ = self.backend.stop();
                    self.streaming = false;
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        device = %self.device_id,
                        %orig_err,
                        %rb_start_err,
                        "camera rollback start failed"
                    );
                    Err(crate::error::CameraError::Disconnected(format!(
                        "resolution change failed ({orig_err}) and rollback start failed ({rb_start_err})"
                    )))
                }
            },
            Err(rb_open_err) => {
                self.streaming = false;
                #[cfg(feature = "tracing")]
                tracing::warn!(
                    device = %self.device_id,
                    %orig_err,
                    %rb_open_err,
                    "camera rollback open failed"
                );
                Err(crate::error::CameraError::Disconnected(format!(
                    "resolution change failed ({orig_err}) and rollback open failed ({rb_open_err})"
                )))
            }
        }
    }

    /// Capture the next raw frame (zero-copy).
    ///
    /// The returned [`Frame`] borrows directly from the backend's buffer pool and carries
    /// dual timestamps (`sensor_timestamp_us`, `host_arrival_timestamp_us`), `ClockDomain`,
    /// colorimetry, and optional [`crate::hal::FrameMetadata`].
    pub fn next_frame(&mut self) -> Result<Frame<'_>> {
        let raw = match self.backend.dequeue() {
            Ok(raw) => raw,
            Err(err) => {
                if matches!(err, crate::error::CameraError::DecodeError(_)) {
                    self.stats.decode_errors = self.stats.decode_errors.saturating_add(1);
                } else if matches!(
                    err,
                    crate::error::CameraError::Disconnected(_)
                        | crate::error::CameraError::StreamNotStarted
                        | crate::error::CameraError::EndOfStream
                ) {
                    self.streaming = false;
                }
                return Err(err);
            }
        };
        let frame = Frame::from_raw(raw);
        sync_resolved_from_frame(&mut self.config, &mut self.streaming, &frame);
        record_frame_stats(
            &mut self.stats,
            frame.sequence(),
            frame.host_arrival_timestamp_us(),
            true,
        );
        Ok(frame)
    }

    /// Capture and decode the next frame into a reusable BGR24 [`Mat`].
    ///
    /// Enforces [`CameraConfig::decode_limits`] and reuses `mat`'s allocation across calls.
    /// Returns `Ok(false)` when the backend signals [`crate::error::CameraError::EndOfStream`].
    pub fn read_decoded(&mut self, mat: &mut Mat) -> Result<bool> {
        let limits = self.requested_config.decode_limits_config();
        let raw = match self.backend.dequeue() {
            Ok(raw) => raw,
            Err(crate::error::CameraError::EndOfStream) => {
                self.streaming = false;
                return Ok(false);
            }
            Err(err) => {
                if matches!(err, crate::error::CameraError::DecodeError(_)) {
                    self.stats.decode_errors = self.stats.decode_errors.saturating_add(1);
                } else if matches!(
                    err,
                    crate::error::CameraError::Disconnected(_)
                        | crate::error::CameraError::StreamNotStarted
                ) {
                    self.streaming = false;
                }
                return Err(err);
            }
        };
        let frame = Frame::from_raw(raw);
        let seq = frame.sequence();
        let arrival_us = frame.host_arrival_timestamp_us();
        let metadata_valid = frame.width() > 0
            && frame.height() > 0
            && frame.width() <= limits.max_width
            && frame.height() <= limits.max_height
            && !matches!(frame.pixel_format(), PixelFormat::Other(_));

        #[cfg(feature = "turbojpeg")]
        let decode_res = {
            if frame.pixel_format() == PixelFormat::Mjpeg && self.decompressor.is_none() {
                match turbojpeg::Decompressor::new() {
                    Ok(dec) => self.decompressor = Some(dec),
                    Err(e) => {
                        self.stats.decode_errors = self.stats.decode_errors.saturating_add(1);
                        return Err(crate::error::CameraError::DecodeError(format!(
                            "turbojpeg init: {}",
                            e
                        )));
                    }
                }
            }
            crate::decode::decode_frame_with_limits_scratch(
                &frame,
                mat,
                limits,
                self.decompressor.as_mut(),
                Some(&mut self.mjpeg_scratch),
            )
        };

        #[cfg(not(feature = "turbojpeg"))]
        let decode_res = crate::decode::decode_frame_with_limits_scratch(
            &frame,
            mat,
            limits,
            None,
            Some(&mut self.mjpeg_scratch),
        );

        if let Err(err) = decode_res {
            // Only synchronize resolved geometry/format and advance `last_sequence` on payload
            // decode errors when the frame header carries valid, within-limits metadata and a
            // non-sentinel sequence number; malformed headers (e.g. 0x0, u32::MAX, Other(_),
            // or seq == u64::MAX) must never pollute `self.config` or saturate `frames_dropped`.
            if metadata_valid {
                sync_resolved_from_frame(&mut self.config, &mut self.streaming, &frame);
                if seq < u64::MAX {
                    record_frame_stats(&mut self.stats, seq, arrival_us, false);
                }
            }
            self.stats.decode_errors = self.stats.decode_errors.saturating_add(1);
            #[cfg(feature = "tracing")]
            tracing::warn!(device = %self.device_id, %err, "frame decode failed");
            return Err(err);
        }

        // Synchronize resolved geometry/format after validation and decoding succeed.
        sync_resolved_from_frame(&mut self.config, &mut self.streaming, &frame);
        record_frame_stats(&mut self.stats, seq, arrival_us, true);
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
    ///
    /// Direct lifecycle calls (`start()` / `stop()`) on the returned backend bypass [`Camera`]'s
    /// tracked [`Self::is_streaming`] state until synchronized again:
    /// - Prefer [`Self::stop`] over `backend_mut().stop()` so [`Self::is_streaming`] stays accurate
    ///   and [`Drop`] does not issue a redundant `backend.stop()`.
    /// - If `backend_mut().start()` is called after [`Self::stop`], [`Self::is_streaming`] remains
    ///   `false` until the next successful [`Self::next_frame`] or [`Self::read_decoded`] call
    ///   resynchronizes it to `true`.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

impl<B: CameraBackend> Drop for Camera<B> {
    fn drop(&mut self) {
        if self.streaming {
            let _ = self.backend.stop();
            self.streaming = false;
        }
    }
}

/// Synchronize [`Camera`]'s streaming state and resolved geometry/format from a dequeued frame.
fn sync_resolved_from_frame(config: &mut ResolvedConfig, streaming: &mut bool, frame: &Frame<'_>) {
    *streaming = true;
    config.width = frame.width();
    config.height = frame.height();
    config.pixel_format = frame.pixel_format();
}

/// Update cumulative delivery/drop counters from a newly dequeued frame.
fn record_frame_stats(
    stats: &mut StreamStats,
    sequence: u64,
    host_arrival_us: u64,
    delivered: bool,
) {
    if let Some(prev_seq) = stats.last_sequence {
        if let Some(gap) = sequence.checked_sub(prev_seq.saturating_add(1)) {
            if gap > 0 {
                stats.frames_dropped = stats.frames_dropped.saturating_add(gap);
            }
        }
    }
    if delivered {
        stats.frames_delivered = stats.frames_delivered.saturating_add(1);
        stats.last_host_arrival_us = host_arrival_us;
    }
    stats.last_sequence = Some(sequence);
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
