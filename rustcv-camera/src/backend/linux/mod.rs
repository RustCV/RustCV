//! Linux V4L2 camera backend implementing [`CameraBackend`] and [`CameraControls`].
//!
//! Talks directly to the kernel V4L2 driver via raw `ioctl` + zero-copy `mmap`, hardened with:
//! - `EINTR`-safe `ioctl` retries and `O_CLOEXEC` descriptors,
//! - `poll()` timeouts + `eventfd` external [`CancelHandle`] wakeups before `VIDIOC_DQBUF`,
//! - strict `index` and `bytesused` bounds validation,
//! - colorimetry (`V4L2_COLORSPACE_*`, `V4L2_QUANTIZATION_*`) propagation, and
//! - `/dev/video*` capture-node discovery with USB `bus_info` topology.

use std::fs;
use std::io;
use std::os::fd::RawFd;
use std::sync::{Arc, Mutex};
use std::time::Duration;

mod sys;
use sys as v4l2_sys;

use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::hal::{
    monotonic_now_us, CameraBackend, CameraControls, CameraMode, CancelHandle, ClockDomain,
    ColorRange, ColorSpace, DeviceInfo, PermissionStatus, RawFrame,
};
use crate::negotiate::{
    clamp_stepwise_dim, select_best_mode, FpsCapability, FrameRate, ModeCandidate, DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
};
use crate::pixel_format::PixelFormat;

// ─── MmapBuffer ─────────────────────────────────────────────────────────────

/// A single memory-mapped kernel buffer released via `munmap()` on drop.
struct MmapBuffer {
    ptr: *mut u8,
    length: usize,
}

// SAFETY: Kernel mmap buffers are accessed exclusively by the owning `V4l2Backend` thread.
unsafe impl Send for MmapBuffer {}

impl Drop for MmapBuffer {
    fn drop(&mut self) {
        v4l2_sys::munmap_buffer(self.ptr, self.length);
    }
}

// ─── Linux Device Discovery & Permissions ───────────────────────────────────

fn c_bytes_to_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
}

fn capture_buf_type(caps: &v4l2_sys_mit::v4l2_capability) -> Option<u32> {
    crate::backend::linux_helpers::capture_buf_type_for_caps(caps.capabilities, caps.device_caps)
}

fn map_open_error(device: &str, err: io::Error) -> CameraError {
    match err.raw_os_error() {
        Some(libc::EACCES | libc::EPERM) => CameraError::PermissionDenied(format!(
            "permission denied opening {device} (add user to the 'video' group or check udev rules)"
        )),
        Some(libc::ENOENT | libc::ENODEV) => {
            CameraError::DeviceNotFound(format!("camera device not found: {device}"))
        }
        Some(libc::EBUSY) => CameraError::DeviceBusy,
        _ => CameraError::Io(err),
    }
}

fn map_v4l2_colorspace(cs: u32) -> ColorSpace {
    match cs {
        // V4L2_COLORSPACE_SMPTE170M (1), V4L2_COLORSPACE_470_SYSTEM_M (5), BG (6), JPEG (7)
        1 | 5 | 6 | 7 => ColorSpace::Bt601,
        // V4L2_COLORSPACE_REC709 (3)
        3 => ColorSpace::Bt709,
        // V4L2_COLORSPACE_SRGB (8)
        8 => ColorSpace::Srgb,
        // V4L2_COLORSPACE_BT2020 (10)
        10 => ColorSpace::Bt2020,
        _ => ColorSpace::Unknown,
    }
}

fn map_v4l2_quantization(quant: u32, colorspace: u32, is_rgb: bool) -> ColorRange {
    match quant {
        // V4L2_QUANTIZATION_FULL_RANGE = 1
        1 => ColorRange::Full,
        // V4L2_QUANTIZATION_LIM_RANGE = 2
        2 => ColorRange::Limited,
        // V4L2_QUANTIZATION_DEFAULT = 0: follows kernel `V4L2_MAP_QUANTIZATION_DEFAULT`:
        // RGB defaults to Full (except BT.2020 = Limited); YUV defaults to Limited (except JPEG = Full).
        _ if is_rgb => {
            if colorspace == 10 {
                ColorRange::Limited
            } else {
                ColorRange::Full
            }
        }
        _ if colorspace == 7 => ColorRange::Full,
        _ => ColorRange::Limited,
    }
}

/// Enumerate all V4L2 video capture devices under `/dev/video*`.
pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
    let mut nodes: Vec<(u32, String)> = Vec::new();
    if let Ok(entries) = fs::read_dir("/dev") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if let Some(suffix) = name_str.strip_prefix("video") {
                if let Some(num) = crate::backend::linux_helpers::parse_canonical_u32(suffix) {
                    nodes.push((num, format!("/dev/{name_str}")));
                }
            }
        }
    }
    nodes.sort_by_key(|(num, _)| *num);

    let mut devices = Vec::new();
    for (dev_num, path) in nodes {
        let Ok(fd) = v4l2_sys::open_device(&path) else {
            continue;
        };
        let (caps, buf_type) = match v4l2_sys::query_capabilities(fd) {
            Ok(c) => match capture_buf_type(&c) {
                Some(bt) => (c, bt),
                None => {
                    v4l2_sys::close_fd(fd);
                    continue;
                }
            },
            Err(_) => {
                v4l2_sys::close_fd(fd);
                continue;
            }
        };

        let name = c_bytes_to_string(&caps.card);
        let bus = c_bytes_to_string(&caps.bus_info);
        let bus_info = if bus.is_empty() { None } else { Some(bus) };
        let supported_modes = enumerate_modes_for_fd(fd, buf_type);
        v4l2_sys::close_fd(fd);

        devices.push(DeviceInfo {
            index: dev_num,
            name,
            id: path,
            bus_info,
            supported_modes,
        });
    }

    Ok(devices)
}

/// Check Linux `/dev/video*` access permissions without modifying device state.
pub(crate) fn permission_status() -> PermissionStatus {
    let mut saw_any = false;
    let mut saw_denied = false;
    if let Ok(entries) = fs::read_dir("/dev") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str
                .strip_prefix("video")
                .is_some_and(|s| crate::backend::linux_helpers::parse_canonical_u32(s).is_some())
            {
                saw_any = true;
                let path = format!("/dev/{name_str}");
                match v4l2_sys::open_device(&path) {
                    Ok(fd) => {
                        v4l2_sys::close_fd(fd);
                        return PermissionStatus::Granted;
                    }
                    Err(e) if matches!(e.raw_os_error(), Some(libc::EACCES | libc::EPERM)) => {
                        saw_denied = true;
                    }
                    Err(_) => {}
                }
            }
        }
    }
    if saw_any && saw_denied {
        PermissionStatus::Denied
    } else {
        PermissionStatus::Granted
    }
}

fn fps_bounds_from_cap(fps_cap: &FpsCapability) -> (u32, u32) {
    match fps_cap {
        FpsCapability::Discrete(rates) if !rates.is_empty() => {
            let lo = rates.iter().map(|r| r.rounded_fps()).min().unwrap_or(0);
            let hi = rates.iter().map(|r| r.rounded_fps()).max().unwrap_or(0);
            (lo, hi)
        }
        FpsCapability::Range {
            min_milli_fps,
            max_milli_fps,
        } => (
            ((min_milli_fps + 500) / 1000) as u32,
            ((max_milli_fps + 500) / 1000) as u32,
        ),
        _ => (0, 0),
    }
}

fn enumerate_modes_for_fd(fd: RawFd, buf_type: u32) -> Vec<CameraMode> {
    use crate::backend::linux_helpers::{
        bounded_v4l2_enum, MAX_V4L2_ENUM_FORMATS, MAX_V4L2_ENUM_FRAME_SIZES,
    };
    use std::ops::ControlFlow;

    let mut modes = Vec::new();
    bounded_v4l2_enum(
        MAX_V4L2_ENUM_FORMATS,
        |fmt_idx| v4l2_sys::enum_formats(fd, buf_type, fmt_idx),
        |desc| {
            let pf = PixelFormat::from_fourcc(desc.pixelformat);
            bounded_v4l2_enum(
                MAX_V4L2_ENUM_FRAME_SIZES,
                |size_idx| v4l2_sys::enum_frame_sizes(fd, desc.pixelformat, size_idx),
                |size| match size.type_ {
                    1 => {
                        // SAFETY: `size.type_ == 1` selects `V4L2_FRMSIZE_TYPE_DISCRETE`.
                        let d = unsafe { &size.__bindgen_anon_1.discrete };
                        if d.width > 0 && d.height > 0 {
                            let fps_cap = V4l2Backend::enumerate_fps_for_mode(
                                fd,
                                desc.pixelformat,
                                d.width,
                                d.height,
                            );
                            let (min_fps, max_fps) = fps_bounds_from_cap(&fps_cap);
                            modes.push(CameraMode {
                                width: d.width,
                                height: d.height,
                                min_fps,
                                max_fps,
                                pixel_format: pf,
                            });
                        }
                        ControlFlow::Continue(())
                    }
                    2 | 3 => {
                        // SAFETY: `size.type_ == 2 | 3` selects `CONTINUOUS`/`STEPWISE`.
                        let sw = unsafe { &size.__bindgen_anon_1.stepwise };
                        for (w, h) in crate::backend::linux_helpers::synthesize_stepwise_resolutions(
                            sw.min_width,
                            sw.max_width,
                            sw.step_width,
                            sw.min_height,
                            sw.max_height,
                            sw.step_height,
                        ) {
                            let fps_cap =
                                V4l2Backend::enumerate_fps_for_mode(fd, desc.pixelformat, w, h);
                            let (min_fps, max_fps) = fps_bounds_from_cap(&fps_cap);
                            modes.push(CameraMode {
                                width: w,
                                height: h,
                                min_fps,
                                max_fps,
                                pixel_format: pf,
                            });
                        }
                        ControlFlow::Break(())
                    }
                    _ => ControlFlow::Break(()),
                },
            );
            ControlFlow::Continue(())
        },
    );
    modes
}

// ─── V4l2Backend ────────────────────────────────────────────────────────────

/// Linux V4L2 synchronous zero-copy capture backend.
pub struct V4l2Backend {
    fd: RawFd,
    buf_type: u32,
    /// Shared `eventfd` slot cleared before closing so cross-thread `CancelHandle` wakers stay safe.
    cancel_efd_slot: Arc<Mutex<Option<RawFd>>>,
    cancel_efd: RawFd,
    cancel: CancelHandle,
    buffers: Vec<MmapBuffer>,
    pending_queue: Option<usize>,
    width: u32,
    height: u32,
    bytes_per_line: usize,
    pixel_format: PixelFormat,
    color_space: ColorSpace,
    color_range: ColorRange,
    timeout: Option<Duration>,
    streaming: bool,
    ts_anchor: Option<(u64, u64)>,
}

impl Default for V4l2Backend {
    fn default() -> Self {
        Self::new()
    }
}

impl V4l2Backend {
    /// Create a new uninitialized V4L2 backend.
    pub fn new() -> Self {
        let cancel_efd = v4l2_sys::create_eventfd().unwrap_or(-1);
        let cancel_efd_slot = Arc::new(Mutex::new((cancel_efd >= 0).then_some(cancel_efd)));
        let cancel = CancelHandle::new();

        let wake_slot = Arc::clone(&cancel_efd_slot);
        cancel.register_waker(move || {
            if let Ok(guard) = wake_slot.lock() {
                if let Some(efd) = *guard {
                    v4l2_sys::signal_eventfd(efd);
                }
            }
        });

        Self {
            fd: -1,
            buf_type: v4l2_sys::V4L2_BUF_TYPE_VIDEO_CAPTURE,
            cancel_efd_slot,
            cancel_efd,
            cancel,
            buffers: Vec::new(),
            pending_queue: None,
            width: 0,
            height: 0,
            bytes_per_line: 0,
            pixel_format: PixelFormat::Mjpeg,
            color_space: ColorSpace::Unknown,
            color_range: ColorRange::Unknown,
            timeout: None,
            streaming: false,
            ts_anchor: None,
        }
    }

    fn release_device(&mut self) {
        if self.streaming {
            let _ = self.stop();
        }
        self.buffers.clear();
        self.pending_queue = None;
        if self.fd >= 0 {
            let _ = v4l2_sys::request_buffers(self.fd, self.buf_type, 0);
            v4l2_sys::close_fd(self.fd);
            self.fd = -1;
        }
        self.buf_type = v4l2_sys::V4L2_BUF_TYPE_VIDEO_CAPTURE;
    }

    fn enumerate_fps_for_mode(fd: RawFd, fourcc: u32, width: u32, height: u32) -> FpsCapability {
        use crate::backend::linux_helpers::{bounded_v4l2_enum, MAX_V4L2_ENUM_FRAME_INTERVALS};
        use std::ops::ControlFlow;

        let mut discrete_rates = Vec::new();
        let mut range_result: Option<FpsCapability> = None;

        bounded_v4l2_enum(
            MAX_V4L2_ENUM_FRAME_INTERVALS,
            |idx| v4l2_sys::enum_frame_intervals(fd, fourcc, width, height, idx),
            |ival| match ival.type_ {
                1 => {
                    // SAFETY: `ival.type_ == 1` selects `V4L2_FRMIVAL_TYPE_DISCRETE`.
                    let d = unsafe { ival.__bindgen_anon_1.discrete };
                    if let Some(rate) = FrameRate::from_v4l2_interval(d.numerator, d.denominator) {
                        discrete_rates.push(rate);
                    }
                    ControlFlow::Continue(())
                }
                2 | 3 => {
                    // SAFETY: `ival.type_ == 2 | 3` selects `CONTINUOUS`/`STEPWISE`.
                    let sw = unsafe { ival.__bindgen_anon_1.stepwise };
                    let max_fps =
                        FrameRate::from_v4l2_interval(sw.min.numerator, sw.min.denominator)
                            .map(FrameRate::milli_fps);
                    let min_fps =
                        FrameRate::from_v4l2_interval(sw.max.numerator, sw.max.denominator)
                            .map(FrameRate::milli_fps);
                    range_result = Some(match (min_fps, max_fps) {
                        (Some(min_milli_fps), Some(max_milli_fps)) => FpsCapability::Range {
                            min_milli_fps,
                            max_milli_fps,
                        },
                        (None, Some(max_milli_fps)) => FpsCapability::Range {
                            min_milli_fps: max_milli_fps,
                            max_milli_fps,
                        },
                        _ => FpsCapability::Unknown,
                    });
                    ControlFlow::Break(())
                }
                _ => ControlFlow::Break(()),
            },
        );

        if let Some(cap) = range_result {
            return cap;
        }
        if discrete_rates.is_empty() {
            FpsCapability::Unknown
        } else {
            FpsCapability::Discrete(discrete_rates)
        }
    }

    fn negotiate_format(
        &mut self,
        config: &CameraConfig,
    ) -> Result<(ResolvedConfig, Option<FrameRate>)> {
        use crate::backend::linux_helpers::{
            bounded_v4l2_enum, MAX_V4L2_ENUM_FORMATS, MAX_V4L2_ENUM_FRAME_SIZES,
        };
        use std::ops::ControlFlow;

        let fd = self.fd;
        let buf_type = self.buf_type;
        let target_w = config.requested_width().unwrap_or(DEFAULT_WIDTH);
        let target_h = config.requested_height().unwrap_or(DEFAULT_HEIGHT);

        let mut candidates = Vec::new();
        bounded_v4l2_enum(
            MAX_V4L2_ENUM_FORMATS,
            |fmt_idx| v4l2_sys::enum_formats(fd, buf_type, fmt_idx),
            |desc| {
                let pf = PixelFormat::from_fourcc(desc.pixelformat);
                if let Some(req_pf) = config.requested_pixel_format() {
                    if pf != req_pf {
                        return ControlFlow::Continue(());
                    }
                } else if matches!(pf, PixelFormat::Other(_)) {
                    return ControlFlow::Continue(());
                }

                bounded_v4l2_enum(
                    MAX_V4L2_ENUM_FRAME_SIZES,
                    |size_idx| v4l2_sys::enum_frame_sizes(fd, desc.pixelformat, size_idx),
                    |size| match size.type_ {
                        1 => {
                            // SAFETY: `size.type_ == 1` selects `discrete`.
                            let discrete = unsafe { &size.__bindgen_anon_1.discrete };
                            if discrete.width > 0 && discrete.height > 0 {
                                let fps_caps = Self::enumerate_fps_for_mode(
                                    fd,
                                    desc.pixelformat,
                                    discrete.width,
                                    discrete.height,
                                );
                                candidates.push(ModeCandidate {
                                    index: candidates.len(),
                                    pixel_format: pf,
                                    width: discrete.width,
                                    height: discrete.height,
                                    fps_caps,
                                });
                            }
                            ControlFlow::Continue(())
                        }
                        2 | 3 => {
                            // SAFETY: `size.type_ == 2 | 3` selects `stepwise`.
                            let sw = unsafe { &size.__bindgen_anon_1.stepwise };
                            let w = clamp_stepwise_dim(
                                target_w,
                                sw.min_width,
                                sw.max_width,
                                sw.step_width,
                            );
                            let h = clamp_stepwise_dim(
                                target_h,
                                sw.min_height,
                                sw.max_height,
                                sw.step_height,
                            );
                            if w > 0 && h > 0 {
                                let fps_caps =
                                    Self::enumerate_fps_for_mode(fd, desc.pixelformat, w, h);
                                candidates.push(ModeCandidate {
                                    index: candidates.len(),
                                    pixel_format: pf,
                                    width: w,
                                    height: h,
                                    fps_caps,
                                });
                            }
                            ControlFlow::Break(())
                        }
                        _ => ControlFlow::Break(()),
                    },
                );
                ControlFlow::Continue(())
            },
        );

        let selected = select_best_mode(&candidates, config, cfg!(feature = "turbojpeg"))?;

        let applied = v4l2_sys::set_format(
            fd,
            buf_type,
            selected.width,
            selected.height,
            selected.pixel_format.to_fourcc(),
        )?;
        self.width = applied.width;
        self.height = applied.height;
        self.bytes_per_line = applied.bytes_per_line;
        self.pixel_format = PixelFormat::from_fourcc(applied.pixelformat);
        crate::backend::linux_helpers::validate_applied_pixel_format(
            config.requested_pixel_format(),
            self.pixel_format,
        )?;
        let is_rgb = matches!(
            self.pixel_format,
            PixelFormat::Bgr24 | PixelFormat::Rgb24 | PixelFormat::Bgra32
        );
        self.color_space = map_v4l2_colorspace(applied.colorspace);
        self.color_range = map_v4l2_quantization(applied.quantization, applied.colorspace, is_rgb);

        let exact_rate = if self.width == selected.width
            && self.height == selected.height
            && self.pixel_format == selected.pixel_format
        {
            selected.exact_rate
        } else {
            None
        };

        Ok((
            ResolvedConfig {
                width: self.width,
                height: self.height,
                fps: selected.target_fps,
                pixel_format: self.pixel_format,
                buffer_count: config.requested_buffer_count(),
            },
            exact_rate,
        ))
    }

    fn allocate_buffers(&mut self, count: u32) -> Result<()> {
        let req = v4l2_sys::request_buffers(self.fd, self.buf_type, count)?;
        let actual_count = req.count;

        if actual_count < 2 {
            return Err(CameraError::BufferAllocationFailed);
        }

        let mut buffers = Vec::with_capacity(actual_count as usize);
        for i in 0..actual_count {
            let (length, offset) = v4l2_sys::query_buffer_mmap(self.fd, self.buf_type, i)?;
            let ptr = v4l2_sys::mmap_buffer(self.fd, length, offset)?;
            buffers.push(MmapBuffer { ptr, length });
        }

        self.buffers = buffers;
        Ok(())
    }
}

impl CameraBackend for V4l2Backend {
    fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        self.release_device();
        self.cancel.reset();
        v4l2_sys::drain_eventfd(self.cancel_efd);
        self.timeout = config.timeout_duration();

        let path = crate::backend::linux_helpers::resolve_v4l2_device_path(device)?;

        let (fd, buf_type) = crate::backend::linux_helpers::open_and_query_caps_with(
            || v4l2_sys::open_device(&path).map_err(|e| map_open_error(&path, e)),
            |opened_fd| {
                let caps = v4l2_sys::query_capabilities(opened_fd)?;
                Ok(capture_buf_type(&caps))
            },
            v4l2_sys::close_fd,
        )?;
        self.fd = fd;
        self.buf_type = buf_type;

        let (mut resolved, negotiated_rate) = match self.negotiate_format(config) {
            Ok(v) => v,
            Err(e) => {
                self.release_device();
                return Err(e);
            }
        };

        let parm_result = if let Some(rate) = negotiated_rate {
            let (sec_num, sec_den) = rate.to_v4l2_interval();
            v4l2_sys::set_frame_interval(fd, buf_type, sec_num, sec_den)
        } else {
            v4l2_sys::set_fps(fd, buf_type, resolved.fps)
        };
        let applied_parm = parm_result.or_else(|_| v4l2_sys::get_fps_parm(fd, buf_type));
        if let Ok(parm) = applied_parm {
            // SAFETY: `parm.type_` is a capture buffer type, selecting `parm.capture`.
            let tpf = unsafe { parm.parm.capture.timeperframe };
            if let Some(rate) = FrameRate::from_v4l2_interval(tpf.numerator, tpf.denominator) {
                resolved.fps = rate.rounded_fps();
            }
        }

        // Disable dynamic framerate in low light so frame pacing stays deterministic.
        let _ = v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0);

        if let Err(e) = self.allocate_buffers(config.requested_buffer_count()) {
            self.release_device();
            return Err(e);
        }
        resolved.buffer_count = self.buffers.len() as u32;

        Ok(resolved)
    }

    fn start(&mut self) -> Result<()> {
        if self.streaming {
            return Ok(());
        }
        if self.fd < 0 || self.buffers.is_empty() {
            return Err(CameraError::StreamNotStarted);
        }
        self.cancel.reset();
        self.ts_anchor = None;
        v4l2_sys::drain_eventfd(self.cancel_efd);

        for i in 0..self.buffers.len() {
            if let Err(e) = v4l2_sys::queue_buffer(self.fd, self.buf_type, i as u32) {
                let _ = v4l2_sys::stream_off(self.fd, self.buf_type);
                return Err(e.into());
            }
        }
        if let Err(e) = v4l2_sys::stream_on(self.fd, self.buf_type) {
            let _ = v4l2_sys::stream_off(self.fd, self.buf_type);
            return Err(e.into());
        }
        self.streaming = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if !self.streaming {
            return Ok(());
        }
        let _ = v4l2_sys::stream_off(self.fd, self.buf_type);
        self.streaming = false;
        self.pending_queue = None;
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        if !self.streaming || self.fd < 0 {
            return Err(CameraError::StreamNotStarted);
        }
        if self.cancel.is_cancelled() {
            return Err(CameraError::Cancelled);
        }

        let fd = self.fd;
        let buf_type = self.buf_type;
        crate::backend::linux_helpers::requeue_pending_buffer(
            &mut self.pending_queue,
            &mut self.streaming,
            libc::ENODEV,
            |idx| v4l2_sys::queue_buffer(fd, buf_type, idx),
        )?;

        // Poll non-blocking device readability alongside cancellation eventfd and configured
        // timeout, retrying `EAGAIN`/`WouldBlock` from `VIDIOC_DQBUF` against a shared deadline.
        let cancel_efd = self.cancel_efd;
        let timeout = self.timeout;
        let cancel = &self.cancel;
        let v4l2_buf = crate::backend::linux_helpers::dequeue_with_poll_and_eagain(
            timeout,
            libc::ENODEV,
            &mut self.streaming,
            || cancel.is_cancelled(),
            |rem| {
                v4l2_sys::poll_readable(fd, cancel_efd, rem).map(|outcome| match outcome {
                    v4l2_sys::PollOutcome::Ready => {
                        crate::backend::linux_helpers::LinuxPollOutcome::Ready
                    }
                    v4l2_sys::PollOutcome::Timeout => {
                        crate::backend::linux_helpers::LinuxPollOutcome::Timeout
                    }
                    v4l2_sys::PollOutcome::Cancelled => {
                        crate::backend::linux_helpers::LinuxPollOutcome::Cancelled
                    }
                    v4l2_sys::PollOutcome::Disconnected => {
                        crate::backend::linux_helpers::LinuxPollOutcome::Disconnected
                    }
                })
            },
            || v4l2_sys::dequeue_buffer_info(fd, buf_type),
        )?;
        let host_arrival = monotonic_now_us();

        let index = v4l2_buf.index as usize;
        let bytesused = v4l2_buf.bytesused as usize;
        let data_offset = v4l2_buf.data_offset as usize;
        if index >= self.buffers.len() {
            return Err(CameraError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "V4L2 driver returned out-of-range buffer index {index} (allocated {})",
                    self.buffers.len()
                ),
            )));
        }

        let buf = &self.buffers[index];
        if (v4l2_buf.flags & v4l2_sys::V4L2_BUF_FLAG_ERROR) != 0
            || bytesused == 0
            || data_offset >= bytesused
        {
            if let Err(e) = v4l2_sys::queue_buffer(self.fd, self.buf_type, index as u32) {
                if e.raw_os_error() == Some(libc::ENODEV) {
                    self.streaming = false;
                    return Err(CameraError::Disconnected(
                        "V4L2 device disconnected".to_string(),
                    ));
                }
                self.pending_queue = Some(index);
            }
            return Err(CameraError::DecodeError(format!(
                "V4L2 driver flagged corrupt/empty frame (flags=0x{:x}, bytesused={bytesused}, data_offset={data_offset})",
                v4l2_buf.flags
            )));
        }
        if bytesused > buf.length {
            if let Err(e) = v4l2_sys::queue_buffer(self.fd, self.buf_type, index as u32) {
                if e.raw_os_error() == Some(libc::ENODEV) {
                    self.streaming = false;
                    return Err(CameraError::Disconnected(
                        "V4L2 device disconnected".to_string(),
                    ));
                }
                self.pending_queue = Some(index);
            }
            return Err(CameraError::DecodeError(format!(
                "V4L2 bytesused ({bytesused}) exceeds mapped buffer length ({})",
                buf.length
            )));
        }

        self.pending_queue = Some(index);

        // SAFETY: `index < self.buffers.len()`, `data_offset < bytesused <= buf.length`, and
        // `buf.ptr` remains mapped and exclusively owned by userspace until re-queued on next `dequeue()`.
        let data = unsafe {
            std::slice::from_raw_parts(buf.ptr.add(data_offset), bytesused - data_offset)
        };

        let raw_ts_us = (v4l2_buf.tv_sec.max(0) as u64)
            .saturating_mul(1_000_000)
            .saturating_add(v4l2_buf.tv_usec.max(0) as u64);
        let ts_type = v4l2_buf.flags & v4l2_sys::V4L2_BUF_FLAG_TIMESTAMP_MASK;
        let (sensor_ts_us, clock_domain) =
            if ts_type == v4l2_sys::V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC && raw_ts_us > 0 {
                let (raw0, host0) = *self.ts_anchor.get_or_insert((raw_ts_us, host_arrival));
                (
                    host0.saturating_add(raw_ts_us.saturating_sub(raw0)),
                    ClockDomain::StreamRelative,
                )
            } else {
                (host_arrival, ClockDomain::Unknown)
            };

        Ok(RawFrame {
            index,
            data,
            width: self.width,
            height: self.height,
            stride: self.bytes_per_line,
            pixel_format: self.pixel_format,
            sequence: u64::from(v4l2_buf.sequence),
            sensor_timestamp_us: sensor_ts_us,
            host_arrival_timestamp_us: host_arrival,
            clock_domain,
            color_space: self.color_space,
            color_range: self.color_range,
            metadata: None,
        })
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.cancel.clone())
    }

    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        if self.fd >= 0 {
            Some(self)
        } else {
            None
        }
    }
}

const V4L2_CTRL_FLAG_DISABLED: u32 = 0x0001;

fn map_ctrl_err(name: &str, err: io::Error) -> CameraError {
    match err.raw_os_error() {
        Some(libc::EINVAL | libc::ENOTTY | libc::EOPNOTSUPP | libc::EACCES) => {
            CameraError::ControlNotSupported(format!("V4L2 control '{name}' unsupported: {err}"))
        }
        _ => CameraError::Io(err),
    }
}

impl CameraControls for V4l2Backend {
    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        if enabled {
            v4l2_sys::set_control(
                self.fd,
                v4l2_sys::V4L2_CID_EXPOSURE_AUTO,
                v4l2_sys::V4L2_EXPOSURE_APERTURE_PRIORITY,
            )
            .or_else(|_| {
                v4l2_sys::set_control(
                    self.fd,
                    v4l2_sys::V4L2_CID_EXPOSURE_AUTO,
                    v4l2_sys::V4L2_EXPOSURE_AUTO,
                )
            })
            .map_err(|e| map_ctrl_err("auto_exposure", e))
        } else {
            v4l2_sys::set_control(
                self.fd,
                v4l2_sys::V4L2_CID_EXPOSURE_AUTO,
                v4l2_sys::V4L2_EXPOSURE_MANUAL,
            )
            .map_err(|e| map_ctrl_err("auto_exposure", e))
        }
    }

    fn auto_exposure(&self) -> Result<bool> {
        let val = v4l2_sys::get_control(self.fd, v4l2_sys::V4L2_CID_EXPOSURE_AUTO)
            .map_err(|e| map_ctrl_err("auto_exposure", e))?;
        Ok(val != v4l2_sys::V4L2_EXPOSURE_MANUAL)
    }

    fn set_exposure_us(&mut self, exposure_us: u32) -> Result<()> {
        let fd = self.fd;
        crate::backend::control_helpers::set_v4l2_manual_control_safe(
            || {
                let qc = v4l2_sys::query_control(fd, v4l2_sys::V4L2_CID_EXPOSURE_ABSOLUTE)
                    .map_err(|e| map_ctrl_err("exposure_us", e))?;
                Ok((
                    qc.minimum,
                    qc.maximum,
                    qc.step,
                    (qc.flags & V4L2_CTRL_FLAG_DISABLED) != 0,
                ))
            },
            || v4l2_sys::get_control(fd, v4l2_sys::V4L2_CID_EXPOSURE_AUTO).ok(),
            |mode| {
                v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_EXPOSURE_AUTO, mode)
                    .map_err(|e| map_ctrl_err("auto_exposure", e))
            },
            |min, max, step| {
                // V4L2_CID_EXPOSURE_ABSOLUTE uses 100-microsecond units.
                let target =
                    crate::backend::control_helpers::exposure_us_to_v4l2_units(exposure_us);
                let units = crate::backend::control_helpers::snap_clamped_control_value(
                    target, min, max, step,
                );
                v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_EXPOSURE_ABSOLUTE, units)
                    .map_err(|e| map_ctrl_err("exposure_us", e))
            },
            v4l2_sys::V4L2_EXPOSURE_MANUAL,
        )
    }

    fn exposure_us(&self) -> Result<u32> {
        let units = v4l2_sys::get_control(self.fd, v4l2_sys::V4L2_CID_EXPOSURE_ABSOLUTE)
            .map_err(|e| map_ctrl_err("exposure_us", e))?;
        Ok((units.max(0) as u32).saturating_mul(100))
    }

    fn set_gain(&mut self, gain: f32) -> Result<()> {
        let qc = v4l2_sys::query_control(self.fd, v4l2_sys::V4L2_CID_GAIN)
            .map_err(|e| map_ctrl_err("gain", e))?;
        if (qc.flags & V4L2_CTRL_FLAG_DISABLED) != 0 {
            return Err(CameraError::ControlNotSupported(
                "V4L2 control 'gain' is disabled".to_string(),
            ));
        }
        let raw = crate::backend::control_helpers::snap_normalized_control_value(
            gain, qc.minimum, qc.maximum, qc.step,
        );
        v4l2_sys::set_control(self.fd, v4l2_sys::V4L2_CID_GAIN, raw)
            .map_err(|e| map_ctrl_err("gain", e))
    }

    fn gain(&self) -> Result<f32> {
        let qc = v4l2_sys::query_control(self.fd, v4l2_sys::V4L2_CID_GAIN)
            .map_err(|e| map_ctrl_err("gain", e))?;
        let raw = v4l2_sys::get_control(self.fd, v4l2_sys::V4L2_CID_GAIN)
            .map_err(|e| map_ctrl_err("gain", e))?;
        let span = (i64::from(qc.maximum) - i64::from(qc.minimum)).max(1) as f64;
        let offset = (i64::from(raw) - i64::from(qc.minimum)) as f64;
        Ok((offset / span).clamp(0.0, 1.0) as f32)
    }

    fn set_auto_focus(&mut self, enabled: bool) -> Result<()> {
        v4l2_sys::set_control(self.fd, v4l2_sys::V4L2_CID_FOCUS_AUTO, i32::from(enabled))
            .map_err(|e| map_ctrl_err("auto_focus", e))
    }

    fn set_focus(&mut self, focus: f32) -> Result<()> {
        let fd = self.fd;
        crate::backend::control_helpers::set_v4l2_manual_control_safe(
            || {
                let qc = v4l2_sys::query_control(fd, v4l2_sys::V4L2_CID_FOCUS_ABSOLUTE)
                    .map_err(|e| map_ctrl_err("focus", e))?;
                Ok((
                    qc.minimum,
                    qc.maximum,
                    qc.step,
                    (qc.flags & V4L2_CTRL_FLAG_DISABLED) != 0,
                ))
            },
            || v4l2_sys::get_control(fd, v4l2_sys::V4L2_CID_FOCUS_AUTO).ok(),
            |mode| {
                v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_FOCUS_AUTO, mode)
                    .map_err(|e| map_ctrl_err("auto_focus", e))
            },
            |min, max, step| {
                let raw = crate::backend::control_helpers::snap_normalized_control_value(
                    focus, min, max, step,
                );
                v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_FOCUS_ABSOLUTE, raw)
                    .map_err(|e| map_ctrl_err("focus", e))
            },
            0,
        )
    }

    fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
        v4l2_sys::set_control(
            self.fd,
            v4l2_sys::V4L2_CID_AUTO_WHITE_BALANCE,
            i32::from(enabled),
        )
        .map_err(|e| map_ctrl_err("auto_white_balance", e))
    }

    fn set_white_balance_kelvin(&mut self, kelvin: u32) -> Result<()> {
        let fd = self.fd;
        crate::backend::control_helpers::set_v4l2_manual_control_safe(
            || {
                let qc = v4l2_sys::query_control(fd, v4l2_sys::V4L2_CID_WHITE_BALANCE_TEMPERATURE)
                    .map_err(|e| map_ctrl_err("white_balance_kelvin", e))?;
                Ok((
                    qc.minimum,
                    qc.maximum,
                    qc.step,
                    (qc.flags & V4L2_CTRL_FLAG_DISABLED) != 0,
                ))
            },
            || v4l2_sys::get_control(fd, v4l2_sys::V4L2_CID_AUTO_WHITE_BALANCE).ok(),
            |mode| {
                v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_AUTO_WHITE_BALANCE, mode)
                    .map_err(|e| map_ctrl_err("auto_white_balance", e))
            },
            |min, max, step| {
                let raw = crate::backend::control_helpers::snap_clamped_control_value(
                    i64::from(kelvin),
                    min,
                    max,
                    step,
                );
                v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_WHITE_BALANCE_TEMPERATURE, raw)
                    .map_err(|e| map_ctrl_err("white_balance_kelvin", e))
            },
            0,
        )
    }
}

impl Drop for V4l2Backend {
    fn drop(&mut self) {
        self.release_device();
        if let Ok(mut guard) = self.cancel_efd_slot.lock() {
            *guard = None;
        }
        v4l2_sys::close_fd(self.cancel_efd);
        self.cancel_efd = -1;
    }
}
