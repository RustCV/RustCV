//! macOS AVFoundation camera backend implementing [`CameraBackend`] and [`CameraControls`].
//!
//! Wraps the Objective-C bridge (`bridge.m`) via FFI.
//!
//! # macOS Privacy Notice
//! Applications accessing cameras on macOS must include `NSCameraUsageDescription` in their
//! `Info.plist` bundle (or run inside a terminal that has been granted camera permission in
//! System Settings → Privacy & Security → Camera). Use [`crate::Camera::permission_status`]
//! and [`crate::Camera::request_permission`] for non-blocking pre-flight checks.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::config::{CameraConfig, FrameDecodeLimits, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::hal::{
    monotonic_now_us, CameraBackend, CameraControls, CameraMode, CancelHandle, ClockDomain,
    ColorRange, ColorSpace, DeviceInfo, FrameMetadata, PermissionStatus, RawFrame,
};
use crate::pixel_format::PixelFormat;

// ─── FFI declarations ────────────────────────────────────────────────────────

mod sys {
    use std::os::raw::{c_char, c_int, c_uint};

    #[repr(C)]
    pub struct AvfCameraOpaque {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct AvfModeInfo {
        pub width: u32,
        pub height: u32,
        pub min_fps: u32,
        pub max_fps: u32,
    }

    #[repr(C)]
    pub struct AvfDeviceInfo {
        pub index: u32,
        pub name: *mut c_char,
        pub unique_id: *mut c_char,
        pub model_id: *mut c_char,
        pub modes: *mut AvfModeInfo,
        pub mode_count: u32,
    }

    #[repr(C)]
    pub struct AvfDeviceList {
        pub devices: *mut AvfDeviceInfo,
        pub count: u32,
    }

    extern "C" {
        pub fn avf_permission_status() -> c_int;
        pub fn avf_request_permission() -> c_int;
        #[allow(dead_code)]
        pub fn avf_request_permission_timeout(timeout_ms: u64) -> c_int;
        pub fn avf_list_devices(out_list: *mut AvfDeviceList) -> c_int;
        pub fn avf_free_device_list(list: *mut AvfDeviceList);

        pub fn avf_camera_open_by_id(
            device_id: *const c_char,
            width: c_uint,
            height: c_uint,
            fps: c_uint,
            max_width: c_uint,
            max_height: c_uint,
            max_source_bytes: u64,
            actual_width: *mut c_uint,
            actual_height: *mut c_uint,
            actual_fps: *mut c_uint,
            out_cam: *mut *mut AvfCameraOpaque,
        ) -> c_int;

        pub fn avf_camera_start(cam: *mut AvfCameraOpaque) -> c_int;
        pub fn avf_camera_stop(cam: *mut AvfCameraOpaque);
        pub fn avf_camera_cancel(cam: *mut AvfCameraOpaque);
        pub fn avf_camera_reset_cancel(cam: *mut AvfCameraOpaque);

        pub fn avf_camera_dequeue_timeout(
            cam: *mut AvfCameraOpaque,
            timeout_ms: i64,
            buf: *mut u8,
            buf_cap: c_uint,
            out_len: *mut c_uint,
            out_width: *mut c_uint,
            out_height: *mut c_uint,
            out_seq: *mut u64,
            out_ts_us: *mut u64,
            out_exposure_us: *mut u64,
        ) -> c_int;

        pub fn avf_set_auto_exposure(cam: *mut AvfCameraOpaque, enabled: c_int) -> c_int;
        pub fn avf_get_auto_exposure(cam: *mut AvfCameraOpaque, out_enabled: *mut c_int) -> c_int;
        pub fn avf_set_exposure_us(cam: *mut AvfCameraOpaque, exposure_us: u32) -> c_int;
        pub fn avf_get_exposure_us(cam: *mut AvfCameraOpaque, out_exposure_us: *mut u32) -> c_int;
        pub fn avf_set_auto_focus(cam: *mut AvfCameraOpaque, enabled: c_int) -> c_int;
        pub fn avf_set_auto_white_balance(cam: *mut AvfCameraOpaque, enabled: c_int) -> c_int;

        pub fn avf_camera_free(cam: *mut AvfCameraOpaque);
    }
}

const AVF_OK: c_int = 0;
const AVF_ERR_PERMISSION: c_int = -1;
const AVF_ERR_DEVICE_NOT_FOUND: c_int = -2;
const AVF_ERR_SESSION: c_int = -3;
const AVF_ERR_STOPPED: c_int = -4;
const AVF_ERR_TIMEOUT: c_int = -5;
const AVF_ERR_CANCELLED: c_int = -6;
const AVF_ERR_CONTROL_UNSUPPORTED: c_int = -7;
const AVF_ERR_DISCONNECTED: c_int = -8;
const AVF_ERR_LIMIT: c_int = -9;

const AVF_PERM_GRANTED: c_int = 0;
const AVF_PERM_DENIED: c_int = 1;
const AVF_PERM_NOT_DETERMINED: c_int = 2;
const AVF_PERM_RESTRICTED: c_int = 3;

fn map_perm(code: c_int) -> PermissionStatus {
    match code {
        AVF_PERM_GRANTED => PermissionStatus::Granted,
        AVF_PERM_NOT_DETERMINED => PermissionStatus::NotDetermined,
        AVF_PERM_RESTRICTED => PermissionStatus::Restricted,
        AVF_PERM_DENIED => PermissionStatus::Denied,
        _ => PermissionStatus::Denied,
    }
}

/// Query macOS camera privacy authorization status without prompting.
pub(crate) fn permission_status() -> PermissionStatus {
    // SAFETY: `avf_permission_status` calls a thread-safe Foundation/AVFoundation query.
    map_perm(unsafe { sys::avf_permission_status() })
}

/// Request macOS camera privacy authorization if currently undetermined, waiting up to the
/// bridge's bounded timeout (`AVF_PERMISSION_TIMEOUT_MS`).
pub(crate) fn request_permission() -> PermissionStatus {
    // SAFETY: `avf_request_permission` delegates to `avf_request_permission_timeout` with a
    // bounded dispatch semaphore wait, returning the current status on response or timeout.
    map_perm(unsafe { sys::avf_request_permission() })
}

/// Enumerate all AVFoundation video devices sorted deterministically by `uniqueID`.
pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
    let mut raw_list = sys::AvfDeviceList {
        devices: std::ptr::null_mut(),
        count: 0,
    };
    // SAFETY: `raw_list` is a valid out-pointer; memory is freed unconditionally below.
    let rc = unsafe { sys::avf_list_devices(&mut raw_list) };
    if rc != AVF_OK {
        return Err(CameraError::Io(std::io::Error::other(format!(
            "AVFoundation device enumeration failed (code {rc})"
        ))));
    }

    let mut out = Vec::with_capacity(raw_list.count as usize);
    if !raw_list.devices.is_null() && raw_list.count > 0 {
        // SAFETY: `avf_list_devices` allocated `raw_list.count` contiguous entries.
        let devs = unsafe { std::slice::from_raw_parts(raw_list.devices, raw_list.count as usize) };
        for d in devs {
            // SAFETY: Strings were allocated via `strdup` in `avf_list_devices` and remain valid until `avf_free_device_list`.
            let name = unsafe { ptr_to_string(d.name) };
            // SAFETY: See above.
            let id = unsafe { ptr_to_string(d.unique_id) };
            // SAFETY: See above.
            let model = unsafe { ptr_to_string(d.model_id) };
            let bus_info = if model.is_empty() { None } else { Some(model) };

            let mut supported_modes = Vec::new();
            if !d.modes.is_null() && d.mode_count > 0 {
                // SAFETY: `d.modes` points to `d.mode_count` valid `AvfModeInfo` items.
                let modes = unsafe { std::slice::from_raw_parts(d.modes, d.mode_count as usize) };
                for m in modes {
                    let mode = CameraMode {
                        width: m.width,
                        height: m.height,
                        min_fps: m.min_fps,
                        max_fps: m.max_fps,
                        pixel_format: PixelFormat::Bgra32,
                    };
                    if !supported_modes.contains(&mode) {
                        supported_modes.push(mode);
                    }
                }
            }

            out.push(DeviceInfo {
                index: d.index,
                name,
                id,
                bus_info,
                supported_modes,
            });
        }
    }

    // SAFETY: `raw_list` was populated by `avf_list_devices` and is never used afterwards.
    unsafe { sys::avf_free_device_list(&mut raw_list) };
    Ok(out)
}

unsafe fn ptr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

/// Synchronized raw pointer wrapper allowing [`CancelHandle`] wakers to signal
/// `avf_camera_cancel` safely without ever racing with `avf_camera_free`.
struct CancelPtr(*mut sys::AvfCameraOpaque);

// SAFETY: `avf_camera_cancel` only locks `cam->mutex` and broadcasts `cam->cond`.
unsafe impl Send for CancelPtr {}

// ─── AvfBackend ──────────────────────────────────────────────────────────────

/// macOS AVFoundation camera capture backend.
pub struct AvfBackend {
    /// Opaque ObjC session handle (`null` before `open()`).
    cam: *mut sys::AvfCameraOpaque,
    /// Shared pointer cleared before `avf_camera_free` so cross-thread cancel wakers stay safe.
    cancel_ptr: Arc<Mutex<Option<CancelPtr>>>,
    /// Reusable cancellation handle wired to `avf_camera_cancel`.
    cancel: CancelHandle,
    /// Configured dequeue timeout (`None` = block indefinitely).
    timeout: Option<Duration>,
    /// Reusable BGRA32 staging buffer borrowed by returned [`RawFrame`]s.
    frame_buf: Vec<u8>,
    /// Decode limits from the active `open()` configuration (enforced on dequeue metadata).
    decode_limits: FrameDecodeLimits,
    /// Per-stream `(raw_pts_us, host_arrival_us)` anchor normalizing PTS onto process epoch.
    ts_anchor: Option<(u64, u64)>,
}

// SAFETY: `cam` is owned exclusively by `AvfBackend`; cross-thread cancel synchronizes via `cancel_ptr`.
unsafe impl Send for AvfBackend {}

impl Default for AvfBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl AvfBackend {
    /// Create a new uninitialized AVFoundation backend.
    pub fn new() -> Self {
        let cancel_ptr: Arc<Mutex<Option<CancelPtr>>> = Arc::new(Mutex::new(None));
        let cancel = CancelHandle::new();

        let wake_ptr = Arc::clone(&cancel_ptr);
        cancel.register_waker(move || {
            if let Ok(guard) = wake_ptr.lock() {
                if let Some(ref ptr) = *guard {
                    // SAFETY: `cancel_ptr` is cleared under this mutex prior to `avf_camera_free`.
                    unsafe { sys::avf_camera_cancel(ptr.0) };
                }
            }
        });

        Self {
            cam: std::ptr::null_mut(),
            cancel_ptr,
            cancel,
            timeout: None,
            frame_buf: Vec::new(),
            decode_limits: FrameDecodeLimits::default(),
            ts_anchor: None,
        }
    }

    fn release_current(&mut self) {
        if !self.cam.is_null() {
            // Clear `cancel_ptr` under lock before freeing `cam` to prevent use-after-free.
            if let Ok(mut guard) = self.cancel_ptr.lock() {
                *guard = None;
            }
            // SAFETY: `self.cam` is a live handle created by `avf_camera_open_by_id`.
            unsafe {
                sys::avf_camera_stop(self.cam);
                sys::avf_camera_free(self.cam);
            }
            self.cam = std::ptr::null_mut();
        }
    }
}

/// Return packed BGRA32 bytes within decode limits and the bridge's 32-bit capacity.
fn validate_bgra_dimensions(width: u32, height: u32, limits: FrameDecodeLimits) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(CameraError::DecodeError(format!(
            "invalid zero frame dimensions: {width}x{height}"
        )));
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(CameraError::DecodeError(format!(
            "frame dimensions {width}x{height} exceed decode limit {}x{}",
            limits.max_width, limits.max_height
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    // The bridge stores buffer capacities in uint32_t.
    if pixels > u64::from(u32::MAX / 4) {
        return Err(CameraError::DecodeError(format!(
            "BGRA32 buffer size for {width}x{height} exceeds bridge limit"
        )));
    }
    let bytes = (pixels * 4) as usize;
    let native_budget = native_bgra_budget_bytes(limits);
    if bytes > native_budget {
        return Err(CameraError::DecodeError(format!(
            "BGRA32 buffer size ({bytes} bytes) exceeds native buffer budget ({native_budget} bytes derived from max_output_bytes={})",
            limits.max_output_bytes
        )));
    }
    Ok(bytes)
}

/// Per-buffer native BGRA32 ceiling derived from the documented BGR24 output budget.
fn native_bgra_budget_bytes(limits: FrameDecodeLimits) -> usize {
    limits.max_output_bytes.saturating_div(3).saturating_mul(4)
}

impl AvfBackend {
    fn open_inner(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        // AVFoundation delivers CoreVideo-converted packed BGRA32 frames to Rust.
        if let Some(pf) = config.requested_pixel_format() {
            if pf != PixelFormat::Bgra32 {
                return Err(CameraError::FormatNotSupported);
            }
        }

        let limits = config.decode_limits_config();
        let width_req = config.requested_width().unwrap_or(640);
        let height_req = config.requested_height().unwrap_or(480);
        // Validate before the bridge allocates native buffers.
        validate_bgra_dimensions(width_req, height_req, limits)?;
        let max_source_bytes = u64::try_from(native_bgra_budget_bytes(limits)).unwrap_or(u64::MAX);

        let c_device = CString::new(device).map_err(|_| {
            CameraError::DeviceNotFound(format!("invalid device identifier: {device}"))
        })?;
        let width = width_req as c_uint;
        let height = height_req as c_uint;
        let fps: c_uint = if config.is_max_fps() {
            0
        } else {
            config.target_fps().unwrap_or(30).max(1) as c_uint
        };

        let mut actual_w: c_uint = width;
        let mut actual_h: c_uint = height;
        let mut actual_fps: c_uint = if fps == 0 { 30 } else { fps };
        let mut cam_ptr: *mut sys::AvfCameraOpaque = std::ptr::null_mut();

        // SAFETY: All out-pointers are valid stack variables; `c_device` is NUL-terminated.
        let ret = unsafe {
            sys::avf_camera_open_by_id(
                c_device.as_ptr(),
                width,
                height,
                fps,
                limits.max_width,
                limits.max_height,
                max_source_bytes,
                &mut actual_w,
                &mut actual_h,
                &mut actual_fps,
                &mut cam_ptr,
            )
        };

        match ret {
            AVF_OK => {}
            AVF_ERR_LIMIT => {
                return Err(CameraError::DecodeError(
                    "AVFoundation selected capture format exceeds configured FrameDecodeLimits"
                        .to_string(),
                ));
            }
            AVF_ERR_PERMISSION => {
                return Err(CameraError::PermissionDenied(
                    "camera access denied — allow camera in System Settings > Privacy & Security > Camera (and ensure NSCameraUsageDescription is set in Info.plist)".to_string(),
                ));
            }
            AVF_ERR_DEVICE_NOT_FOUND => {
                return Err(CameraError::DeviceNotFound(format!(
                    "no camera matching '{device}'"
                )));
            }
            code => {
                return Err(CameraError::Io(std::io::Error::other(format!(
                    "AVFoundation session error (code {code})"
                ))));
            }
        }

        // Validate bridge dimensions before allocating the Rust buffer.
        let frame_bytes = match validate_bgra_dimensions(actual_w, actual_h, limits) {
            Ok(bytes) => bytes,
            Err(err) => {
                // SAFETY: `cam_ptr` is a live handle returned by `avf_camera_open_by_id`.
                unsafe { sys::avf_camera_free(cam_ptr) };
                return Err(err);
            }
        };

        // Release oversized capacity before fallible allocation.
        if self.frame_buf.capacity() > frame_bytes {
            self.frame_buf = Vec::new();
        }
        if frame_bytes > self.frame_buf.len()
            && self
                .frame_buf
                .try_reserve_exact(frame_bytes - self.frame_buf.len())
                .is_err()
        {
            // SAFETY: `cam_ptr` is a live handle returned by `avf_camera_open_by_id`.
            unsafe { sys::avf_camera_free(cam_ptr) };
            return Err(CameraError::BufferAllocationFailed);
        }
        self.frame_buf.resize(frame_bytes, 0);

        self.cam = cam_ptr;
        self.decode_limits = limits;
        if let Ok(mut guard) = self.cancel_ptr.lock() {
            *guard = Some(CancelPtr(cam_ptr));
        }

        Ok(ResolvedConfig {
            width: actual_w,
            height: actual_h,
            fps: actual_fps,
            pixel_format: PixelFormat::Bgra32,
            buffer_count: 1,
        })
    }
}

impl CameraBackend for AvfBackend {
    fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        // Re-open must release the old handle even when validation fails.
        self.release_current();
        self.cancel.reset();
        self.timeout = config.timeout_duration();

        let result = self.open_inner(device, config);
        if result.is_err() {
            self.frame_buf = Vec::new();
        }
        result
    }

    fn start(&mut self) -> Result<()> {
        if self.cam.is_null() {
            return Err(CameraError::StreamNotStarted);
        }
        self.cancel.reset();
        self.ts_anchor = None;
        // SAFETY: `self.cam` is non-null and owned by `self`.
        let rc = unsafe {
            sys::avf_camera_reset_cancel(self.cam);
            sys::avf_camera_start(self.cam)
        };
        match rc {
            AVF_OK => Ok(()),
            AVF_ERR_LIMIT => Err(CameraError::DecodeError(
                "AVFoundation active capture format exceeds configured FrameDecodeLimits"
                    .to_string(),
            )),
            AVF_ERR_DISCONNECTED => Err(CameraError::Disconnected(
                "AVFoundation camera disconnected before start".to_string(),
            )),
            code => Err(CameraError::Io(std::io::Error::other(format!(
                "AVFoundation start error (code {code})"
            )))),
        }
    }

    fn stop(&mut self) -> Result<()> {
        if !self.cam.is_null() {
            // SAFETY: `self.cam` is non-null and owned by `self`.
            unsafe { sys::avf_camera_stop(self.cam) };
        }
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        if self.cam.is_null() {
            return Err(CameraError::StreamNotStarted);
        }
        if self.cancel.is_cancelled() {
            return Err(CameraError::Cancelled);
        }

        let timeout_ms: i64 = match self.timeout {
            Some(d) => {
                let ms = i64::try_from(d.as_millis()).unwrap_or(i64::MAX);
                if !d.is_zero() && ms == 0 {
                    1
                } else {
                    ms
                }
            }
            None => -1,
        };
        let buf_cap = self.frame_buf.len() as c_uint;
        let mut out_len: c_uint = 0;
        let mut out_w: c_uint = 0;
        let mut out_h: c_uint = 0;
        let mut out_seq: u64 = 0;
        let mut out_ts: u64 = 0;
        let mut out_exp_us: u64 = 0;

        // SAFETY: `self.frame_buf` has `buf_cap` writable bytes; all out-pointers are valid.
        let ret = unsafe {
            sys::avf_camera_dequeue_timeout(
                self.cam,
                timeout_ms,
                self.frame_buf.as_mut_ptr(),
                buf_cap,
                &mut out_len,
                &mut out_w,
                &mut out_h,
                &mut out_seq,
                &mut out_ts,
                &mut out_exp_us,
            )
        };

        match ret {
            AVF_OK => {}
            AVF_ERR_LIMIT => {
                return Err(CameraError::DecodeError(
                    "AVFoundation frame rejected by configured FrameDecodeLimits".to_string(),
                ));
            }
            AVF_ERR_SESSION => {
                return Err(CameraError::DecodeError(
                    "AVFoundation frame copy or pixel-buffer validation failed".to_string(),
                ));
            }
            AVF_ERR_TIMEOUT => return Err(CameraError::Timeout),
            AVF_ERR_CANCELLED => return Err(CameraError::Cancelled),
            AVF_ERR_DISCONNECTED => {
                return Err(CameraError::Disconnected(
                    "AVFoundation camera disconnected or session runtime error".to_string(),
                ))
            }
            AVF_ERR_STOPPED => return Err(CameraError::StreamNotStarted),
            code => {
                return Err(CameraError::Io(std::io::Error::other(format!(
                    "AVFoundation dequeue error (code {code})"
                ))));
            }
        }

        let expected_len = validate_bgra_dimensions(out_w, out_h, self.decode_limits)?;
        if out_len as usize != expected_len {
            return Err(CameraError::DecodeError(format!(
                "AVFoundation frame length mismatch: got {out_len} bytes, expected {expected_len} bytes for {out_w}x{out_h}"
            )));
        }

        let host_arrival = monotonic_now_us();
        let (sensor_ts, clock_domain) = if out_ts > 0 {
            let (raw0, host0) = *self.ts_anchor.get_or_insert((out_ts, host_arrival));
            (
                host0.saturating_add(out_ts.saturating_sub(raw0)),
                ClockDomain::StreamRelative,
            )
        } else {
            (host_arrival, ClockDomain::Unknown)
        };

        let metadata = if out_exp_us > 0 {
            Some(FrameMetadata {
                exposure_time_us: Some(out_exp_us),
                gain: None,
                rolling_shutter_readout_us: None,
            })
        } else {
            None
        };

        Ok(RawFrame {
            index: 0,
            data: &self.frame_buf[..out_len as usize],
            width: out_w,
            height: out_h,
            stride: (out_w as usize) * 4,
            pixel_format: PixelFormat::Bgra32,
            sequence: out_seq,
            sensor_timestamp_us: sensor_ts,
            host_arrival_timestamp_us: host_arrival,
            clock_domain,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            metadata,
        })
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.cancel.clone())
    }

    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        if self.cam.is_null() {
            None
        } else {
            Some(self)
        }
    }
}

fn map_ctrl_rc(rc: c_int, name: &str) -> Result<()> {
    match rc {
        AVF_OK => Ok(()),
        AVF_ERR_CONTROL_UNSUPPORTED => Err(CameraError::ControlNotSupported(format!(
            "{name} is not supported by this AVFoundation device"
        ))),
        code => Err(CameraError::Io(std::io::Error::other(format!(
            "AVFoundation control '{name}' failed (code {code})"
        )))),
    }
}

impl CameraControls for AvfBackend {
    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: `self.cam` is a valid non-null handle while `controls()` returned `Some`.
        let rc = unsafe { sys::avf_set_auto_exposure(self.cam, c_int::from(enabled)) };
        map_ctrl_rc(rc, "auto_exposure")
    }

    fn auto_exposure(&self) -> Result<bool> {
        let mut val: c_int = 0;
        // SAFETY: `self.cam` is valid and `&mut val` is a valid stack out-pointer.
        let rc = unsafe { sys::avf_get_auto_exposure(self.cam, &mut val) };
        map_ctrl_rc(rc, "auto_exposure")?;
        Ok(val != 0)
    }

    fn set_exposure_us(&mut self, exposure_us: u32) -> Result<()> {
        // SAFETY: `self.cam` is a valid non-null handle owned by `self`.
        let rc = unsafe { sys::avf_set_exposure_us(self.cam, exposure_us) };
        map_ctrl_rc(rc, "exposure_us")
    }

    fn exposure_us(&self) -> Result<u32> {
        let mut val: u32 = 0;
        // SAFETY: `self.cam` is valid and `&mut val` is a valid stack out-pointer.
        let rc = unsafe { sys::avf_get_exposure_us(self.cam, &mut val) };
        map_ctrl_rc(rc, "exposure_us")?;
        Ok(val)
    }

    fn set_auto_focus(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: `self.cam` is a valid non-null handle owned by `self`.
        let rc = unsafe { sys::avf_set_auto_focus(self.cam, c_int::from(enabled)) };
        map_ctrl_rc(rc, "auto_focus")
    }

    fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: `self.cam` is a valid non-null handle owned by `self`.
        let rc = unsafe { sys::avf_set_auto_white_balance(self.cam, c_int::from(enabled)) };
        map_ctrl_rc(rc, "auto_white_balance")
    }
}

impl Drop for AvfBackend {
    fn drop(&mut self) {
        self.release_current();
    }
}

#[cfg(test)]
mod tests;
