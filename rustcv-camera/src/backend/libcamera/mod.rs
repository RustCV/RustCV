//! Experimental Linux `libcamera` HAL backend (`feature = "libcamera"`).
//!
//! - [`self::format`] is 100% pure Rust and compiled under
//!   `#[cfg(any(all(target_os = "linux", feature = "libcamera"), test))]` so DRM FourCC,
//!   colorimetry, metadata, and buffer validation are tested and Miri-verified on all hosts.
//! - `LibcameraBackend` is compiled under `#[cfg(all(target_os = "linux", feature = "libcamera"))]`
//!   against the system `libcamera` C++ library via a thin C ABI bridge (`bridge.h`/`bridge.cpp`).

pub mod format;

#[cfg(all(target_os = "linux", feature = "libcamera"))]
mod imp {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::io;
    use std::ptr;
    use std::slice;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::format::{
        color_range_from_libcamera, color_space_from_libcamera, drm_fourcc_from_pixel_format,
        frame_metadata_from_libcamera, pixel_format_from_drm_fourcc, validate_libcamera_buffer,
    };
    use crate::config::{CameraConfig, FrameDecodeLimits, ResolvedConfig};
    use crate::error::{CameraError, Result};
    use crate::hal::{
        monotonic_now_us, CameraBackend, CameraControls, CancelHandle, ClockDomain, ColorRange,
        ColorSpace, DeviceInfo, FrameMetadata, FrameSlot, RawFrame,
    };
    use crate::pixel_format::PixelFormat;

    const RUSTCV_LC_OK: i32 = 0;
    const RUSTCV_LC_ERR_NOT_FOUND: i32 = -1;
    const RUSTCV_LC_ERR_BUSY: i32 = -2;
    const RUSTCV_LC_ERR_FORMAT: i32 = -3;
    const RUSTCV_LC_ERR_UNSUPPORTED: i32 = -4;
    const RUSTCV_LC_ERR_DISCONNECTED: i32 = -6;

    #[repr(C)]
    struct RustcvLibcameraHandle {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RustcvLibcameraDeviceInfo {
        id: [c_char; 256],
        model: [c_char; 256],
        location: [c_char; 128],
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct RustcvLibcameraResolved {
        width: u32,
        height: u32,
        stride: u32,
        drm_fourcc: u32,
        buffer_count: u32,
    }

    #[repr(C)]
    struct RustcvLibcameraFrameView {
        data: *const u8,
        data_len: usize,
        width: u32,
        height: u32,
        stride: u32,
        drm_fourcc: u32,
        sequence: u64,
        sensor_timestamp_ns: i64,
        color_space: i32,
        color_range: i32,
        exposure_time_us: i64,
        analogue_gain: f32,
    }

    type FrameCallback =
        unsafe extern "C" fn(ctx: *mut c_void, frame: *const RustcvLibcameraFrameView);
    type DisconnectCallback = unsafe extern "C" fn(ctx: *mut c_void, reason: *const c_char);

    extern "C" {
        fn rustcv_lc_list_devices(
            out_devices: *mut RustcvLibcameraDeviceInfo,
            max_devices: usize,
            out_count: *mut usize,
        ) -> i32;

        fn rustcv_lc_open(
            device_id: *const c_char,
            req_width: u32,
            req_height: u32,
            req_drm_fourcc: u32,
            buffer_count: u32,
            out_handle: *mut *mut RustcvLibcameraHandle,
            out_resolved: *mut RustcvLibcameraResolved,
        ) -> i32;

        fn rustcv_lc_start(
            handle: *mut RustcvLibcameraHandle,
            cb_ctx: *mut c_void,
            frame_cb: FrameCallback,
            disconnect_cb: DisconnectCallback,
        ) -> i32;

        fn rustcv_lc_stop(handle: *mut RustcvLibcameraHandle) -> i32;
        fn rustcv_lc_close(handle: *mut RustcvLibcameraHandle);

        fn rustcv_lc_set_auto_exposure(handle: *mut RustcvLibcameraHandle, enabled: i32) -> i32;
        fn rustcv_lc_set_exposure_us(handle: *mut RustcvLibcameraHandle, exposure_us: u32) -> i32;
        fn rustcv_lc_set_gain(handle: *mut RustcvLibcameraHandle, gain: f32) -> i32;
        fn rustcv_lc_set_auto_white_balance(
            handle: *mut RustcvLibcameraHandle,
            enabled: i32,
        ) -> i32;
        fn rustcv_lc_set_auto_focus(handle: *mut RustcvLibcameraHandle, enabled: i32) -> i32;
        fn rustcv_lc_set_focus(handle: *mut RustcvLibcameraHandle, focus: f32) -> i32;
    }

    fn map_lc_err(code: i32, context: &str) -> CameraError {
        match code {
            RUSTCV_LC_ERR_NOT_FOUND => CameraError::DeviceNotFound(context.to_string()),
            RUSTCV_LC_ERR_BUSY => CameraError::DeviceBusy,
            RUSTCV_LC_ERR_FORMAT => CameraError::FormatNotSupported,
            RUSTCV_LC_ERR_UNSUPPORTED => {
                CameraError::ControlNotSupported(format!("libcamera {context} not supported"))
            }
            RUSTCV_LC_ERR_DISCONNECTED => {
                CameraError::Disconnected(format!("libcamera {context}: disconnected"))
            }
            other => CameraError::Io(io::Error::other(format!(
                "libcamera {context} failed (code={other})"
            ))),
        }
    }

    fn c_buf_to_string(buf: &[c_char]) -> String {
        let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let bytes: Vec<u8> = buf[..nul_pos].iter().map(|&c| c as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    struct LibcameraFrameItem {
        data: Vec<u8>,
        width: u32,
        height: u32,
        stride: usize,
        pixel_format: PixelFormat,
        sequence: u64,
        sensor_timestamp_us: u64,
        host_arrival_timestamp_us: u64,
        color_space: ColorSpace,
        color_range: ColorRange,
        metadata: Option<FrameMetadata>,
    }

    struct CallbackContext {
        slot: FrameSlot<LibcameraFrameItem>,
        limits: FrameDecodeLimits,
        recycle: Mutex<Vec<u8>>,
    }

    unsafe extern "C" fn on_frame(ctx: *mut c_void, frame: *const RustcvLibcameraFrameView) {
        if ctx.is_null() || frame.is_null() {
            return;
        }
        // SAFETY: `ctx` points to a live `CallbackContext` until `rustcv_lc_stop` completes.
        let ctx = unsafe { &*(ctx as *const CallbackContext) };
        // SAFETY: `frame` is a valid non-null frame view provided by `bridge.cpp`.
        let view = unsafe { &*frame };
        if view.data.is_null() || view.data_len == 0 {
            return;
        }

        let pixel_format = pixel_format_from_drm_fourcc(view.drm_fourcc);
        let Ok(stride) = validate_libcamera_buffer(
            view.data_len,
            view.width,
            view.height,
            view.stride as usize,
            pixel_format,
            ctx.limits,
        ) else {
            return;
        };

        // SAFETY: `view.data` is valid for `view.data_len` bytes for the duration of this callback.
        let src = unsafe { slice::from_raw_parts(view.data, view.data_len) };

        let mut buf = {
            let mut guard = match ctx.recycle.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            std::mem::take(&mut *guard)
        };
        if buf.capacity() < src.len() && buf.try_reserve_exact(src.len() - buf.len()).is_err() {
            return;
        }
        buf.clear();
        buf.extend_from_slice(src);

        let arrival_us = monotonic_now_us();
        let sensor_us = if view.sensor_timestamp_ns > 0 {
            (view.sensor_timestamp_ns as u64) / 1_000
        } else {
            arrival_us
        };

        let item = LibcameraFrameItem {
            data: buf,
            width: view.width,
            height: view.height,
            stride,
            pixel_format,
            sequence: view.sequence,
            sensor_timestamp_us: sensor_us,
            host_arrival_timestamp_us: arrival_us,
            color_space: color_space_from_libcamera(view.color_space),
            color_range: color_range_from_libcamera(view.color_range),
            metadata: frame_metadata_from_libcamera(view.exposure_time_us, view.analogue_gain),
        };

        if let Some(old) = ctx.slot.push_latest(item) {
            let mut guard = match ctx.recycle.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *guard = old.data;
        }
    }

    unsafe extern "C" fn on_disconnect(ctx: *mut c_void, reason: *const c_char) {
        if ctx.is_null() {
            return;
        }
        // SAFETY: `ctx` points to a live `CallbackContext` until `rustcv_lc_stop` completes.
        let ctx = unsafe { &*(ctx as *const CallbackContext) };
        let msg = if reason.is_null() {
            "libcamera disconnected".to_string()
        } else {
            // SAFETY: `reason` is a NUL-terminated C string from `bridge.cpp`.
            unsafe { CStr::from_ptr(reason) }
                .to_string_lossy()
                .into_owned()
        };
        ctx.slot.set_disconnected(msg);
    }

    struct LibcameraControls {
        handle: *mut RustcvLibcameraHandle,
    }

    // SAFETY: Control calls acquire `ctrl_mutex` inside `bridge.cpp` and `handle` outlives `self`.
    unsafe impl Send for LibcameraControls {}

    impl CameraControls for LibcameraControls {
        fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
            // SAFETY: `self.handle` is a valid opened `RustcvLibcameraHandle`.
            let rc = unsafe { rustcv_lc_set_auto_exposure(self.handle, i32::from(enabled)) };
            if rc == RUSTCV_LC_OK {
                Ok(())
            } else {
                Err(map_lc_err(rc, "auto_exposure"))
            }
        }

        fn set_exposure_us(&mut self, exposure_us: u32) -> Result<()> {
            // SAFETY: `self.handle` is a valid opened `RustcvLibcameraHandle`.
            let rc = unsafe { rustcv_lc_set_exposure_us(self.handle, exposure_us) };
            if rc == RUSTCV_LC_OK {
                Ok(())
            } else {
                Err(map_lc_err(rc, "exposure_us"))
            }
        }

        fn set_gain(&mut self, gain: f32) -> Result<()> {
            // SAFETY: `self.handle` is a valid opened `RustcvLibcameraHandle`.
            let rc = unsafe { rustcv_lc_set_gain(self.handle, gain) };
            if rc == RUSTCV_LC_OK {
                Ok(())
            } else {
                Err(map_lc_err(rc, "gain"))
            }
        }

        fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
            // SAFETY: `self.handle` is a valid opened `RustcvLibcameraHandle`.
            let rc = unsafe { rustcv_lc_set_auto_white_balance(self.handle, i32::from(enabled)) };
            if rc == RUSTCV_LC_OK {
                Ok(())
            } else {
                Err(map_lc_err(rc, "auto_white_balance"))
            }
        }

        fn set_auto_focus(&mut self, enabled: bool) -> Result<()> {
            // SAFETY: `self.handle` is a valid opened `RustcvLibcameraHandle`.
            let rc = unsafe { rustcv_lc_set_auto_focus(self.handle, i32::from(enabled)) };
            if rc == RUSTCV_LC_OK {
                Ok(())
            } else {
                Err(map_lc_err(rc, "auto_focus"))
            }
        }

        fn set_focus(&mut self, focus: f32) -> Result<()> {
            // SAFETY: `self.handle` is a valid opened `RustcvLibcameraHandle`.
            let rc = unsafe { rustcv_lc_set_focus(self.handle, focus) };
            if rc == RUSTCV_LC_OK {
                Ok(())
            } else {
                Err(map_lc_err(rc, "focus"))
            }
        }
    }

    /// Experimental Linux `libcamera` HAL backend for ISP / MIPI CSI-2 cameras
    /// (Raspberry Pi Cam, Jetson, Qualcomm, Intel IPU6).
    pub struct LibcameraBackend {
        slot: FrameSlot<LibcameraFrameItem>,
        handle: *mut RustcvLibcameraHandle,
        controls: Option<LibcameraControls>,
        callback_ctx: *mut CallbackContext,
        streaming: bool,
        timeout: Option<Duration>,
        limits: FrameDecodeLimits,
        current_frame: Option<LibcameraFrameItem>,
    }

    // SAFETY: `LibcameraBackend` uniquely owns its native handle and callback context,
    // mutating them only under `&mut self` and tearing down synchronously before free.
    unsafe impl Send for LibcameraBackend {}

    impl std::fmt::Debug for LibcameraBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("LibcameraBackend")
                .field("opened", &(!self.handle.is_null()))
                .field("streaming", &self.streaming)
                .finish_non_exhaustive()
        }
    }

    impl Default for LibcameraBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl LibcameraBackend {
        /// Create a new unopened [`LibcameraBackend`].
        pub fn new() -> Self {
            Self {
                slot: FrameSlot::new(),
                handle: ptr::null_mut(),
                controls: None,
                callback_ctx: ptr::null_mut(),
                streaming: false,
                timeout: None,
                limits: FrameDecodeLimits::default(),
                current_frame: None,
            }
        }

        /// Enumerate all cameras managed by Linux `libcamera`.
        pub fn list_devices() -> Result<Vec<DeviceInfo>> {
            const MAX_DEVS: usize = 32;
            let mut raw = [RustcvLibcameraDeviceInfo {
                id: [0; 256],
                model: [0; 256],
                location: [0; 128],
            }; MAX_DEVS];
            let mut total = 0usize;

            // SAFETY: `raw` has capacity `MAX_DEVS` and `total` is a valid out-pointer.
            let rc = unsafe { rustcv_lc_list_devices(raw.as_mut_ptr(), MAX_DEVS, &mut total) };
            if rc != RUSTCV_LC_OK {
                return Err(map_lc_err(rc, "list_devices"));
            }

            let count = total.min(MAX_DEVS);
            let mut out = Vec::with_capacity(count);
            for (idx, item) in raw[..count].iter().enumerate() {
                out.push(DeviceInfo {
                    index: idx as u32,
                    name: c_buf_to_string(&item.model),
                    id: c_buf_to_string(&item.id),
                    bus_info: Some(c_buf_to_string(&item.location)),
                    supported_modes: Vec::new(),
                });
            }
            Ok(out)
        }

        fn teardown_stream(&mut self) {
            self.slot.close();
            if self.streaming && !self.handle.is_null() {
                // SAFETY: `rustcv_lc_stop` stops camera and disconnects callbacks synchronously.
                unsafe {
                    let _ = rustcv_lc_stop(self.handle);
                }
            }
            self.streaming = false;
            if !self.callback_ctx.is_null() {
                // SAFETY: `rustcv_lc_stop` has completed, so no C++ callback can access `callback_ctx`.
                unsafe {
                    drop(Box::from_raw(self.callback_ctx));
                }
                self.callback_ctx = ptr::null_mut();
            }
            self.current_frame = None;
        }

        fn teardown_all(&mut self) {
            self.teardown_stream();
            self.controls = None;
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is uniquely owned and stopped above.
                unsafe { rustcv_lc_close(self.handle) };
                self.handle = ptr::null_mut();
            }
        }
    }

    impl Drop for LibcameraBackend {
        fn drop(&mut self) {
            self.teardown_all();
        }
    }

    impl CameraBackend for LibcameraBackend {
        fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
            self.teardown_all();

            let c_dev = CString::new(device)
                .map_err(|_| CameraError::DeviceNotFound(device.to_string()))?;
            let req_fourcc = config
                .requested_pixel_format()
                .and_then(drm_fourcc_from_pixel_format)
                .unwrap_or(0);
            if config.requested_pixel_format().is_some() && req_fourcc == 0 {
                return Err(CameraError::FormatNotSupported);
            }

            let mut handle: *mut RustcvLibcameraHandle = ptr::null_mut();
            let mut resolved_c = RustcvLibcameraResolved::default();
            // SAFETY: All pointers are valid for the duration of `rustcv_lc_open`.
            let rc = unsafe {
                rustcv_lc_open(
                    c_dev.as_ptr(),
                    config.requested_width().unwrap_or(0),
                    config.requested_height().unwrap_or(0),
                    req_fourcc,
                    config.requested_buffer_count(),
                    &mut handle,
                    &mut resolved_c,
                )
            };
            if rc != RUSTCV_LC_OK || handle.is_null() {
                return Err(map_lc_err(rc, device));
            }

            self.handle = handle;
            self.controls = Some(LibcameraControls { handle });
            self.timeout = config.timeout_duration();
            self.limits = config.decode_limits_config();

            Ok(ResolvedConfig {
                width: resolved_c.width,
                height: resolved_c.height,
                fps: config.target_fps().unwrap_or(30),
                pixel_format: pixel_format_from_drm_fourcc(resolved_c.drm_fourcc),
                buffer_count: resolved_c.buffer_count.max(1),
            })
        }

        fn start(&mut self) -> Result<()> {
            if self.streaming {
                return Ok(());
            }
            if self.handle.is_null() {
                return Err(CameraError::StreamNotStarted);
            }

            self.slot.reset();
            let ctx = Box::into_raw(Box::new(CallbackContext {
                slot: self.slot.clone(),
                limits: self.limits,
                recycle: Mutex::new(Vec::new()),
            }));

            // SAFETY: `self.handle` is valid and `ctx` remains alive until `teardown_stream`
            // finishes calling `rustcv_lc_stop`.
            let rc = unsafe {
                rustcv_lc_start(self.handle, ctx as *mut c_void, on_frame, on_disconnect)
            };
            if rc != RUSTCV_LC_OK {
                // SAFETY: `rustcv_lc_start` failed and disconnected callbacks before returning.
                unsafe {
                    drop(Box::from_raw(ctx));
                }
                return Err(map_lc_err(rc, "start"));
            }

            self.callback_ctx = ctx;
            self.streaming = true;
            Ok(())
        }

        fn stop(&mut self) -> Result<()> {
            self.teardown_stream();
            Ok(())
        }

        fn dequeue(&mut self) -> Result<RawFrame<'_>> {
            if !self.streaming || self.handle.is_null() {
                return Err(CameraError::StreamNotStarted);
            }
            let item = self.slot.take_timeout(self.timeout)?;
            if let Some(prev) = self.current_frame.replace(item) {
                if !self.callback_ctx.is_null() {
                    // SAFETY: `callback_ctx` is live while `self.streaming` is true.
                    let ctx = unsafe { &*self.callback_ctx };
                    if let Ok(mut guard) = ctx.recycle.lock() {
                        if guard.capacity() < prev.data.capacity() {
                            *guard = prev.data;
                        }
                    }
                }
            }

            let active = self.current_frame.as_ref().expect("just stored");
            Ok(RawFrame {
                index: 0,
                data: &active.data,
                width: active.width,
                height: active.height,
                stride: active.stride,
                pixel_format: active.pixel_format,
                sequence: active.sequence,
                sensor_timestamp_us: active.sensor_timestamp_us,
                host_arrival_timestamp_us: active.host_arrival_timestamp_us,
                clock_domain: ClockDomain::Monotonic,
                color_space: active.color_space,
                color_range: active.color_range,
                metadata: active.metadata,
            })
        }

        fn cancel_handle(&self) -> Option<CancelHandle> {
            Some(self.slot.cancel_handle())
        }

        fn controls(&mut self) -> Option<&mut dyn CameraControls> {
            self.controls.as_mut().map(|c| c as &mut dyn CameraControls)
        }
    }
}

#[cfg(all(target_os = "linux", feature = "libcamera"))]
pub use imp::LibcameraBackend;
