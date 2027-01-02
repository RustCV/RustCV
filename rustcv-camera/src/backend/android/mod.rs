//! Android Camera2 NDK (`libcamera2ndk` + `libmediandk`) camera backend.
//!
//! - [`yuv`] is 100% pure Rust and compiled under `#[cfg(any(target_os = "android", test))]`
//!   so unit tests and Miri verify `YUV_420_888` -> `NV12` packing on every platform.
//! - `AndroidNdkBackend` is compiled on `#[cfg(target_os = "android")]` and implements
//!   [`crate::hal::CameraBackend`] using zero-bindgen Android NDK API >= 24 FFI calls.

#[cfg(any(target_os = "android", test))]
pub(crate) mod yuv;

#[cfg(target_os = "android")]
mod ffi;

#[cfg(target_os = "android")]
mod imp {
    use std::ffi::{c_int, c_void, CStr, CString};
    use std::io;
    use std::ptr;
    use std::slice;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    use super::ffi::{
        self, ACameraCaptureSession, ACameraCaptureSession_stateCallbacks, ACameraDevice,
        ACameraDevice_StateCallbacks, ACameraIdList, ACameraManager, ACameraMetadata,
        ACameraMetadata_const_entry, ACameraOutputTarget, ACaptureRequest, ACaptureSessionOutput,
        ACaptureSessionOutputContainer, AImage, AImageReader, AImageReader_ImageListener,
        ANativeWindow,
    };
    use super::yuv::{nv12_row_stride, pack_yuv420_888_to_nv12};
    use crate::config::{CameraConfig, FrameDecodeLimits, ResolvedConfig};
    use crate::error::{CameraError, Result};
    use crate::hal::{
        monotonic_now_us, CameraBackend, CameraControls, CameraMode, CancelHandle, ClockDomain,
        ColorRange, ColorSpace, DeviceInfo, FrameSlot, PermissionStatus, RawFrame,
    };
    use crate::negotiate::{select_best_mode, FpsCapability, ModeCandidate};
    use crate::pixel_format::PixelFormat;

    /// Map a Camera2 NDK `camera_status_t` into [`CameraError`].
    fn map_camera_status(status: ffi::camera_status_t, context: &str) -> CameraError {
        match status {
            ffi::ACAMERA_ERROR_PERMISSION_DENIED => CameraError::PermissionDenied(format!(
                "Android Camera2 {context}: permission denied"
            )),
            ffi::ACAMERA_ERROR_CAMERA_IN_USE | ffi::ACAMERA_ERROR_MAX_CAMERA_IN_USE => {
                CameraError::DeviceBusy
            }
            ffi::ACAMERA_ERROR_CAMERA_DISCONNECTED => {
                CameraError::Disconnected(format!("Android Camera2 {context}: camera disconnected"))
            }
            ffi::ACAMERA_ERROR_CAMERA_DISABLED => {
                CameraError::PermissionDenied(format!("Android Camera2 {context}: camera disabled"))
            }
            code => CameraError::Io(io::Error::other(format!(
                "Android Camera2 {context} failed (status={code})"
            ))),
        }
    }

    /// Map a Media NDK `media_status_t` into [`CameraError`].
    fn map_media_status(status: ffi::media_status_t, context: &str) -> CameraError {
        CameraError::Io(io::Error::other(format!(
            "Android MediaNDK {context} failed (status={status})"
        )))
    }

    /// RAII guard for `ACameraManager`.
    struct ManagerGuard(*mut ACameraManager);

    impl ManagerGuard {
        fn new() -> Result<Self> {
            // SAFETY: `ACameraManager_create` takes no arguments and returns a newly allocated
            // handle or null on allocation/service failure.
            let ptr = unsafe { ffi::ACameraManager_create() };
            if ptr.is_null() {
                return Err(CameraError::Io(io::Error::other(
                    "ACameraManager_create returned null",
                )));
            }
            Ok(Self(ptr))
        }
    }

    impl Drop for ManagerGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by `ACameraManager_create` and is owned uniquely.
                unsafe { ffi::ACameraManager_delete(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    /// RAII guard for `ACameraIdList`.
    struct IdListGuard(*mut ACameraIdList);

    impl IdListGuard {
        fn get(manager: *mut ACameraManager) -> Result<Self> {
            let mut list: *mut ACameraIdList = ptr::null_mut();
            // SAFETY: `manager` is a valid non-null handle and `list` is a valid out-pointer.
            let status = unsafe { ffi::ACameraManager_getCameraIdList(manager, &mut list) };
            if status != ffi::ACAMERA_OK {
                return Err(map_camera_status(status, "getCameraIdList"));
            }
            if list.is_null() {
                return Err(CameraError::Io(io::Error::other(
                    "ACameraManager_getCameraIdList returned null",
                )));
            }
            Ok(Self(list))
        }

        fn ids(&self) -> Vec<String> {
            // SAFETY: `self.0` is non-null and owned by `self`.
            let list = unsafe { &*self.0 };
            if list.num_cameras <= 0 || list.camera_ids.is_null() {
                return Vec::new();
            }
            let count = list.num_cameras as usize;
            // SAFETY: `camera_ids` has `num_cameras` valid NUL-terminated C strings.
            let ptrs = unsafe { slice::from_raw_parts(list.camera_ids, count) };
            ptrs.iter()
                .filter(|p| !p.is_null())
                .map(|&p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                .collect()
        }
    }

    impl Drop for IdListGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `ACameraManager_getCameraIdList`.
                unsafe { ffi::ACameraManager_deleteCameraIdList(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    /// RAII guard for `ACameraMetadata`.
    struct MetadataGuard(*mut ACameraMetadata);

    impl MetadataGuard {
        fn get(manager: *mut ACameraManager, camera_id: &CStr) -> Option<Self> {
            let mut meta: *mut ACameraMetadata = ptr::null_mut();
            // SAFETY: `manager` and `camera_id` are valid pointers.
            let status = unsafe {
                ffi::ACameraManager_getCameraCharacteristics(manager, camera_id.as_ptr(), &mut meta)
            };
            if status == ffi::ACAMERA_OK && !meta.is_null() {
                Some(Self(meta))
            } else {
                None
            }
        }

        fn facing_label(&self) -> &'static str {
            let mut entry = std::mem::MaybeUninit::<ACameraMetadata_const_entry>::zeroed();
            // SAFETY: `self.0` is valid and `entry` is a writable out-pointer.
            let status = unsafe {
                ffi::ACameraMetadata_getConstEntry(
                    self.0,
                    ffi::ACAMERA_LENS_FACING,
                    entry.as_mut_ptr(),
                )
            };
            if status != ffi::ACAMERA_OK {
                return "Camera";
            }
            // SAFETY: `getConstEntry` succeeded and populated `entry`.
            let entry = unsafe { entry.assume_init() };
            if entry.count == 0 {
                return "Camera";
            }
            // SAFETY: `ACAMERA_LENS_FACING` is a `u8` metadata entry.
            let ptr = unsafe { entry.data.u8_ptr };
            if ptr.is_null() {
                return "Camera";
            }
            // SAFETY: `ptr` is non-null and points to at least `entry.count >= 1` initialized `u8`
            // owned by `self.0` for the lifetime of `MetadataGuard`.
            match unsafe { *ptr } {
                ffi::ACAMERA_LENS_FACING_FRONT => "Front Camera",
                ffi::ACAMERA_LENS_FACING_BACK => "Back Camera",
                ffi::ACAMERA_LENS_FACING_EXTERNAL => "External Camera",
                _ => "Camera",
            }
        }

        fn yuv420_modes(&self) -> Vec<CameraMode> {
            let mut entry = std::mem::MaybeUninit::<ACameraMetadata_const_entry>::zeroed();
            // SAFETY: `self.0` is valid and `entry` is a writable out-pointer.
            let status = unsafe {
                ffi::ACameraMetadata_getConstEntry(
                    self.0,
                    ffi::ACAMERA_SCALER_AVAILABLE_STREAM_CONFIGURATIONS,
                    entry.as_mut_ptr(),
                )
            };
            if status != ffi::ACAMERA_OK {
                return Vec::new();
            }
            // SAFETY: `getConstEntry` succeeded.
            let entry = unsafe { entry.assume_init() };
            let count = entry.count as usize;
            // SAFETY: `SCALER_AVAILABLE_STREAM_CONFIGURATIONS` is an `i32` quadruple array.
            let ptr = unsafe { entry.data.i32_ptr };
            if ptr.is_null() || count < 4 {
                return Vec::new();
            }
            // SAFETY: `ptr` points to `count` initialized `i32` entries owned by `self.0`.
            let values = unsafe { slice::from_raw_parts(ptr, count) };
            let mut modes = Vec::new();
            for &[format, width, height, input_flag] in values.as_chunks::<4>().0 {
                if format == ffi::AIMAGE_FORMAT_YUV_420_888
                    && input_flag == ffi::ACAMERA_SCALER_STREAM_OUTPUT
                    && width > 0
                    && height > 0
                {
                    modes.push(CameraMode {
                        width: width as u32,
                        height: height as u32,
                        min_fps: 0,
                        max_fps: 30,
                        pixel_format: PixelFormat::Nv12,
                    });
                }
            }
            modes
        }
    }

    impl Drop for MetadataGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `ACameraManager_getCameraCharacteristics`.
                unsafe { ffi::ACameraMetadata_free(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    struct AndroidFrameItem {
        data: Vec<u8>,
        width: u32,
        height: u32,
        stride: usize,
        sequence: u64,
        sensor_timestamp_us: u64,
        host_arrival_timestamp_us: u64,
    }

    /// Context shared with `AImageReader_ImageListener` and `ACameraDevice_StateCallbacks`.
    ///
    /// Freed strictly AFTER `AImageReader_setImageListener(null)`, `AImageReader_delete`,
    /// and `ACameraDevice_close` have completed so callbacks can never observe freed memory.
    struct CallbackContext {
        slot: FrameSlot<AndroidFrameItem>,
        limits: FrameDecodeLimits,
        sequence: AtomicU64,
        recycle: Mutex<Vec<u8>>,
    }

    unsafe extern "C" fn on_device_disconnected(context: *mut c_void, _device: *mut ACameraDevice) {
        if context.is_null() {
            return;
        }
        // SAFETY: `context` points to a live `CallbackContext` owned by `AndroidNdkBackend`.
        let ctx = unsafe { &*(context as *const CallbackContext) };
        ctx.slot
            .set_disconnected("Android Camera2 device disconnected");
    }

    unsafe extern "C" fn on_device_error(
        context: *mut c_void,
        _device: *mut ACameraDevice,
        error: c_int,
    ) {
        if context.is_null() {
            return;
        }
        // SAFETY: `context` points to a live `CallbackContext` owned by `AndroidNdkBackend`.
        let ctx = unsafe { &*(context as *const CallbackContext) };
        ctx.slot
            .set_disconnected(format!("Android Camera2 device error (code={error})"));
    }

    unsafe extern "C" fn on_session_closed(
        _context: *mut c_void,
        _session: *mut ACameraCaptureSession,
    ) {
    }

    unsafe extern "C" fn on_session_ready(
        _context: *mut c_void,
        _session: *mut ACameraCaptureSession,
    ) {
    }

    unsafe extern "C" fn on_session_active(
        _context: *mut c_void,
        _session: *mut ACameraCaptureSession,
    ) {
    }

    unsafe extern "C" fn on_image_available(context: *mut c_void, reader: *mut AImageReader) {
        if context.is_null() || reader.is_null() {
            return;
        }
        // SAFETY: `context` points to a live `CallbackContext` for the duration of the listener.
        let ctx = unsafe { &*(context as *const CallbackContext) };

        let mut image: *mut AImage = ptr::null_mut();
        // SAFETY: `reader` is valid inside its own callback.
        let status = unsafe { ffi::AImageReader_acquireLatestImage(reader, &mut image) };
        if status != ffi::AMEDIA_OK || image.is_null() {
            return;
        }

        // Always delete `AImage` before returning so ImageReader buffers are never leaked.
        struct ImageGuard(*mut AImage);
        impl Drop for ImageGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `self.0` was acquired via `AImageReader_acquireLatestImage`.
                    unsafe { ffi::AImage_delete(self.0) };
                }
            }
        }
        let img = ImageGuard(image);

        let mut w_i32 = 0i32;
        let mut h_i32 = 0i32;
        let mut ts_ns = 0i64;
        // SAFETY: `img.0` is a valid non-null `AImage`.
        if unsafe { ffi::AImage_getWidth(img.0, &mut w_i32) } != ffi::AMEDIA_OK
            || unsafe { ffi::AImage_getHeight(img.0, &mut h_i32) } != ffi::AMEDIA_OK
            || w_i32 <= 0
            || h_i32 <= 0
        {
            return;
        }
        let _ = unsafe { ffi::AImage_getTimestamp(img.0, &mut ts_ns) };

        let mut planes: [(*mut u8, c_int, i32, i32); 3] = [(ptr::null_mut(), 0, 0, 0); 3];
        for (idx, slot_plane) in planes.iter_mut().enumerate() {
            let mut ptr_data: *mut u8 = ptr::null_mut();
            let mut len: c_int = 0;
            let mut row_stride: i32 = 0;
            let mut pixel_stride: i32 = 0;
            // SAFETY: `img.0` is a valid YUV_420_888 image with planes 0 (Y), 1 (U), 2 (V).
            let ok = unsafe {
                ffi::AImage_getPlaneData(img.0, idx as c_int, &mut ptr_data, &mut len)
                    == ffi::AMEDIA_OK
                    && ffi::AImage_getPlaneRowStride(img.0, idx as c_int, &mut row_stride)
                        == ffi::AMEDIA_OK
                    && ffi::AImage_getPlanePixelStride(img.0, idx as c_int, &mut pixel_stride)
                        == ffi::AMEDIA_OK
            };
            if !ok || ptr_data.is_null() || len <= 0 || row_stride <= 0 || pixel_stride <= 0 {
                return;
            }
            *slot_plane = (ptr_data, len, row_stride, pixel_stride);
        }

        // SAFETY: Each plane pointer and length were validated by `AImage_getPlaneData` and
        // remain alive until `img` is dropped at the end of this function.
        let y_slice = unsafe { slice::from_raw_parts(planes[0].0, planes[0].1 as usize) };
        let u_slice = unsafe { slice::from_raw_parts(planes[1].0, planes[1].1 as usize) };
        let v_slice = unsafe { slice::from_raw_parts(planes[2].0, planes[2].1 as usize) };

        let width = w_i32 as u32;
        let height = h_i32 as u32;
        let mut buf = {
            let mut guard = match ctx.recycle.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            std::mem::take(&mut *guard)
        };

        if pack_yuv420_888_to_nv12(
            y_slice,
            planes[0].2 as usize,
            u_slice,
            planes[1].2 as usize,
            planes[1].3 as usize,
            v_slice,
            planes[2].2 as usize,
            planes[2].3 as usize,
            width,
            height,
            &mut buf,
            ctx.limits,
        )
        .is_err()
        {
            let mut guard = match ctx.recycle.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *guard = buf;
            return;
        }

        let seq = ctx
            .sequence
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let arrival_us = monotonic_now_us();
        let sensor_us = if ts_ns > 0 {
            (ts_ns as u64) / 1_000
        } else {
            arrival_us
        };

        if let Some(overwritten) = ctx.slot.push_latest(AndroidFrameItem {
            data: buf,
            width,
            height,
            stride: nv12_row_stride(width),
            sequence: seq,
            sensor_timestamp_us: sensor_us,
            host_arrival_timestamp_us: arrival_us,
        }) {
            let mut guard = match ctx.recycle.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *guard = overwritten.data;
        }
    }

    struct ActiveCapture {
        reader: *mut AImageReader,
        window: *mut ANativeWindow,
        output_container: *mut ACaptureSessionOutputContainer,
        session_output: *mut ACaptureSessionOutput,
        output_target: *mut ACameraOutputTarget,
        request: *mut ACaptureRequest,
        session: *mut ACameraCaptureSession,
        listener: Box<AImageReader_ImageListener>,
        session_cbs: Box<ACameraCaptureSession_stateCallbacks>,
    }

    struct OpenedCamera {
        manager: ManagerGuard,
        device: *mut ACameraDevice,
        device_cbs: Box<ACameraDevice_StateCallbacks>,
        callback_ctx: *mut CallbackContext,
        resolved: ResolvedConfig,
        timeout: Option<Duration>,
    }

    /// Native Android Camera2 NDK (`libcamera2ndk` + `libmediandk`) camera backend.
    ///
    /// Captures `AIMAGE_FORMAT_YUV_420_888` frames from `AImageReader`, packs them into
    /// canonical `NV12` via `pack_yuv420_888_to_nv12`, and delivers them synchronously
    /// through [`FrameSlot`] with [`CancelHandle`] and per-frame timeout support.
    pub struct AndroidNdkBackend {
        slot: FrameSlot<AndroidFrameItem>,
        opened: Option<OpenedCamera>,
        active: Option<ActiveCapture>,
        current_frame: Option<AndroidFrameItem>,
    }

    // SAFETY: All raw NDK pointers inside `AndroidNdkBackend` are uniquely owned by `self`
    // and only mutated under `&mut self` (while callback access to `CallbackContext` uses
    // thread-safe atomics/mutexes and is torn down deterministically before freeing).
    unsafe impl Send for AndroidNdkBackend {}

    impl std::fmt::Debug for AndroidNdkBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("AndroidNdkBackend")
                .field("opened", &self.opened.is_some())
                .field("streaming", &self.active.is_some())
                .finish_non_exhaustive()
        }
    }

    impl Default for AndroidNdkBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl AndroidNdkBackend {
        /// Create a new unopened [`AndroidNdkBackend`].
        pub fn new() -> Self {
            Self {
                slot: FrameSlot::new(),
                opened: None,
                active: None,
                current_frame: None,
            }
        }

        fn teardown_stream(&mut self) {
            self.slot.close();
            if let Some(cap) = self.active.take() {
                // 1. Stop capture session before detaching ImageReader listener/surfaces.
                if !cap.session.is_null() {
                    // SAFETY: `cap.session` was created by `ACameraDevice_createCaptureSession`.
                    unsafe {
                        let _ = ffi::ACameraCaptureSession_stopRepeating(cap.session);
                        ffi::ACameraCaptureSession_close(cap.session);
                    }
                }
                // 2. Unregister ImageReader listener before deleting reader.
                if !cap.reader.is_null() {
                    // SAFETY: passing null listener stops all further `on_image_available` calls.
                    unsafe {
                        let _ = ffi::AImageReader_setImageListener(cap.reader, ptr::null_mut());
                    }
                }
                if !cap.request.is_null() {
                    // SAFETY: `cap.request` was allocated by `ACameraDevice_createCaptureRequest`
                    // and the repeating session using it has already been closed above.
                    unsafe { ffi::ACaptureRequest_free(cap.request) };
                }
                if !cap.output_target.is_null() {
                    // SAFETY: `cap.output_target` was allocated by `ACameraOutputTarget_create`.
                    unsafe { ffi::ACameraOutputTarget_free(cap.output_target) };
                }
                if !cap.session_output.is_null() {
                    // SAFETY: `cap.session_output` was allocated by `ACaptureSessionOutput_create`.
                    unsafe { ffi::ACaptureSessionOutput_free(cap.session_output) };
                }
                if !cap.output_container.is_null() {
                    // SAFETY: `cap.output_container` was allocated by
                    // `ACaptureSessionOutputContainer_create`.
                    unsafe { ffi::ACaptureSessionOutputContainer_free(cap.output_container) };
                }
                if !cap.reader.is_null() {
                    // SAFETY: `cap.reader` was allocated by `AImageReader_new`, its listener has
                    // been cleared, and the capture session referencing its window is closed.
                    unsafe { ffi::AImageReader_delete(cap.reader) };
                }
                let _ = cap.window;
                drop(cap.listener);
                drop(cap.session_cbs);
            }
            self.current_frame = None;
        }

        fn teardown_all(&mut self) {
            self.teardown_stream();
            if let Some(opened) = self.opened.take() {
                if !opened.device.is_null() {
                    // SAFETY: Close camera device BEFORE freeing `device_cbs` and `callback_ctx`.
                    unsafe {
                        let _ = ffi::ACameraDevice_close(opened.device);
                    }
                }
                drop(opened.device_cbs);
                if !opened.callback_ctx.is_null() {
                    // SAFETY: Both `AImageReader` and `ACameraDevice` are closed, so no NDK
                    // callback can dereference `callback_ctx` anymore.
                    unsafe {
                        drop(Box::from_raw(opened.callback_ctx));
                    }
                }
                drop(opened.manager);
            }
        }
    }

    impl Drop for AndroidNdkBackend {
        fn drop(&mut self) {
            self.teardown_all();
        }
    }

    impl CameraBackend for AndroidNdkBackend {
        fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
            self.teardown_all();

            let manager = ManagerGuard::new()?;
            let id_list = IdListGuard::get(manager.0)?;
            let ids = id_list.ids();
            if ids.is_empty() {
                return Err(CameraError::DeviceNotFound(device.to_string()));
            }

            let target_id = if let Ok(idx) = device.parse::<usize>() {
                ids.get(idx)
                    .cloned()
                    .ok_or_else(|| CameraError::DeviceNotFound(device.to_string()))?
            } else if ids.iter().any(|id| id == device) {
                device.to_string()
            } else {
                return Err(CameraError::DeviceNotFound(device.to_string()));
            };

            let c_id = CString::new(target_id.as_str())
                .map_err(|_| CameraError::DeviceNotFound(device.to_string()))?;

            // Negotiate capture resolution from Android SCALER_AVAILABLE_STREAM_CONFIGURATIONS.
            let (width, height, fps) = if let Some(meta) = MetadataGuard::get(manager.0, &c_id) {
                let modes = meta.yuv420_modes();
                let candidates: Vec<ModeCandidate> = modes
                    .iter()
                    .enumerate()
                    .map(|(index, m)| ModeCandidate {
                        index,
                        pixel_format: PixelFormat::Nv12,
                        width: m.width,
                        height: m.height,
                        fps_caps: FpsCapability::Unknown,
                    })
                    .collect();
                if let Ok(sel) = select_best_mode(&candidates, config, false) {
                    (sel.width, sel.height, sel.target_fps)
                } else {
                    (
                        config.requested_width().unwrap_or(640),
                        config.requested_height().unwrap_or(480),
                        config.target_fps().unwrap_or(30),
                    )
                }
            } else {
                (
                    config.requested_width().unwrap_or(640),
                    config.requested_height().unwrap_or(480),
                    config.target_fps().unwrap_or(30),
                )
            };

            let callback_ctx = Box::into_raw(Box::new(CallbackContext {
                slot: self.slot.clone(),
                limits: config.decode_limits_config(),
                sequence: AtomicU64::new(0),
                recycle: Mutex::new(Vec::new()),
            }));

            let mut device_cbs = Box::new(ACameraDevice_StateCallbacks {
                context: callback_ctx as *mut c_void,
                on_disconnected: Some(on_device_disconnected),
                on_error: Some(on_device_error),
            });

            let mut camera_dev: *mut ACameraDevice = ptr::null_mut();
            // SAFETY: `manager.0`, `c_id`, and `device_cbs` are valid pointers.
            let status = unsafe {
                ffi::ACameraManager_openCamera(
                    manager.0,
                    c_id.as_ptr(),
                    &mut *device_cbs,
                    &mut camera_dev,
                )
            };
            if status != ffi::ACAMERA_OK || camera_dev.is_null() {
                // SAFETY: `openCamera` failed, so no callbacks are registered.
                unsafe {
                    drop(Box::from_raw(callback_ctx));
                }
                return Err(map_camera_status(status, "openCamera"));
            }

            let resolved = ResolvedConfig {
                width,
                height,
                fps,
                pixel_format: PixelFormat::Nv12,
                buffer_count: config.requested_buffer_count().clamp(2, 8),
            };

            self.opened = Some(OpenedCamera {
                manager,
                device: camera_dev,
                device_cbs,
                callback_ctx,
                resolved: resolved.clone(),
                timeout: config.timeout_duration(),
            });

            Ok(resolved)
        }

        fn start(&mut self) -> Result<()> {
            if self.active.is_some() {
                return Ok(());
            }
            let opened = self.opened.as_ref().ok_or(CameraError::StreamNotStarted)?;
            let width = i32::try_from(opened.resolved.width).map_err(|_| {
                CameraError::ResolutionNotSupported(opened.resolved.width, opened.resolved.height)
            })?;
            let height = i32::try_from(opened.resolved.height).map_err(|_| {
                CameraError::ResolutionNotSupported(opened.resolved.width, opened.resolved.height)
            })?;
            let max_images = opened.resolved.buffer_count.clamp(2, 8) as i32;

            self.slot.reset();

            let mut reader: *mut AImageReader = ptr::null_mut();
            // SAFETY: Valid positive dimensions, format, buffer count, and writable out-pointer.
            let status = unsafe {
                ffi::AImageReader_new(
                    width,
                    height,
                    ffi::AIMAGE_FORMAT_YUV_420_888,
                    max_images,
                    &mut reader,
                )
            };
            if status != ffi::AMEDIA_OK || reader.is_null() {
                return Err(map_media_status(status, "AImageReader_new"));
            }

            let mut listener = Box::new(AImageReader_ImageListener {
                context: opened.callback_ctx as *mut c_void,
                on_image_available: Some(on_image_available),
            });
            // SAFETY: `reader` is non-null and `listener` (and `opened.callback_ctx`) outlive the
            // registered listener until `AImageReader_setImageListener(null)` in `teardown_stream`.
            let status = unsafe { ffi::AImageReader_setImageListener(reader, &mut *listener) };
            if status != ffi::AMEDIA_OK {
                // SAFETY: `reader` was created above and has no active listener.
                unsafe { ffi::AImageReader_delete(reader) };
                return Err(map_media_status(status, "AImageReader_setImageListener"));
            }

            let mut window: *mut ANativeWindow = ptr::null_mut();
            // SAFETY: `reader` is valid and `window` is a writable out-pointer.
            let status = unsafe { ffi::AImageReader_getWindow(reader, &mut window) };
            if status != ffi::AMEDIA_OK || window.is_null() {
                // SAFETY: Clear listener before deleting `reader` on error cleanup.
                unsafe {
                    let _ = ffi::AImageReader_setImageListener(reader, ptr::null_mut());
                    ffi::AImageReader_delete(reader);
                }
                return Err(map_media_status(status, "AImageReader_getWindow"));
            }

            let mut container: *mut ACaptureSessionOutputContainer = ptr::null_mut();
            let mut session_output: *mut ACaptureSessionOutput = ptr::null_mut();
            let mut output_target: *mut ACameraOutputTarget = ptr::null_mut();
            let mut request: *mut ACaptureRequest = ptr::null_mut();
            let mut session: *mut ACameraCaptureSession = ptr::null_mut();
            let session_cbs = Box::new(ACameraCaptureSession_stateCallbacks {
                context: ptr::null_mut(),
                on_closed: Some(on_session_closed),
                on_ready: Some(on_session_ready),
                on_active: Some(on_session_active),
            });

            // Helper macro to clean up partial allocations on any setup failure.
            macro_rules! check_cam {
                ($expr:expr, $ctx:expr) => {{
                    let st = $expr;
                    if st != ffi::ACAMERA_OK {
                        // SAFETY: Each handle below is freed at most once in reverse creation
                        // order only when non-null.
                        unsafe {
                            if !session.is_null() {
                                ffi::ACameraCaptureSession_close(session);
                            }
                            if !request.is_null() {
                                ffi::ACaptureRequest_free(request);
                            }
                            if !output_target.is_null() {
                                ffi::ACameraOutputTarget_free(output_target);
                            }
                            if !session_output.is_null() {
                                ffi::ACaptureSessionOutput_free(session_output);
                            }
                            if !container.is_null() {
                                ffi::ACaptureSessionOutputContainer_free(container);
                            }
                            let _ = ffi::AImageReader_setImageListener(reader, ptr::null_mut());
                            ffi::AImageReader_delete(reader);
                        }
                        return Err(map_camera_status(st, $ctx));
                    }
                }};
            }

            // SAFETY: Valid out-pointer for output container creation.
            check_cam!(
                unsafe { ffi::ACaptureSessionOutputContainer_create(&mut container) },
                "ACaptureSessionOutputContainer_create"
            );
            // SAFETY: `window` is a valid `ANativeWindow` owned by `reader`.
            check_cam!(
                unsafe { ffi::ACaptureSessionOutput_create(window, &mut session_output) },
                "ACaptureSessionOutput_create"
            );
            // SAFETY: Both `container` and `session_output` were successfully created above.
            check_cam!(
                unsafe { ffi::ACaptureSessionOutputContainer_add(container, session_output) },
                "ACaptureSessionOutputContainer_add"
            );
            // SAFETY: `opened.device` is an open `ACameraDevice`.
            check_cam!(
                unsafe {
                    ffi::ACameraDevice_createCaptureRequest(
                        opened.device,
                        ffi::TEMPLATE_PREVIEW,
                        &mut request,
                    )
                },
                "ACameraDevice_createCaptureRequest"
            );
            // SAFETY: `window` is valid and `output_target` is a writable out-pointer.
            check_cam!(
                unsafe { ffi::ACameraOutputTarget_create(window, &mut output_target) },
                "ACameraOutputTarget_create"
            );
            // SAFETY: Both `request` and `output_target` were successfully created above.
            check_cam!(
                unsafe { ffi::ACaptureRequest_addTarget(request, output_target) },
                "ACaptureRequest_addTarget"
            );
            // SAFETY: `opened.device`, `container`, and `session_cbs` are valid; `session_cbs` is
            // retained inside `ActiveCapture` until after `ACameraCaptureSession_close`.
            check_cam!(
                unsafe {
                    ffi::ACameraDevice_createCaptureSession(
                        opened.device,
                        container,
                        &*session_cbs,
                        &mut session,
                    )
                },
                "ACameraDevice_createCaptureSession"
            );
            let mut req_ptr = request;
            let mut seq_id: c_int = 0;
            // SAFETY: `session` and `req_ptr` are valid; passing null callbacks is explicitly
            // permitted by Camera2 NDK.
            check_cam!(
                unsafe {
                    ffi::ACameraCaptureSession_setRepeatingRequest(
                        session,
                        ptr::null_mut(),
                        1,
                        &mut req_ptr,
                        &mut seq_id,
                    )
                },
                "ACameraCaptureSession_setRepeatingRequest"
            );

            self.active = Some(ActiveCapture {
                reader,
                window,
                output_container: container,
                session_output,
                output_target,
                request,
                session,
                listener,
                session_cbs,
            });

            Ok(())
        }

        fn stop(&mut self) -> Result<()> {
            self.teardown_stream();
            Ok(())
        }

        fn dequeue(&mut self) -> Result<RawFrame<'_>> {
            if self.active.is_none() {
                return Err(CameraError::StreamNotStarted);
            }
            let opened = self.opened.as_ref().ok_or(CameraError::StreamNotStarted)?;
            let item = self.slot.take_timeout(opened.timeout)?;

            // Recycle the previous frame's backing Vec back to the callback context to stay
            // allocation-free in steady state.
            if let Some(prev) = self.current_frame.replace(item) {
                if !opened.callback_ctx.is_null() {
                    // SAFETY: `callback_ctx` lives as long as `self.opened`.
                    let ctx = unsafe { &*opened.callback_ctx };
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
                pixel_format: PixelFormat::Nv12,
                sequence: active.sequence,
                sensor_timestamp_us: active.sensor_timestamp_us,
                host_arrival_timestamp_us: active.host_arrival_timestamp_us,
                clock_domain: ClockDomain::Monotonic,
                color_space: ColorSpace::Bt601,
                color_range: ColorRange::Limited,
                metadata: None,
            })
        }

        fn cancel_handle(&self) -> Option<CancelHandle> {
            Some(self.slot.cancel_handle())
        }

        fn controls(&mut self) -> Option<&mut dyn CameraControls> {
            None
        }
    }

    /// Enumerate Android Camera2 devices visible to the application.
    pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
        let manager = ManagerGuard::new()?;
        let id_list = IdListGuard::get(manager.0)?;
        let ids = id_list.ids();
        let mut devices = Vec::with_capacity(ids.len());
        for (idx, id) in ids.into_iter().enumerate() {
            let (name, supported_modes) = CString::new(id.as_str())
                .ok()
                .and_then(|c_id| MetadataGuard::get(manager.0, &c_id))
                .map(|meta| {
                    (
                        format!("{} (Camera2 #{})", meta.facing_label(), id),
                        meta.yuv420_modes(),
                    )
                })
                .unwrap_or_else(|| (format!("Android Camera2 #{id}"), Vec::new()));
            devices.push(DeviceInfo {
                index: idx as u32,
                name,
                id,
                bus_info: Some("android-camera2".to_string()),
                supported_modes,
            });
        }
        Ok(devices)
    }

    /// Query Android camera permission status via `ACameraManager_getCameraIdList`.
    pub(crate) fn permission_status() -> PermissionStatus {
        let Ok(manager) = ManagerGuard::new() else {
            return PermissionStatus::NotDetermined;
        };
        match IdListGuard::get(manager.0) {
            Ok(_) => PermissionStatus::Granted,
            Err(CameraError::PermissionDenied(_)) => PermissionStatus::Denied,
            Err(_) => PermissionStatus::NotDetermined,
        }
    }
}

#[cfg(target_os = "android")]
pub use imp::AndroidNdkBackend;
#[cfg(target_os = "android")]
pub(crate) use imp::{list_devices, permission_status};
