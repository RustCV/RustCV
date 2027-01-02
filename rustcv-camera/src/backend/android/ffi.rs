//! Minimal zero-bindgen `extern "C"` FFI bindings for Android Camera2 NDK (`libcamera2ndk`)
//! and Media NDK (`libmediandk`, API level >= 24).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_void};

/// Camera2 NDK status code type (`camera_status_t`).
pub(crate) type camera_status_t = c_int;
/// Media NDK status code type (`media_status_t`).
pub(crate) type media_status_t = c_int;

pub(crate) const ACAMERA_OK: camera_status_t = 0;
pub(crate) const ACAMERA_ERROR_CAMERA_DISCONNECTED: camera_status_t = -10002;
pub(crate) const ACAMERA_ERROR_CAMERA_IN_USE: camera_status_t = -10010;
pub(crate) const ACAMERA_ERROR_MAX_CAMERA_IN_USE: camera_status_t = -10011;
pub(crate) const ACAMERA_ERROR_CAMERA_DISABLED: camera_status_t = -10012;
pub(crate) const ACAMERA_ERROR_PERMISSION_DENIED: camera_status_t = -10013;

pub(crate) const AMEDIA_OK: media_status_t = 0;

/// Android `AIMAGE_FORMAT_YUV_420_888` (`0x23`).
pub(crate) const AIMAGE_FORMAT_YUV_420_888: i32 = 0x23;

/// `ACameraDevice_request_template::TEMPLATE_PREVIEW`.
pub(crate) const TEMPLATE_PREVIEW: c_int = 1;

/// `ACAMERA_LENS_FACING` metadata tag (`ACAMERA_LENS_START = 8 << 16`, entry 5).
pub(crate) const ACAMERA_LENS_FACING: u32 = 0x0008_0005;
/// `ACAMERA_LENS_FACING_FRONT`.
pub(crate) const ACAMERA_LENS_FACING_FRONT: u8 = 0;
/// `ACAMERA_LENS_FACING_BACK`.
pub(crate) const ACAMERA_LENS_FACING_BACK: u8 = 1;
/// `ACAMERA_LENS_FACING_EXTERNAL`.
pub(crate) const ACAMERA_LENS_FACING_EXTERNAL: u8 = 2;

/// `ACAMERA_SCALER_AVAILABLE_STREAM_CONFIGURATIONS` metadata tag (`ACAMERA_SCALER_START + 10`).
pub(crate) const ACAMERA_SCALER_AVAILABLE_STREAM_CONFIGURATIONS: u32 = 0x000D_000A;
/// Output stream configuration flag (`ACAMERA_SCALER_AVAILABLE_STREAM_CONFIGURATIONS_OUTPUT`).
pub(crate) const ACAMERA_SCALER_STREAM_OUTPUT: i32 = 0;

/// Opaque Android Camera2 / Media NDK handles.
#[repr(C)]
pub(crate) struct ACameraManager {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACameraMetadata {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACameraDevice {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACaptureSessionOutputContainer {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACaptureSessionOutput {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACameraCaptureSession {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACaptureRequest {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ACameraOutputTarget {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct AImageReader {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct AImage {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct ANativeWindow {
    _private: [u8; 0],
}

/// Camera ID list returned by `ACameraManager_getCameraIdList`.
#[repr(C)]
pub(crate) struct ACameraIdList {
    pub(crate) num_cameras: c_int,
    pub(crate) camera_ids: *mut *const c_char,
}

/// Data union inside [`ACameraMetadata_const_entry`].
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) union ACameraMetadata_data {
    pub(crate) u8_ptr: *const u8,
    pub(crate) i32_ptr: *const i32,
    pub(crate) f32_ptr: *const f32,
    pub(crate) i64_ptr: *const i64,
    pub(crate) f64_ptr: *const f64,
}

/// Const metadata entry populated by `ACameraMetadata_getConstEntry`.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct ACameraMetadata_const_entry {
    pub(crate) tag: u32,
    pub(crate) entry_type: u8,
    pub(crate) count: u32,
    pub(crate) data: ACameraMetadata_data,
}

/// Device state callbacks passed to `ACameraManager_openCamera`.
#[repr(C)]
pub(crate) struct ACameraDevice_StateCallbacks {
    pub(crate) context: *mut c_void,
    pub(crate) on_disconnected: Option<unsafe extern "C" fn(*mut c_void, *mut ACameraDevice)>,
    pub(crate) on_error: Option<unsafe extern "C" fn(*mut c_void, *mut ACameraDevice, c_int)>,
}

/// Capture session state callbacks passed to `ACameraDevice_createCaptureSession`.
#[repr(C)]
pub(crate) struct ACameraCaptureSession_stateCallbacks {
    pub(crate) context: *mut c_void,
    pub(crate) on_closed: Option<unsafe extern "C" fn(*mut c_void, *mut ACameraCaptureSession)>,
    pub(crate) on_ready: Option<unsafe extern "C" fn(*mut c_void, *mut ACameraCaptureSession)>,
    pub(crate) on_active: Option<unsafe extern "C" fn(*mut c_void, *mut ACameraCaptureSession)>,
}

/// Capture callbacks passed to `ACameraCaptureSession_setRepeatingRequest` (unused, passed null).
#[repr(C)]
pub(crate) struct ACameraCaptureSession_captureCallbacks {
    _private: [u8; 0],
}

/// Image availability listener passed to `AImageReader_setImageListener`.
#[repr(C)]
pub(crate) struct AImageReader_ImageListener {
    pub(crate) context: *mut c_void,
    pub(crate) on_image_available: Option<unsafe extern "C" fn(*mut c_void, *mut AImageReader)>,
}

#[link(name = "camera2ndk")]
extern "C" {
    pub(crate) fn ACameraManager_create() -> *mut ACameraManager;
    pub(crate) fn ACameraManager_delete(manager: *mut ACameraManager);

    pub(crate) fn ACameraManager_getCameraIdList(
        manager: *mut ACameraManager,
        camera_id_list: *mut *mut ACameraIdList,
    ) -> camera_status_t;
    pub(crate) fn ACameraManager_deleteCameraIdList(camera_id_list: *mut ACameraIdList);

    pub(crate) fn ACameraManager_getCameraCharacteristics(
        manager: *mut ACameraManager,
        camera_id: *const c_char,
        characteristics: *mut *mut ACameraMetadata,
    ) -> camera_status_t;
    pub(crate) fn ACameraMetadata_free(metadata: *mut ACameraMetadata);
    pub(crate) fn ACameraMetadata_getConstEntry(
        metadata: *const ACameraMetadata,
        tag: u32,
        entry: *mut ACameraMetadata_const_entry,
    ) -> camera_status_t;

    pub(crate) fn ACameraManager_openCamera(
        manager: *mut ACameraManager,
        camera_id: *const c_char,
        callback: *mut ACameraDevice_StateCallbacks,
        device: *mut *mut ACameraDevice,
    ) -> camera_status_t;
    pub(crate) fn ACameraDevice_close(device: *mut ACameraDevice) -> camera_status_t;

    pub(crate) fn ACaptureSessionOutputContainer_create(
        container: *mut *mut ACaptureSessionOutputContainer,
    ) -> camera_status_t;
    pub(crate) fn ACaptureSessionOutputContainer_free(
        container: *mut ACaptureSessionOutputContainer,
    );
    pub(crate) fn ACaptureSessionOutput_create(
        anw: *mut ANativeWindow,
        output: *mut *mut ACaptureSessionOutput,
    ) -> camera_status_t;
    pub(crate) fn ACaptureSessionOutput_free(output: *mut ACaptureSessionOutput);
    pub(crate) fn ACaptureSessionOutputContainer_add(
        container: *mut ACaptureSessionOutputContainer,
        output: *const ACaptureSessionOutput,
    ) -> camera_status_t;

    pub(crate) fn ACameraDevice_createCaptureRequest(
        device: *const ACameraDevice,
        template_id: c_int,
        request: *mut *mut ACaptureRequest,
    ) -> camera_status_t;
    pub(crate) fn ACaptureRequest_free(request: *mut ACaptureRequest);

    pub(crate) fn ACameraOutputTarget_create(
        window: *mut ANativeWindow,
        output: *mut *mut ACameraOutputTarget,
    ) -> camera_status_t;
    pub(crate) fn ACameraOutputTarget_free(output: *mut ACameraOutputTarget);
    pub(crate) fn ACaptureRequest_addTarget(
        request: *mut ACaptureRequest,
        output: *const ACameraOutputTarget,
    ) -> camera_status_t;

    pub(crate) fn ACameraDevice_createCaptureSession(
        device: *mut ACameraDevice,
        outputs: *const ACaptureSessionOutputContainer,
        callbacks: *const ACameraCaptureSession_stateCallbacks,
        session: *mut *mut ACameraCaptureSession,
    ) -> camera_status_t;
    pub(crate) fn ACameraCaptureSession_setRepeatingRequest(
        session: *mut ACameraCaptureSession,
        callbacks: *mut ACameraCaptureSession_captureCallbacks,
        num_requests: c_int,
        requests: *mut *mut ACaptureRequest,
        capture_sequence_id: *mut c_int,
    ) -> camera_status_t;
    pub(crate) fn ACameraCaptureSession_stopRepeating(
        session: *mut ACameraCaptureSession,
    ) -> camera_status_t;
    pub(crate) fn ACameraCaptureSession_close(session: *mut ACameraCaptureSession);
}

#[link(name = "mediandk")]
extern "C" {
    pub(crate) fn AImageReader_new(
        width: i32,
        height: i32,
        format: i32,
        max_images: i32,
        reader: *mut *mut AImageReader,
    ) -> media_status_t;
    pub(crate) fn AImageReader_delete(reader: *mut AImageReader);
    pub(crate) fn AImageReader_getWindow(
        reader: *mut AImageReader,
        window: *mut *mut ANativeWindow,
    ) -> media_status_t;
    pub(crate) fn AImageReader_setImageListener(
        reader: *mut AImageReader,
        listener: *mut AImageReader_ImageListener,
    ) -> media_status_t;
    pub(crate) fn AImageReader_acquireLatestImage(
        reader: *mut AImageReader,
        image: *mut *mut AImage,
    ) -> media_status_t;

    pub(crate) fn AImage_delete(image: *mut AImage);
    pub(crate) fn AImage_getWidth(image: *const AImage, width: *mut i32) -> media_status_t;
    pub(crate) fn AImage_getHeight(image: *const AImage, height: *mut i32) -> media_status_t;
    pub(crate) fn AImage_getTimestamp(
        image: *const AImage,
        timestamp_ns: *mut i64,
    ) -> media_status_t;
    pub(crate) fn AImage_getPlaneData(
        image: *const AImage,
        plane_idx: c_int,
        data: *mut *mut u8,
        data_length: *mut c_int,
    ) -> media_status_t;
    pub(crate) fn AImage_getPlaneRowStride(
        image: *const AImage,
        plane_idx: c_int,
        row_stride: *mut i32,
    ) -> media_status_t;
    pub(crate) fn AImage_getPlanePixelStride(
        image: *const AImage,
        plane_idx: c_int,
        pixel_stride: *mut i32,
    ) -> media_status_t;
}
