/// C interface to the AVFoundation camera capture bridge (`bridge.m`).
///
/// Thread safety:
/// - `avf_camera_open_by_id` / `start` / `stop` / `free`: single owner thread.
/// - `avf_camera_dequeue_timeout`: single consumer thread.
/// - `avf_camera_cancel`: thread-safe; may be called from any thread while the camera is alive.
/// - `avf_permission_status` / `avf_request_permission` / `avf_request_permission_timeout` / `avf_list_devices`: thread-safe.

#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to an AVFoundation camera capture session.
typedef struct AvfCameraOpaque AvfCameraOpaque;

/// Return codes.
#define AVF_OK                       0
#define AVF_ERR_PERMISSION          (-1)
#define AVF_ERR_DEVICE_NOT_FOUND    (-2)
#define AVF_ERR_SESSION             (-3)
#define AVF_ERR_STOPPED             (-4)
#define AVF_ERR_TIMEOUT             (-5)
#define AVF_ERR_CANCELLED           (-6)
#define AVF_ERR_CONTROL_UNSUPPORTED (-7)
#define AVF_ERR_DISCONNECTED        (-8)
#define AVF_ERR_LIMIT               (-9)

/// Permission status values matching `rustcv_camera::PermissionStatus`.
#define AVF_PERM_GRANTED         0
#define AVF_PERM_DENIED          1
#define AVF_PERM_NOT_DETERMINED  2
#define AVF_PERM_RESTRICTED      3

/// Default timeout (in milliseconds) used by `avf_request_permission`.
#define AVF_PERMISSION_TIMEOUT_MS 15000ULL

/// Native capture mode advertised by an AVFoundation device.
typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t min_fps;
    uint32_t max_fps;
} AvfModeInfo;

/// Device entry returned by `avf_list_devices`.
typedef struct {
    uint32_t     index;
    char        *name;
    char        *unique_id;
    char        *model_id;
    AvfModeInfo *modes;
    uint32_t     mode_count;
} AvfDeviceInfo;

/// List of discovered video capture devices. Free via `avf_free_device_list`.
typedef struct {
    AvfDeviceInfo *devices;
    uint32_t       count;
} AvfDeviceList;

/// Query current OS camera authorization status without prompting.
int avf_permission_status(void);

/// Request OS camera authorization if undetermined, waiting up to `timeout_ms` milliseconds.
///
/// When authorization status is `AVF_PERM_NOT_DETERMINED`:
/// - `timeout_ms == 0` returns `AVF_PERM_NOT_DETERMINED` immediately without prompting.
/// - `timeout_ms > 0` prompts and waits up to `timeout_ms` ms, then re-reads the OS status
///   (returning `AVF_PERM_NOT_DETERMINED` if the prompt has not yet been answered).
int avf_request_permission_timeout(uint64_t timeout_ms);

/// Request OS camera authorization if undetermined, waiting up to `AVF_PERMISSION_TIMEOUT_MS`.
int avf_request_permission(void);

/// Enumerate all video capture devices sorted deterministically by `uniqueID`.
int avf_list_devices(AvfDeviceList *out_list);

/// Release all heap memory allocated by `avf_list_devices`.
void avf_free_device_list(AvfDeviceList *list);

/// Open a camera by numeric index string (e.g. `"0"`) or stable `AVCaptureDevice.uniqueID`.
///
/// `max_width`, `max_height`, and `max_source_bytes` bound the selected native capture format
/// and the CoreVideo source buffers (`width * height * 4`). The effective native format is
/// checked before capture starts, including when session preset fallback is needed.
int avf_camera_open_by_id(const char *device_id,
                          uint32_t width, uint32_t height, uint32_t fps,
                          uint32_t max_width, uint32_t max_height,
                          uint64_t max_source_bytes,
                          uint32_t *actual_width, uint32_t *actual_height,
                          uint32_t *actual_fps,
                          AvfCameraOpaque **out_cam);

/// Start the capture session (begin delivering frames).
int avf_camera_start(AvfCameraOpaque *cam);

/// Stop the capture session and wake any blocked dequeue call.
void avf_camera_stop(AvfCameraOpaque *cam);

/// Signal cancellation and wake any thread blocked in `avf_camera_dequeue_timeout`.
void avf_camera_cancel(AvfCameraOpaque *cam);

/// Reset cancellation flag prior to resuming capture.
void avf_camera_reset_cancel(AvfCameraOpaque *cam);

/// Block up to `timeout_ms` (`< 0` = wait indefinitely) for the next BGRA32 frame.
/// `buf` and all output pointers except `out_exposure_us` must be non-NULL.
/// Missing required buffer/output pointers or insufficient `buf_cap` return
/// `AVF_ERR_SESSION` without modifying outputs or consuming the pending frame.
/// Success copies the entire frame.
int avf_camera_dequeue_timeout(AvfCameraOpaque *cam,
                               int64_t timeout_ms,
                               uint8_t *buf, uint32_t buf_cap,
                               uint32_t *out_len,
                               uint32_t *out_width, uint32_t *out_height,
                               uint64_t *out_seq, uint64_t *out_ts_us,
                               uint64_t *out_exposure_us);

/// Hardware controls (return `AVF_ERR_CONTROL_UNSUPPORTED` when unsupported by device).
int avf_set_auto_exposure(AvfCameraOpaque *cam, int enabled);
int avf_get_auto_exposure(AvfCameraOpaque *cam, int *out_enabled);
int avf_set_exposure_us(AvfCameraOpaque *cam, uint32_t exposure_us);
int avf_get_exposure_us(AvfCameraOpaque *cam, uint32_t *out_exposure_us);
int avf_set_auto_focus(AvfCameraOpaque *cam, int enabled);
int avf_set_auto_white_balance(AvfCameraOpaque *cam, int enabled);

/// Release all resources associated with the camera handle.
void avf_camera_free(AvfCameraOpaque *cam);

#ifdef __cplusplus
}
#endif
