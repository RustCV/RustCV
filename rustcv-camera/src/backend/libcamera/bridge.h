#ifndef RUSTCV_LIBCAMERA_BRIDGE_H
#define RUSTCV_LIBCAMERA_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by the C++ libcamera bridge. */
#define RUSTCV_LC_OK 0
#define RUSTCV_LC_ERR_NOT_FOUND -1
#define RUSTCV_LC_ERR_BUSY -2
#define RUSTCV_LC_ERR_FORMAT -3
#define RUSTCV_LC_ERR_UNSUPPORTED -4
#define RUSTCV_LC_ERR_IO -5
#define RUSTCV_LC_ERR_DISCONNECTED -6

/* Colorimetry IDs matching rustcv-camera/src/backend/libcamera/format.rs. */
#define RUSTCV_LC_COLORSPACE_UNKNOWN 0
#define RUSTCV_LC_COLORSPACE_SRGB 1
#define RUSTCV_LC_COLORSPACE_BT601 2
#define RUSTCV_LC_COLORSPACE_BT709 3
#define RUSTCV_LC_COLORSPACE_BT2020 4

#define RUSTCV_LC_COLORRANGE_UNKNOWN 0
#define RUSTCV_LC_COLORRANGE_FULL 1
#define RUSTCV_LC_COLORRANGE_LIMITED 2

typedef struct RustcvLibcameraHandle RustcvLibcameraHandle;

typedef struct RustcvLibcameraDeviceInfo {
    char id[256];
    char model[256];
    char location[128];
} RustcvLibcameraDeviceInfo;

typedef struct RustcvLibcameraResolved {
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t drm_fourcc;
    uint32_t buffer_count;
} RustcvLibcameraResolved;

typedef struct RustcvLibcameraFrameView {
    const uint8_t *data;
    size_t data_len;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t drm_fourcc;
    uint64_t sequence;
    int64_t sensor_timestamp_ns;
    int32_t color_space;
    int32_t color_range;
    int64_t exposure_time_us;
    float analogue_gain;
} RustcvLibcameraFrameView;

typedef void (*RustcvLibcameraFrameCallback)(
    void *ctx,
    const RustcvLibcameraFrameView *frame
);

typedef void (*RustcvLibcameraDisconnectCallback)(
    void *ctx,
    const char *reason
);

/* Enumerate attached libcamera devices into `out_devices` (up to `max_devices`).
 * Writes total discovered count into `*out_count`. */
int32_t rustcv_lc_list_devices(
    RustcvLibcameraDeviceInfo *out_devices,
    size_t max_devices,
    size_t *out_count
);

/* Open a libcamera device by index string or stable camera ID and configure its stream. */
int32_t rustcv_lc_open(
    const char *device_id,
    uint32_t req_width,
    uint32_t req_height,
    uint32_t req_drm_fourcc, /* 0 = auto (prefer NV12/YUYV/RGB888) */
    uint32_t buffer_count,
    RustcvLibcameraHandle **out_handle,
    RustcvLibcameraResolved *out_resolved
);

/* Start streaming and invoke `frame_cb` for each completed request. */
int32_t rustcv_lc_start(
    RustcvLibcameraHandle *handle,
    void *cb_ctx,
    RustcvLibcameraFrameCallback frame_cb,
    RustcvLibcameraDisconnectCallback disconnect_cb
);

/* Stop streaming synchronously so no callbacks can fire after return. */
int32_t rustcv_lc_stop(RustcvLibcameraHandle *handle);

/* Close camera and release all libcamera resources. Safe to pass NULL. */
void rustcv_lc_close(RustcvLibcameraHandle *handle);

/* Hardware controls (applied to queued requests). */
int32_t rustcv_lc_set_auto_exposure(RustcvLibcameraHandle *handle, int32_t enabled);
int32_t rustcv_lc_set_exposure_us(RustcvLibcameraHandle *handle, uint32_t exposure_us);
int32_t rustcv_lc_set_gain(RustcvLibcameraHandle *handle, float gain);
int32_t rustcv_lc_set_auto_white_balance(RustcvLibcameraHandle *handle, int32_t enabled);
int32_t rustcv_lc_set_auto_focus(RustcvLibcameraHandle *handle, int32_t enabled);
int32_t rustcv_lc_set_focus(RustcvLibcameraHandle *handle, float focus);

#ifdef __cplusplus
}
#endif

#endif /* RUSTCV_LIBCAMERA_BRIDGE_H */
