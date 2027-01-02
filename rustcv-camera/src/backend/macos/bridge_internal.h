/// Internal shared declarations for the AVFoundation Objective-C bridge translation units.
///
/// Not part of the public C ABI (see `bridge.h`).

#pragma once

@import AVFoundation;
@import Accelerate;
@import CoreFoundation;
@import CoreMedia;
@import CoreVideo;
@import Foundation;

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <objc/message.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bridge.h"

/// Reference-counted synchronization state owned by ARC so `NSNotificationCenter`
/// observer blocks can safely signal disconnect even if they fire concurrently with
/// `avf_camera_free` after `removeObserver:` returns.
@interface AvfCameraSync : NSObject {
@public
    pthread_mutex_t mutex;
    pthread_cond_t  cond;
    int mutex_initialized;
    int cond_initialized;
    int has_frame;
    int stopped;
    int cancelled;
    int disconnected;
    int last_error;
}
@end


// ─── AvfCameraOpaque ─────────────────────────────────────────────────────────

struct AvfCameraOpaque {
    CFTypeRef session;               // AVCaptureSession *
    CFTypeRef video_output;          // AVCaptureVideoDataOutput *
    CFTypeRef capture_queue;         // dispatch_queue_t (bridged as OS object)
    CFTypeRef delegate_obj;          // AvfDelegate *
    CFTypeRef device;                // AVCaptureDevice *
    CFTypeRef sync_obj;              // AvfCameraSync * (ARC-managed mutex/cond/flags)
    CFTypeRef disconnect_observer;   // id<NSObject>
    CFTypeRef runtime_err_observer;  // id<NSObject>
    CFTypeRef configured_format;     // AVCaptureDeviceFormat *
    CMTime    configured_duration;
    int       has_configured_duration;
    int       configured_max_fps_mode;
    uint32_t  configured_fps;
    double    configured_clamped_fps;
    int config_lock_held;            // 1 if [device lockForConfiguration] is held until startRunning
    uint32_t  max_source_width;      // native-source dimension limits from FrameDecodeLimits
    uint32_t  max_source_height;
    uint64_t  max_source_bytes;      // packed source budget; row alignment gets bounded headroom
    int       source_limits_enforced; // 1 for real opens, 0 for unlimited test mocks

    uint8_t  *frame_data;
    uint32_t  frame_data_len;
    uint32_t  frame_data_cap;
    uint8_t  *staging_data;
    uint32_t  staging_cap;
    void     *vimage_temp_buf;
    size_t    vimage_temp_cap;

    uint32_t  target_w;
    uint32_t  target_h;

    uint32_t  width;
    uint32_t  height;
    uint64_t  sequence;
    uint64_t  timestamp_us;
    uint64_t  exposure_us;
};


typedef struct {
    int64_t res_err;
    int64_t primary_fps_key;
    int     below_target;
    int     fmt_pen;
    int64_t raw_fps_err_milli;
    int64_t neg_fps_milli;
} AvfModeKey;


typedef int32_t (*AvfPixelBufferLockFn)(void *pixel_buffer, uint64_t flags);

// ─── Shared Pixel / Math Helpers (`bridge_pixel.m`) ──────────────────────────
uint64_t avf_bgra_bytes(uint32_t width, uint32_t height);
uint64_t avf_source_row_limit(uint64_t max_source_bytes, uint32_t height);
int32_t avf_cv_lock_adapter(void *buf, uint64_t flags);
int32_t avf_cv_unlock_adapter(void *buf, uint64_t flags);
uint64_t avf_pts_seconds_to_us(double pts_sec);
int avf_is_valid_fps_range(double min_fps, double max_fps);
uint32_t avf_clamp_fps_u32(double fps);
int32_t avf_clamp_fps_i32(double fps);
int64_t avf_fps_to_milli(double fps);
int avf_validate_pixel_buffer_span(size_t hw_w,
                                   size_t hw_h,
                                   size_t row_bytes,
                                   size_t data_size,
                                   int is_planar);
int avf_camera_ingest_pixel_buffer(struct AvfCameraOpaque *cam,
                                   void *img_buf_ptr,
                                   uint64_t ts_us,
                                   uint64_t exposure_us,
                                   AvfPixelBufferLockFn lock_fn,
                                   AvfPixelBufferLockFn unlock_fn);

// ─── Shared Discovery / Negotiation Helpers (`bridge_discovery.m`) ───────────
NSArray<AVCaptureDevice *> *avf_enumerate_video_devices(void);
int avf_mode_key_better(AvfModeKey a, AvfModeKey b);
AVFrameRateRange *avf_pick_best_fps_range(AVCaptureDeviceFormat *fmt,
                                          double target_fps,
                                          double *out_clamped_fps,
                                          CMTime *out_duration);
int avf_apply_session_preset_fallback_limited(void *session_ptr,
                                              uint32_t width,
                                              uint32_t height,
                                              uint32_t max_width,
                                              uint32_t max_height,
                                              uint64_t max_source_bytes);
int avf_configure_device_format(void *device_ptr,
                                void *best_format_ptr,
                                int has_duration,
                                int64_t duration_value,
                                int32_t duration_timescale,
                                int max_fps_mode,
                                uint32_t requested_fps,
                                double best_clamped_fps,
                                int *out_config_lock_held,
                                uint32_t *out_negotiated_fps);
int avf_device_active_format_within_limits(AVCaptureDevice *device,
                                           uint32_t max_width,
                                           uint32_t max_height,
                                           uint64_t max_source_bytes);
