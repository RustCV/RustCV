/// AVFoundation camera capture bridge — Objective-C implementation.
///
/// Delivers packed BGRA32 frames (`kCVPixelFormatType_32BGRA`) at the negotiated resolution
/// using Accelerate `vImageScale_ARGB8888` when hardware dimensions differ, synchronized via
/// `pthread_mutex` + `pthread_cond_timedwait` with explicit timeout and cancellation support.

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

// ─── AvfCameraSync (ARC-managed mutex/cond/flags) ───────────────────────────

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

@implementation AvfCameraSync

- (instancetype)init {
    self = [super init];
    if (self) {
        mutex_initialized = 0;
        cond_initialized  = 0;
        has_frame         = 0;
        stopped           = 1;
        cancelled         = 0;
        disconnected      = 0;
        last_error        = 0;
        if (pthread_mutex_init(&mutex, NULL) != 0) {
            return nil;
        }
        mutex_initialized = 1;
        if (pthread_cond_init(&cond, NULL) != 0) {
            return nil;
        }
        cond_initialized = 1;
    }
    return self;
}

- (void)dealloc {
    if (cond_initialized) {
        pthread_cond_destroy(&cond);
    }
    if (mutex_initialized) {
        pthread_mutex_destroy(&mutex);
    }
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

// ─── CoreVideo Pixel Buffer Copy Helper ──────────────────────────────────────

static uint64_t avf_bgra_bytes(uint32_t width, uint32_t height);
static uint64_t avf_source_row_limit(uint64_t max_source_bytes, uint32_t height);

typedef int32_t (*AvfPixelBufferLockFn)(void *pixel_buffer, uint64_t flags);

static int32_t avf_cv_lock_adapter(void *buf, uint64_t flags)
{
    return (int32_t)CVPixelBufferLockBaseAddress((CVPixelBufferRef)buf, (CVOptionFlags)flags);
}

static int32_t avf_cv_unlock_adapter(void *buf, uint64_t flags)
{
    return (int32_t)CVPixelBufferUnlockBaseAddress((CVPixelBufferRef)buf, (CVOptionFlags)flags);
}

// ─── Overflow-Safe Float-to-Integer & FPS Range Helpers (Issue #104) ─────────

/// Convert presentation timestamp seconds to microseconds without C UB on
/// `NaN`, negative, or out-of-range (`>= 2^64` us) floating-point values.
uint64_t avf_pts_seconds_to_us(double pts_sec)
{
    if (!isfinite(pts_sec) || pts_sec <= 0.0) {
        return 0ULL;
    }
    double us = pts_sec * 1000000.0;
    // 2^64 is exact in IEEE-754 double; any value >= 2^64 cannot convert to uint64_t.
    if (!isfinite(us) || us >= 18446744073709551616.0) {
        return UINT64_MAX;
    }
    return (uint64_t)us;
}

/// Return non-zero iff `[min_fps, max_fps]` is a finite, positive, ordered FPS range.
int avf_is_valid_fps_range(double min_fps, double max_fps)
{
    return isfinite(min_fps) && isfinite(max_fps) &&
           min_fps >= 0.0 && max_fps > 0.0 && min_fps <= max_fps;
}

/// Round and clamp an FPS value safely into `[1, UINT32_MAX]`.
uint32_t avf_clamp_fps_u32(double fps)
{
    if (!isfinite(fps) || fps <= 1.0) {
        return 1U;
    }
    if (fps >= (double)UINT32_MAX) {
        return UINT32_MAX;
    }
    return (uint32_t)llround(fps);
}

/// Round and clamp an FPS value safely into `[1, INT32_MAX]`.
int32_t avf_clamp_fps_i32(double fps)
{
    if (!isfinite(fps) || fps <= 1.0) {
        return 1;
    }
    if (fps >= (double)INT32_MAX) {
        return INT32_MAX;
    }
    return (int32_t)llround(fps);
}

/// Convert FPS to milli-FPS bounded to `[0, UINT32_MAX * 1000]` so downstream
/// `+ 500`, negation, and `llabs` differences can never overflow `int64_t`.
int64_t avf_fps_to_milli(double fps)
{
    if (!isfinite(fps) || fps <= 0.0) {
        return 0LL;
    }
    double clamped = fmin(fps, (double)UINT32_MAX);
    return (int64_t)llround(clamped * 1000.0);
}

/// Validate that a locked `CVPixelBuffer` is non-planar and that its backing
/// allocation (`data_size`) covers the full overflow-checked BGRA32 byte span
/// `(hw_h - 1) * row_bytes + hw_w * 4`.
///
/// Exported for deterministic unit testing in `tests.rs`.
int avf_validate_pixel_buffer_span(size_t hw_w,
                                   size_t hw_h,
                                   size_t row_bytes,
                                   size_t data_size,
                                   int is_planar)
{
    if (is_planar != 0) {
        return AVF_ERR_SESSION;
    }
    if (hw_w == 0 || hw_h == 0 ||
        hw_w > UINT32_MAX || hw_h > UINT32_MAX ||
        hw_w > SIZE_MAX / 4) {
        return AVF_ERR_SESSION;
    }
    size_t row_min = hw_w * 4;
    if (row_bytes < row_min) {
        return AVF_ERR_SESSION;
    }
    size_t rows_before_last = hw_h - 1;
    if (rows_before_last > (SIZE_MAX - row_min) / row_bytes) {
        return AVF_ERR_SESSION;
    }
    size_t required_bytes = rows_before_last * row_bytes + row_min;
    if (data_size < required_bytes) {
        return AVF_ERR_SESSION;
    }
    return AVF_OK;
}

static int avf_copy_cv_pixel_buffer_bgra_with_scratch_impl(void *img_buf_ptr,
                                                            uint32_t target_w,
                                                            uint32_t target_h,
                                                            uint8_t **io_buf,
                                                            uint32_t *io_cap,
                                                            uint32_t *out_len,
                                                            void **io_vimage_buf,
                                                            size_t *io_vimage_cap,
                                                            AvfPixelBufferLockFn lock_fn,
                                                            AvfPixelBufferLockFn unlock_fn,
                                                            uint32_t max_source_width,
                                                            uint32_t max_source_height,
                                                            uint64_t max_source_bytes)
{
    @autoreleasepool {
        uint64_t px_count = (uint64_t)target_w * (uint64_t)target_h;
        if (!img_buf_ptr || !io_buf || !io_cap || !out_len || !lock_fn || !unlock_fn ||
            px_count == 0 || px_count > (uint64_t)(UINT32_MAX / 4U)) {
            return AVF_ERR_SESSION;
        }
        uint64_t out_cap64 = px_count * 4ULL;
        if (out_cap64 > max_source_bytes) {
            return AVF_ERR_LIMIT;
        }

        CVImageBufferRef imgBuf = (CVImageBufferRef)img_buf_ptr;
        // Verify CoreVideo delivered a non-planar BGRA32 pixel buffer before locking:
        // for planar buffers `CVPixelBufferGetBaseAddress()` returns a `CVPlanarPixelBufferInfo*`
        // header rather than contiguous BGRA pixel bytes.
        if (CVPixelBufferIsPlanar(imgBuf)) {
            return AVF_ERR_SESSION;
        }
        OSType pixFmt = CVPixelBufferGetPixelFormatType(imgBuf);
        if (pixFmt != kCVPixelFormatType_32BGRA) {
            return AVF_ERR_SESSION;
        }

        int32_t lock_rc = lock_fn(img_buf_ptr, (uint64_t)kCVPixelBufferLock_ReadOnly);
        if (lock_rc != kCVReturnSuccess) {
            return AVF_ERR_SESSION;
        }

        BOOL pixel_locked = YES;
        @try {
            void *base = CVPixelBufferGetBaseAddress(imgBuf);
            if (!base) {
                return AVF_ERR_SESSION;
            }

            size_t hw_w_sz   = CVPixelBufferGetWidth(imgBuf);
            size_t hw_h_sz   = CVPixelBufferGetHeight(imgBuf);
            size_t row_bytes = CVPixelBufferGetBytesPerRow(imgBuf);
            size_t data_size = CVPixelBufferGetDataSize(imgBuf);
            if (avf_validate_pixel_buffer_span(
                    hw_w_sz, hw_h_sz, row_bytes, data_size,
                    CVPixelBufferIsPlanar(imgBuf) ? 1 : 0) != AVF_OK) {
                return AVF_ERR_SESSION;
            }
            uint32_t hw_w = (uint32_t)hw_w_sz;
            uint32_t hw_h = (uint32_t)hw_h_sz;

            // Charge source stride to the budget, allowing up to 63 extra bytes/row.
            if (hw_w > max_source_width || hw_h > max_source_height) {
                return AVF_ERR_LIMIT;
            }
            uint64_t hw_px = (uint64_t)hw_w * (uint64_t)hw_h;
            if (hw_px > max_source_bytes / 4ULL ||
                (uint64_t)row_bytes > avf_source_row_limit(max_source_bytes, hw_h)) {
                return AVF_ERR_LIMIT;
            }

            uint32_t out_cap = (uint32_t)out_cap64;
            if (out_cap > *io_cap || !*io_buf) {
                uint32_t prev_cap = *io_buf ? *io_cap : 0;
                uint8_t *grown = (uint8_t *)realloc(*io_buf, out_cap);
                if (!grown) {
                    return AVF_ERR_SESSION;
                }
                if (out_cap > prev_cap) {
                    memset(grown + prev_cap, 0, (size_t)(out_cap - prev_cap));
                }
                *io_buf = grown;
                *io_cap = out_cap;
            }

            if (hw_w != target_w || hw_h != target_h) {
                vImage_Buffer src = {
                    .data     = base,
                    .height   = hw_h,
                    .width    = hw_w,
                    .rowBytes = row_bytes,
                };
                vImage_Buffer dst = {
                    .data     = *io_buf,
                    .height   = target_h,
                    .width    = target_w,
                    .rowBytes = (size_t)target_w * 4,
                };
                void *temp_buf = NULL;
                if (io_vimage_buf && io_vimage_cap) {
                    vImage_Error temp_sz_or_err =
                        vImageScale_ARGB8888(&src, &dst, NULL, kvImageGetTempBufferSize);
                    if (temp_sz_or_err < 0) {
                        return AVF_ERR_SESSION;
                    }
                    size_t needed = (size_t)temp_sz_or_err;
                    // Fixed headroom covers vImage filter tables and tiny-frame overhead.
                    uint64_t scratch_limit = max_source_bytes > UINT64_MAX - 65536ULL
                                                 ? UINT64_MAX
                                                 : max_source_bytes + 65536ULL;
                    if ((uint64_t)needed > scratch_limit) {
                        return AVF_ERR_LIMIT;
                    }
                    if (needed > 0) {
                        if (needed > *io_vimage_cap || !*io_vimage_buf) {
                            void *grown_temp = realloc(*io_vimage_buf, needed);
                            if (!grown_temp) {
                                return AVF_ERR_SESSION;
                            }
                            *io_vimage_buf = grown_temp;
                            *io_vimage_cap = needed;
                        }
                        temp_buf = *io_vimage_buf;
                    }
                }
                vImage_Error vErr = vImageScale_ARGB8888(&src, &dst, temp_buf, kvImageNoFlags);
                if (vErr != kvImageNoError) {
                    return AVF_ERR_SESSION;
                }
            } else {
                size_t dst_row_bytes = (size_t)target_w * 4;
                if (row_bytes == dst_row_bytes) {
                    memcpy(*io_buf, base, out_cap);
                } else {
                    const uint8_t *src_ptr = (const uint8_t *)base;
                    for (uint32_t y = 0; y < target_h; y++) {
                        memcpy(*io_buf + (size_t)y * dst_row_bytes,
                               src_ptr + (size_t)y * row_bytes,
                               dst_row_bytes);
                    }
                }
            }

            *out_len = out_cap;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_ERR_SESSION;
        } @finally {
            if (pixel_locked) {
                unlock_fn(img_buf_ptr, (uint64_t)kCVPixelBufferLock_ReadOnly);
            }
        }
    }
}

int avf_copy_cv_pixel_buffer_bgra_with_scratch(void *img_buf_ptr,
                                               uint32_t target_w,
                                               uint32_t target_h,
                                               uint8_t **io_buf,
                                               uint32_t *io_cap,
                                               uint32_t *out_len,
                                               void **io_vimage_buf,
                                               size_t *io_vimage_cap,
                                               AvfPixelBufferLockFn lock_fn,
                                               AvfPixelBufferLockFn unlock_fn)
{
    return avf_copy_cv_pixel_buffer_bgra_with_scratch_impl(img_buf_ptr,
                                                           target_w,
                                                           target_h,
                                                           io_buf,
                                                           io_cap,
                                                           out_len,
                                                           io_vimage_buf,
                                                           io_vimage_cap,
                                                           lock_fn,
                                                           unlock_fn,
                                                           UINT32_MAX,
                                                           UINT32_MAX,
                                                           UINT64_MAX);
}

int avf_copy_cv_pixel_buffer_bgra(void *img_buf_ptr,
                                  uint32_t target_w,
                                  uint32_t target_h,
                                  uint8_t **io_buf,
                                  uint32_t *io_cap,
                                  uint32_t *out_len,
                                  AvfPixelBufferLockFn lock_fn,
                                  AvfPixelBufferLockFn unlock_fn)
{
    @autoreleasepool {
        return avf_copy_cv_pixel_buffer_bgra_with_scratch(img_buf_ptr,
                                                          target_w,
                                                          target_h,
                                                          io_buf,
                                                          io_cap,
                                                          out_len,
                                                          NULL,
                                                          NULL,
                                                          lock_fn,
                                                          unlock_fn);
    }
}

static int avf_camera_ingest_pixel_buffer(struct AvfCameraOpaque *cam,
                                          void *img_buf_ptr,
                                          uint64_t ts_us,
                                          uint64_t exposure_us,
                                          AvfPixelBufferLockFn lock_fn,
                                          AvfPixelBufferLockFn unlock_fn)
{
    if (!cam || !cam->sync_obj || !img_buf_ptr || !lock_fn || !unlock_fn) {
        return AVF_ERR_SESSION;
    }

    @autoreleasepool {
        AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;

        pthread_mutex_lock(&sync->mutex);
        if (sync->stopped || sync->disconnected) {
            pthread_mutex_unlock(&sync->mutex);
            return AVF_ERR_STOPPED;
        }
        uint32_t out_w = cam->target_w;
        uint32_t out_h = cam->target_h;
        pthread_mutex_unlock(&sync->mutex);

        uint32_t copied_len = 0;
        int copy_rc = avf_copy_cv_pixel_buffer_bgra_with_scratch_impl(
            img_buf_ptr,
            out_w,
            out_h,
            &cam->staging_data,
            &cam->staging_cap,
            &copied_len,
            &cam->vimage_temp_buf,
            &cam->vimage_temp_cap,
            lock_fn,
            unlock_fn,
            cam->max_source_width,
            cam->max_source_height,
            cam->max_source_bytes);
        if (copy_rc != AVF_OK) {
            pthread_mutex_lock(&sync->mutex);
            if (!sync->stopped && !sync->disconnected && !sync->cancelled) {
                sync->last_error = copy_rc;
                pthread_cond_broadcast(&sync->cond);
            }
            pthread_mutex_unlock(&sync->mutex);
            return copy_rc;
        }

        pthread_mutex_lock(&sync->mutex);
        if (sync->stopped || sync->disconnected) {
            pthread_mutex_unlock(&sync->mutex);
            return AVF_ERR_STOPPED;
        }

        uint8_t *tmp_data  = cam->frame_data;
        uint32_t tmp_cap   = cam->frame_data_cap;
        cam->frame_data     = cam->staging_data;
        cam->frame_data_cap = cam->staging_cap;
        cam->staging_data   = tmp_data;
        cam->staging_cap    = tmp_cap;

        cam->frame_data_len = copied_len;
        cam->width          = out_w;
        cam->height         = out_h;
        cam->sequence      += 1;
        cam->timestamp_us   = ts_us;
        cam->exposure_us    = exposure_us;
        sync->has_frame     = 1;

        pthread_cond_signal(&sync->cond);
        pthread_mutex_unlock(&sync->mutex);
        return AVF_OK;
    }
}

int avf_camera_ingest_pixel_buffer_for_test(struct AvfCameraOpaque *cam,
                                            void *img_buf_ptr,
                                            uint64_t ts_us,
                                            uint64_t exposure_us,
                                            AvfPixelBufferLockFn lock_fn,
                                            AvfPixelBufferLockFn unlock_fn)
{
    @autoreleasepool {
        return avf_camera_ingest_pixel_buffer(cam,
                                              img_buf_ptr,
                                              ts_us,
                                              exposure_us,
                                              lock_fn,
                                              unlock_fn);
    }
}

// ─── AvfDelegate ─────────────────────────────────────────────────────────────

@interface AvfDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, assign) struct AvfCameraOpaque *cam;
@end

@implementation AvfDelegate

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection
{
    (void)output;
    (void)connection;
    @autoreleasepool {
        @try {
            struct AvfCameraOpaque *cam = self.cam;
            if (!cam || !cam->sync_obj) return;
            if (!sampleBuffer || !CMSampleBufferIsValid(sampleBuffer) ||
                !CMSampleBufferDataIsReady(sampleBuffer)) return;

            CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sampleBuffer);
            if (!imgBuf) return;

            CMTime pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer);
            uint64_t ts = 0ULL;
            if (CMTIME_IS_NUMERIC(pts)) {
                ts = avf_pts_seconds_to_us(CMTimeGetSeconds(pts));
            }

            // Note: AVCaptureDevice.exposureDuration is iOS-only (API_UNAVAILABLE on macOS).
            uint64_t exp_us = 0;

            (void)avf_camera_ingest_pixel_buffer(cam,
                                                 (void *)imgBuf,
                                                 ts,
                                                 exp_us,
                                                 avf_cv_lock_adapter,
                                                 avf_cv_unlock_adapter);
        } @catch (NSException *ex) {
            (void)ex;
        }
    }
}

@end

// ─── Permission & Discovery Helpers ──────────────────────────────────────────

static int map_auth_status(AVAuthorizationStatus status)
{
    switch (status) {
        case AVAuthorizationStatusAuthorized:    return AVF_PERM_GRANTED;
        case AVAuthorizationStatusDenied:        return AVF_PERM_DENIED;
        case AVAuthorizationStatusRestricted:    return AVF_PERM_RESTRICTED;
        case AVAuthorizationStatusNotDetermined: return AVF_PERM_NOT_DETERMINED;
        default:                                 return AVF_PERM_DENIED;
    }
}

int avf_permission_status(void)
{
    @autoreleasepool {
        @try {
            AVAuthorizationStatus status =
                [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
            return map_auth_status(status);
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_PERM_DENIED;
        }
    }
}

int avf_request_permission_timeout(uint64_t timeout_ms)
{
    @autoreleasepool {
        @try {
            AVAuthorizationStatus status =
                [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];

            if (status == AVAuthorizationStatusNotDetermined) {
                if (timeout_ms == 0) {
                    return AVF_PERM_NOT_DETERMINED;
                }

                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                if (!sem) {
                    return AVF_PERM_NOT_DETERMINED;
                }

                const uint64_t max_ms = (uint64_t)(INT64_MAX / (int64_t)NSEC_PER_MSEC);
                int64_t delta_ns = (timeout_ms >= max_ms)
                    ? INT64_MAX
                    : (int64_t)(timeout_ms * (uint64_t)NSEC_PER_MSEC);
                dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, delta_ns);

                [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                       completionHandler:^(BOOL granted) {
                    (void)granted;
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, deadline);
                status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
            }

            return map_auth_status(status);
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_PERM_DENIED;
        }
    }
}

int avf_request_permission(void)
{
    return avf_request_permission_timeout(AVF_PERMISSION_TIMEOUT_MS);
}

int avf_should_pump_discovery_runloop(int is_main_thread)
{
    return is_main_thread ? 0 : 1;
}

/// Enumerate all video capture devices using modern `AVCaptureDeviceDiscoverySession`
/// (with external UVC & Continuity Camera support) sorted deterministically by `uniqueID`.
static NSArray<AVCaptureDevice *> *enumerate_video_devices(void)
{
    // In headless CLI worker threads without an active AppKit event loop, CoreMediaIO USB
    // attach/detach notifications queue on the thread's CFRunLoop and do not refresh
    // `AVCaptureDeviceDiscoverySession` until the run loop is briefly pumped.
    // Never pump `kCFRunLoopDefaultMode` on the main thread (avoids GUI event re-entrancy
    // panics and 10 ms UI stalls); on background threads return as soon as a source fires.
    if (avf_should_pump_discovery_runloop([NSThread isMainThread] ? 1 : 0)) {
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.01, true);
    }

    NSMutableArray<AVCaptureDeviceType> *types = [NSMutableArray array];
    [types addObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
#if defined(__MAC_14_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_14_0
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
        [types addObject:AVCaptureDeviceTypeContinuityCamera];
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [types addObject:AVCaptureDeviceTypeExternalUnknown];
#pragma clang diagnostic pop
    }
#else
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    [types addObject:AVCaptureDeviceTypeExternalUnknown];
#pragma clang diagnostic pop
#endif

    AVCaptureDeviceDiscoverySession *session =
        [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:types
                                                               mediaType:AVMediaTypeVideo
                                                                position:AVCaptureDevicePositionUnspecified];
    NSMutableArray<AVCaptureDevice *> *connected =
        [NSMutableArray arrayWithCapacity:session.devices.count];
    for (AVCaptureDevice *dev in session.devices) {
        if (dev.isConnected) {
            [connected addObject:dev];
        }
    }
    return [connected sortedArrayUsingComparator:^NSComparisonResult(AVCaptureDevice *a,
                                                                     AVCaptureDevice *b) {
        return [a.uniqueID compare:b.uniqueID];
    }];
}

static char *dup_nsstring(NSString *s)
{
    const char *utf8 = s ? [s UTF8String] : "";
    if (!utf8) utf8 = "";
    return strdup(utf8);
}

int avf_list_devices(AvfDeviceList *out_list)
{
    if (!out_list) return AVF_ERR_SESSION;
    out_list->devices = NULL;
    out_list->count   = 0;

    @autoreleasepool {
        AvfDeviceInfo *arr = NULL;
        uint32_t count = 0;
        @try {
            NSArray<AVCaptureDevice *> *devices = enumerate_video_devices();
            count = (uint32_t)devices.count;
            if (count == 0) {
                return AVF_OK;
            }

            arr = (AvfDeviceInfo *)calloc(count, sizeof(AvfDeviceInfo));
            if (!arr) return AVF_ERR_SESSION;

            for (uint32_t i = 0; i < count; i++) {
                AVCaptureDevice *dev = devices[i];
                arr[i].index     = i;
                arr[i].name      = dup_nsstring(dev.localizedName);
                arr[i].unique_id = dup_nsstring(dev.uniqueID);
                arr[i].model_id  = dup_nsstring(dev.modelID);

                NSArray<AVCaptureDeviceFormat *> *formats = dev.formats;
                uint32_t cap = (uint32_t)formats.count;
                if (cap > 0) {
                    AvfModeInfo *modes = (AvfModeInfo *)calloc(cap, sizeof(AvfModeInfo));
                    uint32_t m_count = 0;
                    if (modes) {
                        for (AVCaptureDeviceFormat *fmt in formats) {
                            CMFormatDescriptionRef desc = fmt.formatDescription;
                            if (!desc) continue;
                            CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(desc);
                            if (dim.width <= 0 || dim.height <= 0) continue;

                            double min_fps = INFINITY;
                            double max_fps = 0.0;
                            for (AVFrameRateRange *r in fmt.videoSupportedFrameRateRanges) {
                                if (!avf_is_valid_fps_range(r.minFrameRate, r.maxFrameRate)) {
                                    continue;
                                }
                                if (r.minFrameRate < min_fps) min_fps = r.minFrameRate;
                                if (r.maxFrameRate > max_fps) max_fps = r.maxFrameRate;
                            }
                            if (!isfinite(max_fps) || max_fps <= 0.0) continue;
                            if (!isfinite(min_fps) || min_fps > max_fps) min_fps = max_fps;

                            uint32_t min_u32 = avf_clamp_fps_u32(min_fps);
                            uint32_t max_u32 = avf_clamp_fps_u32(max_fps);
                            if (min_u32 > max_u32) min_u32 = max_u32;

                            modes[m_count].width   = (uint32_t)dim.width;
                            modes[m_count].height  = (uint32_t)dim.height;
                            modes[m_count].min_fps = min_u32;
                            modes[m_count].max_fps = max_u32;
                            m_count++;
                        }
                        arr[i].modes      = modes;
                        arr[i].mode_count = m_count;
                    }
                }
            }

            out_list->devices = arr;
            out_list->count   = count;
            arr = NULL;
        } @catch (NSException *ex) {
            (void)ex;
            if (arr) {
                out_list->devices = arr;
                out_list->count   = count;
            }
            avf_free_device_list(out_list);
            return AVF_ERR_SESSION;
        }
    }

    return AVF_OK;
}

void avf_free_device_list(AvfDeviceList *list)
{
    if (!list || !list->devices) return;
    for (uint32_t i = 0; i < list->count; i++) {
        free(list->devices[i].name);
        free(list->devices[i].unique_id);
        free(list->devices[i].model_id);
        free(list->devices[i].modes);
    }
    free(list->devices);
    list->devices = NULL;
    list->count   = 0;
}

// ─── Negotiation Helpers ─────────────────────────────────────────────────────

typedef struct {
    int64_t res_err;
    int64_t primary_fps_key;
    int     below_target;
    int     fmt_pen;
    int64_t raw_fps_err_milli;
    int64_t neg_fps_milli;
} AvfModeKey;

static int avf_mode_key_better(AvfModeKey a, AvfModeKey b)
{
    if (a.res_err != b.res_err) return a.res_err < b.res_err;
    if (a.primary_fps_key != b.primary_fps_key) return a.primary_fps_key < b.primary_fps_key;
    if (a.below_target != b.below_target) return a.below_target < b.below_target;
    if (a.fmt_pen != b.fmt_pen) return a.fmt_pen < b.fmt_pen;
    if (a.raw_fps_err_milli != b.raw_fps_err_milli) return a.raw_fps_err_milli < b.raw_fps_err_milli;
    return a.neg_fps_milli < b.neg_fps_milli;
}

static AVFrameRateRange *pick_best_fps_range(AVCaptureDeviceFormat *fmt,
                                             double target_fps,
                                             double *out_clamped_fps,
                                             CMTime *out_duration)
{
    AVFrameRateRange *bestRange = nil;
    double bestClamped = 30.0;

    if (target_fps <= 0.0) {
        double highestMax = -1.0;
        for (AVFrameRateRange *range in fmt.videoSupportedFrameRateRanges) {
            if (!avf_is_valid_fps_range(range.minFrameRate, range.maxFrameRate)) {
                continue;
            }
            if (range.maxFrameRate > highestMax) {
                highestMax  = range.maxFrameRate;
                bestClamped = range.maxFrameRate;
                bestRange   = range;
            }
        }
        if (!bestRange) return nil;
        if (out_clamped_fps) *out_clamped_fps = bestClamped;
        if (out_duration)    *out_duration    = bestRange.minFrameDuration;
        return bestRange;
    }

    double bestErr = INFINITY;
    bestClamped = target_fps;

    for (AVFrameRateRange *range in fmt.videoSupportedFrameRateRanges) {
        if (!avf_is_valid_fps_range(range.minFrameRate, range.maxFrameRate)) {
            continue;
        }
        double clamped = fmin(fmax(target_fps, range.minFrameRate), range.maxFrameRate);
        double err = fabs(clamped - target_fps);
        if (err < bestErr - 1e-6 ||
            (fabs(err - bestErr) <= 1e-6 &&
             bestRange != nil &&
             range.maxFrameRate > bestRange.maxFrameRate)) {
            bestErr = err;
            bestClamped = clamped;
            bestRange = range;
        }
    }

    if (!bestRange) return nil;

    CMTime chosen;
    if (bestRange.maxFrameRate - bestRange.minFrameRate < 0.01) {
        chosen = bestRange.minFrameDuration;
    } else {
        int32_t clamped_int = avf_clamp_fps_i32(bestClamped);
        chosen = CMTimeMake(1, clamped_int);
        if (CMTimeCompare(chosen, bestRange.minFrameDuration) < 0) {
            chosen = bestRange.minFrameDuration;
        } else if (CMTimeCompare(chosen, bestRange.maxFrameDuration) > 0) {
            chosen = bestRange.maxFrameDuration;
        }
    }

    if (out_clamped_fps) *out_clamped_fps = bestClamped;
    if (out_duration)    *out_duration    = chosen;
    return bestRange;
}

// ─── Internal Negotiation / Exception-Safe Configuration Helpers ─────────────

// Packed BGRA32 byte size (overflow-safe).
static uint64_t avf_bgra_bytes(uint32_t width, uint32_t height)
{
    uint64_t px = (uint64_t)width * (uint64_t)height;
    if (px > UINT64_MAX / 4ULL) return UINT64_MAX;
    return px * 4ULL;
}

// Divide before alignment to avoid overflowing row_bytes * height.
static uint64_t avf_source_row_limit(uint64_t max_source_bytes, uint32_t height)
{
    if (height == 0) return 0;
    uint64_t row = max_source_bytes / (uint64_t)height;
    if (row > UINT64_MAX - 63ULL) return UINT64_MAX;
    return (row + 63ULL) & ~63ULL;
}

static int avf_apply_session_preset_fallback_limited(void *session_ptr, uint32_t width,
                                                      uint32_t height, uint32_t max_width,
                                                      uint32_t max_height,
                                                      uint64_t max_source_bytes)
{
    if (!session_ptr) return AVF_ERR_SESSION;

    @autoreleasepool {
        AVCaptureSession *session = (__bridge AVCaptureSession *)session_ptr;
        @try {
            struct {
                NSString * __unsafe_unretained preset;
                uint32_t w;
                uint32_t h;
            } kPresets[] = {
                { AVCaptureSessionPreset352x288,   352,  288 },
                { AVCaptureSessionPreset640x480,   640,  480 },
                { AVCaptureSessionPreset1280x720,  1280, 720 },
                { AVCaptureSessionPreset1920x1080, 1920, 1080 },
            };

            NSString *chosenPreset = nil;
            BOOL foundPreset = NO;
            BOOL sawLimitedPreset = NO;
            int64_t bestPresetScore = INT64_MAX;

            for (size_t i = 0; i < sizeof(kPresets) / sizeof(kPresets[0]); i++) {
                if (![session canSetSessionPreset:kPresets[i].preset]) continue;
                uint64_t preset_bytes = avf_bgra_bytes(kPresets[i].w, kPresets[i].h);
                if (kPresets[i].w > max_width || kPresets[i].h > max_height ||
                    preset_bytes > max_source_bytes) {
                    sawLimitedPreset = YES;
                    continue;
                }
                int64_t dw = llabs((int64_t)kPresets[i].w - (int64_t)width);
                int64_t dh = llabs((int64_t)kPresets[i].h - (int64_t)height);
                if (dw + dh < bestPresetScore) {
                    bestPresetScore = dw + dh;
                    chosenPreset    = kPresets[i].preset;
                    foundPreset     = YES;
                }
            }

            // PresetHigh has unknown dimensions; allow it only for the unbounded wrapper.
            if (!foundPreset && max_width == UINT32_MAX && max_height == UINT32_MAX &&
                max_source_bytes == UINT64_MAX &&
                [session canSetSessionPreset:AVCaptureSessionPresetHigh]) {
                chosenPreset = AVCaptureSessionPresetHigh;
                foundPreset  = YES;
            }

            if (!foundPreset) {
                return sawLimitedPreset ? AVF_ERR_LIMIT : AVF_ERR_SESSION;
            }

            session.sessionPreset = chosenPreset;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_ERR_SESSION;
        }
    }
}

int avf_apply_session_preset_fallback(void *session_ptr, uint32_t width, uint32_t height)
{
    return avf_apply_session_preset_fallback_limited(session_ptr,
                                                     width,
                                                     height,
                                                     UINT32_MAX,
                                                     UINT32_MAX,
                                                     UINT64_MAX);
}

int avf_configure_device_format(void *device_ptr,
                                void *best_format_ptr,
                                int has_duration,
                                int64_t duration_value,
                                int32_t duration_timescale,
                                int max_fps_mode,
                                uint32_t requested_fps,
                                double best_clamped_fps,
                                int *out_config_lock_held,
                                uint32_t *out_negotiated_fps)
{
    if (out_config_lock_held) {
        *out_config_lock_held = 0;
    }
    if (!device_ptr || !best_format_ptr || !out_config_lock_held || !out_negotiated_fps) {
        return AVF_ERR_SESSION;
    }

    @autoreleasepool {
        AVCaptureDevice *device = (__bridge AVCaptureDevice *)device_ptr;
        AVCaptureDeviceFormat *bestFormat = (__bridge AVCaptureDeviceFormat *)best_format_ptr;
        BOOL locked = NO;

        @try {
            NSError *error = nil;
            locked = [device lockForConfiguration:&error];
            if (!locked) {
                return AVF_ERR_SESSION;
            }

            device.activeFormat = bestFormat;

            if (has_duration) {
                // On macOS 15+, setting `activeVideoMinFrameDuration` / `activeVideoMaxFrameDuration`
                // throws `NSInvalidArgumentException` if `autoVideoFrameRateEnabled` is YES.
                SEL isVfrEnabledSel = NSSelectorFromString(@"isAutoVideoFrameRateEnabled");
                SEL setVfrEnabledSel = NSSelectorFromString(@"setAutoVideoFrameRateEnabled:");
                if ([device respondsToSelector:isVfrEnabledSel] &&
                    [device respondsToSelector:setVfrEnabledSel]) {
                    BOOL vfrSupported = YES;
                    SEL isVfrSupportedSel = NSSelectorFromString(@"isAutoVideoFrameRateSupported");
                    if ([bestFormat respondsToSelector:isVfrSupportedSel]) {
                        vfrSupported = ((BOOL (*)(id, SEL))objc_msgSend)(bestFormat, isVfrSupportedSel);
                    }
                    if (vfrSupported) {
                        BOOL vfrEnabled = ((BOOL (*)(id, SEL))objc_msgSend)(device, isVfrEnabledSel);
                        if (vfrEnabled) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(device, setVfrEnabledSel, NO);
                        }
                    }
                }

                // Reset both bounds to `kCMTimeInvalid` before applying the target duration so
                // lowering FPS on the same `activeFormat` can never violate `min <= max`.
                device.activeVideoMinFrameDuration = kCMTimeInvalid;
                device.activeVideoMaxFrameDuration = kCMTimeInvalid;

                CMTime bestDuration = CMTimeMake(duration_value, duration_timescale);
                if (CMTIME_IS_VALID(bestDuration)) {
                    device.activeVideoMinFrameDuration = bestDuration;
                    device.activeVideoMaxFrameDuration = bestDuration;
                }
            }

            uint32_t negotiated_fps = max_fps_mode ? 30 : requested_fps;
            CMTime appliedMin = device.activeVideoMinFrameDuration;
            if (CMTIME_IS_VALID(appliedMin) && appliedMin.value > 0 && appliedMin.timescale > 0) {
                double appliedFps = (double)appliedMin.timescale / (double)appliedMin.value;
                if (isfinite(appliedFps) && appliedFps >= 0.5 && appliedFps < 100000.0) {
                    negotiated_fps = avf_clamp_fps_u32(appliedFps);
                } else {
                    negotiated_fps = avf_clamp_fps_u32(best_clamped_fps);
                }
            } else {
                negotiated_fps = avf_clamp_fps_u32(best_clamped_fps);
            }

            *out_config_lock_held = 1;
            *out_negotiated_fps   = negotiated_fps;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            if (locked) {
                @try {
                    [device unlockForConfiguration];
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
            }
            *out_config_lock_held = 0;
            return AVF_ERR_SESSION;
        }
    }
}

static int avf_device_active_format_within_limits(AVCaptureDevice *device,
                                                 uint32_t max_width,
                                                 uint32_t max_height,
                                                 uint64_t max_source_bytes)
{
    if (!device) return 0;
    AVCaptureDeviceFormat *activeFormat = device.activeFormat;
    if (!activeFormat) return 0;
    CMFormatDescriptionRef desc = activeFormat.formatDescription;
    if (!desc) return 0;
    CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(desc);
    if (dim.width <= 0 || dim.height <= 0) return 0;
    if ((uint32_t)dim.width > max_width || (uint32_t)dim.height > max_height) return 0;
    uint64_t bytes =
        avf_bgra_bytes((uint32_t)dim.width, (uint32_t)dim.height);
    return bytes <= max_source_bytes;
}

// ─── C API ───────────────────────────────────────────────────────────────────

int avf_camera_open_by_id(const char *device_id,
                          uint32_t width, uint32_t height, uint32_t fps,
                          uint32_t max_width, uint32_t max_height,
                          uint64_t max_source_bytes,
                          uint32_t *actual_width, uint32_t *actual_height,
                          uint32_t *actual_fps,
                          struct AvfCameraOpaque **out_cam)
{
    uint64_t px_count = (uint64_t)width * (uint64_t)height;
    if (px_count == 0 || px_count > (uint64_t)(UINT32_MAX / 4U) || !device_id ||
        !actual_width || !actual_height || !out_cam) {
        return AVF_ERR_SESSION;
    }
    if (width > max_width || height > max_height ||
        px_count > max_source_bytes / 4ULL) {
        return AVF_ERR_LIMIT;
    }
    uint64_t buf_size64 = px_count * 4ULL;

    @autoreleasepool {
        AVCaptureDevice *device = nil;
        AVCaptureSession *session = nil;
        AVCaptureVideoDataOutput *videoOutput = nil;
        AvfDelegate *delegate = nil;
        id disconnectObs = nil;
        id runtimeErrObs = nil;
        int config_lock_held = 0;
        struct AvfCameraOpaque *cam = NULL;

        @try {
            // Look up the requested device before prompting for camera permission so
            // nonexistent devices fail fast without triggering TCC permission prompts.
            NSArray<AVCaptureDevice *> *devices = enumerate_video_devices();

            // First try matching exact `uniqueID`; if not found, parse as numeric index.
            NSString *reqId = [NSString stringWithUTF8String:device_id];
            if (reqId) {
                for (AVCaptureDevice *cand in devices) {
                    if ([cand.uniqueID isEqualToString:reqId]) {
                        device = cand;
                        break;
                    }
                }
            }
            if (!device) {
                char *endptr = NULL;
                unsigned long idx = strtoul(device_id, &endptr, 10);
                if (endptr != device_id && *endptr == '\0' && idx < (unsigned long)devices.count) {
                    device = devices[(NSUInteger)idx];
                }
            }
            if (!device) {
                return AVF_ERR_DEVICE_NOT_FOUND;
            }

            if (avf_request_permission() != AVF_PERM_GRANTED) {
                return AVF_ERR_PERMISSION;
            }

            session = [[AVCaptureSession alloc] init];
            [session beginConfiguration];

            NSError *error = nil;
            AVCaptureDeviceInput *inputDev =
                [AVCaptureDeviceInput deviceInputWithDevice:device error:&error];
            if (!inputDev || ![session canAddInput:inputDev]) {
                [session commitConfiguration];
                return AVF_ERR_SESSION;
            }
            [session addInput:inputDev];

            videoOutput = [[AVCaptureVideoDataOutput alloc] init];
            videoOutput.videoSettings = @{
                (NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
            };
            videoOutput.alwaysDiscardsLateVideoFrames = YES;

            if (![session canAddOutput:videoOutput]) {
                [session commitConfiguration];
                return AVF_ERR_SESSION;
            }
            [session addOutput:videoOutput];

            int max_fps_mode = (fps == 0);
            double target_fps = max_fps_mode ? 0.0 : (double)fps;
            int64_t target_milli = avf_fps_to_milli(target_fps);
            AVCaptureDeviceFormat *bestFormat = nil;
            CMTime bestDuration = kCMTimeInvalid;
            double bestClampedFps = max_fps_mode ? 30.0 : target_fps;
            AvfModeKey bestKey = { INT64_MAX, INT64_MAX, INT_MAX, INT_MAX, INT64_MAX, INT64_MAX };
            int saw_limited_format = 0;
            int saw_in_limit_format = 0;

            for (AVCaptureDeviceFormat *fmt in device.formats) {
                CMFormatDescriptionRef desc = fmt.formatDescription;
                if (!desc) continue;
                CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(desc);
                if (dim.width <= 0 || dim.height <= 0) continue;
                uint64_t src_bytes =
                    avf_bgra_bytes((uint32_t)dim.width, (uint32_t)dim.height);
                if ((uint32_t)dim.width > max_width || (uint32_t)dim.height > max_height ||
                    src_bytes > max_source_bytes) {
                    saw_limited_format = 1;
                    continue;
                }
                saw_in_limit_format = 1;

                double fmtClampedFps = 30.0;
                CMTime fmtDuration = kCMTimeInvalid;
                AVFrameRateRange *range =
                    pick_best_fps_range(fmt, target_fps, &fmtClampedFps, &fmtDuration);
                if (!range) continue;

                int64_t dw = llabs((int64_t)dim.width  - (int64_t)width);
                int64_t dh = llabs((int64_t)dim.height - (int64_t)height);
                int64_t res_err = dw + dh;
                int64_t fps_milli = avf_fps_to_milli(fmtClampedFps);

                FourCharCode sub = CMFormatDescriptionGetMediaSubType(desc);
                int fmt_pen = 2;
                if (sub == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                    sub == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
                    fmt_pen = 0;
                } else if (sub == kCVPixelFormatType_422YpCbCr8_yuvs ||
                           sub == kCVPixelFormatType_422YpCbCr8) {
                    fmt_pen = 1;
                }

                AvfModeKey key;
                if (max_fps_mode) {
                    int64_t rounded_fps = (fps_milli + 500) / 1000;
                    key.res_err           = res_err;
                    key.primary_fps_key   = -rounded_fps;
                    key.below_target      = 0;
                    key.fmt_pen           = fmt_pen;
                    key.raw_fps_err_milli = 0;
                    key.neg_fps_milli     = -fps_milli;
                } else {
                    int64_t raw_diff = llabs(fps_milli - target_milli);
                    int64_t bucket   = (raw_diff <= 500) ? 0 : raw_diff;
                    int below        = (bucket > 0 && fps_milli < target_milli) ? 1 : 0;
                    key.res_err           = res_err;
                    key.primary_fps_key   = bucket;
                    key.below_target      = below;
                    key.fmt_pen           = fmt_pen;
                    key.raw_fps_err_milli = raw_diff;
                    key.neg_fps_milli     = -fps_milli;
                }

                if (!bestFormat || avf_mode_key_better(key, bestKey)) {
                    bestKey        = key;
                    bestFormat     = fmt;
                    bestDuration   = fmtDuration;
                    bestClampedFps = fmtClampedFps;
                }
            }

            uint32_t negotiated_fps = max_fps_mode ? 30 : fps;
            int format_ok = 0;
            int has_duration = 0;
            if (bestFormat) {
                has_duration = CMTIME_IS_VALID(bestDuration) ? 1 : 0;
                int fmt_rc = avf_configure_device_format(
                    (__bridge void *)device,
                    (__bridge void *)bestFormat,
                    has_duration,
                    has_duration ? bestDuration.value : 0,
                    has_duration ? bestDuration.timescale : 0,
                    max_fps_mode,
                    fps,
                    bestClampedFps,
                    &config_lock_held,
                    &negotiated_fps);
                if (fmt_rc == AVF_OK) {
                    format_ok = 1;
                }
            }

            if (!format_ok) {
                int fallback_rc = avf_apply_session_preset_fallback_limited(
                    (__bridge void *)session,
                    width,
                    height,
                    max_width,
                    max_height,
                    max_source_bytes);
                if (fallback_rc != AVF_OK) {
                    [session commitConfiguration];
                    // Preserve configuration errors when an in-limit format existed.
                    return (bestFormat == nil && !saw_in_limit_format &&
                            (fallback_rc == AVF_ERR_LIMIT || saw_limited_format))
                               ? AVF_ERR_LIMIT
                               : AVF_ERR_SESSION;
                }
            }

            [session commitConfiguration];

            // Release the device configuration lock before returning to Rust:
            // `AvfBackend` is `Send`, so keeping `lockForConfiguration:` held across FFI
            // calls would allow cross-thread `unlockForConfiguration`, conflict with
            // `avf_set_auto_*` control setters, and retain the exclusive lock indefinitely
            // if `start()` is never called. `avf_camera_start()` re-acquires the lock and
            // re-applies `configured_format` around `[session startRunning]` on the calling
            // thread, unlocking in its `@finally` block.
            if (config_lock_held && device) {
                @try {
                    [device unlockForConfiguration];
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
                config_lock_held = 0;
            }

            // Preset output dimensions do not bound the native source format.
            if (!avf_device_active_format_within_limits(device,
                                                        max_width,
                                                        max_height,
                                                        max_source_bytes)) {
                return AVF_ERR_LIMIT;
            }

            cam = (struct AvfCameraOpaque *)calloc(1, sizeof(struct AvfCameraOpaque));
            if (!cam) {
                return AVF_ERR_SESSION;
            }

            AvfCameraSync *syncObj = [[AvfCameraSync alloc] init];
            if (!syncObj) {
                free(cam);
                cam = NULL;
                return AVF_ERR_SESSION;
            }

            cam->target_w = width;
            cam->target_h = height;
            cam->width    = width;
            cam->height   = height;

            uint32_t buf_size = (uint32_t)buf_size64;
            cam->frame_data   = (uint8_t *)calloc(1, buf_size);
            if (!cam->frame_data) {
                free(cam);
                cam = NULL;
                return AVF_ERR_SESSION;
            }
            cam->frame_data_cap = buf_size;
            cam->max_source_width = max_width;
            cam->max_source_height = max_height;
            cam->max_source_bytes = max_source_bytes;
            cam->source_limits_enforced = 1;

            // Retain `syncObj` onto `cam` before wiring delegate and notification observers.
            cam->sync_obj = CFBridgingRetain(syncObj);

            delegate     = [[AvfDelegate alloc] init];
            delegate.cam = cam;

            dispatch_queue_t queue =
                dispatch_queue_create("com.rustcv.camera.capture", DISPATCH_QUEUE_SERIAL);
            [videoOutput setSampleBufferDelegate:delegate queue:queue];

            // Notification blocks strongly capture ARC-managed `syncObj` (never raw `cam`),
            // eliminating any UAF if Foundation delivers a snapshotted notification concurrently
            // with `avf_camera_free`.
            NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
            disconnectObs = [nc addObserverForName:AVCaptureDeviceWasDisconnectedNotification
                                            object:device
                                             queue:nil
                                        usingBlock:^(NSNotification *note) {
                (void)note;
                pthread_mutex_lock(&syncObj->mutex);
                syncObj->disconnected = 1;
                pthread_cond_broadcast(&syncObj->cond);
                pthread_mutex_unlock(&syncObj->mutex);
            }];
            runtimeErrObs = [nc addObserverForName:AVCaptureSessionRuntimeErrorNotification
                                            object:session
                                             queue:nil
                                        usingBlock:^(NSNotification *note) {
                (void)note;
                pthread_mutex_lock(&syncObj->mutex);
                syncObj->disconnected = 1;
                pthread_cond_broadcast(&syncObj->cond);
                pthread_mutex_unlock(&syncObj->mutex);
            }];

            cam->session              = CFBridgingRetain(session);
            cam->video_output         = CFBridgingRetain(videoOutput);
            cam->capture_queue        = CFBridgingRetain(queue);
            cam->delegate_obj         = CFBridgingRetain(delegate);
            cam->device               = CFBridgingRetain(device);
            cam->disconnect_observer  = CFBridgingRetain(disconnectObs);
            cam->runtime_err_observer = CFBridgingRetain(runtimeErrObs);
            cam->config_lock_held     = config_lock_held;
            if (format_ok && bestFormat) {
                cam->configured_format       = CFBridgingRetain(bestFormat);
                cam->configured_duration     = bestDuration;
                cam->has_configured_duration = has_duration;
                cam->configured_max_fps_mode = max_fps_mode;
                cam->configured_fps          = fps;
                cam->configured_clamped_fps  = bestClampedFps;
            }

            *actual_width  = width;
            *actual_height = height;
            if (actual_fps) *actual_fps = negotiated_fps;
            *out_cam       = cam;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
            if (disconnectObs) {
                @try { [nc removeObserver:disconnectObs]; } @catch (NSException *ignored) { (void)ignored; }
            }
            if (runtimeErrObs) {
                @try { [nc removeObserver:runtimeErrObs]; } @catch (NSException *ignored) { (void)ignored; }
            }
            if (videoOutput) {
                @try { [videoOutput setSampleBufferDelegate:nil queue:NULL]; } @catch (NSException *ignored) { (void)ignored; }
            }
            if (delegate) {
                delegate.cam = NULL;
            }
            if (config_lock_held && device) {
                @try { [device unlockForConfiguration]; } @catch (NSException *ignored) { (void)ignored; }
                config_lock_held = 0;
            }
            if (cam) {
                if (cam->disconnect_observer)  CFRelease(cam->disconnect_observer);
                if (cam->runtime_err_observer) CFRelease(cam->runtime_err_observer);
                if (cam->video_output)         CFRelease(cam->video_output);
                if (cam->capture_queue)        CFRelease(cam->capture_queue);
                if (cam->session)              CFRelease(cam->session);
                if (cam->delegate_obj)         CFRelease(cam->delegate_obj);
                if (cam->device)               CFRelease(cam->device);
                if (cam->configured_format)    CFRelease(cam->configured_format);
                if (cam->sync_obj)             CFRelease(cam->sync_obj);
                free(cam->frame_data);
                free(cam->staging_data);
                free(cam->vimage_temp_buf);
                free(cam);
            }
            return AVF_ERR_SESSION;
        }
    }
}

int avf_camera_start(struct AvfCameraOpaque *cam)
{
    if (!cam || !cam->sync_obj || !cam->session) {
        return AVF_ERR_SESSION;
    }
    @autoreleasepool {
        AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;

        @try {
            pthread_mutex_lock(&sync->mutex);
            int was_disconnected = sync->disconnected;
            if (!was_disconnected) {
                // Discard any queued frame/error from a previous stream before starting.
                sync->has_frame  = 0;
                sync->last_error = 0;
            }
            pthread_mutex_unlock(&sync->mutex);
            if (was_disconnected) {
                return AVF_ERR_DISCONNECTED;
            }

            if (cam->device) {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                if (!device.isConnected) {
                    pthread_mutex_lock(&sync->mutex);
                    sync->disconnected = 1;
                    pthread_cond_broadcast(&sync->cond);
                    pthread_mutex_unlock(&sync->mutex);
                    return AVF_ERR_DISCONNECTED;
                }
            }

            if (!cam->config_lock_held && cam->configured_format && cam->device) {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                AVCaptureDeviceFormat *fmt =
                    (__bridge AVCaptureDeviceFormat *)cam->configured_format;
                uint32_t unused_fps = 0;
                int fmt_rc = avf_configure_device_format(
                    (__bridge void *)device,
                    (__bridge void *)fmt,
                    cam->has_configured_duration,
                    cam->has_configured_duration ? cam->configured_duration.value : 0,
                    cam->has_configured_duration ? cam->configured_duration.timescale : 0,
                    cam->configured_max_fps_mode,
                    cam->configured_fps,
                    cam->configured_clamped_fps,
                    &cam->config_lock_held,
                    &unused_fps);
                if (fmt_rc != AVF_OK) {
                    pthread_mutex_lock(&sync->mutex);
                    sync->stopped = 1;
                    pthread_cond_broadcast(&sync->cond);
                    pthread_mutex_unlock(&sync->mutex);
                    return AVF_ERR_SESSION;
                }
            }

            if (cam->source_limits_enforced) {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                if (!avf_device_active_format_within_limits(device,
                                                            cam->max_source_width,
                                                            cam->max_source_height,
                                                            cam->max_source_bytes)) {
                    AVCaptureSession *session =
                        (__bridge AVCaptureSession *)cam->session;
                    if (session.isRunning) {
                        [session stopRunning];
                    }
                    pthread_mutex_lock(&sync->mutex);
                    sync->stopped = 1;
                    pthread_cond_broadcast(&sync->cond);
                    pthread_mutex_unlock(&sync->mutex);
                    return AVF_ERR_LIMIT;
                }
            }

            pthread_mutex_lock(&sync->mutex);
            if (sync->disconnected) {
                pthread_mutex_unlock(&sync->mutex);
                return AVF_ERR_DISCONNECTED;
            }
            sync->stopped   = 0;
            sync->cancelled = 0;
            pthread_mutex_unlock(&sync->mutex);

            AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
            [session startRunning];
            if (!session.isRunning) {
                pthread_mutex_lock(&sync->mutex);
                sync->stopped = 1;
                pthread_cond_broadcast(&sync->cond);
                pthread_mutex_unlock(&sync->mutex);
                return AVF_ERR_SESSION;
            }
            if (cam->source_limits_enforced) {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                if (!avf_device_active_format_within_limits(device,
                                                            cam->max_source_width,
                                                            cam->max_source_height,
                                                            cam->max_source_bytes)) {
                    [session stopRunning];
                    pthread_mutex_lock(&sync->mutex);
                    sync->stopped = 1;
                    pthread_cond_broadcast(&sync->cond);
                    pthread_mutex_unlock(&sync->mutex);
                    return AVF_ERR_LIMIT;
                }
            }
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            if (cam->session) {
                AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
                @try {
                    if (session.isRunning) {
                        [session stopRunning];
                    }
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
            }
            pthread_mutex_lock(&sync->mutex);
            sync->stopped = 1;
            pthread_cond_broadcast(&sync->cond);
            pthread_mutex_unlock(&sync->mutex);
            return AVF_ERR_SESSION;
        } @finally {
            if (cam->config_lock_held && cam->device) {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                @try {
                    [device unlockForConfiguration];
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
                cam->config_lock_held = 0;
            }
        }
    }
}

void avf_camera_stop(struct AvfCameraOpaque *cam)
{
    if (!cam || !cam->sync_obj) return;
    @autoreleasepool {
        AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
        pthread_mutex_lock(&sync->mutex);
        sync->stopped = 1;
        pthread_cond_broadcast(&sync->cond);
        pthread_mutex_unlock(&sync->mutex);

        @try {
            if (cam->session) {
                AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
                [session stopRunning];
            }
        } @catch (NSException *ex) {
            (void)ex;
        }

        // Defense-in-depth: never leave a device configuration lock retained across stop.
        if (cam->config_lock_held && cam->device) {
            @try {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                [device unlockForConfiguration];
            } @catch (NSException *ignored) {
                (void)ignored;
            }
            cam->config_lock_held = 0;
        }
    }
}

void avf_camera_cancel(struct AvfCameraOpaque *cam)
{
    if (!cam || !cam->sync_obj) return;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
    pthread_mutex_lock(&sync->mutex);
    sync->cancelled = 1;
    pthread_cond_broadcast(&sync->cond);
    pthread_mutex_unlock(&sync->mutex);
}

void avf_camera_reset_cancel(struct AvfCameraOpaque *cam)
{
    if (!cam || !cam->sync_obj) return;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
    pthread_mutex_lock(&sync->mutex);
    sync->cancelled = 0;
    pthread_mutex_unlock(&sync->mutex);
}

/// Read `CLOCK_UPTIME_RAW` into `*out_ns` (nanoseconds), returning 0 on success
/// and -1 if `clock_gettime` fails or reports negative time components.
static int avf_monotonic_now_ns(uint64_t *out_ns)
{
    struct timespec now_ts = {0};
    if (clock_gettime(CLOCK_UPTIME_RAW, &now_ts) != 0 ||
        now_ts.tv_sec < 0 || now_ts.tv_nsec < 0) {
        return -1;
    }
    *out_ns = (uint64_t)now_ts.tv_sec * 1000000000ULL + (uint64_t)now_ts.tv_nsec;
    return 0;
}

/// Classify a `pthread_cond_timedwait_relative_np` / `pthread_cond_wait` return code:
/// - `0`: signalled or spurious wakeup (re-check predicate)
/// - `1`: `ETIMEDOUT` (break wait loop)
/// - `-1`: fatal pthread error (e.g. `EINVAL`; abort wait loop to prevent CPU spin)
///
/// Exported for deterministic unit testing in `tests.rs`.
int avf_classify_cond_wait_rc(int rc)
{
    if (rc == 0) {
        return 0;
    }
    if (rc == ETIMEDOUT) {
        return 1;
    }
    return -1;
}

int avf_camera_dequeue_timeout(struct AvfCameraOpaque *cam,
                               int64_t timeout_ms,
                               uint8_t *buf, uint32_t buf_cap,
                               uint32_t *out_len,
                               uint32_t *out_width, uint32_t *out_height,
                               uint64_t *out_seq, uint64_t *out_ts_us,
                               uint64_t *out_exposure_us)
{
    if (!cam || !cam->sync_obj) return AVF_ERR_STOPPED;
    if (!buf || !out_len || !out_width || !out_height || !out_seq || !out_ts_us) {
        return AVF_ERR_SESSION;
    }
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;

    // Track deadline using monotonic CLOCK_UPTIME_RAW (immune to wall-clock jumps) and
    // wait with `pthread_cond_timedwait_relative_np` to handle spurious wakeups safely.
    const int64_t MAX_TIMEOUT_MS = 365LL * 24LL * 3600LL * 1000LL;
    int use_timeout = (timeout_ms >= 0);
    int64_t clamped_ms = timeout_ms > MAX_TIMEOUT_MS ? MAX_TIMEOUT_MS : timeout_ms;
    uint64_t deadline_ns = 0;
    if (use_timeout) {
        uint64_t now_ns = 0;
        if (avf_monotonic_now_ns(&now_ns) != 0) {
            return AVF_ERR_SESSION;
        }
        deadline_ns = now_ns + (uint64_t)clamped_ms * 1000000ULL;
    }

    pthread_mutex_lock(&sync->mutex);

    while (!sync->has_frame && !sync->stopped && !sync->cancelled &&
           !sync->disconnected && sync->last_error == 0) {
        if (use_timeout) {
            uint64_t now_ns = 0;
            if (avf_monotonic_now_ns(&now_ns) != 0) {
                pthread_mutex_unlock(&sync->mutex);
                return AVF_ERR_SESSION;
            }
            if (now_ns >= deadline_ns) {
                break;
            }
            uint64_t rem_ns = deadline_ns - now_ns;
            struct timespec rel;
            rel.tv_sec  = (time_t)(rem_ns / 1000000000ULL);
            rel.tv_nsec = (long)(rem_ns % 1000000000ULL);
            int rc = pthread_cond_timedwait_relative_np(&sync->cond, &sync->mutex, &rel);
            int action = avf_classify_cond_wait_rc(rc);
            if (action == 1) {
                break;
            }
            if (action < 0) {
                pthread_mutex_unlock(&sync->mutex);
                return AVF_ERR_SESSION;
            }
        } else {
            int rc = pthread_cond_wait(&sync->cond, &sync->mutex);
            if (rc != 0) {
                pthread_mutex_unlock(&sync->mutex);
                return AVF_ERR_SESSION;
            }
        }
    }

    if (sync->cancelled) {
        pthread_mutex_unlock(&sync->mutex);
        return AVF_ERR_CANCELLED;
    }
    if (sync->last_error != 0) {
        int pending_error = sync->last_error;
        sync->last_error = 0;
        pthread_mutex_unlock(&sync->mutex);
        return pending_error;
    }
    if (sync->disconnected && !sync->has_frame) {
        pthread_mutex_unlock(&sync->mutex);
        return AVF_ERR_DISCONNECTED;
    }
    if (sync->stopped && !sync->has_frame) {
        pthread_mutex_unlock(&sync->mutex);
        return AVF_ERR_STOPPED;
    }
    if (!sync->has_frame) {
        pthread_mutex_unlock(&sync->mutex);
        return AVF_ERR_TIMEOUT;
    }

    if (!cam->frame_data || buf_cap < cam->frame_data_len) {
        pthread_mutex_unlock(&sync->mutex);
        return AVF_ERR_SESSION;
    }
    uint32_t copy_len = cam->frame_data_len;
    memcpy(buf, cam->frame_data, copy_len);

    *out_len    = copy_len;
    *out_width  = cam->width;
    *out_height = cam->height;
    *out_seq    = cam->sequence;
    *out_ts_us  = cam->timestamp_us;
    if (out_exposure_us) *out_exposure_us = cam->exposure_us;
    sync->has_frame = 0;

    pthread_mutex_unlock(&sync->mutex);
    return AVF_OK;
}

// ─── Hardware Controls ───────────────────────────────────────────────────────

int avf_set_auto_exposure(struct AvfCameraOpaque *cam, int enabled)
{
    if (!cam || !cam->device) return AVF_ERR_CONTROL_UNSUPPORTED;
    @autoreleasepool {
        AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
        BOOL acquired_lock = NO;
        @try {
            AVCaptureExposureMode mode = enabled
                ? AVCaptureExposureModeContinuousAutoExposure
                : AVCaptureExposureModeLocked;
            if (![dev isExposureModeSupported:mode]) {
                return AVF_ERR_CONTROL_UNSUPPORTED;
            }
            // Avoid nested lockForConfiguration / premature unlock if a lock is already held.
            if (!cam->config_lock_held) {
                NSError *err = nil;
                acquired_lock = [dev lockForConfiguration:&err];
                if (!acquired_lock) {
                    return AVF_ERR_SESSION;
                }
            }
            dev.exposureMode = mode;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_ERR_SESSION;
        } @finally {
            if (acquired_lock) {
                @try {
                    [dev unlockForConfiguration];
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
            }
        }
    }
}

int avf_get_auto_exposure(struct AvfCameraOpaque *cam, int *out_enabled)
{
    if (!cam || !cam->device || !out_enabled) return AVF_ERR_CONTROL_UNSUPPORTED;
    @autoreleasepool {
        @try {
            AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
            *out_enabled = (dev.exposureMode == AVCaptureExposureModeContinuousAutoExposure ||
                            dev.exposureMode == AVCaptureExposureModeAutoExpose) ? 1 : 0;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_ERR_SESSION;
        }
    }
}

int avf_set_exposure_us(struct AvfCameraOpaque *cam, uint32_t exposure_us)
{
    // Note: macOS AVCaptureDevice does not expose `setExposureModeCustomWithDuration`
    // (that API is iOS-only); lock exposure mode if supported when requested.
    (void)cam;
    (void)exposure_us;
    return AVF_ERR_CONTROL_UNSUPPORTED;
}

int avf_get_exposure_us(struct AvfCameraOpaque *cam, uint32_t *out_exposure_us)
{
    // AVCaptureDevice.exposureDuration is unavailable on macOS.
    (void)cam;
    (void)out_exposure_us;
    return AVF_ERR_CONTROL_UNSUPPORTED;
}

int avf_set_auto_focus(struct AvfCameraOpaque *cam, int enabled)
{
    if (!cam || !cam->device) return AVF_ERR_CONTROL_UNSUPPORTED;
    @autoreleasepool {
        AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
        BOOL acquired_lock = NO;
        @try {
            AVCaptureFocusMode mode = enabled
                ? AVCaptureFocusModeContinuousAutoFocus
                : AVCaptureFocusModeLocked;
            if (![dev isFocusModeSupported:mode]) {
                return AVF_ERR_CONTROL_UNSUPPORTED;
            }
            // Avoid nested lockForConfiguration / premature unlock if a lock is already held.
            if (!cam->config_lock_held) {
                NSError *err = nil;
                acquired_lock = [dev lockForConfiguration:&err];
                if (!acquired_lock) {
                    return AVF_ERR_SESSION;
                }
            }
            dev.focusMode = mode;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_ERR_SESSION;
        } @finally {
            if (acquired_lock) {
                @try {
                    [dev unlockForConfiguration];
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
            }
        }
    }
}

int avf_set_auto_white_balance(struct AvfCameraOpaque *cam, int enabled)
{
    if (!cam || !cam->device) return AVF_ERR_CONTROL_UNSUPPORTED;
    @autoreleasepool {
        AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
        BOOL acquired_lock = NO;
        @try {
            AVCaptureWhiteBalanceMode mode = enabled
                ? AVCaptureWhiteBalanceModeContinuousAutoWhiteBalance
                : AVCaptureWhiteBalanceModeLocked;
            if (![dev isWhiteBalanceModeSupported:mode]) {
                return AVF_ERR_CONTROL_UNSUPPORTED;
            }
            // Avoid nested lockForConfiguration / premature unlock if a lock is already held.
            if (!cam->config_lock_held) {
                NSError *err = nil;
                acquired_lock = [dev lockForConfiguration:&err];
                if (!acquired_lock) {
                    return AVF_ERR_SESSION;
                }
            }
            dev.whiteBalanceMode = mode;
            return AVF_OK;
        } @catch (NSException *ex) {
            (void)ex;
            return AVF_ERR_SESSION;
        } @finally {
            if (acquired_lock) {
                @try {
                    [dev unlockForConfiguration];
                } @catch (NSException *ignored) {
                    (void)ignored;
                }
            }
        }
    }
}

void avf_camera_free(struct AvfCameraOpaque *cam)
{
    if (!cam) return;

    @autoreleasepool {
        // 1. Mark stopped and stop the session.
        if (cam->sync_obj) {
            AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
            pthread_mutex_lock(&sync->mutex);
            sync->stopped = 1;
            pthread_cond_broadcast(&sync->cond);
            pthread_mutex_unlock(&sync->mutex);
        }

        if (cam->session) {
            @try {
                AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
                [session stopRunning];
            } @catch (NSException *ex) {
                (void)ex;
            }
        }

        // 2. Remove notification observers. Any observer block already snapshotted by
        //    NSNotificationCenter holds its own ARC reference to `AvfCameraSync`, so
        //    releasing `cam->sync_obj` and freeing `cam` below is 100% UAF-free.
        NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
        if (cam->disconnect_observer) {
            @try {
                [nc removeObserver:(__bridge id)cam->disconnect_observer];
            } @catch (NSException *ex) {
                (void)ex;
            }
            CFRelease(cam->disconnect_observer);
            cam->disconnect_observer = NULL;
        }
        if (cam->runtime_err_observer) {
            @try {
                [nc removeObserver:(__bridge id)cam->runtime_err_observer];
            } @catch (NSException *ex) {
                (void)ex;
            }
            CFRelease(cam->runtime_err_observer);
            cam->runtime_err_observer = NULL;
        }

        // 3. Detach sample buffer delegate and drain the serial capture queue synchronously
        //    so any in-flight or queued callback completes before `cam` is freed (prevents UAF).
        if (cam->video_output) {
            @try {
                AVCaptureVideoDataOutput *videoOutput =
                    (__bridge AVCaptureVideoDataOutput *)cam->video_output;
                [videoOutput setSampleBufferDelegate:nil queue:NULL];
            } @catch (NSException *ex) {
                (void)ex;
            }
        }
        if (cam->capture_queue) {
            dispatch_queue_t queue = (__bridge dispatch_queue_t)cam->capture_queue;
            dispatch_sync(queue, ^{});
        }
        if (cam->delegate_obj) {
            @try {
                AvfDelegate *delegate = (__bridge AvfDelegate *)cam->delegate_obj;
                delegate.cam = NULL;
            } @catch (NSException *ex) {
                (void)ex;
            }
        }

        if (cam->config_lock_held && cam->device) {
            @try {
                AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
                [device unlockForConfiguration];
            } @catch (NSException *ex) {
                (void)ex;
            }
            cam->config_lock_held = 0;
        }

        @try {
            if (cam->video_output)  CFRelease(cam->video_output);
            if (cam->capture_queue) CFRelease(cam->capture_queue);
            if (cam->session)           CFRelease(cam->session);
            if (cam->delegate_obj)      CFRelease(cam->delegate_obj);
            if (cam->device)            CFRelease(cam->device);
            if (cam->configured_format) CFRelease(cam->configured_format);
            if (cam->sync_obj)          CFRelease(cam->sync_obj);
        } @catch (NSException *ex) {
            (void)ex;
        }
    }

    free(cam->frame_data);
    free(cam->staging_data);
    free(cam->vimage_temp_buf);
    free(cam);
}

// ─── Internal Test Helpers (Issue #29) ───────────────────────────────────────

struct AvfCameraOpaque *avf_camera_create_with_mocks(void *session_ptr,
                                                     void *device_ptr,
                                                     void *format_ptr,
                                                     int has_duration,
                                                     int64_t dur_val,
                                                     int32_t dur_ts,
                                                     int max_fps_mode,
                                                     uint32_t fps,
                                                     double clamped_fps,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     int config_lock_held)
{
    uint64_t px_count = (uint64_t)width * (uint64_t)height;
    if (!session_ptr || px_count == 0 || px_count > (uint64_t)(UINT32_MAX / 4U)) {
        return NULL;
    }
    uint32_t buf_size = (uint32_t)(px_count * 4ULL);

    @autoreleasepool {
        struct AvfCameraOpaque *cam =
            (struct AvfCameraOpaque *)calloc(1, sizeof(struct AvfCameraOpaque));
        if (!cam) {
            return NULL;
        }

        AvfCameraSync *syncObj = [[AvfCameraSync alloc] init];
        if (!syncObj) {
            free(cam);
            return NULL;
        }

        cam->frame_data = (uint8_t *)calloc(1, buf_size);
        if (!cam->frame_data) {
            free(cam);
            return NULL;
        }
        cam->frame_data_cap    = buf_size;
        cam->max_source_width  = UINT32_MAX;
        cam->max_source_height = UINT32_MAX;
        cam->max_source_bytes  = UINT64_MAX;
        cam->source_limits_enforced = 0;
        cam->target_w         = width;
        cam->target_h         = height;
        cam->width            = width;
        cam->height           = height;

        cam->sync_obj = CFBridgingRetain(syncObj);
        cam->session  = CFBridgingRetain((__bridge id)session_ptr);
        if (device_ptr) {
            cam->device = CFBridgingRetain((__bridge id)device_ptr);
        }
        if (format_ptr) {
            cam->configured_format = CFBridgingRetain((__bridge id)format_ptr);
        }
        cam->has_configured_duration = has_duration ? 1 : 0;
        cam->configured_duration =
            has_duration ? CMTimeMake(dur_val, dur_ts) : kCMTimeInvalid;
        cam->configured_max_fps_mode = max_fps_mode ? 1 : 0;
        cam->configured_fps          = fps;
        cam->configured_clamped_fps  = clamped_fps;
        cam->config_lock_held        = config_lock_held ? 1 : 0;

        return cam;
    }
}

void avf_camera_set_source_limits_for_test(struct AvfCameraOpaque *cam,
                                           uint32_t max_width, uint32_t max_height,
                                           uint64_t max_source_bytes)
{
    if (!cam) return;
    cam->max_source_width  = max_width;
    cam->max_source_height = max_height;
    cam->max_source_bytes  = max_source_bytes;
    cam->source_limits_enforced = 1;
}

void avf_camera_mark_disconnected_for_test(struct AvfCameraOpaque *cam)
{
    if (!cam || !cam->sync_obj) return;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
    pthread_mutex_lock(&sync->mutex);
    sync->disconnected = 1;
    pthread_cond_broadcast(&sync->cond);
    pthread_mutex_unlock(&sync->mutex);
}
