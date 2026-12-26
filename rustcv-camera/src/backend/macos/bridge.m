/// AVFoundation camera capture bridge — Objective-C implementation.
///
/// Design overview:
///
///   ┌─────────────────────────────────────────────────────────────────┐
///   │  AVFoundation (system)                                          │
///   │    AVCaptureSession → AVCaptureVideoDataOutput                  │
///   │              ↓ (serial capture queue)                           │
///   │    AvfDelegate.captureOutput:...                                │
///   │      - CVPixelBuffer lock (BGRA32, hardware native resolution)  │
///   │      - if hw_size != target_size:                               │
///   │          vImageScale_ARGB8888 → cam->frame_data (SIMD scale)   │
///   │        else:                                                     │
///   │          memcpy → cam->frame_data                              │
///   │      - pthread_cond_signal                                      │
///   └─────────────────────────────────────────────────────────────────┘
///           ↑ pthread_mutex + pthread_cond
///   ┌───────────────────────────────────────────────┐
///   │  Rust thread (avf_camera_dequeue_blocking)    │
///   │    - pthread_cond_wait until has_frame        │
///   │    - memcpy frame_data → caller's buffer      │
///   │    - return AVF_OK                            │
///   └───────────────────────────────────────────────┘
///
/// Pixel format: kCVPixelFormatType_32BGRA (4 bytes per pixel).
/// This matches PixelFormat::Bgra32 on the Rust side.
///
/// Resolution contract:
/// The bridge always delivers frames at exactly (target_w × target_h).
/// If the camera hardware outputs at a different native resolution
/// (e.g. minimum 1280×720 on modern MacBooks), vImageScale_ARGB8888
/// from Accelerate.framework performs SIMD-accelerated scaling before
/// signalling the condvar.  The caller therefore always receives the
/// exact dimensions requested via avf_camera_open().

@import AVFoundation;
@import Accelerate;
@import CoreMedia;
@import CoreVideo;
@import Foundation;

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include "bridge.h"

// ─── AvfCameraOpaque ─────────────────────────────────────────────────────────

struct AvfCameraOpaque {
    // AVFoundation objects, retained with CFBridgingRetain.
    CFTypeRef session;       // AVCaptureSession *
    CFTypeRef delegate_obj;  // AvfDelegate *
    CFTypeRef device;        // AVCaptureDevice * (retained to hold config lock across startRunning)
    int config_lock_held;    // 1 if [device lockForConfiguration] is held until startRunning

    // Frame buffer — written by the delegate, read by dequeue_blocking.
    // Always contains a frame at (target_w × target_h) BGRA32 after scaling.
    uint8_t  *frame_data;
    uint32_t  frame_data_len;
    uint32_t  frame_data_cap;

    // User-requested output dimensions.  The delegate scales every hardware
    // frame to exactly these dimensions before signalling has_frame = 1.
    uint32_t  target_w;
    uint32_t  target_h;

    // Frame metadata (reflects post-scale dimensions).
    uint32_t  width;
    uint32_t  height;
    uint64_t  sequence;
    uint64_t  timestamp_us;

    // Synchronisation between the capture callback and dequeue_blocking.
    pthread_mutex_t mutex;
    pthread_cond_t  cond;
    int has_frame;  // 1 when a new frame is ready to consume
    int stopped;    // 1 after avf_camera_stop() is called
};

// ─── AvfDelegate ─────────────────────────────────────────────────────────────

@interface AvfDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, assign) struct AvfCameraOpaque *cam;
@end

@implementation AvfDelegate

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection
{
    struct AvfCameraOpaque *cam = self.cam;
    if (!cam || cam->stopped) return;

    CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imgBuf) return;

    CVPixelBufferLockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);

    void    *base      = CVPixelBufferGetBaseAddress(imgBuf);
    uint32_t hw_w      = (uint32_t)CVPixelBufferGetWidth(imgBuf);
    uint32_t hw_h      = (uint32_t)CVPixelBufferGetHeight(imgBuf);
    size_t   row_bytes = CVPixelBufferGetBytesPerRow(imgBuf); // may be padded

    CMTime pts    = CMSampleBufferGetPresentationTimeStamp(sampleBuffer);
    uint64_t ts   = (uint64_t)(CMTimeGetSeconds(pts) * 1000000.0);

    pthread_mutex_lock(&cam->mutex);

    uint32_t out_w   = cam->target_w;
    uint32_t out_h   = cam->target_h;
    uint64_t out_cap64 = (uint64_t)out_w * (uint64_t)out_h * 4ULL;
    if (out_cap64 == 0 || out_cap64 > UINT32_MAX) {
        pthread_mutex_unlock(&cam->mutex);
        CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
        return;
    }
    uint32_t out_cap = (uint32_t)out_cap64;

    // Grow the output buffer if necessary (e.g. first frame or config change).
    if (out_cap > cam->frame_data_cap) {
        uint8_t *grown = (uint8_t *)realloc(cam->frame_data, out_cap);
        if (!grown) {
            pthread_mutex_unlock(&cam->mutex);
            CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
            return;
        }
        cam->frame_data     = grown;
        cam->frame_data_cap = out_cap;
    }

    if (hw_w != out_w || hw_h != out_h) {
        // Hardware resolution differs from the requested resolution.
        // Use vImageScale_ARGB8888 (Accelerate.framework) for SIMD-accelerated
        // scaling.  Works for both upscale and downscale.
        //
        // Note: vImage treats ARGB8888 and BGRA8888 identically — it scales
        // each of the 4 channels independently, so the channel order does not
        // matter here.
        vImage_Buffer src = {
            .data     = base,
            .height   = hw_h,
            .width    = hw_w,
            .rowBytes = row_bytes,   // actual stride, may include row padding
        };
        vImage_Buffer dst = {
            .data     = cam->frame_data,
            .height   = out_h,
            .width    = out_w,
            .rowBytes = (size_t)out_w * 4,  // packed output, no padding
        };
        vImageScale_ARGB8888(&src, &dst, NULL, kvImageNoFlags);
    } else {
        // Dimensions already match — direct copy is faster than vImage.
        // Guard against CVPixelBuffer row padding (row_bytes != out_w * 4)
        // to avoid heap buffer overflow and stride corruption.
        size_t dst_row_bytes = (size_t)out_w * 4;
        if (row_bytes == dst_row_bytes) {
            memcpy(cam->frame_data, base, out_cap);
        } else {
            size_t copy_row_bytes = row_bytes < dst_row_bytes ? row_bytes : dst_row_bytes;
            const uint8_t *src_ptr = (const uint8_t *)base;
            for (uint32_t y = 0; y < out_h; y++) {
                memcpy(cam->frame_data + (size_t)y * dst_row_bytes,
                       src_ptr + (size_t)y * row_bytes,
                       copy_row_bytes);
            }
        }
    }

    cam->frame_data_len = out_cap;
    cam->width          = out_w;
    cam->height         = out_h;
    cam->sequence      += 1;
    cam->timestamp_us   = ts;
    cam->has_frame      = 1;

    pthread_cond_signal(&cam->cond);
    pthread_mutex_unlock(&cam->mutex);

    CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
}

@end

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// Request camera permission synchronously (blocks until the user responds).
/// Returns 1 if authorized, 0 otherwise.
static int request_camera_permission(void)
{
    AVAuthorizationStatus status =
        [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];

    if (status == AVAuthorizationStatusNotDetermined) {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                               completionHandler:^(BOOL granted) {
            (void)granted;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    }

    return (status == AVAuthorizationStatusAuthorized) ? 1 : 0;
}

/// Enumerate all video capture devices (built-in and external).
static NSArray<AVCaptureDevice *> *enumerate_video_devices(void)
{
    // Use the deprecated-but-universal API to avoid SDK version #ifdefs.
    // This works on macOS 10.7–14+ and produces a deprecation warning on 10.15+
    // which we suppress here.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return [AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic pop
}

/// Lexicographic ranking key mirroring `rustcv-camera/src/negotiate.rs` so
/// macOS AVFoundation follows the exact same priority order as Linux V4L2 and
/// Windows MSMF without weighted multipliers:
///   1. Closest resolution (`res_err`)
///   2. Closest achievable FPS within ±0.5 fps tolerance (or highest rounded FPS in max_fps)
///   3. Higher FPS on equidistant misses outside the tolerance bucket
///   4. Lower format preference penalty (NV12 < YUY2/UYVY < other)
///   5. Exact milli-fps closeness / higher FPS micro tie-breaker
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

/// Pick the best frame-rate range on `fmt` for `target_fps` (or highest
/// supported FPS when `target_fps <= 0.0`), returning the exact `CMTime`
/// duration accepted by AVFoundation (handles discrete UVC intervals such as
/// `30.000030` or `60.000240` without exact-float mismatch or
/// `NSInvalidArgumentException`).
static AVFrameRateRange *pick_best_fps_range(AVCaptureDeviceFormat *fmt,
                                             double target_fps,
                                             double *out_clamped_fps,
                                             CMTime *out_duration)
{
    AVFrameRateRange *bestRange = nil;
    double bestClamped = 30.0;

    if (target_fps <= 0.0) {
        // Max-FPS mode: choose the range with the highest maxFrameRate and use
        // its shortest frame duration (minFrameDuration).
        double highestMax = -1.0;
        for (AVFrameRateRange *range in fmt.videoSupportedFrameRateRanges) {
            if (range.maxFrameRate > highestMax) {
                highestMax  = range.maxFrameRate;
                bestClamped = range.maxFrameRate;
                bestRange   = range;
            }
        }
        if (!bestRange) {
            return nil;
        }
        if (out_clamped_fps) *out_clamped_fps = bestClamped;
        if (out_duration)    *out_duration    = bestRange.minFrameDuration;
        return bestRange;
    }

    double bestErr = INFINITY;
    bestClamped = target_fps;

    for (AVFrameRateRange *range in fmt.videoSupportedFrameRateRanges) {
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

    if (!bestRange) {
        return nil;
    }

    CMTime chosen;
    if (bestRange.maxFrameRate - bestRange.minFrameRate < 0.01) {
        // Discrete UVC range (e.g. [30.000030..30.000030] or [60.000240..60.000240]):
        // pass the driver-advertised minFrameDuration directly.
        chosen = bestRange.minFrameDuration;
    } else {
        int32_t clamped_int = (int32_t)llround(bestClamped);
        if (clamped_int < 1) clamped_int = 1;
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

// ─── C API ───────────────────────────────────────────────────────────────────

int avf_camera_open(uint32_t index,
                    uint32_t width, uint32_t height, uint32_t fps,
                    uint32_t *actual_width, uint32_t *actual_height,
                    uint32_t *actual_fps,
                    struct AvfCameraOpaque **out_cam)
{
    uint64_t buf_size64 = (uint64_t)width * (uint64_t)height * 4ULL;
    if (buf_size64 == 0 || buf_size64 > UINT32_MAX) {
        return AVF_ERR_SESSION;
    }

    // 1. Check / request camera permission.
    if (!request_camera_permission()) {
        return AVF_ERR_PERMISSION;
    }

    // 2. Find the requested device.
    NSArray<AVCaptureDevice *> *devices = enumerate_video_devices();
    if (index >= (uint32_t)devices.count) {
        return AVF_ERR_DEVICE_NOT_FOUND;
    }
    AVCaptureDevice *device = devices[index];

    // 3. Create and configure the capture session.
    AVCaptureSession *session = [[AVCaptureSession alloc] init];
    [session beginConfiguration];

    // 4. Add the device as an input.
    NSError *error = nil;
    AVCaptureDeviceInput *inputDev =
        [AVCaptureDeviceInput deviceInputWithDevice:device error:&error];
    if (!inputDev || ![session canAddInput:inputDev]) {
        [session commitConfiguration];
        return AVF_ERR_SESSION;
    }
    [session addInput:inputDev];

    // 5. Create and add the BGRA32 video output.
    AVCaptureVideoDataOutput *videoOutput =
        [[AVCaptureVideoDataOutput alloc] init];
    videoOutput.videoSettings = @{
        (NSString *)kCVPixelBufferPixelFormatTypeKey:
            @(kCVPixelFormatType_32BGRA)
    };
    // Drop frames if the consumer (dequeue_blocking) is busy rather than
    // accumulating a queue of stale frames.
    videoOutput.alwaysDiscardsLateVideoFrames = YES;

    if (![session canAddOutput:videoOutput]) {
        [session commitConfiguration];
        return AVF_ERR_SESSION;
    }
    [session addOutput:videoOutput];

    // 6. Select the exact matching AVCaptureDeviceFormat & AVFrameRateRange
    //    directly from `device.formats` so UVC cameras (e.g. 640x480@60fps,
    //    1280x720@60fps, 848x480@60fps) run at native resolution and exact
    //    hardware frame rate without AVCaptureSessionPreset overrides or
    //    unnecessary vImage scaling.
    //    `fps == 0` selects the highest supported FPS at the closest resolution.
    int max_fps_mode = (fps == 0);
    double target_fps = max_fps_mode ? 0.0 : (double)fps;
    int64_t target_milli = (int64_t)llround(target_fps * 1000.0);
    AVCaptureDeviceFormat *bestFormat = nil;
    CMTime bestDuration = kCMTimeInvalid;
    double bestClampedFps = max_fps_mode ? 30.0 : target_fps;
    AvfModeKey bestKey = { INT64_MAX, INT64_MAX, INT_MAX, INT_MAX, INT64_MAX, INT64_MAX };

    for (AVCaptureDeviceFormat *fmt in device.formats) {
        CMFormatDescriptionRef desc = fmt.formatDescription;
        if (!desc) continue;
        CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(desc);
        if (dim.width <= 0 || dim.height <= 0) continue;

        double fmtClampedFps = 30.0;
        CMTime fmtDuration = kCMTimeInvalid;
        AVFrameRateRange *range =
            pick_best_fps_range(fmt, target_fps, &fmtClampedFps, &fmtDuration);
        if (!range) continue;

        int64_t dw = llabs((int64_t)dim.width  - (int64_t)width);
        int64_t dh = llabs((int64_t)dim.height - (int64_t)height);
        int64_t res_err = dw + dh;
        int64_t fps_milli = (int64_t)llround(fmax(0.0, fmtClampedFps) * 1000.0);

        FourCharCode sub = CMFormatDescriptionGetMediaSubType(desc);
        int fmt_pen = 2;
        if (sub == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
            sub == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
            fmt_pen = 0; // NV12 ('420v'/'420f'): low USB bandwidth + native CoreVideo conversion
        } else if (sub == kCVPixelFormatType_422YpCbCr8_yuvs ||
                   sub == kCVPixelFormatType_422YpCbCr8) {
            fmt_pen = 1; // YUY2/UYVY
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

    int config_lock_held = 0;
    uint32_t negotiated_fps = max_fps_mode ? 30 : fps;

    if (bestFormat && [device lockForConfiguration:&error]) {
        // Assign activeFormat BEFORE frame durations (setting activeFormat
        // resets frame duration to the format's default). Hold the device lock
        // across [session startRunning] so AVFoundation does not override our
        // activeFormat/FPS with the session's default preset.
        device.activeFormat = bestFormat;
        if (CMTIME_IS_VALID(bestDuration)) {
            device.activeVideoMinFrameDuration = bestDuration;
            device.activeVideoMaxFrameDuration = bestDuration;
        }
        // Read back the actual applied frame duration from AVFoundation.
        CMTime appliedMin = device.activeVideoMinFrameDuration;
        if (CMTIME_IS_VALID(appliedMin) && appliedMin.value > 0 && appliedMin.timescale > 0) {
            double appliedFps = (double)appliedMin.timescale / (double)appliedMin.value;
            if (appliedFps >= 0.5 && appliedFps < 100000.0) {
                negotiated_fps = (uint32_t)llround(appliedFps);
            } else {
                negotiated_fps = (uint32_t)fmax(1.0, llround(bestClampedFps));
            }
        } else {
            negotiated_fps = (uint32_t)fmax(1.0, llround(bestClampedFps));
        }
        config_lock_held = 1;
    } else {
        // Fallback for virtual cameras with empty `device.formats`: use presets.
        struct { NSString * __unsafe_unretained preset; uint32_t w; uint32_t h; } kPresets[] = {
            { AVCaptureSessionPreset352x288,  352,  288 },
            { AVCaptureSessionPreset640x480,  640,  480 },
            { AVCaptureSessionPreset1280x720,  1280,  720 },
            { AVCaptureSessionPreset1920x1080, 1920, 1080 },
        };

        NSString *chosenPreset = AVCaptureSessionPreset640x480;
        int32_t bestPresetScore = INT32_MAX;

        for (size_t i = 0; i < sizeof(kPresets)/sizeof(kPresets[0]); i++) {
            if (![session canSetSessionPreset:kPresets[i].preset]) continue;
            int32_t dw = abs((int32_t)kPresets[i].w - (int32_t)width);
            int32_t dh = abs((int32_t)kPresets[i].h - (int32_t)height);
            if (dw + dh < bestPresetScore) {
                bestPresetScore = dw + dh;
                chosenPreset    = kPresets[i].preset;
            }
        }
        session.sessionPreset = chosenPreset;
    }

    [session commitConfiguration];

    // 7. Allocate the internal camera struct.
    struct AvfCameraOpaque *cam =
        (struct AvfCameraOpaque *)calloc(1, sizeof(struct AvfCameraOpaque));
    if (!cam) {
        if (config_lock_held) [device unlockForConfiguration];
        return AVF_ERR_SESSION;
    }

    pthread_mutex_init(&cam->mutex, NULL);
    pthread_cond_init(&cam->cond, NULL);

    // Store the user-requested target dimensions.  The delegate will scale
    // only if the hardware format differs from target dimensions.
    cam->target_w = width;
    cam->target_h = height;
    cam->width    = width;
    cam->height   = height;

    // Pre-allocate the frame buffer for the TARGET resolution (post-scale).
    uint32_t buf_size   = (uint32_t)buf_size64;
    cam->frame_data     = (uint8_t *)malloc(buf_size);
    if (!cam->frame_data) {
        pthread_mutex_destroy(&cam->mutex);
        pthread_cond_destroy(&cam->cond);
        free(cam);
        if (config_lock_held) [device unlockForConfiguration];
        return AVF_ERR_SESSION;
    }
    cam->frame_data_cap = buf_size;

    // 8. Create the delegate and connect it to the output.
    AvfDelegate *delegate  = [[AvfDelegate alloc] init];
    delegate.cam           = cam;

    dispatch_queue_t queue =
        dispatch_queue_create("com.rustcv.camera.capture", DISPATCH_QUEUE_SERIAL);
    [videoOutput setSampleBufferDelegate:delegate queue:queue];

    // Retain ObjC objects so ARC doesn't release them when the local variables
    // go out of scope; we take manual ownership via CFBridgingRetain.
    cam->session          = CFBridgingRetain(session);
    cam->delegate_obj     = CFBridgingRetain(delegate);
    cam->device           = CFBridgingRetain(device);
    cam->config_lock_held = config_lock_held;

    // Report the output dimensions & negotiated hardware FPS.
    *actual_width  = width;
    *actual_height = height;
    if (actual_fps) *actual_fps = negotiated_fps;
    *out_cam       = cam;
    return AVF_OK;
}

void avf_camera_start(struct AvfCameraOpaque *cam)
{
    AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
    [session startRunning];
    if (cam->config_lock_held && cam->device) {
        AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
        [device unlockForConfiguration];
        cam->config_lock_held = 0;
    }
}

void avf_camera_stop(struct AvfCameraOpaque *cam)
{
    AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
    [session stopRunning];

    // Wake any thread blocked in avf_camera_dequeue_blocking.
    pthread_mutex_lock(&cam->mutex);
    cam->stopped = 1;
    pthread_cond_broadcast(&cam->cond);
    pthread_mutex_unlock(&cam->mutex);
}

int avf_camera_dequeue_blocking(struct AvfCameraOpaque *cam,
                                uint8_t *buf, uint32_t buf_cap,
                                uint32_t *out_len,
                                uint32_t *out_width, uint32_t *out_height,
                                uint64_t *out_seq, uint64_t *out_ts_us)
{
    pthread_mutex_lock(&cam->mutex);

    // Wait until a frame arrives or the session is stopped.
    while (!cam->has_frame && !cam->stopped) {
        pthread_cond_wait(&cam->cond, &cam->mutex);
    }

    if (cam->stopped && !cam->has_frame) {
        pthread_mutex_unlock(&cam->mutex);
        return AVF_ERR_STOPPED;
    }

    // Copy frame data into the caller's buffer.
    uint32_t copy_len =
        cam->frame_data_len < buf_cap ? cam->frame_data_len : buf_cap;
    memcpy(buf, cam->frame_data, copy_len);

    *out_len    = copy_len;
    *out_width  = cam->width;
    *out_height = cam->height;
    *out_seq    = cam->sequence;
    *out_ts_us  = cam->timestamp_us;
    cam->has_frame = 0;  // consumed

    pthread_mutex_unlock(&cam->mutex);
    return AVF_OK;
}

void avf_camera_free(struct AvfCameraOpaque *cam)
{
    if (!cam) return;

    if (cam->config_lock_held && cam->device) {
        AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
        [device unlockForConfiguration];
        cam->config_lock_held = 0;
    }

    // Release the retained ObjC objects.
    if (cam->session)      CFRelease(cam->session);
    if (cam->delegate_obj) CFRelease(cam->delegate_obj);
    if (cam->device)       CFRelease(cam->device);

    free(cam->frame_data);
    pthread_mutex_destroy(&cam->mutex);
    pthread_cond_destroy(&cam->cond);
    free(cam);
}
