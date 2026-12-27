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
    int has_frame;
    int stopped;
    int cancelled;
    int disconnected;
}
@end

@implementation AvfCameraSync

- (instancetype)init {
    self = [super init];
    if (self) {
        pthread_mutex_init(&mutex, NULL);
        pthread_cond_init(&cond, NULL);
        has_frame    = 0;
        stopped      = 0;
        cancelled    = 0;
        disconnected = 0;
    }
    return self;
}

- (void)dealloc {
    pthread_mutex_destroy(&mutex);
    pthread_cond_destroy(&cond);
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
    int config_lock_held;            // 1 if [device lockForConfiguration] is held until startRunning

    uint8_t  *frame_data;
    uint32_t  frame_data_len;
    uint32_t  frame_data_cap;

    uint32_t  target_w;
    uint32_t  target_h;

    uint32_t  width;
    uint32_t  height;
    uint64_t  sequence;
    uint64_t  timestamp_us;
    uint64_t  exposure_us;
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
    (void)output;
    (void)connection;
    struct AvfCameraOpaque *cam = self.cam;
    if (!cam || !cam->sync_obj) return;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;

    CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imgBuf) return;

    // Verify CoreVideo delivered the expected BGRA32 pixel format before copying.
    OSType pixFmt = CVPixelBufferGetPixelFormatType(imgBuf);
    if (pixFmt != kCVPixelFormatType_32BGRA) {
        return;
    }

    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer);
    uint64_t ts = 0ULL;
    if (CMTIME_IS_NUMERIC(pts)) {
        double ptsSec = CMTimeGetSeconds(pts);
        if (isfinite(ptsSec) && ptsSec > 0.0) {
            ts = (uint64_t)(ptsSec * 1000000.0);
        }
    }

    // Note: AVCaptureDevice.exposureDuration is iOS-only (API_UNAVAILABLE on macOS).
    uint64_t exp_us = 0;

    CVPixelBufferLockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);

    void *base = CVPixelBufferGetBaseAddress(imgBuf);
    if (!base) {
        CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
        return;
    }
    uint32_t hw_w      = (uint32_t)CVPixelBufferGetWidth(imgBuf);
    uint32_t hw_h      = (uint32_t)CVPixelBufferGetHeight(imgBuf);
    size_t   row_bytes = CVPixelBufferGetBytesPerRow(imgBuf);

    pthread_mutex_lock(&sync->mutex);
    if (sync->stopped || sync->disconnected) {
        pthread_mutex_unlock(&sync->mutex);
        CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
        return;
    }

    uint32_t out_w   = cam->target_w;
    uint32_t out_h   = cam->target_h;
    uint64_t out_cap64 = (uint64_t)out_w * (uint64_t)out_h * 4ULL;
    if (out_cap64 == 0 || out_cap64 > UINT32_MAX) {
        pthread_mutex_unlock(&sync->mutex);
        CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
        return;
    }
    uint32_t out_cap = (uint32_t)out_cap64;

    if (out_cap > cam->frame_data_cap) {
        uint8_t *grown = (uint8_t *)realloc(cam->frame_data, out_cap);
        if (!grown) {
            pthread_mutex_unlock(&sync->mutex);
            CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
            return;
        }
        cam->frame_data     = grown;
        cam->frame_data_cap = out_cap;
    }

    if (hw_w != out_w || hw_h != out_h) {
        vImage_Buffer src = {
            .data     = base,
            .height   = hw_h,
            .width    = hw_w,
            .rowBytes = row_bytes,
        };
        vImage_Buffer dst = {
            .data     = cam->frame_data,
            .height   = out_h,
            .width    = out_w,
            .rowBytes = (size_t)out_w * 4,
        };
        vImage_Error vErr = vImageScale_ARGB8888(&src, &dst, NULL, kvImageNoFlags);
        if (vErr != kvImageNoError) {
            pthread_mutex_unlock(&sync->mutex);
            CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
            return;
        }
    } else {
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
    cam->exposure_us    = exp_us;
    sync->has_frame     = 1;

    pthread_cond_signal(&sync->cond);
    pthread_mutex_unlock(&sync->mutex);

    CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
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
    AVAuthorizationStatus status =
        [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    return map_auth_status(status);
}

int avf_request_permission(void)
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

    return map_auth_status(status);
}

/// Enumerate all video capture devices using modern `AVCaptureDeviceDiscoverySession`
/// (with external UVC & Continuity Camera support) sorted deterministically by `uniqueID`.
static NSArray<AVCaptureDevice *> *enumerate_video_devices(void)
{
    // In headless CLI processes without an active AppKit event loop, CoreMediaIO USB
    // attach/detach notifications queue on the thread's CFRunLoop and do not refresh
    // `AVCaptureDeviceDiscoverySession` until the run loop is briefly pumped.
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.01, false);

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
        NSArray<AVCaptureDevice *> *devices = enumerate_video_devices();
        uint32_t count = (uint32_t)devices.count;
        if (count == 0) {
            return AVF_OK;
        }

        AvfDeviceInfo *arr = (AvfDeviceInfo *)calloc(count, sizeof(AvfDeviceInfo));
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
                            if (r.minFrameRate < min_fps) min_fps = r.minFrameRate;
                            if (r.maxFrameRate > max_fps) max_fps = r.maxFrameRate;
                        }
                        if (max_fps <= 0.0) continue;
                        if (!isfinite(min_fps)) min_fps = max_fps;

                        modes[m_count].width   = (uint32_t)dim.width;
                        modes[m_count].height  = (uint32_t)dim.height;
                        modes[m_count].min_fps = (uint32_t)fmax(1.0, llround(min_fps));
                        modes[m_count].max_fps = (uint32_t)fmax(1.0, llround(max_fps));
                        m_count++;
                    }
                    arr[i].modes      = modes;
                    arr[i].mode_count = m_count;
                }
            }
        }

        out_list->devices = arr;
        out_list->count   = count;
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

int avf_camera_open_by_id(const char *device_id,
                          uint32_t width, uint32_t height, uint32_t fps,
                          uint32_t *actual_width, uint32_t *actual_height,
                          uint32_t *actual_fps,
                          struct AvfCameraOpaque **out_cam)
{
    uint64_t buf_size64 = (uint64_t)width * (uint64_t)height * 4ULL;
    if (buf_size64 == 0 || buf_size64 > UINT32_MAX || !device_id) {
        return AVF_ERR_SESSION;
    }

    @autoreleasepool {
    if (avf_request_permission() != AVF_PERM_GRANTED) {
        return AVF_ERR_PERMISSION;
    }

    NSArray<AVCaptureDevice *> *devices = enumerate_video_devices();
    AVCaptureDevice *device = nil;

    // First try matching exact `uniqueID`; if not found, parse as numeric index.
    NSString *reqId = [NSString stringWithUTF8String:device_id];
    for (AVCaptureDevice *cand in devices) {
        if ([cand.uniqueID isEqualToString:reqId]) {
            device = cand;
            break;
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

    AVCaptureSession *session = [[AVCaptureSession alloc] init];
    [session beginConfiguration];

    NSError *error = nil;
    AVCaptureDeviceInput *inputDev =
        [AVCaptureDeviceInput deviceInputWithDevice:device error:&error];
    if (!inputDev || ![session canAddInput:inputDev]) {
        [session commitConfiguration];
        return AVF_ERR_SESSION;
    }
    [session addInput:inputDev];

    AVCaptureVideoDataOutput *videoOutput = [[AVCaptureVideoDataOutput alloc] init];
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

    int config_lock_held = 0;
    uint32_t negotiated_fps = max_fps_mode ? 30 : fps;

    if (bestFormat && [device lockForConfiguration:&error]) {
        device.activeFormat = bestFormat;
        if (CMTIME_IS_VALID(bestDuration)) {
            device.activeVideoMinFrameDuration = bestDuration;
            device.activeVideoMaxFrameDuration = bestDuration;
        }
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
        struct { NSString * __unsafe_unretained preset; uint32_t w; uint32_t h; } kPresets[] = {
            { AVCaptureSessionPreset352x288,  352,  288 },
            { AVCaptureSessionPreset640x480,  640,  480 },
            { AVCaptureSessionPreset1280x720,  1280, 720 },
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

    struct AvfCameraOpaque *cam =
        (struct AvfCameraOpaque *)calloc(1, sizeof(struct AvfCameraOpaque));
    if (!cam) {
        if (config_lock_held) [device unlockForConfiguration];
        return AVF_ERR_SESSION;
    }

    AvfCameraSync *syncObj = [[AvfCameraSync alloc] init];
    if (!syncObj) {
        free(cam);
        if (config_lock_held) [device unlockForConfiguration];
        return AVF_ERR_SESSION;
    }

    cam->target_w = width;
    cam->target_h = height;
    cam->width    = width;
    cam->height   = height;

    uint32_t buf_size = (uint32_t)buf_size64;
    cam->frame_data   = (uint8_t *)malloc(buf_size);
    if (!cam->frame_data) {
        free(cam);
        if (config_lock_held) [device unlockForConfiguration];
        return AVF_ERR_SESSION;
    }
    cam->frame_data_cap = buf_size;

    // Retain `syncObj` onto `cam` before wiring delegate and notification observers.
    cam->sync_obj = CFBridgingRetain(syncObj);

    AvfDelegate *delegate  = [[AvfDelegate alloc] init];
    delegate.cam           = cam;

    dispatch_queue_t queue =
        dispatch_queue_create("com.rustcv.camera.capture", DISPATCH_QUEUE_SERIAL);
    [videoOutput setSampleBufferDelegate:delegate queue:queue];

    // Notification blocks strongly capture ARC-managed `syncObj` (never raw `cam`),
    // eliminating any UAF if Foundation delivers a snapshotted notification concurrently
    // with `avf_camera_free`.
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    id disconnectObs = [nc addObserverForName:AVCaptureDeviceWasDisconnectedNotification
                                       object:device
                                        queue:nil
                                   usingBlock:^(NSNotification *note) {
        (void)note;
        pthread_mutex_lock(&syncObj->mutex);
        syncObj->disconnected = 1;
        pthread_cond_broadcast(&syncObj->cond);
        pthread_mutex_unlock(&syncObj->mutex);
    }];
    id runtimeErrObs = [nc addObserverForName:AVCaptureSessionRuntimeErrorNotification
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

    *actual_width  = width;
    *actual_height = height;
    if (actual_fps) *actual_fps = negotiated_fps;
    *out_cam       = cam;
    return AVF_OK;
    }
}

void avf_camera_start(struct AvfCameraOpaque *cam)
{
    if (!cam || !cam->sync_obj) return;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
    pthread_mutex_lock(&sync->mutex);
    sync->has_frame    = 0;
    sync->stopped      = 0;
    sync->cancelled    = 0;
    sync->disconnected = 0;
    pthread_mutex_unlock(&sync->mutex);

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
    if (!cam || !cam->sync_obj) return;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;
    pthread_mutex_lock(&sync->mutex);
    sync->stopped = 1;
    pthread_cond_broadcast(&sync->cond);
    pthread_mutex_unlock(&sync->mutex);

    AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
    [session stopRunning];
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

int avf_camera_dequeue_timeout(struct AvfCameraOpaque *cam,
                               int64_t timeout_ms,
                               uint8_t *buf, uint32_t buf_cap,
                               uint32_t *out_len,
                               uint32_t *out_width, uint32_t *out_height,
                               uint64_t *out_seq, uint64_t *out_ts_us,
                               uint64_t *out_exposure_us)
{
    if (!cam || !cam->sync_obj) return AVF_ERR_STOPPED;
    AvfCameraSync *sync = (__bridge AvfCameraSync *)cam->sync_obj;

    // Track deadline using monotonic CLOCK_UPTIME_RAW (immune to wall-clock jumps) and
    // wait with `pthread_cond_timedwait_relative_np` to handle spurious wakeups safely.
    const int64_t MAX_TIMEOUT_MS = 365LL * 24LL * 3600LL * 1000LL;
    int use_timeout = (timeout_ms >= 0);
    int64_t clamped_ms = timeout_ms > MAX_TIMEOUT_MS ? MAX_TIMEOUT_MS : timeout_ms;
    uint64_t deadline_ns = 0;
    if (use_timeout) {
        struct timespec now_ts;
        clock_gettime(CLOCK_UPTIME_RAW, &now_ts);
        uint64_t now_ns = (uint64_t)now_ts.tv_sec * 1000000000ULL + (uint64_t)now_ts.tv_nsec;
        deadline_ns = now_ns + (uint64_t)clamped_ms * 1000000ULL;
    }

    pthread_mutex_lock(&sync->mutex);

    while (!sync->has_frame && !sync->stopped && !sync->cancelled && !sync->disconnected) {
        if (use_timeout) {
            struct timespec now_ts;
            clock_gettime(CLOCK_UPTIME_RAW, &now_ts);
            uint64_t now_ns = (uint64_t)now_ts.tv_sec * 1000000000ULL + (uint64_t)now_ts.tv_nsec;
            if (now_ns >= deadline_ns) {
                break;
            }
            uint64_t rem_ns = deadline_ns - now_ns;
            struct timespec rel;
            rel.tv_sec  = (time_t)(rem_ns / 1000000000ULL);
            rel.tv_nsec = (long)(rem_ns % 1000000000ULL);
            int rc = pthread_cond_timedwait_relative_np(&sync->cond, &sync->mutex, &rel);
            if (rc == ETIMEDOUT) {
                break;
            }
        } else {
            pthread_cond_wait(&sync->cond, &sync->mutex);
        }
    }

    if (sync->cancelled) {
        pthread_mutex_unlock(&sync->mutex);
        return AVF_ERR_CANCELLED;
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

    uint32_t copy_len =
        cam->frame_data_len < buf_cap ? cam->frame_data_len : buf_cap;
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
    AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
    AVCaptureExposureMode mode = enabled
        ? AVCaptureExposureModeContinuousAutoExposure
        : AVCaptureExposureModeLocked;
    if (![dev isExposureModeSupported:mode]) {
        return AVF_ERR_CONTROL_UNSUPPORTED;
    }
    NSError *err = nil;
    if (![dev lockForConfiguration:&err]) {
        return AVF_ERR_SESSION;
    }
    dev.exposureMode = mode;
    [dev unlockForConfiguration];
    return AVF_OK;
}

int avf_get_auto_exposure(struct AvfCameraOpaque *cam, int *out_enabled)
{
    if (!cam || !cam->device || !out_enabled) return AVF_ERR_CONTROL_UNSUPPORTED;
    AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
    *out_enabled = (dev.exposureMode == AVCaptureExposureModeContinuousAutoExposure ||
                    dev.exposureMode == AVCaptureExposureModeAutoExpose) ? 1 : 0;
    return AVF_OK;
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
    AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
    AVCaptureFocusMode mode = enabled
        ? AVCaptureFocusModeContinuousAutoFocus
        : AVCaptureFocusModeLocked;
    if (![dev isFocusModeSupported:mode]) {
        return AVF_ERR_CONTROL_UNSUPPORTED;
    }
    NSError *err = nil;
    if (![dev lockForConfiguration:&err]) {
        return AVF_ERR_SESSION;
    }
    dev.focusMode = mode;
    [dev unlockForConfiguration];
    return AVF_OK;
}

int avf_set_auto_white_balance(struct AvfCameraOpaque *cam, int enabled)
{
    if (!cam || !cam->device) return AVF_ERR_CONTROL_UNSUPPORTED;
    AVCaptureDevice *dev = (__bridge AVCaptureDevice *)cam->device;
    AVCaptureWhiteBalanceMode mode = enabled
        ? AVCaptureWhiteBalanceModeContinuousAutoWhiteBalance
        : AVCaptureWhiteBalanceModeLocked;
    if (![dev isWhiteBalanceModeSupported:mode]) {
        return AVF_ERR_CONTROL_UNSUPPORTED;
    }
    NSError *err = nil;
    if (![dev lockForConfiguration:&err]) {
        return AVF_ERR_SESSION;
    }
    dev.whiteBalanceMode = mode;
    [dev unlockForConfiguration];
    return AVF_OK;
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
            AVCaptureSession *session = (__bridge AVCaptureSession *)cam->session;
            [session stopRunning];
        }

        // 2. Remove notification observers. Any observer block already snapshotted by
        //    NSNotificationCenter holds its own ARC reference to `AvfCameraSync`, so
        //    releasing `cam->sync_obj` and freeing `cam` below is 100% UAF-free.
        NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
        if (cam->disconnect_observer) {
            [nc removeObserver:(__bridge id)cam->disconnect_observer];
            CFRelease(cam->disconnect_observer);
            cam->disconnect_observer = NULL;
        }
        if (cam->runtime_err_observer) {
            [nc removeObserver:(__bridge id)cam->runtime_err_observer];
            CFRelease(cam->runtime_err_observer);
            cam->runtime_err_observer = NULL;
        }

        // 3. Detach sample buffer delegate and drain the serial capture queue synchronously
        //    so any in-flight or queued callback completes before `cam` is freed (prevents UAF).
        if (cam->video_output) {
            AVCaptureVideoDataOutput *videoOutput =
                (__bridge AVCaptureVideoDataOutput *)cam->video_output;
            [videoOutput setSampleBufferDelegate:nil queue:NULL];
        }
        if (cam->capture_queue) {
            dispatch_queue_t queue = (__bridge dispatch_queue_t)cam->capture_queue;
            dispatch_sync(queue, ^{});
        }
        if (cam->delegate_obj) {
            AvfDelegate *delegate = (__bridge AvfDelegate *)cam->delegate_obj;
            delegate.cam = NULL;
        }

        if (cam->config_lock_held && cam->device) {
            AVCaptureDevice *device = (__bridge AVCaptureDevice *)cam->device;
            [device unlockForConfiguration];
            cam->config_lock_held = 0;
        }

        if (cam->video_output)  CFRelease(cam->video_output);
        if (cam->capture_queue) CFRelease(cam->capture_queue);
        if (cam->session)       CFRelease(cam->session);
        if (cam->delegate_obj)  CFRelease(cam->delegate_obj);
        if (cam->device)        CFRelease(cam->device);
        if (cam->sync_obj)      CFRelease(cam->sync_obj);
    }

    free(cam->frame_data);
    free(cam);
}
