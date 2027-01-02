/// AVFoundation camera capture bridge — core session lifecycle and Objective-C C API.
///
/// Delivers packed BGRA32 frames (`kCVPixelFormatType_32BGRA`) at the negotiated resolution
/// using Accelerate `vImageScale_ARGB8888` when hardware dimensions differ, synchronized via
/// `pthread_mutex` + `pthread_cond_timedwait` with explicit timeout and cancellation support.

#include "bridge_internal.h"

// ─── AvfCameraSync (ARC-managed mutex/cond/flags) ───────────────────────────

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
            NSArray<AVCaptureDevice *> *devices = avf_enumerate_video_devices();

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
                    avf_pick_best_fps_range(fmt, target_fps, &fmtClampedFps, &fmtDuration);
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
