/// AVFoundation permission, device enumeration, and format negotiation helpers.

#include "bridge_internal.h"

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
NSArray<AVCaptureDevice *> *avf_enumerate_video_devices(void)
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
            NSArray<AVCaptureDevice *> *devices = avf_enumerate_video_devices();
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

int avf_mode_key_better(AvfModeKey a, AvfModeKey b)
{
    if (a.res_err != b.res_err) return a.res_err < b.res_err;
    if (a.primary_fps_key != b.primary_fps_key) return a.primary_fps_key < b.primary_fps_key;
    if (a.below_target != b.below_target) return a.below_target < b.below_target;
    if (a.fmt_pen != b.fmt_pen) return a.fmt_pen < b.fmt_pen;
    if (a.raw_fps_err_milli != b.raw_fps_err_milli) return a.raw_fps_err_milli < b.raw_fps_err_milli;
    return a.neg_fps_milli < b.neg_fps_milli;
}

AVFrameRateRange *avf_pick_best_fps_range(AVCaptureDeviceFormat *fmt,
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
int avf_apply_session_preset_fallback_limited(void *session_ptr, uint32_t width,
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

int avf_device_active_format_within_limits(AVCaptureDevice *device,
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
