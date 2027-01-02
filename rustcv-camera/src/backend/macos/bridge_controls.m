/// AVFoundation hardware camera controls (exposure, focus, white balance).

#include "bridge_internal.h"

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
