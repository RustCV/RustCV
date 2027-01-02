/// AVFoundation CoreVideo BGRA pixel buffer validation, scaling, and staging helpers.

#include "bridge_internal.h"


// Packed BGRA32 byte size (overflow-safe).
uint64_t avf_bgra_bytes(uint32_t width, uint32_t height)
{
    uint64_t px = (uint64_t)width * (uint64_t)height;
    if (px > UINT64_MAX / 4ULL) return UINT64_MAX;
    return px * 4ULL;
}

// Divide before alignment to avoid overflowing row_bytes * height.
uint64_t avf_source_row_limit(uint64_t max_source_bytes, uint32_t height)
{
    if (height == 0) return 0;
    uint64_t row = max_source_bytes / (uint64_t)height;
    if (row > UINT64_MAX - 63ULL) return UINT64_MAX;
    return (row + 63ULL) & ~63ULL;
}


// ─── CoreVideo Pixel Buffer Copy Helper ──────────────────────────────────────

int32_t avf_cv_lock_adapter(void *buf, uint64_t flags)
{
    return (int32_t)CVPixelBufferLockBaseAddress((CVPixelBufferRef)buf, (CVOptionFlags)flags);
}

int32_t avf_cv_unlock_adapter(void *buf, uint64_t flags)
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

int avf_camera_ingest_pixel_buffer(struct AvfCameraOpaque *cam,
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
