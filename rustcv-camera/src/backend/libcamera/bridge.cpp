#include "bridge.h"

#include <libcamera/libcamera.h>
#include <libcamera/property_ids.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace {

struct MappedPlane {
    void *map_addr = nullptr;
    size_t map_length = 0;
    const uint8_t *data_addr = nullptr;
    size_t data_length = 0;
};

struct MappedBuffer {
    libcamera::FrameBuffer *fb = nullptr;
    std::vector<MappedPlane> planes;
};

void copy_cstr(char *dst, size_t cap, const std::string &src) {
    if (cap == 0) {
        return;
    }
    const size_t n = std::min(src.size(), cap - 1);
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

int32_t map_color_space(const std::optional<libcamera::ColorSpace> &cs) {
    if (!cs.has_value()) {
        return RUSTCV_LC_COLORSPACE_UNKNOWN;
    }
    switch (cs->ycbcrEncoding) {
        case libcamera::ColorSpace::YcbcrEncoding::Rec601:
            return RUSTCV_LC_COLORSPACE_BT601;
        case libcamera::ColorSpace::YcbcrEncoding::Rec709:
            return RUSTCV_LC_COLORSPACE_BT709;
        case libcamera::ColorSpace::YcbcrEncoding::Rec2020:
            return RUSTCV_LC_COLORSPACE_BT2020;
        case libcamera::ColorSpace::YcbcrEncoding::None:
            if (cs->primaries == libcamera::ColorSpace::Primaries::Rec709) {
                return RUSTCV_LC_COLORSPACE_SRGB;
            }
            if (cs->primaries == libcamera::ColorSpace::Primaries::Rec2020) {
                return RUSTCV_LC_COLORSPACE_BT2020;
            }
            return RUSTCV_LC_COLORSPACE_UNKNOWN;
    }
    return RUSTCV_LC_COLORSPACE_UNKNOWN;
}

int32_t map_color_range(const std::optional<libcamera::ColorSpace> &cs) {
    if (!cs.has_value()) {
        return RUSTCV_LC_COLORRANGE_UNKNOWN;
    }
    switch (cs->range) {
        case libcamera::ColorSpace::Range::Full:
            return RUSTCV_LC_COLORRANGE_FULL;
        case libcamera::ColorSpace::Range::Limited:
            return RUSTCV_LC_COLORRANGE_LIMITED;
    }
    return RUSTCV_LC_COLORRANGE_UNKNOWN;
}

} // namespace

struct RustcvLibcameraHandle {
    std::unique_ptr<libcamera::CameraManager> manager;
    std::shared_ptr<libcamera::Camera> camera;
    std::unique_ptr<libcamera::CameraConfiguration> config;
    std::unique_ptr<libcamera::FrameBufferAllocator> allocator;
    std::vector<std::unique_ptr<libcamera::Request>> requests;
    std::vector<MappedBuffer> mapped_buffers;
    libcamera::Stream *stream = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    uint32_t drm_fourcc = 0;
    int32_t color_space = RUSTCV_LC_COLORSPACE_UNKNOWN;
    int32_t color_range = RUSTCV_LC_COLORRANGE_UNKNOWN;

    std::atomic<bool> streaming{false};
    std::mutex cb_mutex;
    void *cb_ctx = nullptr;
    RustcvLibcameraFrameCallback frame_cb = nullptr;
    RustcvLibcameraDisconnectCallback disconnect_cb = nullptr;
    std::vector<uint8_t> scratch;

    std::mutex ctrl_mutex;
    std::optional<bool> pending_ae;
    std::optional<int32_t> pending_exposure_us;
    std::optional<float> pending_gain;
    std::optional<bool> pending_awb;
    std::optional<bool> pending_af;
    std::optional<float> pending_lens_pos;

    void apply_pending_controls(libcamera::ControlList &ctrls) {
        std::lock_guard<std::mutex> lock(ctrl_mutex);
        if (pending_ae.has_value()) {
            ctrls.set(libcamera::controls::AeEnable, *pending_ae);
        }
        if (pending_exposure_us.has_value()) {
            ctrls.set(libcamera::controls::ExposureTime, *pending_exposure_us);
        }
        if (pending_gain.has_value()) {
            ctrls.set(libcamera::controls::AnalogueGain, *pending_gain);
        }
        if (pending_awb.has_value()) {
            ctrls.set(libcamera::controls::AwbEnable, *pending_awb);
        }
        if (pending_af.has_value()) {
            ctrls.set(
                libcamera::controls::AfMode,
                *pending_af ? libcamera::controls::AfModeContinuous
                            : libcamera::controls::AfModeManual
            );
        }
        if (pending_lens_pos.has_value()) {
            ctrls.set(libcamera::controls::LensPosition, *pending_lens_pos);
        }
    }

    void on_request_completed(libcamera::Request *request) {
        if (!request || request->status() == libcamera::Request::RequestCancelled) {
            return;
        }
        if (!streaming.load(std::memory_order_acquire)) {
            return;
        }

        auto it = request->buffers().find(stream);
        if (it == request->buffers().end() || !it->second) {
            return;
        }
        libcamera::FrameBuffer *fb = it->second;
        const MappedBuffer *mapped = nullptr;
        for (const auto &entry : mapped_buffers) {
            if (entry.fb == fb) {
                mapped = &entry;
                break;
            }
        }
        if (!mapped || mapped->planes.empty()) {
            return;
        }

        const auto &meta = fb->metadata();
        const uint8_t *frame_ptr = nullptr;
        size_t frame_len = 0;

        if (mapped->planes.size() == 1) {
            size_t bytesused = mapped->planes[0].data_length;
            if (!meta.planes().empty() && meta.planes()[0].bytesused > 0) {
                bytesused = std::min<size_t>(meta.planes()[0].bytesused, mapped->planes[0].data_length);
            }
            frame_ptr = mapped->planes[0].data_addr;
            frame_len = bytesused;
        } else {
            // Multi-plane buffer (e.g., NV12 Y + UV): assemble into contiguous scratch buffer.
            size_t total = 0;
            for (size_t i = 0; i < mapped->planes.size(); ++i) {
                size_t plen = mapped->planes[i].data_length;
                if (i < meta.planes().size() && meta.planes()[i].bytesused > 0) {
                    plen = std::min<size_t>(meta.planes()[i].bytesused, plen);
                }
                total += plen;
            }
            scratch.resize(total);
            size_t offset = 0;
            for (size_t i = 0; i < mapped->planes.size(); ++i) {
                size_t plen = mapped->planes[i].data_length;
                if (i < meta.planes().size() && meta.planes()[i].bytesused > 0) {
                    plen = std::min<size_t>(meta.planes()[i].bytesused, plen);
                }
                std::memcpy(scratch.data() + offset, mapped->planes[i].data_addr, plen);
                offset += plen;
            }
            frame_ptr = scratch.data();
            frame_len = scratch.size();
        }

        int64_t exposure_us = -1;
        if (auto exp = request->metadata().get(libcamera::controls::ExposureTime)) {
            exposure_us = static_cast<int64_t>(*exp);
        }
        float analogue_gain = -1.0f;
        if (auto gain = request->metadata().get(libcamera::controls::AnalogueGain)) {
            analogue_gain = *gain;
        }

        RustcvLibcameraFrameView view{};
        view.data = frame_ptr;
        view.data_len = frame_len;
        view.width = width;
        view.height = height;
        view.stride = stride;
        view.drm_fourcc = drm_fourcc;
        view.sequence = meta.sequence;
        view.sensor_timestamp_ns = static_cast<int64_t>(meta.timestamp);
        view.color_space = color_space;
        view.color_range = color_range;
        view.exposure_time_us = exposure_us;
        view.analogue_gain = analogue_gain;

        {
            std::lock_guard<std::mutex> lock(cb_mutex);
            if (streaming.load(std::memory_order_acquire) && frame_cb) {
                frame_cb(cb_ctx, &view);
            }
        }

        if (streaming.load(std::memory_order_acquire)) {
            request->reuse(libcamera::Request::ReuseBuffers);
            apply_pending_controls(request->controls());
            camera->queueRequest(request);
        }
    }

    void unmap_all() {
        for (auto &mb : mapped_buffers) {
            for (auto &p : mb.planes) {
                if (p.map_addr && p.map_addr != MAP_FAILED && p.map_length > 0) {
                    munmap(p.map_addr, p.map_length);
                }
            }
        }
        mapped_buffers.clear();
    }
};

extern "C" {

int32_t rustcv_lc_list_devices(
    RustcvLibcameraDeviceInfo *out_devices,
    size_t max_devices,
    size_t *out_count
) {
    if (!out_count) {
        return RUSTCV_LC_ERR_IO;
    }
    *out_count = 0;

    auto cm = std::make_unique<libcamera::CameraManager>();
    if (cm->start() != 0) {
        return RUSTCV_LC_ERR_IO;
    }

    const auto cams = cm->cameras();
    *out_count = cams.size();
    const size_t n = out_devices ? std::min(max_devices, cams.size()) : 0;
    for (size_t i = 0; i < n; ++i) {
        const auto &cam = cams[i];
        copy_cstr(out_devices[i].id, sizeof(out_devices[i].id), cam->id());

        std::string model = cam->id();
        if (auto m = cam->properties().get(libcamera::properties::Model)) {
            model = *m;
        }
        copy_cstr(out_devices[i].model, sizeof(out_devices[i].model), model);

        std::string loc = "libcamera";
        if (auto l = cam->properties().get(libcamera::properties::Location)) {
            if (*l == libcamera::properties::CameraLocationFront) {
                loc = "libcamera-front";
            } else if (*l == libcamera::properties::CameraLocationBack) {
                loc = "libcamera-back";
            } else if (*l == libcamera::properties::CameraLocationExternal) {
                loc = "libcamera-external";
            }
        }
        copy_cstr(out_devices[i].location, sizeof(out_devices[i].location), loc);
    }

    cm->stop();
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_open(
    const char *device_id,
    uint32_t req_width,
    uint32_t req_height,
    uint32_t req_drm_fourcc,
    uint32_t buffer_count,
    RustcvLibcameraHandle **out_handle,
    RustcvLibcameraResolved *out_resolved
) {
    if (!device_id || !out_handle || !out_resolved) {
        return RUSTCV_LC_ERR_IO;
    }
    *out_handle = nullptr;

    auto handle = std::make_unique<RustcvLibcameraHandle>();
    handle->manager = std::make_unique<libcamera::CameraManager>();
    if (handle->manager->start() != 0) {
        return RUSTCV_LC_ERR_IO;
    }

    const auto cams = handle->manager->cameras();
    if (cams.empty()) {
        handle->manager->stop();
        return RUSTCV_LC_ERR_NOT_FOUND;
    }

    std::string selector(device_id);
    std::shared_ptr<libcamera::Camera> chosen;
    bool all_digits = !selector.empty() &&
        std::all_of(selector.begin(), selector.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
    if (all_digits) {
        size_t idx = 0;
        const char *begin = selector.data();
        const char *end = begin + selector.size();
        const auto [ptr, ec] = std::from_chars(begin, end, idx);
        if (ec == std::errc{} && ptr == end && idx < cams.size()) {
            chosen = cams[idx];
        }
    } else {
        chosen = handle->manager->get(selector);
    }

    if (!chosen) {
        handle->manager->stop();
        return RUSTCV_LC_ERR_NOT_FOUND;
    }
    if (chosen->acquire() != 0) {
        handle->manager->stop();
        return RUSTCV_LC_ERR_BUSY;
    }
    handle->camera = chosen;

    auto cfg = chosen->generateConfiguration({ libcamera::StreamRole::VideoRecording });
    if (!cfg || cfg->empty()) {
        chosen->release();
        handle->manager->stop();
        return RUSTCV_LC_ERR_FORMAT;
    }

    libcamera::StreamConfiguration &stream_cfg = cfg->at(0);
    if (req_width > 0 && req_height > 0) {
        stream_cfg.size.width = req_width;
        stream_cfg.size.height = req_height;
    }
    if (req_drm_fourcc != 0) {
        stream_cfg.pixelFormat = libcamera::PixelFormat(req_drm_fourcc);
    } else {
        stream_cfg.pixelFormat = libcamera::formats::NV12;
    }
    if (buffer_count > 0) {
        stream_cfg.bufferCount = std::clamp<uint32_t>(buffer_count, 2, 8);
    }

    if (cfg->validate() == libcamera::CameraConfiguration::Invalid) {
        chosen->release();
        handle->manager->stop();
        return RUSTCV_LC_ERR_FORMAT;
    }
    if (chosen->configure(cfg.get()) != 0) {
        chosen->release();
        handle->manager->stop();
        return RUSTCV_LC_ERR_FORMAT;
    }

    const auto &applied = cfg->at(0);
    handle->stream = applied.stream();
    handle->width = applied.size.width;
    handle->height = applied.size.height;
    handle->stride = applied.stride;
    handle->drm_fourcc = applied.pixelFormat.fourcc();
    handle->color_space = map_color_space(applied.colorSpace);
    handle->color_range = map_color_range(applied.colorSpace);
    handle->config = std::move(cfg);

    out_resolved->width = handle->width;
    out_resolved->height = handle->height;
    out_resolved->stride = handle->stride;
    out_resolved->drm_fourcc = handle->drm_fourcc;
    out_resolved->buffer_count = applied.bufferCount;

    *out_handle = handle.release();
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_start(
    RustcvLibcameraHandle *handle,
    void *cb_ctx,
    RustcvLibcameraFrameCallback frame_cb,
    RustcvLibcameraDisconnectCallback disconnect_cb
) {
    if (!handle || !handle->camera || !handle->stream) {
        return RUSTCV_LC_ERR_IO;
    }
    if (handle->streaming.load(std::memory_order_acquire)) {
        return RUSTCV_LC_OK;
    }

    handle->allocator = std::make_unique<libcamera::FrameBufferAllocator>(handle->camera);
    if (handle->allocator->allocate(handle->stream) < 0) {
        handle->allocator.reset();
        return RUSTCV_LC_ERR_IO;
    }

    const auto &buffers = handle->allocator->buffers(handle->stream);
    handle->mapped_buffers.clear();
    handle->requests.clear();

    const long raw_page_size = sysconf(_SC_PAGESIZE);
    const size_t page_size = (raw_page_size > 0) ? static_cast<size_t>(raw_page_size) : 4096;

    for (const auto &buf : buffers) {
        MappedBuffer mb;
        mb.fb = buf.get();
        for (const auto &plane : buf->planes()) {
            // Page-align DMABUF plane offset for mmap() (multi-plane NV12 often shares one fd
            // where the UV plane starts at a non-page-aligned offset like 640*480 = 307200).
            const size_t plane_offset = static_cast<size_t>(plane.offset);
            const size_t map_offset = (plane_offset / page_size) * page_size;
            const size_t delta = plane_offset - map_offset;
            if (plane.length == 0 || plane.length > std::numeric_limits<size_t>::max() - delta) {
                handle->unmap_all();
                handle->allocator->free(handle->stream);
                handle->allocator.reset();
                return RUSTCV_LC_ERR_IO;
            }
            const size_t map_length = plane.length + delta;
            void *addr = mmap(
                nullptr,
                map_length,
                PROT_READ,
                MAP_SHARED,
                plane.fd.get(),
                static_cast<off_t>(map_offset)
            );
            if (addr == MAP_FAILED) {
                handle->unmap_all();
                handle->allocator->free(handle->stream);
                handle->allocator.reset();
                return RUSTCV_LC_ERR_IO;
            }
            mb.planes.push_back(MappedPlane{
                addr,
                map_length,
                static_cast<const uint8_t *>(addr) + delta,
                plane.length
            });
        }
        handle->mapped_buffers.push_back(std::move(mb));

        auto req = handle->camera->createRequest();
        if (!req || req->addBuffer(handle->stream, buf.get()) < 0) {
            handle->requests.clear();
            handle->unmap_all();
            handle->allocator->free(handle->stream);
            handle->allocator.reset();
            return RUSTCV_LC_ERR_IO;
        }
        handle->apply_pending_controls(req->controls());
        handle->requests.push_back(std::move(req));
    }

    {
        std::lock_guard<std::mutex> lock(handle->cb_mutex);
        handle->cb_ctx = cb_ctx;
        handle->frame_cb = frame_cb;
        handle->disconnect_cb = disconnect_cb;
    }

    handle->streaming.store(true, std::memory_order_release);
    handle->camera->requestCompleted.connect(handle, &RustcvLibcameraHandle::on_request_completed);

    if (handle->camera->start() != 0) {
        handle->streaming.store(false, std::memory_order_release);
        handle->camera->requestCompleted.disconnect(handle);
        handle->requests.clear();
        handle->unmap_all();
        handle->allocator->free(handle->stream);
        handle->allocator.reset();
        return RUSTCV_LC_ERR_IO;
    }

    for (auto &req : handle->requests) {
        if (handle->camera->queueRequest(req.get()) < 0) {
            rustcv_lc_stop(handle);
            return RUSTCV_LC_ERR_IO;
        }
    }

    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_stop(RustcvLibcameraHandle *handle) {
    if (!handle) {
        return RUSTCV_LC_OK;
    }
    if (!handle->streaming.exchange(false, std::memory_order_acq_rel)) {
        return RUSTCV_LC_OK;
    }

    if (handle->camera) {
        handle->camera->stop();
        handle->camera->requestCompleted.disconnect(handle);
    }
    {
        std::lock_guard<std::mutex> lock(handle->cb_mutex);
        handle->cb_ctx = nullptr;
        handle->frame_cb = nullptr;
        handle->disconnect_cb = nullptr;
    }

    handle->requests.clear();
    handle->unmap_all();
    if (handle->allocator && handle->stream) {
        handle->allocator->free(handle->stream);
    }
    handle->allocator.reset();
    return RUSTCV_LC_OK;
}

void rustcv_lc_close(RustcvLibcameraHandle *handle) {
    if (!handle) {
        return;
    }
    rustcv_lc_stop(handle);
    if (handle->camera) {
        handle->camera->release();
        handle->camera.reset();
    }
    handle->config.reset();
    if (handle->manager) {
        handle->manager->stop();
        handle->manager.reset();
    }
    delete handle;
}

int32_t rustcv_lc_set_auto_exposure(RustcvLibcameraHandle *handle, int32_t enabled) {
    if (!handle || !handle->camera) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    if (handle->camera->controls().find(&libcamera::controls::AeEnable) == handle->camera->controls().end()) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> lock(handle->ctrl_mutex);
    handle->pending_ae = (enabled != 0);
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_set_exposure_us(RustcvLibcameraHandle *handle, uint32_t exposure_us) {
    if (!handle || !handle->camera) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const auto it = handle->camera->controls().find(&libcamera::controls::ExposureTime);
    if (it == handle->camera->controls().end()) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const int32_t lo = it->second.min().get<int32_t>();
    const int32_t hi = it->second.max().get<int32_t>();
    if (hi < lo || hi <= 0) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const int32_t safe_lo = std::max<int32_t>(lo, 0);
    const int32_t val = std::clamp<int32_t>(
        static_cast<int32_t>(std::min<uint32_t>(exposure_us, static_cast<uint32_t>(hi))),
        safe_lo,
        hi
    );
    std::lock_guard<std::mutex> lock(handle->ctrl_mutex);
    handle->pending_ae = false;
    handle->pending_exposure_us = val;
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_set_gain(RustcvLibcameraHandle *handle, float gain) {
    if (!handle || !handle->camera) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const auto it = handle->camera->controls().find(&libcamera::controls::AnalogueGain);
    if (it == handle->camera->controls().end()) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const float lo = it->second.min().get<float>();
    const float hi = it->second.max().get<float>();
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const float norm = std::isfinite(gain) ? std::clamp(gain, 0.0f, 1.0f) : 0.0f;
    std::lock_guard<std::mutex> lock(handle->ctrl_mutex);
    handle->pending_gain = lo + (hi - lo) * norm;
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_set_auto_white_balance(RustcvLibcameraHandle *handle, int32_t enabled) {
    if (!handle || !handle->camera) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    if (handle->camera->controls().find(&libcamera::controls::AwbEnable) == handle->camera->controls().end()) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> lock(handle->ctrl_mutex);
    handle->pending_awb = (enabled != 0);
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_set_auto_focus(RustcvLibcameraHandle *handle, int32_t enabled) {
    if (!handle || !handle->camera) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    if (handle->camera->controls().find(&libcamera::controls::AfMode) == handle->camera->controls().end()) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> lock(handle->ctrl_mutex);
    handle->pending_af = (enabled != 0);
    return RUSTCV_LC_OK;
}

int32_t rustcv_lc_set_focus(RustcvLibcameraHandle *handle, float focus) {
    if (!handle || !handle->camera) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const auto it = handle->camera->controls().find(&libcamera::controls::LensPosition);
    if (it == handle->camera->controls().end()) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const float lo = it->second.min().get<float>();
    const float hi = it->second.max().get<float>();
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo) {
        return RUSTCV_LC_ERR_UNSUPPORTED;
    }
    const float norm = std::isfinite(focus) ? std::clamp(focus, 0.0f, 1.0f) : 0.0f;
    std::lock_guard<std::mutex> lock(handle->ctrl_mutex);
    handle->pending_af = false;
    handle->pending_lens_pos = lo + (hi - lo) * norm;
    return RUSTCV_LC_OK;
}

} // extern "C"
