# ADR-0001: Boundary Between `rustcv_camera::Mat` and `rustcv::Mat`

- **Status:** Accepted (Pre-1.0 Contract)
- **Date:** 2027-01-02
- **Applies to:** `rustcv-camera` (`>= 0.5.1`), `rustcv` (`>= 0.5.1`), upcoming `v0.6.0` (`video-io`) and `v0.8.0` (`Z16` depth / RGB-D)

## Context

RustCV separates hardware capture (`rustcv-camera`) from computer vision operators and AI tensor pipelines (`rustcv`). Both crates currently define a type named `Mat`:

1. `rustcv_camera::Mat`: A lightweight, zero-extra-dependency container holding contiguous, tightly packed 8-bit 3-channel `BGR24` pixels, colorimetry metadata (`ColorSpace`, `ColorRange`), and an internal reusable MJPEG `scratch` buffer.
2. `rustcv::Mat`: A full-featured multi-type (`U8`, `U16`, `I16`, `F16`, `F32`), multi-channel (`1`, `3`, `4`), dual-layout (`Hwc`, `Chw`), stride-aware matrix with zero-copy `MatView`/`MatViewMut` ROI views, alignment helpers, `MatPool`, `ndarray` interop, and CPU **DLPack v1.0** exchange.

As RustCV approaches `v0.6.0` (`video-io` / encoded passthrough) and `v0.8.0` (`Z16` depth, `Y16`, `P010` high-bit-depth sensors, Bayer RAW), there is a risk of duplicating multi-type, stride, and tensor features inside `rustcv_camera::Mat`.

## Decision

The Pre-1.0 contract locks three strictly separated responsibilities:

1. **`rustcv_camera::Mat` is permanently scoped to 8-bit `BGR24` decoded capture buffers.**
   - It exists to support standalone OpenCV-style `rustcv_camera::VideoCapture::read(&mut mat)` with zero-allocation buffer and MJPEG scratch reuse.
   - It will **not** grow `U16`, `I16`, `F16`, `F32`, `TensorLayout::Chw`, arbitrary non-BGR channel counts, ROI views, or depth/tensor semantics.

2. **`RawFrame<'_>` / `Frame<'_>` / `OwnedFrame` is the sole universal raw transport layer.**
   - All non-`BGR24` formats (`Y16`, `P010`, future `Z16` depth, Bayer RAW, and zero-decode H.264/H.265/MJPEG encoded passthrough streams) flow out of `CameraBackend` and `Camera::next_frame()` as raw byte views with explicit `PixelFormat`, `stride`, `ColorSpace`/`ColorRange`, dual timestamps, and `FrameMetadata`.

3. **`rustcv::Mat` is the sole universal compute, depth, and AI tensor container.**
   - All multi-type, planar (`CHW`), aligned, pooled, ROI, DLPack, and `imgproc` capabilities live exclusively in `rustcv::core::mat`.

### Cross-Layer Handoff Rules (`rustcv::videoio`)

- **8-bit `BGR24` capture path:** `Frame<'_>` → `rustcv_camera::Mat` (reusing the backing `Vec<u8>` and MJPEG `scratch`) → `TryFrom<rustcv_camera::Mat> for rustcv::Mat` zero-copy buffer ownership transfer guarded by panic-safe `MatDecodeGuard`.
- **Future high-bit-depth / depth / RAW path (`v0.6.0+` / `v0.8.0+`):** `rustcv::videoio` decodes or copies directly from `Frame<'_>` into `rustcv::Mat` (`ElementType::U16`, `I16`, `F16`, or `F32`), bypassing `rustcv_camera::Mat` entirely.

## Consequences

- **Zero breaking changes:** Fully compatible with `v0.5.1` public APIs in both `rustcv-camera` and `rustcv`.
- **Minimal footprint for standalone `rustcv-camera`:** Capture-only callers avoid carrying tensor, alignment, and multi-type abstractions.
- **Clear extension seam:** Adding `Z16` depth maps, `Y16` thermal frames, `P010` HDR frames, or encoded `video-io` passthrough requires zero duplication across the two `Mat` types.
