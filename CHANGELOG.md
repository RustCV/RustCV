# Changelog

All notable changes to RustCV are documented in this file.

## [0.2.1] - 2026-12-24

### Added
- **Cross-platform `CameraConfig::max_fps()`**: Opt-in API to select the highest hardware frame rate supported at the negotiated resolution across Linux V4L2 (`VIDIOC_ENUM_FRAMEINTERVALS`), macOS AVFoundation, and Windows MSMF, while keeping `Camera::open(0)` on a safe `640x480 @ 30fps` default.
- **Project Planning & Production Standards (`docs/`)**: Added [`ROADMAP.md`](docs/ROADMAP.md), [`PRODUCTION_STANDARDS.md`](docs/PRODUCTION_STANDARDS.md) (38-point commercial-grade checklist), and [`IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

### Fixed
- **macOS AVFoundation native `activeFormat` & UVC discrete FPS negotiation (`bridge.m`)**: Fixed exact-float mismatch against UVC discrete frame-rate ranges (e.g. `30.000030` / `60.000240`) that previously left high-FPS UVC cameras (such as Orbbec Gemini 335) stuck at 15fps; now selects native `AVCaptureDeviceFormat` directly (zero `vImage` scaling when native resolution matches), reports actual negotiated FPS in `ResolvedConfig.fps`, and guards against buffer-size overflow and `NULL` allocations.
- **Examples**: Updated all hardware camera examples (`rustcv/examples/camera_demo.rs`, `rustcv-camera/examples/{camera_demo,zero_copy_demo,resolution_bench}.rs`) to use `.max_fps()` and disable `minifb` frame-rate throttling (`set_target_fps(0)`).

## [0.2.0] - 2026-12-24

### Architecture & Breaking Changes
- **Unified capture engine (`rustcv` → `rustcv-camera`)**: Replaced the legacy Tokio-based `rustcv-core` + `rustcv-backend-{v4l2, avf, msmf}` pipeline with `rustcv-camera` as the single synchronous, zero-copy capture engine (#8).
- **Removed legacy crates**: Archived `rustcv-core`, `rustcv-backend-v4l2`, `rustcv-backend-avf`, and `rustcv-backend-msmf` at Git tag `archive/legacy-async-backends` and removed them from the workspace (#9).
- **Removed `rustcv::videoio::backend` & hidden Tokio runtime**: `rustcv` no longer depends on `tokio`, `crossbeam-channel`, or `imageproc`.
- **Re-exported native zero-copy types**: `rustcv` now re-exports `Camera`, `CameraConfig`, `Frame`, `OwnedFrame`, and `PixelFormat` from `rustcv-camera`.

### Added
- **Windows Media Foundation backend in `rustcv-camera`**: Pure-synchronous MSMF implementation (`IMFSourceReaderCallback` + `Mutex`/`Condvar`) supporting `YUYV`, `NV12`, `BGRA32`, `BGR24`, and `MJPEG` with 2D stride handling (#8).
- **Dynamic resolution hot-reloading**: Added `Camera::set_resolution` and `VideoCapture::set_resolution` in `rustcv-camera` (#8).
- **Pure-Rust MJPEG fallback**: Added `jpeg-decoder` fallback in `rustcv-camera` when the `turbojpeg` feature is not enabled, and updated Linux/Windows format negotiation to prefer uncompressed formats without `turbojpeg` (#8).
- **`rustcv-simulation` & hardware-free E2E tests**: Implemented `SimulatedCamera` supporting `BGR24`, `RGB24`, `BGRA32`, `YUYV`, `NV12` with configurable row padding, plus `rustcv::videoio::FrameSource` / `VideoCapture::from_source` for CI end-to-end testing (#8).

### Fixed
- **macOS `bridge.m` heap buffer overflow**: Fixed row-padded `CVPixelBuffer` copies (`row_bytes > out_w * 4`) to copy row-by-row instead of overflowing `cam->frame_data` (#8).
- **Full stride/padding awareness**: Propagated `stride` across `RawFrame`, `Frame`, and `OwnedFrame`; updated all pixel decoders (`YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`) and `highgui::mat_to_u32_buffer` to respect row stride (#8).
- **TurboJPEG decompressor reuse**: Cached and reused `turbojpeg::Decompressor` across frames in `Camera` instead of re-initializing on every frame (#8).
- **Zero-copy `Mat` buffer reuse in `rustcv::VideoCapture::read`**: Eliminated intermediate per-frame `Vec<u8>` allocations by swapping the caller's `Mat` buffer directly into `rustcv-camera` (#8).
