---
title: Changelog
description: Release notes and architecture milestones for RustCV.
---

## 0.2.1 (2026-12-24)

### Added
- **Cross-platform `CameraConfig::max_fps()`**: Opt-in API selecting the highest hardware FPS supported at the negotiated resolution across Linux V4L2 (`VIDIOC_ENUM_FRAMEINTERVALS`), macOS AVFoundation, and Windows MSMF, while keeping `Camera::open(0)` on a safe `640x480 @ 30fps` default.
- **Roadmap & 38-Point Production Standards**: Published `docs/ROADMAP.md`, `docs/PRODUCTION_STANDARDS.md`, and `docs/IMPLEMENTATION_PLAN.md` defining the `v0.3.0` → `v1.0.0` LTS path.

### Fixed
- **macOS AVFoundation native `activeFormat` & UVC discrete FPS negotiation**: Fixed exact-float mismatch against UVC discrete ranges (e.g. `30.000030` / `60.000240`) so 60fps UVC cameras (such as Orbbec Gemini 335) run at full native frame rate with zero unnecessary `vImage` scaling.
- **macOS-only `cc` build dependency**: Scoped `cc = "1"` to `target_os = "macos"`, eliminating unused build-dependency warnings on Linux and Windows.
- **Examples**: Updated all hardware camera examples to use `.max_fps()` and `minifb` `set_target_fps(0)`.

## 0.2.0 (2026-12-24)

### Architecture & Breaking Changes
- **Unified capture engine (`rustcv` → `rustcv-camera`)**: Replaced the legacy Tokio-based `rustcv-core` + `rustcv-backend-*` pipeline with `rustcv-camera` (#8).
- **Removed legacy crates**: Archived `rustcv-core`, `rustcv-backend-v4l2`, `rustcv-backend-avf`, and `rustcv-backend-msmf` at tag `archive/legacy-async-backends` (#9).
- **WebAssembly (`wasm32`) support**: `rustcv` (`Mat`, `imgproc`, `imgcodecs`) now compiles cleanly to `wasm32-unknown-unknown`, with an optional `embedded-font` default feature and a lightweight 5×7 ASCII fallback for tiny WASM binaries.

### Added
- **Windows Media Foundation backend** in `rustcv-camera` (pure synchronous, 2D stride support) (#8).
- **Dynamic resolution hot-reloading** (`Camera::set_resolution` / `VideoCapture::set_resolution`) (#8).
- **Pure-Rust MJPEG fallback** via `jpeg-decoder` when `turbojpeg` is disabled (#8).
- **`rustcv-simulation`** synthetic frame generator and `VideoCapture::from_source` for hardware-free E2E tests (#8).

### Fixed
- **macOS `bridge.m` heap buffer overflow** when `CVPixelBuffer` rows are padded (#8).
- **Full stride awareness** across all pixel decoders and `highgui::mat_to_u32_buffer` (#8).
- **Reusable `turbojpeg::Decompressor`** cached across frames in `Camera` (#8).
- **Zero-copy `Mat` buffer reuse** inside `rustcv::VideoCapture::read` (#8).
