---
title: Changelog
description: Release notes and architecture milestones for RustCV.
---

## Unreleased (Target: 0.2.0)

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
