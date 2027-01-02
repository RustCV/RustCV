---
title: Changelog
description: Release notes, architecture milestones, and migration guides for RustCV.
---

## 0.6.0 (2027-01-02)

Lockstep release of `rustcv` (`0.6.0`), `rustcv-camera` (`0.6.0`), `rustcv-doctor` (`0.6.0`), and `rustcv-simulation` (`0.6.0`), featuring cross-platform `InlineWorkPool` parallelism, core `imgproc` expansion, pure-Rust `video-io` containers, userspace UVC & Android/libcamera backends, and VI v2.0 SVG branding.

### Added
- **Core `imgproc` Expansion & 16-Bit PNG**: Added morphology (`erode`, `dilate`, `morphology_ex`), `connected_components_with_stats`, `distance_transform`, `find_contours` + geometry helpers, `match_template` + `min_max_loc`, RANSAC `find_homography`, Brown-Conrady `undistort`, and native `U16` PNG R/W.
- **Pure-Rust `video-io` & `Y16` Direct Decode**: Opt-in `video-io` feature with AVI, MP4, and image-sequence readers/writers, zero-decode `EncodedPacket` passthrough (`Mjpeg`/`H264`/`H265`), and direct `Y16 → U16 Mat` decoding.
- **Non-V4L2 Capture Backends & `rustcv-doctor --backend`**: Added pure-Rust userspace UVC 1.1/1.5 (`--features uvc`, verified live on Orbbec Gemini 335), Android Camera2 NDK (`target_os = "android"`), and experimental Linux `libcamera` (`--features libcamera`).

### Performance & Fixed
- **Caller-Participating `InlineWorkPool` & SIMD Kernels**: Pure-Rust zero-C-FFI adaptive spin-then-park thread pool paired with Q17 LUT HSV, 2-row fused vertical NEON Gaussian blur, 16-bit Q15→Q7 resize/blob, analytical-clipped Q16 warp affine, 4-bank histograms, and parallel CLAHE/Canny (`22 / 22` multi-core wins vs. OpenCV `5.1.0` C++ & Python `cv2` on Apple M4).
- **Composite Bulk UVC Hardware Fixes**: Bound composite VC/VS interfaces via `VC_HEADER.baInterfaceNr`, added multi-transfer Bulk continuation/ZLP/coalescing assembly, and drained + `clear_halt()` + re-sent `VS_COMMIT` across hot-reload and fault recovery.
- **`camera_demo` CLI & Hardening**: Added `--backend`, `--device`, `--width`, `--height`, `3s` capture timeout, and `500ms` spacebar debounce.
- **Repository Hygiene & VI v2.0 Branding**: Relocated `cargo-fuzz` harness to `tools/fuzz/`, added adaptive dark/light SVG logos and hover-interactive inline SVGs on `rustcv.org`.

## 0.5.1 (2026-12-31)

Lockstep patch release of `rustcv` (`0.5.1`), `rustcv-camera` (`0.5.1`), `rustcv-doctor` (`0.5.1`), and `rustcv-simulation` (`0.5.1`) focusing on cross-platform soundness, memory/resource-limit hardening, zero-allocation MJPEG decoding, and release security. Fully SemVer-compatible with `v0.5.0`.

### Performance & Camera Decoding
- **Zero-Allocation Direct YCbCr → BGR MJPEG Decode** (`#15`, `#16`): Direct `YCbCr → BGR` decoding into reusable `Mat` backing storage on the default `zune-jpeg` backend with strict UVC parity (`strict_mode(true)`).
- **MJPEG Resource-Limit & Pre-Decode Hardening** (`#78`, `#79`, `#87`, `#145`): Pre-decode EOI validation, `SOF`/limit validation before Annex K Huffman repair allocation, and exact progressive/multi-scan working-set accounting across both `zune-jpeg` and `turbojpeg`.
- **Stream Metadata Atomicity** (`#88`): `Camera::read_decoded()` protects resolved config and drop telemetry from malformed frame headers.

### Platform Backend Soundness & Safety
- **Windows MSMF** (`#66`, `#72`, `#73`, `#74`, `#75`, `#82`, `#83`, `#109`, `#112`): Off-callback MTA `MFShutdown`, deferred teardown when callbacks exceed drain timeout, monotonic callback generation fencing, `CoTaskMemGuard`, `BufferLockGuard` for `Unlock2D`/`Unlock`, and overflow-checked fallible buffer sizing with `FrameDecodeLimits`.
- **macOS AVFoundation** (`#58`, `#85`, `#103`, `#104`, `#105`, `#107`, PR `#142`): Full `FrameDecodeLimits` enforcement on capture/staging/vImage scratch, same-thread configuration lock pairing, `CVPixelBufferIsPlanar` + `CVPixelBufferGetDataSize` bounds checks, UB-free float-to-int/FPS helpers, and checked `pthread`/`clock_gettime` error handling.
- **Linux V4L2** (`#80`, `#81`, `#102`): `O_NONBLOCK` + `fstat(S_IFCHR)` validation, path-traversal prevention on relative device IDs, bounded `VIDIOC_ENUM_*` loops, and deadline-aware `EAGAIN` handling on `VIDIOC_DQBUF`.

### Core Library & Release Hardening
- **Atomic `imwrite()` & Image Codec Limits** (`#76`, `#148`, `#149`): Sibling temp-file atomic `imwrite()` with pre-filesystem JPEG/BMP dimension checks, TOCTOU-safe `imread_with_limits`, and PNG `eXIf` chunk pre-decode caps.
- **VideoIO, DLPack, Drawing & Filters** (`#48`, `#57`, `#77`, `#95`, `#96`, `#97`): Panic-safe `MatDecodeGuard` + full layout validation in `videoio`, `512 MiB` default broadcast-stride cap + `*_with_max_bytes` APIs in `core::dlpack`, `65_536`-tile cap in `clahe_into`, font/glyph raster bounds in `drawing`, and `< 3×3` early return in `canny_into`.
- **Release Workflow Security** (`#59`, `#60`, `#144`): `env:`-isolated inputs, strict SemVer regex validation, and detached tag checkout in `.github/workflows/release.yml`.

## 0.5.0 (2026-12-28)

Lockstep release of `rustcv` (`0.5.0`), `rustcv-camera` (`0.5.0`), `rustcv-doctor` (`0.5.0`), and `rustcv-simulation` (`0.5.0`, now published on crates.io), paired with the official Python bindings repository [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python).

### Added
- **Core Data Model Extensions, 64-Byte Alignment & `MatPool` (`rustcv::core`)**:
  - Added zero-dependency IEEE-754 half-precision `F16` (`#[repr(transparent)]` over `u16` with round-to-nearest-ties-to-even `f32` conversion), `ElementType::{I16, F16}`, and explicit `TensorLayout::{Hwc, Chw}` planar layout on `Mat`.
  - Added `AlignedBuf` (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`), `Mat::try_new_aligned` / `ensure_size_aligned`, and best-fit recycling `MatPool` / `PooledMat` verified to perform **0 steady-state heap allocations**.
- **Image Pyramids & Histograms (`rustcv::imgproc::{pyramid, hist}`)**:
  - Added separable 5×5 Gaussian pyramids (`pyr_down`/`pyr_down_into`, `pyr_up`/`pyr_up_into`) and zero-allocation stack histograms / equalization (`calc_hist*`, `calc_hist_view*`, `equalize_hist*`).
- **Cross-Architecture SIMD Engine & RISC-V 64 Support (`simd_backend`)**:
  - Added bit-exact (`0 LSB`) ARM64 NEON, x86_64 AVX2, WASM SIMD128, and branchless RISC-V-friendly scalar kernels across YUYV/NV12 decoding, color conversion, bilinear resize vertical blending, Gaussian blur, exact Q24 reciprocal box blur, and Sobel gradients.
  - Rebuilt the website live demo with `-C target-feature=+simd128` at **46,182 bytes (~45.1 KiB; ~20.2 KiB gzip)** (`< 60 KiB` gate) and added official **RISC-V 64 (`riscv64gc-unknown-linux-gnu`)** QEMU runtime testing in CI.
- **Controllable Multi-Core Parallelism (`parallel` Feature)**:
  - Added opt-in `parallel` feature with `ParallelConfig`, `set_parallel_config`, and scoped `ParallelPool::install` (sharing one bounded Rayon thread pool across `rustcv` and `rustcv-camera` with **0 steady-state heap allocations**).
- **AI / VLA Zero-Copy Inference Bridge**:
  - Added single-pass fused `blob_from_image` / `blob_from_image_into` (`BlobConfig::{yolov8, imagenet, vla_clip}`) fusing `Letterbox/Resize + BGR→RGB + Normalize + HWC→CHW` (`F32`/`F16`) (**~326 µs / 3,067 FPS** on Apple M4; **38.5 µs / 44.2× faster** than Python `cv2 5.1.0` + NumPy `F16` on 24-thread AVX2 Linux).
  - Added pure-Rust zero-dependency CPU **DLPack v1.0** C ABI (`DlPackView`, `DlPackTensor`, `DlPackTensorVersioned`) plus opt-in `ndarray` 3D/4D zero-copy views.
- **Examples, Dual-Track OpenCV Benchmarks & 4-Platform Hardware QA**:
  - Added `pyramid_hist_demo`, `simd_parallel_demo`, and `dlpack_blob_demo`, the reproducible dual-track OpenCV `5.1.0` benchmark suite (`tools/bench-opencv` & [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)), the OpenCV migration guide ([`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)), and sanitized 4-platform hardware QA reports (0 failures across `linux-x86_64`, `macos-aarch64`, `macos-x86_64`, `windows-x86_64`): [`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md).

### `v0.4 → v0.5` Migration Guide
- `Mat` now carries `pub layout: TensorLayout` (`TensorLayout::Hwc` by default). All constructors default to `TensorLayout::Hwc` with **zero code changes required**; only exhaustive struct destructuring patterns without `..` need `layout` or `..`.

## 0.4.0 (2026-12-27)

Lockstep release of `rustcv` (`0.4.0`), `rustcv-camera` (`0.4.0`), and the new `rustcv-doctor` diagnostic CLI (`0.4.0`).

### Added
- **Pluggable Camera HAL (`rustcv_camera::hal`)**:
  - Public zero-cost `CameraBackend` trait (`open`, `start`, `stop`, `dequeue`, `cancel_handle`, `controls`) and `impl CameraBackend for Box<dyn CameraBackend>`, powering generic `Camera<B = PlatformBackend>` and `VideoCapture::from_backend(...)`.
  - Dual timestamps (`sensor_timestamp_us` + `host_arrival_timestamp_us`), `ClockDomain`, `ColorSpace`/`ColorRange`, and optional `FrameMetadata` on `RawFrame`/`Frame`/`OwnedFrame`.
  - `DeviceInfo` (with `id`, USB `bus_info`, and native `supported_modes`), `CameraMode`, `PermissionStatus`, `StreamStats`, cross-thread `CancelHandle`, reusable Always-Latest `FrameSlot`, `FrameDecodeLimits`, reserved `PixelFormat::{Y16, P010}`, and structured `CameraError::{Timeout, Disconnected, PermissionDenied, Cancelled, ControlNotSupported}`.
  - Implemented `CameraBackend` directly for `rustcv-simulation::SimulatedCamera` and deprecated legacy `videoio::FrameSource`.
- **Device Discovery, Pre-Flight Permissions & Synchronous `CameraControls`**:
  - Added `Camera::list_devices()`, `Camera::open_by_id()`, `Camera::permission_status()`, and `Camera::request_permission()` (mirrored on `VideoCapture`).
  - Added `CameraControls` (exposure, gain, focus, white balance) across Linux V4L2, Windows MSMF (`IAMCameraControl`/`IAMVideoProcAmp`), and macOS AVFoundation.
  - Added optional `tracing` feature in `rustcv-camera`.
- **Diagnostics CLI, Examples, Dual License & CI Hardening**:
  - Added standalone workspace CLI `rustcv-doctor` (`cargo install rustcv-doctor`), 5 `v0.4.0` examples (`list_cameras`, `custom_backend_demo`, `cancel_timeout_rollback_demo`, `camera_controls_demo`, `colorimetry_and_limits_demo`), Hardware Compatibility List ([`docs/HCL.md`](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md)), ARM64 (`aarch64`) cross-compile CI, real Linux `vivid` V4L2 driver CI, and `cargo-semver-checks`.
  - Adopted Rust-standard **`MIT OR Apache-2.0`** dual licensing with `LICENSE-MIT`, `LICENSE-APACHE`, and `NOTICE`.
  - Added guided cross-platform QA harness (`tools/qa`) and published real-machine hardware verification reports (0 failures across Linux V4L2, macOS AVFoundation, and Windows MSMF, including USB hot-unplug & auto-replug recovery): [`docs/test-reports/v0.4.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md).

### Changed & Hardened
- **Atomic `set_resolution` Rollback**: Automatically restores the previous working capture configuration if hot-reloading fails.
- **Colorimetry-Aware Decoding & MJPEG DHT Repair**: Supports `BT.601`/`BT.709`/`BT.2020` + `Limited`/`Full` YUV decoding with end-to-end colorimetry propagation onto `rustcv::Mat`, enforces `FrameDecodeLimits`, and auto-injects Annex K Huffman tables (`DHT`) for non-compliant UVC MJPEG cameras.
- **Cross-Platform Driver Hardening**: Linux `EINTR`/`O_CLOEXEC`/`poll + eventfd` cancellation & strict bounds checks; macOS `pthread_cond_timedwait`, `AVCaptureDeviceDiscoverySession` sorted by `uniqueID`, & `32BGRA` verification; Windows negative-pitch (`pitch < 0`) row copy fix, race-free `MFStartup`/`MFShutdown` + per-thread COM lifecycle, `FrameSlot` disconnect wakeup, & monotonic clock normalization.

## 0.3.1 (2026-12-26)

Patch release for `rustcv` (`0.3.1`) and `rustcv-camera` (`0.3.1`) with zero breaking API changes.

### Fixed
- **Unified cross-platform lexicographic camera format negotiation ([#11](https://github.com/RustCV/RustCV/issues/11), [#12](https://github.com/RustCV/RustCV/pull/12))**:
  - Fixed Linux (V4L2) and Windows (MSMF) preferring low-FPS uncompressed `YUYV` (`10 fps` at 720p / `5 fps` at 1080p) over `MJPEG @ 30 fps` when requesting explicit frame rates without `turbojpeg`.
  - Introduced a shared platform-independent negotiation engine (`rustcv-camera/src/negotiate.rs`) enforcing strict lexicographic ordering (`explicit pixel_format → resolution → achievable/max FPS → format tie-breaker`) with `±0.5 fps` NTSC fractional tolerance and 13 unit tests.
  - Added full V4L2 interval enumeration (`DISCRETE`/`CONTINUOUS`/`STEPWISE` + `Unknown` fallback), Linux `PixelFormat::Other(_)` auto-selection filtering, exact rational `VIDIOC_S_PARM` + `VIDIOC_G_PARM` read-back, Windows `GetCurrentMediaType` read-back, and macOS `AvfModeKey` lexicographic alignment + strict explicit `pixel_format` validation.

## 0.3.0 (2026-12-25)

Both `rustcv` (`0.3.0`) and `rustcv-camera` (`0.3.0`) are released together with **MSRV `1.88`** and a packaged `rustcv` crate size of **~152 KiB (`< 200 KiB`)**.

### Breaking Changes
- **Structured `rustcv::Result<T>` / `RustCvError` replaces `anyhow::Result`**: All fallible public APIs in `rustcv` (`Mat`, `VideoCapture`, `FrameSource`, `imgproc`, `imgcodecs`, `highgui`) now return `rustcv::Result<T>` backed by `RustCvError` (`thiserror`), enabling callers to match on typed failure categories without string inspection. `RustCvError`, `ElementType`, `ColorSpace`, `ImreadMode`, and `ImageFormat` are marked `#[non_exhaustive]` for forward-compatible additions.
- **Expanded `Mat` public fields (`elem_type`, `color_space`, `color_range`)**: `Mat` now carries explicit element-type and colorimetry metadata. Callers that previously constructed `v0.2` struct literals (`Mat { data, rows, cols, step, channels }`) should switch to `Mat::from_raw_parts` or `Mat::try_new`.
- **OpenCV-compatible blocking `highgui::wait_key(0)`**: `highgui::wait_key(0)` now blocks indefinitely until a key is pressed or the last window closes (matching OpenCV's `cv::waitKey(0)`). Use `wait_key(1)` for live polling loops.
- **Removed 8.2 MB bundled `font.ttf` and `embedded-font` feature**: Lightweight 95-character printable ASCII 5×7 bitmap `put_text` is now the zero-payload default. TrueType rendering moved behind the opt-in `ttf-font` feature with user-supplied fonts (`Font::from_file` / `Font::from_bytes` + `put_text_with_font`).
- **Fine-grained Cargo feature gates**: `default = ["camera", "highgui", "imgcodecs"]`, with optional `ttf-font` and `turbojpeg`. Use `default-features = false, features = ["camera"]` for headless edge builds or `default-features = false` for compact `wasm32` builds pulling zero `image`/`minifb`/`ab_glyph`/`rustcv-camera`.
- **Example rename in `rustcv-camera`**: The low-level hardware preview example in `rustcv-camera` is renamed from `camera_demo` to `raw_camera_demo`.

### Added
- **Multi-type `Mat` & Zero-Copy `MatView` ROI**: Added `ElementType::{U8, U16, F32}`, `1`/`3`/`4`-channel support, `ColorSpace` (`Srgb`/`Bt601`/`Bt709`), `ColorRange` (`Full`/`Limited`), overflow/OOM-safe `try_new` / `try_new_with_type` / `from_raw_parts` / `ensure_size`, reusable `ScratchBuf`, and zero-copy `mat.roi(rect)` (`MatView`) / `mat.roi_mut(rect)` (`MatViewMut`).
- **15+ Pure-Rust `imgproc` Operators (Zero-Alloc `*_into` Contract)**: Every operator pairs an allocating helper with a zero-allocation `*_into` variant (verified at 0 steady-state heap allocations by a `CountingAllocator` CI test):
  - *Color & Transform*: `cvt_color` (7 codes: `BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra`), `flip`, `rotate`
  - *Geometry & Warping*: `resize` (`Nearest`/`Bilinear`), `letterbox` (`LetterboxInfo` inverse coordinate mapping), `get_rotation_matrix_2d`, `warp_affine`, `warp_perspective`, `remap` (`F32` LUT)
  - *Filtering & Edges*: `gaussian_blur` (3×3 & 5×5), `box_blur`, `sharpen`, `sobel`, `canny`, `threshold` (`Binary`/`Mean`/`Otsu`), `clahe`, `apply_color_map` (`Jet`/`Inferno`)
  - *Drawing*: `rectangle`, `line`, `circle`, `polylines`, `put_text` (filled & stroked, 1ch & 3ch)
- **Hardened `imgcodecs` (`image 0.25`)**: Added `imdecode`/`imencode`, `imread_with_mode`/`imread_with_limits`/`imdecode_with_limits`, `ImreadMode` (`Color`/`Grayscale`/`Unchanged`), strided 1/3/4ch encode, automatic EXIF orientation (`1..=8`), and four-stage `ImageDecodeLimits` decompression-bomb defense.
- **Hardened `highgui` (`minifb 0.28`) & `VideoCapture` re-export**: Added OpenCV-compatible blocking `wait_key(0)`, window close detection (`wait_key` returns `KEY_ESCAPE` when the last window closes), `is_window_open`, framebuffer reuse across resizes, single event pump per frame, and expanded edge-triggered key mapping. `VideoCapture` is now also re-exported directly at `rustcv::VideoCapture`.
- **Unified Website WASM Demo (~42.5 KiB)**: `website/wasm/src/lib.rs` now delegates every operator directly to `rustcv::imgproc::*_into` + `ScratchBuf` (zero hand-rolled CV loops, **43,549 bytes (~42.5 KiB; ~19.0 KiB gzip)** with `lol_alloc` + `panic = "abort"` + `wasm-opt -Oz`, zero steady-state WASM memory growth).
- **Examples, Benchmarks & Supply-Chain Security**: Added 7 new hardware-free examples (8 hardware-free / 9 total in `rustcv` including `camera_demo`), Criterion benchmarks (`rustcv/benches/imgproc.rs`), `SECURITY.md`, `deny.toml` supply-chain audit, and an MSRV `1.88` CI gate.

### `v0.2 → v0.3` Migration Guide

1. **Replace `anyhow::Result` with `rustcv::Result` & handle `#[non_exhaustive]` enums**:
   ```rust
   // Before (v0.2)
   use anyhow::Result;

   // After (v0.3) — or use `rustcv::prelude::*`, which re-exports `Result` & `RustCvError`
   use rustcv::Result;
   ```
   Update custom `FrameSource` implementations (`next_frame`, `set_resolution`) to return `rustcv::Result<...>`. Because `RustCvError`, `ElementType`, `ColorSpace`, `ImreadMode`, and `ImageFormat` are `#[non_exhaustive]`, include a `_ => ...` wildcard arm when matching them externally.

2. **Replace `v0.2` `Mat` struct literals with safe constructors**:
   - `Mat` gained public `elem_type`, `color_space`, and `color_range` fields. Replace `Mat { data, rows, cols, step, channels }` struct literals with `Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8)` or `Mat::try_new(rows, cols, channels)`.

3. **Note blocking `highgui::wait_key(0)` & root `rustcv::VideoCapture` re-export**:
   - `highgui::wait_key(0)` now blocks until a key is pressed or the last window closes (like OpenCV `waitKey(0)`); use `wait_key(1)` for live preview loops.
   - `VideoCapture` is now also available at `rustcv::VideoCapture` (alongside `rustcv::prelude::*` and `rustcv::videoio::VideoCapture`).

4. **Switch from `embedded-font` to default 5×7 bitmap or opt-in `ttf-font`**:
   - If the built-in 95-char printable ASCII 5×7 HUD renderer fits your needs, remove `embedded-font` from `Cargo.toml` and keep calling `imgproc::put_text(...)` with zero font payload.
   - If you need anti-aliased TrueType glyphs, enable `features = ["ttf-font"]`, load your own font via `imgproc::Font::from_file` or `Font::from_bytes`, and call `imgproc::put_text_with_font(...)` (note `font_scale` is scaled by 20 px, e.g. `1.4` for ~28 px tall glyphs).

5. **Review Cargo features for headless edge or WASM targets**:
   ```toml
   # Standard desktop (camera + highgui + imgcodecs)
   rustcv = "0.3"

   # Headless edge / robotics (capture + Mat + imgproc only)
   rustcv = { version = "0.3", default-features = false, features = ["camera"] }

   # Compact WebAssembly (Mat + ScratchBuf + imgproc only)
   rustcv = { version = "0.3", default-features = false }
   ```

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
