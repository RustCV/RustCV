# RustCV Implementation Plan (`v0.3.0` & `v0.4.0`)

This document details the near-term engineering execution for **`v0.3.0`** and **`v0.4.0`** from [ROADMAP.md](./ROADMAP.md) and [PRODUCTION_STANDARDS.md](./PRODUCTION_STANDARDS.md).

---

## Release `v0.3.0` — Core `Mat`, Zero-Alloc `imgproc`, Typed Errors & Feature Decoupling

> Focused 100% on pure-Rust core data structures, zero-allocation `*_into` operators, typed errors, lightweight packaging, and feature-gate decoupling—fast, low-risk, and fully testable without camera hardware.

### Sprint 3.1: Feature Gates, Light Packaging, Typed Errors, Multi-Type `Mat` & Hardening
- [ ] **Workspace, MSRV, Dependencies, Security & CI Gates**
  - Add `rust-version = "1.88"` to root `Cargo.toml` (matches `slice::as_chunks` stabilized in 1.88 and `is_multiple_of` in 1.87).
  - Add root `SECURITY.md` (vulnerability reporting & disclosure SLA) and GitHub Issue Templates (`.github/ISSUE_TEMPLATE/hardware_report.yml`, `bug_report.yml`).
  - Refactor `rustcv/Cargo.toml` with fine-grained, `wasm32`-safe features:
    - `default = ["camera", "highgui", "imgcodecs"]` (replace `v0.2.0`'s `default = ["embedded-font"]`).
    - Make `image` optional under `imgcodecs` (upgrade `image` `0.24` → `0.25` for native `Limits` support), so `--no-default-features` (including `wasm32`) pulls **zero** `image` / `minifb` / `rusttype` / `rustcv-camera` dependencies.
    - Remove redundant `once_cell` (use `std::sync::LazyLock` / `OnceLock`) and align `minifb` versions across `rustcv` and `rustcv-camera` dev-dependencies.
    - Delete the 8.2 MB `rustcv/src/assets/font.ttf` and remove the `embedded-font` feature (whose path bypassed `exclude = ["assets/*"]`); make the existing lightweight 5×7 bitmap renderer the default and expose optional `ttf-font` (`dep:rusttype`, user supplies `Font::from_file` / `Font::from_bytes`) so the published `rustcv` crate shrinks to `<200 KB`.
    - Gate/document `TickMeter` (`std::time::Instant::now()`) safely on `wasm32-unknown-unknown`.
  - Update `.github/workflows/ci.yml` to verify `wasm32-unknown-unknown` (`--no-default-features`) and headless edge (`--no-default-features --features camera`) builds on every PR.
- [ ] **Structured Error Type (`rustcv/src/error.rs`)**
  - Introduce `RustCvError` (`thiserror`) covering `CameraError`, `InvalidDimensions`, `InvalidRoi`, `UnsupportedFormat`, `UnsupportedChannels`, `MemoryLimitExceeded`, `ImageCodecError`, `WindowError`, and `Io`.
  - Expose `pub type Result<T> = std::result::Result<T, RustCvError>;` across public `rustcv` APIs (replacing `anyhow::Result` in public signatures).
- [ ] **Multi-Type `Mat`, Colorimetry, Overflow Safety & Zero-Copy ROI (`rustcv/src/core/mat.rs`)**
  - Support `ElementType` (`U8`, `U16`, `F32`) and `channels = 1 | 3 | 4`, plus `ColorSpace` (`Srgb`, `Bt601`, `Bt709`) and `ColorRange` (`Full`, `Limited`) metadata. *(Note: `rustcv_camera::Mat` remains the lightweight BGR24 capture-decode target in `v0.3.0`; colorimetry propagation is wired in `v0.4.0`.)*
  - Guard all allocation & index arithmetic with `checked_mul` and explicit bounds checks (reject negative dimensions cleanly; never panic on out-of-bounds `row_bytes`).
  - Add `row_bytes_mut`, `at_bgr`, `at_bgr_mut`, `clone_packed`, and reusable `ScratchBuf` for zero-allocation operator pipelines.
  - Introduce `MatView<'a>` / `MatViewMut<'a>` with `Mat::roi(rect)` and `Mat::roi_mut(rect)` (zero-copy, bounds-checked, zero-panic).
- [ ] **Hardening `highgui` & `imgcodecs`**
  - `rustcv/src/highgui/mod.rs`: Handle window close button (`!window.is_open()`), expand `wait_key` beyond 4 hardcoded keys, and guard/document main-thread safety on macOS AppKit.
  - `rustcv/src/imgcodecs/mod.rs`: Add in-memory `imdecode(&[u8])` / `imencode(format, &Mat)`, 1-channel grayscale support, auto-apply **EXIF Orientation** (`1`–`8`), and enforce `ImageDecodeLimits` (max width/height/memory cap against decompression bombs).
- [ ] **Color, Transform & Drawing (`rustcv/src/imgproc/`)**
  - `color.rs`: `cvt_color` + `cvt_color_into` (`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`).
  - `transform.rs`: `flip` / `flip_into` (`Horizontal`, `Vertical`, `Both`) and `rotate` / `rotate_into` (`Rotate90Cw`, `Rotate180`, `Rotate90Ccw`).
  - `drawing.rs`: Add `line`, `circle`, `polylines`, and filled shapes (`thickness < 0`), supporting 1-channel and 3-channel `Mat`.

### Sprint 3.2: Zero-Alloc Resize, Warp/Remap, Filtering, Golden Tests & Website WASM Unification
- [ ] **Resizing & Geometric Warping (`rustcv/src/imgproc/resize.rs`, `warp.rs`)**
  - `Interpolation`: `Nearest`, `Bilinear`.
  - `resize` / `resize_into`, `letterbox` / `letterbox_into -> Result<LetterboxInfo>`.
  - `warp_affine` / `warp_affine_into`, `warp_perspective` / `warp_perspective_into`, and general `remap` / `remap_into` (foundation for `v0.9` `undistort` and rectification).
- [ ] **Filtering, Contrast & Edge Operators (`rustcv/src/imgproc/filter.rs`)**
  - `gaussian_blur` / `gaussian_blur_into` (separable 3×3 / 5×5 using `&mut ScratchBuf`).
  - `box_blur`, `sharpen`, `sobel`, `canny`, `threshold` (`Binary`, `Mean`, `Otsu`), `clahe` (local contrast enhancement), and `apply_color_map` (`Jet`, `Inferno`) — each with `*_into` zero-allocation counterparts.
- [ ] **Golden Reference Tests, 0-Alloc Verification & Benchmarks**
  - Golden Reference integration tests (`rustcv/tests/`) validating pixel error bounds (`max_abs_diff <= 1`) on synthetic patterns, odd dimensions, `0x0`/`1x1` edge cases, and padded strides.
  - Counting-allocator steady-state test proving **0 heap allocations** across chained `*_into` calls after warmup.
  - Criterion benchmarks (`rustcv/benches/imgproc.rs`) for `cvt_color`, `resize`, `warp_affine`, `gaussian_blur`, and `sobel`.
- [ ] **Website WASM Unification & `v0.3.0` Release**
  - Refactor `website/wasm/src/lib.rs` to delete hand-rolled operators and call `rustcv::imgproc::*` directly (with `default-features = false`, now also excluding `image`); confirm WASM binary stays `< 60 KB`.
  - Document migration guide (`anyhow` → `RustCvError`, `embedded-font` removal → default bitmap renderer + optional `ttf-font`, new feature gates) in `CHANGELOG.md` and `rustcv.org`.
  - Publish `rustcv 0.3.0` (and `rustcv-camera 0.3.0` if version-locked).

---

## Release `v0.4.0` — Pluggable Camera HAL, Diagnostics, Production Hardening & Hardware Controls

> Focused 100% on `rustcv-camera` (and `rustcv::videoio` HAL alignment): zero-cost HAL contract, per-frame metadata & dual timestamps, cross-platform hardware hardening (timeouts, cancellation, disconnect safety, MJPEG DHT repair, pre-flight permissions), `rustcv-doctor` CLI, real V4L2 CI, and supply-chain gates.

### Sprint 4.1: Public `CameraBackend` HAL, Frame Metadata, Safety Hardening & Device Topology
- [ ] **Public HAL Layer (`rustcv-camera/src/hal/`)**
  - `mod.rs`: Define `CameraBackend` trait, `RawFrame<'a>` (with `ColorSpace`/`ColorRange`, `ClockDomain`, dual `sensor_timestamp_us` + `host_arrival_timestamp_us`, and optional `FrameMetadata { exposure_time_us, gain, rolling_shutter_readout_us }`), `StreamStats`, `CancelHandle`, and `impl CameraBackend for Box<dyn CameraBackend>`.
  - `device.rs`: Define `DeviceInfo { index, name, id, bus_info: Option<String>, supported_modes: Vec<CameraMode> }`, `CameraMode`, and `PermissionStatus { Granted, Denied, NotDetermined, Restricted }`.
  - `frame_slot.rs`: Shared push-to-pull buffer slot supporting `Always-Latest` policy and external cancellation wakeups.
  - Reserve high-bit-depth `PixelFormat` variants (`Y16`, `P010`) for upcoming thermal/HDR/depth pipelines.
- [ ] **Generic `Camera<B>`, Timeouts, Permissions, Rollback, Strict Decoders & Facade Convergence (`camera.rs`, `decode.rs`, `rustcv/src/videoio/`)**
  - `pub struct Camera<B: CameraBackend = PlatformBackend>` with `open`, `open_by_id`, `from_backend`, `list_devices`, `permission_status`, `request_permission`, `cancel_handle`, and `stats() -> StreamStats`.
  - Add `CameraConfig::timeout(Duration)`, `CameraConfig::decode_limits(FrameDecodeLimits)`, and distinct `CameraError::{Timeout, Disconnected, PermissionDenied, ControlNotSupported}`.
  - Roll back `Camera::set_resolution` to the previous working configuration on failure instead of leaving `Camera` broken.
  - Make all pixel decoders (`yuyv`, `nv12`, `bgra32`, `rgb24`, `bgr24`, `mjpeg`) respect `ColorSpace`/`ColorRange`, propagate colorimetry onto `rustcv_camera::Mat` → `rustcv::Mat`, enforce `FrameDecodeLimits`, auto-inject standard Annex K Huffman (DHT) tables for non-compliant UVC MJPEG streams, and return `Err(CameraError::DecodeError)` on truncated buffers instead of silently leaving stale pixels.
  - Implement `CameraBackend` for `rustcv-simulation::SimulatedCamera`, add `rustcv::videoio::VideoCapture::from_backend(...)`, and converge/deprecate `FrameSource` via a thin adapter.
- [ ] **Platform Backend Production Hardening (`rustcv-camera/src/backend/`)**
  - Clean up outdated Windows "stub" doc-comment in `backend/mod.rs`.
  - **Linux (`linux/`)**:
    - Retry `libc::ioctl` on `EINTR`; open with `O_RDWR | O_CLOEXEC`; map `EACCES` → `CameraError::PermissionDenied`.
    - Add `poll()` with timeout + `eventfd` cancellation before `VIDIOC_DQBUF`; validate `index < buffers.len()` and `bytesused <= buf.length`.
    - Support `V4L2_FRMSIZE_TYPE_STEPWISE` and `CONTINUOUS` (Jetson / Raspberry Pi / ISP cameras) in addition to `DISCRETE`.
    - Enumerate `/dev/video*` with `caps.bus_info`, formats, sizes, and frame intervals; document `// SAFETY:` invariants on every `unsafe` block.
  - **macOS (`macos/`)**: *(Native `activeFormat` + discrete UVC FPS negotiation + `max_fps()` + buffer overflow/`NULL` guards already landed post-`v0.2.0`.)*
    - Use `pthread_cond_timedwait` in `avf_camera_dequeue_blocking` to honor timeouts and external cancellation.
    - Map `AVF_ERR_PERMISSION` to `CameraError::PermissionDenied` (not `DeviceNotFound`) and expose `avf_permission_status()` / `avf_request_permission()`; document `NSCameraUsageDescription` requirement.
    - Verify `CVPixelBufferGetPixelFormatType == kCVPixelFormatType_32BGRA` in `captureOutput`.
    - Replace deprecated `devicesWithMediaType:` with `AVCaptureDeviceDiscoverySession` sorted deterministically by `uniqueID`; add `avf_list_devices` FFI.
  - **Windows (`windows/`)**:
    - Map `E_ACCESSDENIED` → `CameraError::PermissionDenied`; normalize `OnReadSample` stream-relative `lltimestamp` to a monotonic `ClockDomain` epoch.
    - Fix negative-pitch (`pitch < 0`) bottom-up row copy order in `copy_from_2d_buffer`.
    - Fix `initialize_mf` / `MF_REFCNT` race and per-thread COM lifecycle so `CoUninitialize` is never invoked on a different thread than `CoInitializeEx`.
    - Use `cond.wait_timeout` in `dequeue()` and wake `condvar` with an error state when `OnReadSample` receives `hrstatus.is_err()` (USB disconnect).
    - Implement `CameraBackend` + `list_devices` returning friendly names, symbolic links (`id`), and `IMFMediaType` modes.
- [ ] **Examples & Diagnostics (`rustcv/examples/list_cameras.rs`, `rustcv-doctor`)**:
  - `list_cameras.rs`: Print all detected cameras, `id`/`bus_info`, and supported modes.
  - `rustcv-doctor`: One-command hardware diagnostic tool printing OS backend, permission status, USB topology, native formats/FPS, and running a 3-second real capture jitter/drop test; publish initial Hardware Compatibility List (HCL) starting with verified hardware (Orbbec Gemini 335, Apple FaceTime, Linux `vivid`).

### Sprint 4.2: Hardware Controls, Real V4L2 CI & Supply-Chain Gates
- [ ] **Hardware Controls (`rustcv-camera/src/hal/controls.rs`)**
  - Define `CameraControls` trait (`set_exposure_us`, `set_auto_exposure`, `set_gain`, `set_focus`, `set_white_balance`), returning `CameraError::ControlNotSupported` cleanly when unsupported.
  - Port V4L2 and MSMF control implementations from Git tag `archive/legacy-async-backends` and add macOS AVFoundation equivalents.
- [ ] **Observability & Production CI Hardening**
  - Wire optional `tracing` instrumentation in `rustcv-camera`.
  - Add Linux `vivid` / `v4l2loopback` virtual-driver V4L2 integration tests to CI.
  - Add `deny.toml` (`cargo-deny`), `cargo-semver-checks`, and `aarch64-unknown-linux-gnu` cross-compile checks to `.github/workflows/ci.yml`.
- [ ] **Docs & `v0.4.0` Release**
  - Update `rustcv.org` (EN + ZH docs, `llms.txt`, `llms-full.txt`) with HAL extension guide, device discovery, hardware controls, `rustcv-doctor`/HCL, and production troubleshooting.
  - Publish `rustcv-camera 0.4.0` → `rustcv 0.4.0`, tag `v0.4.0`, and create GitHub Release.

---

## Standard Verification Commands (Every Sprint)

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo check -p rustcv --no-default-features
cargo check -p rustcv --no-default-features --features camera
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
