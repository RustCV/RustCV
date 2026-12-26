# RustCV Implementation Plan (`v0.3.0` & `v0.4.0`)

This document details the near-term engineering execution for **`v0.3.0`** (completed) and **`v0.4.0`** (completed) from [ROADMAP.md](./ROADMAP.md) and [PRODUCTION_STANDARDS.md](./PRODUCTION_STANDARDS.md).

---

## Release `v0.3.0` — Core `Mat`, Zero-Alloc `imgproc`, Typed Errors & Feature Decoupling (Completed)

> Focused 100% on pure-Rust core data structures, zero-allocation `*_into` operators, typed errors, lightweight packaging, and feature-gate decoupling—fast, low-risk, and fully testable without camera hardware.

### Sprint 3.1: Feature Gates, Light Packaging, Typed Errors, Multi-Type `Mat` & Hardening
- [x] **Workspace, MSRV, Dependencies, Security & CI Gates**
  - Add `rust-version = "1.88"` to root `Cargo.toml` (matches `slice::as_chunks` stabilized in 1.88 and `is_multiple_of` in 1.87).
  - Add root `SECURITY.md` (vulnerability reporting & disclosure SLA) and GitHub Issue Templates (`.github/ISSUE_TEMPLATE/hardware_report.yml`, `bug_report.yml`).
  - Refactor `rustcv/Cargo.toml` with fine-grained, `wasm32`-safe features:
    - `default = ["camera", "highgui", "imgcodecs"]` (replaces `v0.2`'s `default = ["embedded-font"]`).
    - Make `image` optional under `imgcodecs` (upgraded `image` `0.24` → `0.25` for native `Limits` & EXIF orientation support), so `--no-default-features` (including `wasm32`) pulls **zero** `image` / `minifb` / `ab_glyph` / `rustcv-camera` dependencies.
    - Remove redundant `once_cell` (uses `thread_local!` + `std::sync::OnceLock` with zero `unsafe`) and align `minifb 0.28` across `rustcv` and `rustcv-camera` dev-dependencies.
    - Delete the 8.2 MB `rustcv/src/assets/font.ttf` and remove the `embedded-font` feature; make the lightweight 95-char 5×7 ASCII bitmap renderer the default and expose optional `ttf-font` (`dep:ab_glyph`, user supplies `Font::from_file` / `Font::from_bytes`) so the published `rustcv` crate shrinks to `< 200 KiB`.
    - Gate `TickMeter` cleanly off `wasm32-unknown-unknown`.
  - Update `.github/workflows/ci.yml` with `wasm32-unknown-unknown` (`--no-default-features`), headless edge (`--no-default-features --features camera`), MSRV `1.88.0`, Rustdoc `-D warnings` + doc-tests, hardware-free example smoke runs, crate/WASM size gates, and `cargo-deny` (`deny.toml`) supply-chain auditing (pulled forward from `v0.4.0`).
- [x] **Structured Error Type (`rustcv/src/error.rs`)**
  - Introduce `RustCvError` (`thiserror`) covering `Camera`, `InvalidDimensions`, `InvalidRoi`, `UnsupportedFormat`, `UnsupportedChannels`, `MemoryLimitExceeded`, `ImageCodec`, `Window`, and `Io`.
  - Expose `pub type Result<T> = std::result::Result<T, RustCvError>;` across public `rustcv` APIs (replacing `anyhow::Result` in public signatures).
- [x] **Multi-Type `Mat`, Colorimetry, Overflow Safety & Zero-Copy ROI (`rustcv/src/core/mat.rs`)**
  - Support `ElementType` (`U8`, `U16`, `F32`) and `channels = 1 | 3 | 4`, plus `ColorSpace` (`Srgb`, `Bt601`, `Bt709`) and `ColorRange` (`Full`, `Limited`) metadata. *(Note: `rustcv_camera::Mat` remains the lightweight BGR24 capture-decode target in `v0.3.0`; colorimetry propagation is wired in `v0.4.0`.)*
  - Guard all allocation & index arithmetic with `checked_mul`, `isize::MAX` bounds, and `Vec::try_reserve_exact`.
  - Add `row_bytes_mut`, `at_bgr`, `at_bgr_mut`, `at_u16`, `at_f32`, `clone_packed`, and reusable `ScratchBuf` for zero-allocation operator pipelines.
  - Introduce `MatView<'a>` / `MatViewMut<'a>` with `Mat::roi(rect)` and `Mat::roi_mut(rect)` (zero-copy, bounds-checked, zero-panic).
- [x] **Hardening `highgui` & `imgcodecs`**
  - `rustcv/src/highgui/mod.rs`: Handle window close button (`!window.is_open()`), `is_window_open`/`destroy_window`, expanded key mapping, 1/3/4ch strided display, and documented main-thread safety on macOS AppKit.
  - `rustcv/src/imgcodecs/mod.rs`: Add in-memory `imdecode` / `imencode`, `ImreadMode`, 1/3/4ch strided encoding, automatic **EXIF Orientation** (`1`–`8`), and `ImageDecodeLimits` decompression-bomb defense.
- [x] **Color, Transform & Drawing (`rustcv/src/imgproc/`)**
  - `color.rs`: `cvt_color` + `cvt_color_into` (`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra`).
  - `transform.rs`: `flip` / `flip_into` (`Horizontal`, `Vertical`, `Both`) and `rotate` / `rotate_into` (`Rotate90Cw`, `Rotate180`, `Rotate90Ccw`).
  - `drawing.rs`: `rectangle`, `line`, `circle`, `polylines`, and filled shapes (`thickness < 0`), plus 95-char 5×7 `put_text` and optional `put_text_with_font`, supporting 1-channel and 3-channel `Mat`.

### Sprint 3.2: Zero-Alloc Resize, Warp/Remap, Filtering, Golden Tests, Examples & Website WASM Unification
- [x] **Resizing & Geometric Warping (`rustcv/src/imgproc/resize.rs`, `warp.rs`)**
  - `Interpolation`: `Nearest`, `Bilinear`.
  - `resize` / `resize_into`, `letterbox` / `letterbox_into -> Result<LetterboxInfo>` (with `map_point_to_src` and `map_rect_to_src`).
  - `get_rotation_matrix_2d`, `BorderMode::{Constant, Replicate}`, `warp_affine` / `warp_affine_into`, `warp_perspective` / `warp_perspective_into`, and general `F32` LUT `remap` / `remap_into` (foundation for `v0.9` `undistort` and rectification).
- [x] **Filtering, Contrast & Edge Operators (`rustcv/src/imgproc/filter.rs`)**
  - `BlurKernel::{Size3, Size5}`, `gaussian_blur` / `gaussian_blur_into` (separable 3×3 / 5×5 using `&mut ScratchBuf`).
  - `box_blur`, `sharpen`, `sobel`, `canny` (full 4-stage pipeline in `ScratchBuf`), `threshold` (`Binary`, `Mean`, `Otsu`), `clahe` (local contrast enhancement), and `apply_color_map` (`Jet`, `Inferno`) — each with `*_into` zero-allocation counterparts in 100% safe Rust.
- [x] **Golden Reference Tests, 0-Alloc Verification, Benchmarks & Per-Feature Examples**
  - Golden Reference integration tests (`rustcv/tests/golden_imgproc.rs`) validating pixel error bounds (`max_abs_diff <= 1`) on synthetic patterns, odd dimensions, `0x0`/`1x1` edge cases, and `0xA5`-guarded padded strides.
  - Counting-allocator steady-state test (`rustcv/tests/zero_alloc.rs`) proving **0 heap allocations** across every Sprint 3.1 + 3.2 `*_into` operator and drawing primitive (default and `--no-default-features`).
  - Criterion benchmarks (`rustcv/benches/imgproc.rs`) and published scalar baseline report ([BENCHMARKS.md](./BENCHMARKS.md)).
  - 7 new hardware-free per-feature examples (`mat_roi_demo`, `imgcodecs_demo`, `color_transform_demo`, `drawing_demo`, `resize_letterbox_demo`, `warp_remap_demo`, `filter_edges_demo`) smoke-tested in CI, plus renamed `rustcv-camera`'s `raw_camera_demo` to eliminate the Cargo output filename collision warning.
- [x] **Website WASM Unification & `v0.3.0` Release Prep**
  - Refactored `website/wasm/src/lib.rs` to delete all hand-rolled operators and call `rustcv::imgproc::*_into` + `ScratchBuf` directly (`default-features = false`); rebuilt `website/public/wasm/rustcv_wasm_demo_bg.wasm` at **43,549 bytes (~42.5 KiB; ~19.0 KiB gzip)** (`< 60 KiB` CI gate) via `npm --prefix website run build:wasm`.
  - Documented full `v0.3.0` release notes and `v0.2 → v0.3` migration guide in `CHANGELOG.md`, `README.md`, `README_zh.md`, and `rustcv.org` (`website/` EN + ZH + `llms.txt` / `llms-full.txt`).
  - Bumped workspace version cleanly to `0.3.0` (`rustcv 0.3.0` + `rustcv-camera 0.3.0`).

---

## Release `v0.4.0` — Pluggable Camera HAL, Diagnostics, Production Hardening & Hardware Controls (Completed)

> Focused 100% on `rustcv-camera` (and `rustcv::videoio` HAL alignment): zero-cost HAL contract, per-frame metadata & dual timestamps, cross-platform hardware hardening (timeouts, cancellation, disconnect safety, MJPEG DHT repair, pre-flight permissions), `rustcv-doctor` CLI, real V4L2 CI, and `cargo-semver-checks`.

### Sprint 4.1: Public `CameraBackend` HAL, Frame Metadata, Safety Hardening & Device Topology
- [x] **Public HAL Layer (`rustcv-camera/src/hal/`)**
  - `mod.rs`: Defined `CameraBackend` trait, `RawFrame<'a>` (with `ColorSpace`/`ColorRange`, `ClockDomain`, dual `sensor_timestamp_us` + `host_arrival_timestamp_us`, and optional `FrameMetadata`), `StreamStats`, `CancelHandle`, and `impl CameraBackend for Box<dyn CameraBackend>`.
  - `device.rs`: Defined `DeviceInfo { index, name, id, bus_info, supported_modes }`, `CameraMode`, and `PermissionStatus { Granted, Denied, NotDetermined, Restricted }`.
  - `frame_slot.rs`: Shared push-to-pull `FrameSlot` supporting `Always-Latest` policy, timeouts, disconnect signaling, and external `CancelHandle` wakeups.
  - Reserved high-bit-depth `PixelFormat` variants (`Y16`, `P010`).
- [x] **Generic `Camera<B>`, Timeouts, Permissions, Rollback, Strict Decoders & Facade Convergence (`camera.rs`, `decode.rs`, `rustcv/src/videoio/`)**
  - Implemented `pub struct Camera<B: CameraBackend = PlatformBackend>` with `open`, `open_by_id`, `from_backend`, `list_devices`, `permission_status`, `request_permission`, `cancel_handle`, `controls`, and `stats() -> StreamStats`.
  - Added `CameraConfig::timeout(Duration)`, `CameraConfig::decode_limits(FrameDecodeLimits)`, and `CameraError::{Timeout, Disconnected, PermissionDenied, Cancelled, ControlNotSupported}`.
  - Added atomic rollback in `Camera::set_resolution` on open/start failure.
  - Made `decode.rs` colorimetry-aware (`BT.601`/`BT.709`, `Limited`/`Full`), propagated colorimetry onto `rustcv_camera::Mat` → `rustcv::Mat`, enforced `FrameDecodeLimits`, added automatic Annex K MJPEG DHT repair, and validated all truncated buffers strictly.
  - Implemented `CameraBackend` for `rustcv-simulation::SimulatedCamera`, added `rustcv::videoio::VideoCapture::from_backend(...)`, and deprecated legacy `FrameSource` cleanly via compatibility adapter.
- [x] **Platform Backend Production Hardening (`rustcv-camera/src/backend/`)**
  - Cleaned up outdated Windows stub comment in `backend/mod.rs`.
  - **Linux (`linux/`)**: `EINTR` `ioctl` retries, `O_RDWR | O_CLOEXEC`, `EACCES` → `PermissionDenied`, `poll()` timeout + `eventfd` cancellation, strict `index`/`bytesused` validation, `STEPWISE`/`CONTINUOUS` sizes, `/dev/video*` capture enumeration with `bus_info`, and `// SAFETY:` invariants on all `unsafe` blocks.
  - **macOS (`macos/`)**: `pthread_cond_timedwait` timeouts & `avf_camera_cancel` wakeups, `AVF_ERR_PERMISSION` → `PermissionDenied`, `avf_permission_status()`/`avf_request_permission()`, `kCVPixelFormatType_32BGRA` format verification, deterministic `AVCaptureDeviceDiscoverySession`, and `avf_list_devices` FFI.
  - **Windows (`windows/`)**: `E_ACCESSDENIED` → `PermissionDenied`, monotonic timestamp normalization, negative-pitch (`pitch < 0`) row copy fix, race-free `MFStartup`/`MFShutdown` + per-thread COM lifecycle, `FrameSlot` timeout/cancel/disconnect propagation, and `list_devices` returning friendly names, symbolic links, and `IMFMediaType` modes.
- [x] **Examples & Diagnostics (`rustcv/examples/list_cameras.rs`, `rustcv-doctor`)**:
  - Added `rustcv/examples/list_cameras.rs`.
  - Added standalone workspace CLI crate `rustcv-doctor` and initial Hardware Compatibility List ([HCL.md](./HCL.md)).

### Sprint 4.2: Hardware Controls, Real V4L2 CI & SemVer/ARM64 Gates
- [x] **Hardware Controls (`rustcv-camera/src/hal/controls.rs`)**
  - Defined `CameraControls` trait (`set_auto_exposure`, `auto_exposure`, `set_exposure_us`, `exposure_us`, `set_gain`, `gain`, `set_auto_focus`, `set_focus`, `set_auto_white_balance`, `set_white_balance_kelvin`) returning `CameraError::ControlNotSupported` cleanly when unsupported.
  - Implemented native controls on Linux V4L2 (`VIDIOC_G_CTRL`/`S_CTRL`/`QUERYCTRL`), Windows MSMF (`IAMCameraControl`/`IAMVideoProcAmp`), and macOS AVFoundation (`AVCaptureDevice`).
- [x] **Observability & Production CI Hardening**
  - Wired optional `tracing` feature in `rustcv-camera` and enabled `#![warn(missing_docs)]` on `rustcv-camera` and `rustcv-doctor`.
  - Added Linux `vivid` virtual kernel driver V4L2 integration test (`rustcv-camera/tests/vivid_v4l2.rs`) to CI.
  - Added `cargo-semver-checks` and `aarch64-unknown-linux-gnu` cross-compile checks to `.github/workflows/ci.yml`.
- [x] **Docs & `v0.4.0` Release Prep**
  - Synced `CHANGELOG.md`, `docs/ROADMAP.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/PRODUCTION_STANDARDS.md`, and `docs/HCL.md`.
  - Bumped workspace version to `0.4.0` (`rustcv`, `rustcv-camera`, `rustcv-doctor`).

---

## Standard Verification Commands (Every Sprint)

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc -p rustcv --no-deps --features camera,highgui,imgcodecs,ttf-font
cargo test --workspace
cargo test --doc --workspace
cargo test -p rustcv --no-default-features
cargo check -p rustcv --no-default-features --features camera
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
cargo check --manifest-path website/wasm/Cargo.toml --target wasm32-unknown-unknown
```
