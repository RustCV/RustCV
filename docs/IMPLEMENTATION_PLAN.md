# RustCV Implementation Plan (`v0.3.0` – `v0.6.0`)

This document details the engineering execution for **`v0.3.0`** (completed), **`v0.4.0`** (completed), **`v0.5.0`** (completed), **`v0.5.1`** (completed), post-`v0.5.1` maintainability/safety hardening, and **`v0.6.0`** (in progress) from [ROADMAP.md](./ROADMAP.md) and [PRODUCTION_STANDARDS.md](./PRODUCTION_STANDARDS.md).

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

## Release `v0.5.0` — Cross-Arch SIMD, Parallelism, RISC-V Support & AI/DLPack Bridge (Completed)

> Focused 100% on maximizing pure-CPU throughput across **x86_64**, **ARM64 (`aarch64`)**, **RISC-V 64 (`riscv64gc`)**, and **WebAssembly (`wasm32`)**, controllable multi-core `rayon` parallelism, AI tensor layouts (`I16`/`F16`, `HWC`/`CHW`, 64-byte alignment, `MatPool`), single-pass fused preprocessing, zero-copy CPU **DLPack v1.0** & `ndarray` interop, reproducible benchmarks vs. OpenCV/`nokhwa`, and an OpenCV → RustCV migration cheat sheet.

### Target Architecture & Acceleration Matrix

| Architecture | Target Triples | Representative Hardware | `v0.5.0` Acceleration Strategy | CI Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **x86_64** | `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `x86_64-apple-darwin` | Desktops, servers, industrial PCs | Runtime `is_x86_feature_detected!("avx2")` dispatch (auto scalar fallback on older CPUs) | Native CI (`ubuntu-latest`, `windows-latest`) + `vivid` V4L2 |
| **ARM64** | `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu` | Apple Silicon (M1–M4), RK3588, Jetson, Ascend ARM host, Horizon RDK | Compile-time baseline **ARM64 NEON** + optional `rayon` multi-core | macOS CI + `aarch64` Linux cross-compile (V4L2 + `doctor`) |
| **RISC-V 64** | `riscv64gc-unknown-linux-gnu` | SpacemiT K1, T-Head TH1520, StarFive JH7110, Sophgo SG2042/SG2000 | Branchless chunked (`slice::as_chunks`) auto-vectorization-friendly scalar kernels + optional `rayon` multi-core + reserved `simd/rvv` slot (no unstable nightly intrinsics; preserves `MSRV 1.88`) | Linux `riscv64` cross-compile + **`qemu-riscv64` runtime test execution** |
| **WebAssembly** | `wasm32-unknown-unknown` | Browser live CV (`rustcv.org`), edge sandboxes | Compile-time `#[cfg(target_feature = "simd128")]` **WASM SIMD128** | `wasm32` build + `< 60 KiB` WASM size gate |

### Feature & Footprint Policy
- **Default features unchanged**: `default = ["camera", "highgui", "imgcodecs"]`; `--no-default-features` remains zero heavy dependencies, and CI enforces zero bundled binary assets in the published `rustcv` crate (without capping pure-Rust source code or thorough documentation).
- **Two new opt-in features** (both `MIT OR Apache-2.0`, compliant with `deny.toml`):
  - `parallel` (`dep:rayon`, forwarded to `rustcv-camera/parallel`): row-striped multi-core parallelism with configurable thread-pool limits.
  - `ndarray` (`dep:ndarray`): zero-copy `Mat` ↔ `ndarray::ArrayView3` / `ArrayView4` interop.
- **Zero-dependency built-ins**: `F16` (IEEE-754 `u16`), `I16`, `TensorLayout::{Hwc, Chw}`, `AlignedBuf`, `MatPool`, fused YOLO/VLA preprocessing, and standard **CPU DLPack v1.0 C ABI**.
- **Strict CI Whitelist Policy**: All CI workflows (including any new `riscv64-cross` job or dedicated workflow) MUST strictly use `paths` whitelist triggers—never `paths-ignore` blacklists—so `docs/**`, `tools/**`, `scripts/**`, and website-only edits never trigger heavy Rust CI runs.

### Stage 1: Core Data Model Extensions, 64B Alignment & `MatPool` (`rustcv::core`)
- [x] **Zero-Dependency `F16` & `I16` (`rustcv/src/core/f16.rs`, `mat.rs`)**
  - Implement `#[repr(transparent)] pub struct F16(pub u16)` with exact IEEE-754 binary16 ↔ `f32` conversion (NaN, Inf, subnormals, round-to-nearest-even).
  - Extend `#[non_exhaustive] ElementType` with `I16` and `F16` (2 bytes each) and add safe typed accessors (`at_i16`, `at_f16`, typed row slices).
- [x] **Tensor Layout Metadata (`rustcv/src/core/mat.rs`)**
  - Add `pub enum TensorLayout { #[default] Hwc, Chw }` and `Mat::try_new_chw` / `with_layout` constructors to lock AI tensor layout contracts prior to `v1.0`.
- [x] **64-Byte Aligned Buffers & `MatPool` (`rustcv/src/core/aligned.rs`, `pool.rs`)**
  - Add `AlignedBuf` (64-byte cache-line/SIMD default alignment, configurable up to 4 KB page alignment) and `Mat::try_new_aligned`.
  - Add bounded reusable `MatPool` for steady-state zero-allocation frame recycling.

### Stage 2: Image Pyramids & Histograms (`rustcv::imgproc`)
- [x] **Image Pyramids (`rustcv/src/imgproc/pyramid.rs`)**
  - `pyr_down` / `pyr_down_into` (5×5 separable `[1, 4, 6, 4, 1] / 16` Gaussian filter + 2× decimation with `&mut ScratchBuf`).
  - `pyr_up` / `pyr_up_into` (2× zero-insertion upsampling + 4× Gaussian smoothing with `&mut ScratchBuf`).
- [x] **Histograms & Equalization (`rustcv/src/imgproc/hist.rs`)**
  - `calc_hist` / `calc_hist_into` (256-bin `[u32; 256]` over `Mat` or `MatView` ROI, zero heap allocations).
  - `equalize_hist` / `equalize_hist_into` (global CDF LUT equalization complementing local `clahe_into`).
- [x] **Tests**: Add Golden Reference accuracy tests (`tests/golden_imgproc.rs`) and steady-state 0-allocation gates (`tests/zero_alloc.rs`).

### Stage 3: Cross-Arch SIMD Engine & RISC-V-Friendly Scalar Kernels
- [x] **Unified SIMD Dispatch & Observability (`rustcv/src/simd/`, `rustcv-camera/src/simd/`, `rustcv-doctor`)**
  - Expose `rustcv::core::simd_backend() -> &'static str` (`"avx2"` / `"neon"` / `"wasm-simd128"` / `"scalar"`, reserving `"rvv"`).
  - Report active `SIMD Backend:` in `rustcv-doctor` diagnostics.
  - Structure all scalar fallback loops as branchless fixed-width `slice::as_chunks` kernels to maximize LLVM auto-vectorization (including `-C target-feature=+v` on RVV 1.0 RISC-V boards) while keeping `MSRV 1.88`.
- [x] **Camera YUV Decode SIMD (`rustcv-camera/src/decode.rs`, `simd/`)**
  - Accelerate `YUYV → BGR24` and `NV12 → BGR24` with fixed-point **ARM64 NEON** and **x86_64 AVX2** across all colorimetry matrices (`BT.601`/`BT.709`/`BT.2020` × `Limited`/`Full`).
- [x] **`imgproc` Hot-Path SIMD (NEON + AVX2 + WASM SIMD128)**
  - Accelerate `cvt_color_into` (`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `BgraToBgr`, `BgrToBgra`), `resize_into` (`Bilinear`), `gaussian_blur_into` (`Size3`/`Size5`), `box_blur_into`, and `sobel_into`.
  - Rebuild `website/wasm` with `+simd128` while enforcing the `< 60 KiB` WASM size gate.
- [x] **Cross-Arch Rounding Bounds**: Add `simd_parity` tests enforcing `max_abs_diff <= 1 LSB` (`u8`) between SIMD and scalar paths, and document cross-architecture rounding bounds.

### Stage 4: Controllable Multi-Core Parallelism (`parallel` Feature)
- [x] **Controllable Thread Pool (`rustcv/src/core/parallel.rs`)**
  - Add opt-in `parallel = ["dep:rayon"]` (wired across `rustcv` and `rustcv-camera`).
  - Provide `ParallelConfig` / bounded worker pool so vision workloads never starve real-time robotics control loops, with adaptive pixel-count thresholds (e.g., `>= 640×480`) to avoid thread-dispatch overhead on small frames.
- [x] **Row-Striped Parallel Kernels**
  - Parallelize `YUYV/NV12` decoding, `cvt_color_into`, `resize_into`, `warp_affine_into`, `warp_perspective_into`, `gaussian_blur_into`, `sobel_into`, and fused blob preprocessing with pre-sliced `ScratchBuf` workspace.
  - Verify 0 steady-state heap allocations under `--features parallel` in `tests/zero_alloc.rs`.

### Stage 5: AI / VLA Zero-Copy Inference Bridge
- [x] **Single-Pass Fused Preprocessing (`rustcv/src/imgproc/blob.rs`)**
  - Add `BlobConfig` (presets: `yolov8(640, 640)`, `imagenet(224, 224)`, `vla_clip(224, 224)`) and `blob_from_image` / `blob_from_image_into`.
  - Fuse `Letterbox / Resize` (returning `Option<LetterboxInfo>`) + `BGR → RGB` + `(px * scale - mean) / std` + `HWC → CHW` (`F32` / `F16`) into a single cache-friendly pass with 0 steady-state allocations.
- [x] **Zero-Dependency CPU DLPack v1.0 (`rustcv/src/core/dlpack.rs`)**
  - Pure-Rust `#[repr(C)]` `DLManagedTensor` / `DLTensor` / `DLDevice` (`kDLCPU = 1`, reserving GPU device enums for `v0.7`).
  - Zero-copy export (`[H, W, C]`, `[C, H, W]`, `[1, C, H, W]`) with safe `deleter` lifecycle and safe CPU DLPack import views.
- [x] **Optional `ndarray` Interop (`rustcv/src/core/ndarray_interop.rs`)**
  - Under `features = ["ndarray"]`, add `as_array_view3::<T>()` / `as_array_view_mut3::<T>()` respecting row `step` and `TensorLayout`.

### Stage 6: RISC-V 64 (`riscv64gc`) CI Cross-Compile, QEMU Runtime Tests & Strict Whitelist Gates
- [x] **Supply-Chain Audit (`deny.toml`)**: Add `"riscv64gc-unknown-linux-gnu"` to `[graph] targets`.
- [x] **CI `riscv64-cross` Job (`.github/workflows/ci.yml` — Strict `paths` Whitelist)**
  - Keep `.github/workflows/ci.yml` strictly under the `paths` whitelist (never `paths-ignore`).
  - Install `gcc-riscv64-linux-gnu`, `libc6-dev-riscv64-cross`, `linux-libc-dev-riscv64-cross`, and `qemu-user`.
  - Cross-check `rustcv-camera` (V4L2 + `tracing`), `rustcv-doctor`, and `rustcv` (`camera,imgcodecs,ttf-font,parallel,ndarray`) for `riscv64gc-unknown-linux-gnu`.
  - Execute `cargo test -p rustcv --no-default-features --features parallel,ndarray --target riscv64gc-unknown-linux-gnu` under `qemu-riscv64` to verify `F16`, `AlignedBuf`, `DLPack`, `golden_imgproc`, and `zero_alloc` on real RISC-V 64 instructions.

### Stage 7: Examples, Benchmarks vs. OpenCV/`nokhwa`, Migration Guide & Release Readiness
- [x] **Main Repo Hardware-Free Examples (CI Smoke-Tested)**: Add `pyramid_hist_demo.rs`, `simd_parallel_demo.rs`, and `dlpack_blob_demo.rs`.
- [ ] **Companion `rustcv-examples` Flagship Demo**: Add real-time Camera → RustCV fused blob + DLPack → `ort` (ONNX Runtime) YOLOv8 detection → `LetterboxInfo` box projection demo (deferred until user-approved `v0.5.0` publish on crates.io so standalone `rustcv-examples` CI stays green while keeping heavy `ort` out of main `RustCV/Cargo.lock`).
- [x] **Benchmarks, Migration Cheat Sheet & Website Sync**:
  - Publish `v0.5.0` (`NEON` / `AVX2` / `Rayon`) vs. `v0.3.0` scalar vs. OpenCV / `nokhwa` reproducible benchmarks in [BENCHMARKS.md](./BENCHMARKS.md).
  - Add `docs/OPENCV_MIGRATION.md` + bilingual website guides (`rustcv.org`) and announce official **x86_64 + ARM64 + RISC-V 64 + WASM32** support.
- [x] **Pre-Release Automated & Swarm Quality Gates**: Per-stage strictly read-only `/swarm` review across Stages 1–7 (`0 Critical / 0 High / 0 Medium`), `cargo-deny` audit, zero-bundled-binary-assets `.crate` & `< 60 KiB` `+simd128` WASM (`46,182 B`) gates, and `0` steady-state heap allocations (`tests/zero_alloc.rs` sequential & parallel).
- [x] **3-Platform Physical Hardware QA & User-Approved Release**: Completed 4-platform real-machine QA (`linux-x86_64`, `macos-aarch64`, `macos-x86_64`, `windows-x86_64`; see [`docs/test-reports/v0.5.0/SUMMARY.md`](./test-reports/v0.5.0/SUMMARY.md)) and released `v0.5.0`.

## Release `v0.5.1` & Post-`v0.5.1` Hardening (Completed)
- [x] **`v0.5.1` Patch Release (2026-12-31)**: Zero-allocation direct `YCbCr -> BGR` MJPEG decoding, cross-platform soundness hardening (Windows MSMF, macOS AVFoundation, Linux V4L2), atomic `imwrite`, JPEG/PNG decompression-bomb caps, DLPack broadcast caps, CLAHE tile cap, and release workflow security hardening (see [`CHANGELOG.md`](../CHANGELOG.md)).
- [x] **Post-`v0.5.1` Fixes (`#155`–`#158`)**: V4L2 stream-error queue/cancellation recovery, scale-invariant affine inversion, standalone BGR converter stride checks, and preserving stopped state across resolution changes.
- [x] **Modularization & ADR-0001**: Split `rustcv-camera/src/decode/`, `rustcv/src/imgproc/filter/`, `rustcv/src/core/mat/`, `rustcv/src/imgcodecs/`, and macOS AVFoundation `bridge*.m` translation units (100% SemVer-compatible); locked dual `Mat` boundary in [`docs/adr/0001-camera-mat-vs-core-mat-boundary.md`](./adr/0001-camera-mat-vs-core-mat-boundary.md).
- [x] **Dynamic Safety Verification (Miri & `cargo-fuzz`)**: Added `not(miri)` scalar SIMD fallback routing, isolated 6-target `tools/fuzz/` libFuzzer harness, and `.github/workflows/security-verify.yml` (verified by `ci_workflow_contract.rs`).

---

## Release `v0.6.0` — OpenCV `5.1.0` Performance Overtake, Core `imgproc` Expansion, Pure-Rust `video-io` & Non-V4L2 Backends (In Progress)

> Re-anchors RustCV cleanly as a high-performance pure-Rust computer vision framework while preserving `CameraBackend` HAL / `DLPack` / `F16` / `CHW` interoperability. Dataset & robotics middleware bridges (MCAP, LeRobot, ROS 2, Zenoh, Dora-rs) are scoped cleanly as independent external crates implementing `CameraBackend`.

### Wave 0: Roadmap & Planning Realignment
- [x] Realign [ROADMAP.md](./ROADMAP.md), [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md), and [PRODUCTION_STANDARDS.md](./PRODUCTION_STANDARDS.md) to the pure-vision `v0.6.0` scope (SIMD/L1-cache/parallel OpenCV `5.1.0` overtake, core `imgproc` expansion, pure-Rust `video-io`, non-V4L2 backends, and external ecosystem boundary for dataset/middleware bridges).

### Wave 1: OpenCV `5.1.0` Performance Overtake (SIMD / L1-Cache / Parallel)
- [x] **Stage 1a — Parallel Runtime Lock-Free Fast Path & Uniform Stripe Tuning (`rustcv/src/core/parallel.rs`)**: Lock-free global `num_threads`/`min_pixels` mirror synchronized with `set_parallel_config` and `ParallelPool::install`, plus coarse uniform row-stripe chunking (`chunk_rows_uniform` / `for_each_uniform_row_stripe_mut`) eliminating over-splitting on `< 100 µs` memory-bound kernels with `0` steady-state allocations and `0 LSB` parity.
- [x] **Stage 1b — `cvt_color` LUT + SIMD (`BGR -> HSV`) & 2× Unrolled `BGR -> Gray` (`rustcv/src/simd/`, `rustcv/src/imgproc/color.rs`)**: Division-free `.rodata` reciprocal LUT `bgr_to_hsv_row` across scalar, ARM64 NEON, x86_64 AVX2, and WASM SIMD128 (0-LSB bit-exact over all RGB/delta/max combinations) and 32 px/iter unrolled `bgr_to_gray_row`.
- [x] **Stage 1c — Pyramids, Resize, Fused Blob & Warp/Remap SIMD + L1-Cache Tiling**: Full SIMD/cache/parallel acceleration for `pyr_down`/`pyr_up`, `resize_into`/`blob_from_image_into`, and `warp_affine`/`warp_perspective`.
- [x] **Stage 1d — Filtering, Histograms, CLAHE & Canny Optimization**: L1-cache-blocked / SIMD-accelerated `gaussian_blur`, 4-way unrolled bank-conflict-free `calc_hist`/`equalize_hist`, fused `clahe`, and optimized `canny` pipeline.

### Wave 2: Core `imgproc` Expansion & 16-bit PNG (`imgcodecs`)
- [x] **Morphology (`rustcv/src/imgproc/morphology.rs`)**: Structuring elements (`Rect`, `Cross`, `Ellipse`), `erode`/`erode_into`, `dilate`/`dilate_into`, and `morphology_ex`/`morphology_ex_into` (`Open`, `Close`, `Gradient`, `TopHat`, `BlackHat`) with `ScratchBuf` zero-alloc guarantee and SIMD separable fast paths.
- [x] **Binary Analysis & Shape Metrics (`rustcv/src/imgproc/`)**: `connected_components_with_stats`, `find_contours` + geometry metrics (`contour_area`, `arc_length`, `bounding_rect`, `convex_hull`, `approx_poly_dp`), and Euclidean/Manhattan `distance_transform`.
- [x] **Matching, Projective Geometry & Lens Undistortion (`rustcv/src/imgproc/`)**: `match_template` (`SqDiff`, `SqDiffNormed`, `CCorr`, `CCorrNormed`, `CCoeff`, `CCoeffNormed`), RANSAC `find_homography`, and `init_undistort_rectify_map` / `undistort` (building on `remap_into`).
- [x] **16-bit PNG (`rustcv/src/imgcodecs/`)**: Native `ElementType::U16` PNG read/write (`imread`/`imwrite`/`imdecode`/`imencode`) enforcing `ImageDecodeLimits` and decompression-bomb bounds.

### Wave 3: Pure-Rust `video-io` & `Y16` Direct Decode
- [x] **Pure-Rust `video-io` (`rustcv/src/videoio/`, feature-gated `video-io`)**: `VideoCapture::from_file` and `VideoWriter` (pure-Rust AVI/MP4/image-sequence containers, zero C/FFmpeg dependency), plus zero-decode `EncodedPacket` passthrough for recording/streaming.
- [x] **16-bit `Y16` Direct Decode (`rustcv-camera/src/decode/`)**: Direct `PixelFormat::Y16` decoding into `ElementType::U16` buffers with strict stride/bounds checks and `FrameDecodeLimits` enforcement, plus `H264`/`HEVC`/`H265` FourCC helpers.

### Wave 4: Non-V4L2 Capture Backends & Diagnostics
- [x] **Pure-Rust `uvc` Backend (`rustcv-camera/src/backend/uvc/`, `nusb`)**: Userspace USB Video Class 1.1/1.5 discovery, descriptor & Probe/Commit parsing, bounded payload reassembly (`UvcPayloadAssembler`), streaming, `CameraControls` via `nusb`, and `fuzz_uvc_descriptor_and_payload` ASAN target.
- [x] **Android Camera2 NDK Backend (`rustcv-camera/src/backend/android/`)**: `CameraBackend` implementation over Android Camera2 NDK (`ACameraManager` / `AImageReader`) + pure-Rust `pack_yuv420_888_to_nv12` gated cleanly behind `target_os = "android"`.
- [x] **Experimental Linux `libcamera` Backend & `rustcv-doctor --backend`**: Feature-gated Linux `libcamera` HAL backend (zero extra Rust crates, page-aligned DMABUF C++17 bridge, pure-Rust DRM FourCC/colorimetry/metadata validation) and `--backend native|uvc|libcamera` selection/capability reporting in `rustcv-doctor`.

### `v0.6.0` Verification, Fuzz, Miri & Benchmark Gates
- **Correctness & Zero-Alloc Gates**: `0 LSB` SIMD parity (`tests/simd_parity.rs`), `0 LSB` parallel parity (`tests/parallel_parity.rs`), Golden Reference accuracy (`tests/golden_imgproc.rs`), and `0` steady-state heap allocations across all `*_into` operators (`tests/zero_alloc.rs`, sequential and `--features parallel`).
- **Cross-Platform & Toolchain Gates**: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p rustcv --features parallel,ndarray --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `wasm32-unknown-unknown` (`< 60 KiB` `+simd128` website bundle), `riscv64gc` QEMU tests, `aarch64` Linux cross-compile, `cargo-deny`, and `cargo-semver-checks`.
- **Dynamic Safety Gates**: `MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test` on core/SIMD scalar fallback/new `imgproc` kernels and expanded `cargo-fuzz` targets covering `video-io` parsers, `Y16` decode, 16-bit PNG, and UVC descriptor parsing.
- **OpenCV `5.1.0` Benchmark Overtake Gate**: Reproducible dual-track Criterion & OpenCV `5.1.0` benchmark suite (`tools/qa` / [BENCHMARKS.md](./BENCHMARKS.md)) validating RustCV parity or overtake across `pyr_down`/`pyr_up`, `resize`/`blob`, `warp_affine`/`warp_perspective`, `cvt_color` HSV/Gray, `gaussian_blur`, `equalize_hist`, `clahe`, and `canny`.

---

## Standard Verification Commands (Every Sprint)

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc -p rustcv --no-deps --features camera,highgui,imgcodecs,ttf-font,parallel,ndarray,video-io,uvc
cargo test --workspace
cargo test --doc --workspace
cargo test -p rustcv --no-default-features
cargo test -p rustcv --features parallel,ndarray,video-io
cargo test -p rustcv-camera --features uvc
cargo test -p rustcv-doctor --features uvc
cargo check -p rustcv --no-default-features --features camera
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
cargo check --manifest-path website/wasm/Cargo.toml --target wasm32-unknown-unknown
```
