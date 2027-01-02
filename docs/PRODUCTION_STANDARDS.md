# RustCV Production & Commercial-Grade Standards

This document defines the world-class engineering bar for **RustCV** across general computer vision, embodied AI robotics, and heterogeneous/domestic compute platforms. Every requirement (38 standards across 8 domains) is categorized into **Pre-1.0 (Core Contract & Foundation)**—which locks public APIs and safety invariants before `v1.0.0`—and **Post-1.0 (`v1.x` Additive Ecosystem)**—which grows via backward-compatible plugins and extensions.

> **Status Legend (`v0.5.0` Baseline):** `Done` = fully shipped and verified in CI; `In Progress` = core foundation shipped, remaining stages tracked by milestone; `Planned` = scheduled in upcoming Pre-1.0 or Post-1.0 milestone.

---

## 1. Core Data Model, Memory Engine & Real-Time Determinism

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 1 | **Multi-Type `Mat` & Tensor Layouts** | First-class support for `u8`, `u16` (`Z16`), `i16`, `f16`, and `f32` elements across 1/3/4 channels (`u8`/`u16`/`f32` in `v0.3`, `i16`/`f16` + explicit `HWC`/`CHW` layout metadata in `v0.5`). | **Pre-1.0** (`v0.3`–`v0.5`) | `Done` (`v0.5`, `u8`/`u16`/`i16`/`f16`/`f32` + `TensorLayout::{Hwc, Chw}` shipped) |
| 2 | **Buffer Pools, Alignment & Pinned Memory** | Reusable `MatPool` / `FramePool`, 64-byte (SIMD) and 4 KB (DMA) aligned allocators, plus pinned host memory abstraction for high-throughput GPU upload. | **Pre-1.0** (`v0.5`–`v0.7`) | `In Progress` (`MatPool`, `AlignedBuf`/`AlignedMat`/`AlignedMatPool`, 64-byte `SIMD_ALIGN` & 4 KB `PAGE_ALIGN` shipped in `v0.5`; pinned GPU host memory in `v0.7`) |
| 3 | **DLPack Zero-Copy Exchange** | Implement `DLManagedTensor` export/import (CPU in `v0.5`, GPU in `v0.7`) so CPU and GPU frames hand off zero-copy to PyTorch, TensorRT, ONNX Runtime, JAX, Candle, and Burn. | **Pre-1.0** (`v0.5`–`v0.7`) | `In Progress` (CPU `DLPack v1.0` `DLManagedTensor`/`DLManagedTensorVersioned` shipped in `v0.5`; GPU in `v0.7`) |
| 4 | **Colorimetry Metadata** | Carry explicit `ColorSpace` (`BT.601`, `BT.709`, `BT.2020`, `sRGB`, `Linear`) and `ColorRange` (`Limited` vs `Full`) across `Frame`, `rustcv_camera::Mat`, and `rustcv::Mat` to prevent washed-out or color-shifted outputs. | **Pre-1.0** (`v0.3`–`v0.4`) | `Done` (`v0.4`, full capture-to-`Mat` colorimetry propagation) |
| 5 | **Zero-Allocation Hot-Path Contract (`*_into` + `ScratchBuf`)** | Provide `*_into(src, dst, &mut scratch)` variants for every core `imgproc` operator (`cvt_color`, `resize`, `warp_*`, `remap`, `letterbox`, `gaussian_blur`, `sobel`, `canny`, `undistort`), verified via a counting-allocator 0-allocation CI test. | **Pre-1.0** (`v0.3`–`v0.5`) | `Done` (`v0.3` 15+ ops + `tests/zero_alloc.rs` CI gate) |
| 6 | **Cross-Architecture Determinism & Rounding Policy** | Document error bounds (`x86 AVX2` vs `ARM64 NEON` vs `wgpu` vs `wasm32`) in `v0.5`, and offer an optional bit-exact deterministic mode for reproducible robotics/AI replay in `v1.x`. | **Pre-1.0 / Post-1.0** (`v0.5`, `v1.x`) | `In Progress` (cross-architecture rounding bounds `<= 1 LSB` / `0 LSB` documented & verified in CI across `x86 AVX2`, `ARM64 NEON`, `wasm32`, `riscv64` in `v0.5`; bit-exact replay mode in `v1.x`) |
| 7 | **`no_std` + `alloc` Core Layer** | Support `#![no_std]` for pure `Mat` / `MatView` / core `imgproc` math so RustCV runs on MCUs, DSPs, and safety-critical RTOSes (Zephyr, NuttX, QNX). | **Post-1.0** (`v1.x`) | `Planned` |

---

## 2. Capture, Pluggable HAL & Hardware Protocols

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 8 | **Pluggable Camera HAL (`CameraBackend`) & Clock Semantics** | Zero-cost static-dispatch `Camera<B = PlatformBackend>` + `Box<dyn CameraBackend>` dynamic erasure + shared `FrameSlot` + unified `ClockDomain` monotonic timestamp normalization. Built-in OS backends (`linux`, `macos`, `windows`, `android`, `uvc`) vs. external crates for proprietary vendor SDKs and custom RTOS BSPs. | **Pre-1.0** (`v0.4`–`v0.6`) | `In Progress` (`CameraBackend` HAL & 3 desktop backends shipped in `v0.4`) |
| 9 | **Per-Frame Physical Metadata & Dual Timestamps** | Carry both `sensor_timestamp_us` and `host_arrival_timestamp_us` (measuring USB/driver latency) plus optional `FrameMetadata` (`exposure_time_us`, `gain`, `rolling_shutter_readout_us`) for VIO/SLAM and motion-blur diagnosis. | **Pre-1.0** (`v0.4`) | `Done` (`v0.4`) |
| 10 | **High-Bit-Depth (`10/12/16-bit`), HDR & Thermal Formats** | Reserve `PixelFormat` variants (`Y16`, `P010`) in `v0.4`–`v0.8`; add HDR tone mapping (Reinhard/ACES/Exposure Fusion), radiometric thermal scaling, and depth post-processing (hole-filling, spatiotemporal bilateral filtering) in `v1.x`. | **Pre-1.0 / Post-1.0** (`v0.4`, `v1.x`) | `In Progress` (`Y16`/`P010` reserved in `v0.4`) |
| 11 | **Linux `libcamera` / PipeWire Support** | Support modern Linux camera stacks (Raspberry Pi 5, Intel IPU6 laptops, modern ARM64 SoCs) where raw `/dev/video0` V4L2 access is no longer sufficient (`v0.6` experimental HAL backend; `v1.x` full PipeWire/ISP support). | **Pre-1.0 / Post-1.0** (`v0.6`, `v1.x`) | `Planned` |
| 12 | **Bayer RAW & ISP Pipeline** | Support 8/10/12/16-bit Bayer RAW (`RGGB`/`BGGR`/`GRBG`/`GBRG`) with Demosaic (Bilinear / Malvar-He-Cutler), Black Level Correction, Auto White Balance, and Gamma/Tone Mapping. | **Post-1.0** (`v1.x`) | `Planned` |
| 13 | **Hardware Trigger, Strobe & PTP (IEEE 1588)** | Sub-millisecond external GPIO trigger modes, strobe sync, and IEEE 1588 PTP nanosecond clock sync for high-speed stereo and industrial inspection. | **Post-1.0** (`v1.x`) | `Planned` |
| 14 | **Hardware Video Codecs & Encoded Passthrough** | Pure-Rust `video-io` (`VideoCapture::from_file`/`VideoWriter`) + zero-decode `EncodedPacket` passthrough (`v0.6`), plus platform hardware encode/decode (`NVENC/NVDEC`, `VideoToolbox`, `VAAPI`, `V4L2 M2M`, `MFT`) via `AccelBackend` plugins (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.6`, `v1.x`) | `Planned` |
| 15 | **Network Streams & Industrial Standards** | Low-latency WebRTC/RTSP/SRT streaming for robot teleoperation and external HAL support for GenICam / GigE Vision / USB3 Vision. | **Post-1.0** (`v1.x`) | `Planned` |

---

## 3. Heterogeneous & Domestic Compute Acceleration (`AccelBackend`)

To serve global edge platforms (NVIDIA Jetson, Apple Silicon, x86) and domestic compute ecosystems (**Huawei Ascend NPU**, **Moore Threads GPU**, **Rockchip RK3588**, **Horizon Robotics**) without vendor lock-in or proprietary SDK contamination:

### Architecture Contract (Pre-1.0)
- **Unified `MemoryType` Descriptor**: `CpuHost`, `CpuPinned`, `DmaBuf(RawFd)`, `WgpuTexture`, `MetalTexture`, `CudaDevice`, `AscendDevice`, `MusaDevice`.
- **Pluggable `AccelBackend` HAL Trait**: Standardized interface for hardware-accelerated `cvt_color`, `resize`, `letterbox`, `gaussian_blur`, `jpeg_decode`, and `video_encode`, paired with **DLPack** zero-copy tensor handoff.
- **Zero-Cost Baseline Coverage**:
  - **ARM64 NEON + `aarch64-unknown-linux-gnu` CI** (`v0.4`–`v0.5`): Immediate CPU acceleration across RK3588, Ascend ARM64 hosts, Horizon RDK, Jetson, and Apple Silicon.
  - **`wgpu` (Vulkan) in `extensions/rustcv-gpu`** (`v0.7`): Naturally runs across **Moore Threads GPUs (Vulkan)**, NVIDIA, AMD, Intel, Apple Metal, and ARM Mali.

### Vendor Accelerator Plugins (Independent Optional Crates, Dynamic Loading / MIT-Clean Core)
| Plugin Crate | Target Silicon | Hardware Capabilities | Timing | Status |
| :--- | :--- | :--- | :--- | :---: |
| `rustcv-accel-rga` | **Rockchip RK3588 / RK3576** | `DMA-BUF` → RGA 2D hardware `cvt_color`/`resize`/`rotate` + MPP hardware codecs → RKNN NPU zero-copy | **Post-1.0** (`v1.x`, or optional `v0.9+`) | `Planned` |
| `rustcv-accel-ascend` | **Huawei Ascend (310B / 310P / 910B)** | CANN **DVPP** (VPC / JPEGD / VDEC / VENC) hardware preprocessing & decode → AscendCL (ACL) zero-copy | **Post-1.0** (`v1.x`, or optional `v0.9+`) | `Planned` |
| `rustcv-accel-musa` | **Moore Threads (MTT S80 / S4000)** | MUSA device memory zero-copy, custom kernels & MTVideo hardware codecs (complementing baseline Vulkan) | **Post-1.0** (`v1.x`) | `Planned` |
| `rustcv-accel-cuda` | **NVIDIA Jetson / Desktop** | CUDA / VPI / NVENC zero-copy pipeline (first-class peer to domestic plugins) | **Post-1.0** (`v1.x`) | `Planned` |
| Community Plugins | **Horizon BPU/VPS, Cambricon, etc.** | Pluggable external crates implementing `AccelBackend` | **Post-1.0** (`v1.x`) | `Planned` |

---

## 4. Core CV Algorithms, Imaging Fidelity & 3D Robotics Math

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 16 | **Core Geometry & Remapping** | `warp_affine`, `warp_perspective`, and general lookup-table `remap` (`v0.3`), RANSAC `find_homography` and `undistort`/`init_undistort_rectify_map` (`v0.6`), plus full camera calibration & 6DoF `solve_pnp` (`v0.9`). | **Pre-1.0** (`v0.3`–`v0.9`) | `In Progress` (`warp_*` & `remap` shipped in `v0.3`; RANSAC `find_homography` & `undistort` scheduled in `v0.6`) |
| 17 | **Pyramids, Histograms, CLAHE, Morphology & Connected Components** | `CLAHE` (`v0.3`), `pyr_down`/`pyr_up` & `calc_hist`/`equalize_hist` (`v0.5`), plus morphology (`erode`/`dilate`/`morphology_ex`), `connected_components_with_stats`, `find_contours` + geometry metrics, `distance_transform`, `match_template`, and full OpenCV `5.1.0` SIMD/L1-cache/parallel overtake (`v0.6`). | **Pre-1.0** (`v0.3`–`v0.6`) | `In Progress` (`CLAHE` shipped in `v0.3`; `pyr_down`/`pyr_up` & `calc_hist`/`equalize_hist` shipped in `v0.5`; morphology, connected components, contours, distance transform, template matching & SIMD/cache/parallel overtake in `v0.6`) |
| 18 | **EXIF Orientation, Gamma-Correct Resampling & Scientific Codecs** | Auto-apply EXIF Orientation tags (`1`–`8`) in `imgcodecs` (`v0.3`); add optional Linear-space (`sRGB ↔ Linear`) resampling and `WebP`/`AVIF`/`TIFF`/`EXR` (synthetic sim depth/flow) support in `v1.x`. | **Pre-1.0 / Post-1.0** (`v0.3`, `v1.x`) | `In Progress` (EXIF `1`–`8` shipped in `v0.3`) |
| 19 | **Fisheye Calibration, ChArUco & Camera-IMU Extrinsics** | Wide-angle Fisheye models (Kannala-Brandt / Double-Sphere) and occlusion-resistant ChArUco calibration (`v0.9`), plus Camera-IMU time-offset & extrinsics interfaces (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.9`, `v1.x`) | `Planned` |
| 20 | **Features, Optical Flow & Multi-Object Tracking** | FAST/Harris/Shi-Tomasi, ORB descriptors/matching, Lucas-Kanade pyramidal optical flow, and Kalman + ByteTrack/SORT trackers. | **Post-1.0** (`v1.x`) | `Planned` |
| 21 | **Stereo Vision & Hand-Eye Calibration** | `stereo_calibrate`, `stereo_rectify`, SGM/BM disparity, and `calibrate_hand_eye` (`AX = XB`) for robotic arms. | **Post-1.0** (`v1.x`) | `Planned` |
| 22 | **Unified 2D/3D Coordinate Conventions** | Documented optical (RDF) vs. robot body (FLU) frames, SE(3) conventions, pixel-center semantics, and optional `glam`/`nalgebra` interop. | **Pre-1.0** (`v0.8`–`v0.9`) | `In Progress` (2D pixel-center locked in `v0.3`) |
| 23 | **Declarative Pipeline Graph & Operator Fusion** | Lazy `Pipeline::new().cvt_color().resize().normalize().compile()` engine that fuses stages into cache-resident CPU tiles or single GPU/NPU submissions to cut DRAM bandwidth 3–4×. | **Post-1.0** (`v1.x`) | `Planned` |

---

## 5. Execution Model, Concurrency, Resilience & IPC

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 24 | **Controllable Multi-Threaded Parallelism** | Optional row-striped `rayon` parallelism for `imgproc`/decoders with configurable thread pool / core pinning so vision never starves robot control loops. | **Pre-1.0** (`v0.5`) | `Done` (`v0.5`, `ParallelConfig`, bounded `ParallelPool` & `DecodeParallelConfig` shipped) |
| 25 | **1-to-N Zero-Copy Fan-Out & Backpressure** | Reference-counted pooled frame sharing for simultaneous consumers (AI inference + recording + streaming + preview), supporting both `Always-Latest` and `Drop-None`. | **Pre-1.0** (`v0.8`) | `Planned` |
| 26 | **Health State Machine, Backoff & Black-Box Flight Recorder** | Structured device health states (`Healthy → Degraded → Reconnecting → Faulted`) with exponential backoff + circuit breaker (`v0.8`), plus ring-buffer anomaly dumps to MCAP/MP4 (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.8`, `v1.x`) | `Planned` |
| 27 | **Cross-Process Zero-Copy IPC** | Shared-memory frame transport (`memfd`/`shm_open` + `SCM_RIGHTS` or `iceoryx2` bridge) for fault-isolated multi-process robotics stacks. | **Post-1.0** (`v1.x`) | `Planned` |
| 28 | **Hot-Plug Events & Graceful Cancellation** | External `CancelHandle` to unblock `dequeue()` cleanly on shutdown (`v0.4`), plus OS device hot-plug notifications (`udev` / AVF notifications / `WM_DEVICECHANGE`) (`v0.8`). | **Pre-1.0** (`v0.4`–`v0.8`) | `In Progress` (`CancelHandle` shipped in `v0.4`) |

---

## 6. Visualization, Permissions UX & Sandbox Compatibility

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 29 | **Remove 8.2 MB Embedded Font (Zero Bundled Binary Assets)** | Deleted 8.2 MB `src/assets/font.ttf` and `embedded-font`, made the 95-char 5×7 bitmap renderer the zero-payload default, and exposed optional `ttf-font` (`Font::from_file` / `Font::from_bytes`); CI enforces zero bundled binary assets in `.crate` and `<60 KiB` WASM bundle gates. | **Pre-1.0** (`v0.3`) | `Done` (`v0.3`, zero bundled binary assets & ~45.1 KiB `+simd128` WASM) |
| 30 | **Pre-Flight Permissions UX & OS Sandboxes** | Non-blocking `Camera::permission_status()` / `request_permission()` API (`v0.4`) + macOS `NSCameraUsageDescription` docs; Linux XDG Desktop Portal (Flatpak/Snap) and macOS Continuity Camera / CMIO Virtual Camera compatibility (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.4`, `v1.x`) | `In Progress` (`permission_status`/`request_permission` shipped in `v0.4`) |
| 31 | **Headless Remote Visualization** | Native Rerun SDK / Foxglove Bridge exporters (`v0.9`) and a lightweight MJPEG/WebRTC remote preview server (`v1.x`) for headless robots and servers. | **Pre-1.0 / Post-1.0** (`v0.9`, `v1.x`) | `Planned` |

---

## 7. Quality Assurance, Real-Driver CI, Diagnostics & Security

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 32 | **Zero-Panic Guarantee, Dirty-Hardware Defense & Input Limits** | Truncated frames, corrupt MJPEG/PNG bombs, negative sizes, or USB disconnects always return `Result::Err`. Enforces `ImageDecodeLimits` (`v0.3`) and `FrameDecodeLimits` + automatic Annex K MJPEG DHT repair + `CameraError::PermissionDenied` (`v0.4`). | **Pre-1.0** (`v0.3`–`v0.4`) | `Done` (`v0.4`) |
| 33 | **Real Kernel Driver CI (`vivid` / `v4l2loopback`)** | Execute real Linux V4L2 `ioctl`/`mmap` paths in CI using kernel virtual video drivers (`vivid` / `v4l2loopback`) alongside `rustcv-simulation`. | **Pre-1.0** (`v0.4`) | `Done` (`v0.4`, `vivid_v4l2.rs` CI job) |
| 34 | **Fuzzing, Miri & Continuous Soak Testing** | `cargo-fuzz` for pixel decoders, `video-io` parsers, `Y16`, 16-bit PNG, and UVC descriptors (`v0.6`), Miri strict-provenance audits for `Mat`/`MatView`/SIMD fallbacks (`v0.5`–`v0.6`), and 72h+ continuous soak & 10,000-cycle hot-reload tests under ASAN/LSAN/TSAN (`v0.10`) to verify zero memory/fd/COM/ObjC leaks. | **Pre-1.0** (`v0.5`–`v0.10`) | `In Progress` (Miri strict-provenance/alignment checks & 4 `cargo-fuzz` targets shipped in `security-verify.yml`; `video-io`/`Y16`/UVC fuzz expansion in `v0.6`; 72h ASAN/LSAN/TSAN soak tests in `v0.10`) |
| 35 | **Supply-Chain, SBOM & Air-Gapped Compliance** | `SECURITY.md`, `deny.toml` (`cargo-deny` MIT/Apache-2.0 license gate + RustSec audit), explicit MSRV (`1.88`) verified in CI, `#![warn(missing_docs)]` + Rustdoc `-D warnings` gate (`v0.3`), plus mandatory `// SAFETY:` invariants (`v0.4`), CycloneDX/SPDX SBOM, Sigstore release signing, and offline air-gapped build verification (`v0.10`). | **Pre-1.0** (`v0.3`–`v0.10`) | `In Progress` (`SECURITY.md`, `deny.toml`, MSRV `1.88`, Rustdoc CI shipped in `v0.3`) |

---

## 8. Cross-Language Interop, Diagnostics & Product Governance

| # | Standard | Scope | Timing | Status |
| :-: | :--- | :--- | :--- | :---: |
| 36 | **Stable C ABI, Python Bindings & Ecosystem Bridges** | `extensions/rustcv-py` (PyO3 zero-copy NumPy/DLPack preview in `v0.10`, full in `v1.x`), `extensions/rustcv-ffi` (C ABI via `cbindgen` in `v1.x`), plus optional adapters for `image`, `egui`/`bevy`, `arrow` (Lance/Parquet), and OpenTelemetry/Prometheus (`v1.x`). | **v0.10 / Post-1.0** | `Planned` |
| 37 | **WASM SIMD128 & WebWorker Support** | Enable `wasm32` `simd128` for 2–4× faster browser CV (`v0.5`) and document WebWorker/`OffscreenCanvas` integration (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.5`, `v1.x`) | `In Progress` (`wasm32` `simd128` kernels & CI gate shipped in `v0.5`; WebWorker/`OffscreenCanvas` docs in `v1.x`) |
| 38 | **Diagnostics CLI (`rustcv-doctor`), HCL, SemVer Gate & Cookbooks** | Built-in `rustcv-doctor` hardware diagnostic tool (with `--backend` selection in `v0.6`) & living Hardware Compatibility List (HCL) (`v0.4`), `cargo-semver-checks` CI gate (`v0.4`), OpenCV → RustCV migration guide & reproducible benchmarks (`v0.3` scalar baseline in [BENCHMARKS.md](./BENCHMARKS.md); OpenCV `5.1.0` comparison in `v0.5` and SIMD/L1-cache/parallel overtake in `v0.6`), Docker/`udev`/signing guides & ADRs (`v0.10`), and full production Cookbooks (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.3`–`v1.x`) | `In Progress` (`rustcv-doctor`, `docs/HCL.md`, & SemVer CI in `v0.4`; `OPENCV_MIGRATION.md` & OpenCV `5.1.0` benchmarks in `v0.5`; `--backend` & OpenCV `5.1.0` overtake in `v0.6`) |
