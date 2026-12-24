# RustCV Production & Commercial-Grade Standards

This document defines the world-class engineering bar for **RustCV** across general computer vision, embodied AI robotics, and heterogeneous/domestic compute platforms. Every requirement is categorized into **Pre-1.0 (Core Contract & Foundation)**—which locks public APIs and safety invariants before `v1.0.0`—and **Post-1.0 (`v1.x` Additive Ecosystem)**—which grows via backward-compatible plugins and extensions.

---

## 1. Core Data Model & Memory Engine

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 1 | **Multi-Type `Mat` & Tensor Layouts** | First-class support for `u8`, `u16` (`Z16`), `i16`, `f16`, and `f32` elements across 1/3/4 channels (`u8`/`u16`/`f32` in `v0.3`, `i16`/`f16` + explicit `HWC`/`CHW` layout metadata in `v0.5`). | **Pre-1.0** (`v0.3`–`v0.5`) |
| 2 | **Buffer Pools, Alignment & Pinned Memory** | Reusable `MatPool` / `FramePool`, 64-byte (SIMD) and 4 KB (DMA) aligned allocators, plus pinned host memory abstraction for high-throughput GPU upload. | **Pre-1.0** (`v0.5`–`v0.7`) |
| 3 | **DLPack Zero-Copy Exchange** | Implement `DLManagedTensor` export/import (CPU in `v0.5`, GPU in `v0.7`) so CPU and GPU frames hand off zero-copy to PyTorch, TensorRT, ONNX Runtime, JAX, Candle, and Burn. | **Pre-1.0** (`v0.5`–`v0.7`) |
| 4 | **Colorimetry Metadata** | Carry explicit `ColorSpace` (`BT.601`, `BT.709`, `BT.2020`, `sRGB`, `Linear`) and `ColorRange` (`Limited` vs `Full`) across `Frame`, `rustcv_camera::Mat`, and `rustcv::Mat` to prevent washed-out or color-shifted outputs. | **Pre-1.0** (`v0.3`–`v0.4`) |

---

## 2. Capture, Pluggable HAL & Hardware Protocols

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 5 | **Pluggable Camera HAL (`CameraBackend`) & Clock Semantics** | Zero-cost static-dispatch `Camera<B = PlatformBackend>` + `Box<dyn CameraBackend>` dynamic erasure + shared `FrameSlot` + unified `ClockDomain` monotonic timestamp normalization. Built-in OS backends (`linux`, `macos`, `windows`, `android`, `uvc`) vs. external crates for proprietary vendor SDKs and custom RTOS BSPs. | **Pre-1.0** (`v0.4`–`v0.6`) |
| 6 | **Linux `libcamera` / PipeWire Support** | Support modern Linux camera stacks (Raspberry Pi 5, Intel IPU6 laptops, modern ARM64 SoCs) where raw `/dev/video0` V4L2 access is no longer sufficient (`v0.6` experimental HAL backend; `v1.x` full PipeWire/ISP support). | **Pre-1.0 / Post-1.0** (`v0.6`, `v1.x`) |
| 7 | **Bayer RAW & ISP Pipeline** | Support 8/10/12/16-bit Bayer RAW (`RGGB`/`BGGR`/`GRBG`/`GBRG`) with Demosaic (Bilinear / Malvar-He-Cutler), Black Level Correction, Auto White Balance, and Gamma/Tone Mapping. | **Post-1.0** (`v1.x`) |
| 8 | **Hardware Trigger, Strobe & PTP (IEEE 1588)** | Sub-millisecond external GPIO trigger modes, strobe sync, and IEEE 1588 PTP nanosecond clock sync for high-speed stereo and industrial inspection. | **Post-1.0** (`v1.x`) |
| 9 | **Hardware Video Codecs & Encoded Passthrough** | Zero-decode encoded passthrough for H.264/H.265/MJPEG recording/streaming (`v0.6`), plus platform hardware encode/decode (`NVENC/NVDEC`, `VideoToolbox`, `VAAPI`, `V4L2 M2M`, `MFT`) via `AccelBackend` plugins (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.6`, `v1.x`) |
| 10 | **Network Streams & Industrial Standards** | Low-latency WebRTC/RTSP/SRT streaming for robot teleoperation and external HAL support for GenICam / GigE Vision / USB3 Vision. | **Post-1.0** (`v1.x`) |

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
| Plugin Crate | Target Silicon | Hardware Capabilities | Timing |
| :--- | :--- | :--- | :--- |
| `rustcv-accel-rga` | **Rockchip RK3588 / RK3576** | `DMA-BUF` → RGA 2D hardware `cvt_color`/`resize`/`rotate` + MPP hardware codecs → RKNN NPU zero-copy | **Post-1.0** (`v1.x`, or optional `v0.9+`) |
| `rustcv-accel-ascend` | **Huawei Ascend (310B / 310P / 910B)** | CANN **DVPP** (VPC / JPEGD / VDEC / VENC) hardware preprocessing & decode → AscendCL (ACL) zero-copy | **Post-1.0** (`v1.x`, or optional `v0.9+`) |
| `rustcv-accel-musa` | **Moore Threads (MTT S80 / S4000)** | MUSA device memory zero-copy, custom kernels & MTVideo hardware codecs (complementing baseline Vulkan) | **Post-1.0** (`v1.x`) |
| `rustcv-accel-cuda` | **NVIDIA Jetson / Desktop** | CUDA / VPI / NVENC zero-copy pipeline (first-class peer to domestic plugins) | **Post-1.0** (`v1.x`) |
| Community Plugins | **Horizon BPU/VPS, Cambricon, etc.** | Pluggable external crates implementing `AccelBackend` | **Post-1.0** (`v1.x`) |

---

## 4. Core CV Algorithms & 3D Robotics Math

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 11 | **Core Geometry & Remapping** | `warp_affine`, `warp_perspective`, and general lookup-table `remap` (`v0.3`) plus RANSAC `find_homography` (`v0.9`, alongside calibration and `solve_pnp`). | **Pre-1.0** (`v0.3`–`v0.9`) |
| 12 | **Pyramids, Histograms, CLAHE & Connected Components** | `CLAHE` (`v0.3`), `pyr_down`/`pyr_up` & `calc_hist`/`equalize_hist` (`v0.5`), plus `connected_components_with_stats` and `distance_transform` (`v0.9`). | **Pre-1.0** (`v0.3`–`v0.9`) |
| 13 | **Features, Optical Flow & Multi-Object Tracking** | FAST/Harris/Shi-Tomasi, ORB descriptors/matching, Lucas-Kanade pyramidal optical flow, and Kalman + ByteTrack/SORT trackers. | **Post-1.0** (`v1.x`) |
| 14 | **Stereo Vision & Hand-Eye Calibration** | `stereo_calibrate`, `stereo_rectify`, SGM/BM disparity, and `calibrate_hand_eye` (`AX = XB`) for robotic arms. | **Post-1.0** (`v1.x`) |
| 15 | **Unified 2D/3D Coordinate Conventions** | Documented optical (RDF) vs. robot body (FLU) frames, SE(3) conventions, pixel-center semantics, and optional `glam`/`nalgebra` interop. | **Pre-1.0** (`v0.8`–`v0.9`) |

---

## 5. Execution Model, Concurrency & IPC

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 16 | **Controllable Multi-Threaded Parallelism** | Optional row-striped `rayon` parallelism for `imgproc`/decoders with configurable thread pool / core pinning so vision never starves robot control loops. | **Pre-1.0** (`v0.5`) |
| 17 | **1-to-N Zero-Copy Fan-Out & Backpressure** | Reference-counted pooled frame sharing for simultaneous consumers (AI inference + recording + streaming + preview), supporting both `Always-Latest` and `Drop-None`. | **Pre-1.0** (`v0.8`) |
| 18 | **Cross-Process Zero-Copy IPC** | Shared-memory frame transport (`memfd`/`shm_open` + `SCM_RIGHTS` or `iceoryx2` bridge) for fault-isolated multi-process robotics stacks. | **Post-1.0** (`v1.x`) |
| 19 | **Hot-Plug Events & Graceful Cancellation** | External `CancelHandle` to unblock `dequeue()` cleanly on shutdown (`v0.4`), plus OS device hot-plug notifications (`udev` / AVF notifications / `WM_DEVICECHANGE`) (`v0.8`). | **Pre-1.0** (`v0.4`–`v0.8`) |

---

## 6. Visualization & Lightweight Assets

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 20 | **Remove 8.2 MB Embedded Font (`<200 KB` Crate)** | `v0.2.0` already includes a 5×7 bitmap fallback behind `--no-default-features`, but `default = ["embedded-font"]` still bundles the 8.2 MB `src/assets/font.ttf`. In `v0.3`, delete `src/assets/font.ttf` and `embedded-font`, make the lightweight bitmap renderer the default, and expose optional `ttf-font` (`Font::from_file` / `Font::from_bytes`) for arbitrary Unicode/CJK fonts. | **Pre-1.0** (`v0.3`) |
| 21 | **Headless Remote Visualization** | Native Rerun SDK / Foxglove Bridge exporters (`v0.9`) and a lightweight MJPEG/WebRTC remote preview server (`v1.x`) for headless robots and servers. | **Pre-1.0 / Post-1.0** (`v0.9`, `v1.x`) |

---

## 7. Quality Assurance, Real-Driver CI & Security

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 22 | **Zero-Panic Guarantee & Input Defense** | Truncated frames, corrupt MJPEG/PNG bombs, negative sizes, or USB disconnects always return `Result::Err`. Add configurable `ImageDecodeLimits` (`v0.3`) / `FrameDecodeLimits` (`v0.4`) and cross-platform `CameraError::PermissionDenied` (Linux `EACCES`, macOS `AVF_ERR_PERMISSION`, Windows `E_ACCESSDENIED`). | **Pre-1.0** (`v0.3`–`v0.4`) |
| 23 | **Real Kernel Driver CI (`vivid` / `v4l2loopback`)** | Execute real Linux V4L2 `ioctl`/`mmap` paths in CI using kernel virtual video drivers (`vivid` / `v4l2loopback`) alongside `rustcv-simulation`. | **Pre-1.0** (`v0.4`) |
| 24 | **Fuzzing, Miri & Continuous Soak Testing** | `cargo-fuzz` for pixel decoders, Miri for `Mat`/`MatView`, and 72h+ continuous soak & 10,000-cycle hot-reload tests under ASAN/LSAN/TSAN to verify zero memory/fd/COM/ObjC leaks. | **Pre-1.0** (`v0.10`) |
| 25 | **Supply-Chain & Security Governance** | `SECURITY.md`, `cargo-deny` (MIT/Apache-2.0 license gate + RustSec audit), explicit MSRV (`1.88`), and mandatory `// SAFETY:` invariants on all `unsafe` blocks. | **Pre-1.0** (`v0.3`–`v0.4`) |

---

## 8. Cross-Language Interop, Packaging & Product Governance

| # | Standard | Scope | Timing |
| :-: | :--- | :--- | :--- |
| 26 | **Stable C ABI & Python Bindings** | `extensions/rustcv-py` (PyO3 zero-copy NumPy/DLPack preview in `v0.10`, full bindings in `v1.x`) and `extensions/rustcv-ffi` (C ABI via `cbindgen` + CMake/pkg-config in `v1.x`). | **v0.10 / Post-1.0** |
| 27 | **WASM SIMD128 & WebWorker Support** | Enable `wasm32` `simd128` for 2–4× faster browser CV (`v0.5`) and document WebWorker/`OffscreenCanvas` integration (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.5`, `v1.x`) |
| 28 | **SemVer Gate, Continuous Benchmarks & Cookbooks** | Enforce `cargo-semver-checks` in CI (`v0.4`), publish reproducible RustCV vs OpenCV/nokhwa/GStreamer benchmarks (`v0.5`), add Docker/`udev`/macOS signing deployment guides & ADR records (`v0.10`), and expand full production Cookbooks (`v1.x`). | **Pre-1.0 / Post-1.0** (`v0.4`–`v1.x`) |
