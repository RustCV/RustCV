---
title: Roadmap & Architecture Vision
description: RustCV's product roadmap from v0.6.0 to v1.0.0 LTS — dual pluggable HALs, Embodied AI robotics, and heterogeneous edge compute.
---

RustCV is evolving from a fast, zero-allocation pure-Rust computer vision framework (**v0.6.0**, with cross-architecture NEON/AVX2/WASM-SIMD128 + RISC-V 64 support, caller-participating `InlineWorkPool` parallelism, core `imgproc` expansion, pure-Rust `video-io`, userspace UVC / Android / `libcamera` backends, single-pass AI/VLA fused preprocessing, CPU DLPack v1.0, and pluggable `CameraBackend` HAL) into a production-grade vision infrastructure for both **general CV** and **embodied AI robotics / heterogeneous edge compute**.

> **Status clarity:** Features listed under **v0.2.1** through **v0.6.0** are implemented and verified today (alongside the official Python bindings in [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)). Milestones **v0.7.0 – v1.0.0** and **v1.x** are planned engineering deliverables tracked in [`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) and [`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md).

## Dual Pluggable HAL Architecture

To avoid lock-in to any single OS kernel (V4L2), GUI toolkit, or proprietary hardware SDK (CUDA, CANN, MUSA, RGA), RustCV standardizes two orthogonal zero-cost abstraction boundaries:

1. **Pluggable Camera HAL (`CameraBackend`, shipped in `v0.4.0`)**:
   - Zero-cost static dispatch (`Camera<B = PlatformBackend>`) plus dynamic erasure (`Box<dyn CameraBackend>`) for heterogeneous multi-camera pipelines.
   - Built-in OS backends (`linux`, `macos`, `windows`, plus planned `uvc`, `android`, and `libcamera`) alongside external crates for proprietary vendor SDKs (RealSense, Orbbec, ZED, GigE/GenICam) and custom RTOS BSPs.
2. **Pluggable Compute & Media Accelerator HAL (`AccelBackend`, planned `v0.7.0`)**:
   - Unified `MemoryType` (`CpuHost`, `CpuPinned`, `DmaBuf`, `WgpuTexture`, `MetalTexture`, `CudaDevice`, `AscendDevice`, `MusaDevice`) paired with **DLPack** zero-copy tensor handoff to PyTorch, ONNX Runtime, TensorRT, Candle, and Burn.
   - Zero-vendor-lock baseline via **ARM64 NEON + `DMA-BUF` + `wgpu` (Vulkan)**—covering NVIDIA, AMD, Intel, Apple Silicon, **Moore Threads (Vulkan)**, and ARM64 SoCs out of the box—plus optional independent MIT-clean accelerator plugins (`rustcv-accel-ascend`, `rustcv-accel-rga`, `rustcv-accel-musa`, `rustcv-accel-cuda`) in `v1.x`.

## Release Milestones (`v0.6.0` → `v1.0.0` LTS)

| Version | Status | Core Focus |
| :--- | :--- | :--- |
| **`v0.2.1`** | **Released** | Unified `rustcv-camera` zero-copy engine, Linux/macOS/Windows native capture, `CameraConfig::max_fps()`, macOS native `activeFormat` + discrete UVC FPS, initial `wasm32`, `rustcv-simulation` |
| **`v0.3.x`** | **Released** | Multi-type `Mat` (`u8`/`u16`/`f32`), zero-copy `MatView` ROI, structured `RustCvError`, fine-grained feature gates (~152 KiB crate, MSRV `1.88`), 15+ pure-Rust `imgproc` ops with zero-alloc `*_into` + `ScratchBuf`, hardened `imgcodecs` (EXIF + bomb limits) & `highgui`, unified ~42.5 KiB `rustcv::imgproc` WASM demo, unified format/FPS negotiation (`v0.3.1`) |
| **`v0.4.0`** | **Released** | Public `CameraBackend` HAL, dual timestamps & `FrameMetadata`, `list_devices()` with USB topology, `open_by_id()`, synchronous `CameraControls`, `CancelHandle` & timeouts, pre-flight permissions, MJPEG DHT repair, `rustcv-doctor` CLI + HCL, real Linux `vivid` CI, `aarch64` CI, `cargo-semver-checks` |
| **`v0.5.x`** | **Released** | ARM64 NEON + x86_64 AVX2 + WASM SIMD128 + RISC-V 64 QEMU CI, `AlignedBuf` & `MatPool`, `I16`/`F16` + `HWC`/`CHW`, pyramids & histograms, CPU **DLPack v1.0** & `ndarray`, fused YOLOv8/VLA `blob_from_image_into`, OpenCV `5.1` dual-track benchmarks, 4-platform hardware QA, zero-alloc MJPEG decode & safety hardening (`v0.5.1`), and official Python bindings ([`rustcv-python`](https://github.com/RustCV/rustcv-python)) |
| **`v0.6.0`** | **Current** | Caller-participating `InlineWorkPool` parallelism + deep SIMD overtake (`22/22` 10T vs. OpenCV `5.1.0`), core `imgproc` expansion (morphology, contours, connected components, distance transform, template matching, homography, undistort), 16-bit PNG, pure-Rust `video-io` + `Y16` direct decode, userspace `uvc` (`nusb`, verified on Orbbec Gemini 335), `android` (Camera2 NDK), experimental Linux `libcamera`, `tools/fuzz/` harness, and VI v2.0 SVG branding |
| **`v0.7.0`** | Planned | `extensions/rustcv-gpu`: `AccelBackend` HAL, `MemoryType`, GPU **DLPack**, native `DMABUF`/`IOSurface`/`DXGI` handles, `wgpu` compute shaders (incl. Moore Threads Vulkan), GPU `highgui` |
| **`v0.8.0`** | Planned | `extensions/rustcv-robotics`: `MultiCamSync`, 1-to-N zero-copy Fan-Out, OS hot-plug + health state machine, `Z16` depth & RGB-D → 3D point cloud, unified 3D coordinate frames |
| **`v0.9.0`** | Planned | Pinhole + Fisheye & ChArUco calibration, `undistort`, RANSAC `find_homography`, AprilTag/ArUco + 6DoF `solve_pnp`, morphology/contours, **Zenoh** / **Dora-rs** / **ROS 2** / **Rerun** / **Foxglove** bridges |
| **`v0.10.0`** | Planned | 72h+ continuous soak & 10,000-cycle hot-reload (ASAN/LSAN/TSAN), `cargo-fuzz` + Miri audits, CycloneDX/SPDX SBOM + air-gapped build verification, `extensions/rustcv-py` (PyO3) preview, API freeze |
| **`v1.0.0`** | Planned | **Production LTS** — SemVer stability, zero-alloc & reliability gates verified across desktop, edge, and real robotics deployments |
| **`v1.x`** | Additive Ecosystem | Optional vendor accelerator plugins (`Ascend` DVPP/ACL, `RK3588` RGA/MPP, `Moore Threads` MUSA, `NVIDIA` CUDA/NVENC), declarative fusion `Pipeline` graph, `no_std` core tier, Bayer RAW + ISP, stereo SGM & hand-eye calibration, stable C ABI (`rustcv-ffi`) |

## Deep-Dive Planning Documents

- Full Roadmap & Architecture Plan: [`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md)
- 38-Point Production & Commercial-Grade Standards: [`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)
- Near-Term Sprint Implementation Plan: [`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
