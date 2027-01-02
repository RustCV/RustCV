# RustCV Roadmap & Architecture Plan

**Baseline:** `v0.5.0` (2026-12-28, lockstep workspace `rustcv 0.5.0` + `rustcv-camera 0.5.0` + `rustcv-doctor 0.5.0` + `rustcv-simulation 0.5.0`, MSRV `1.88`, plus official Python bindings [`rustcv-python`](https://github.com/RustCV/rustcv-python))

- **4-Crate Core Workspace:** `rustcv 0.5.0` (OpenCV-compatible facade, multi-type `Mat`/`MatView` ROI with `F16`/`I16` & `TensorLayout::{Hwc, Chw}`, 64-byte `AlignedBuf` & `MatPool`, cross-arch NEON/AVX2/WASM-SIMD128 + RISC-V 64 support, opt-in bounded `parallel` & `ndarray`, single-pass fused AI/VLA `blob_from_image_into`, zero-dep CPU DLPack v1.0, `wasm32`), `rustcv-camera 0.5.0` (synchronous zero-copy capture engine, SIMD YUYV/NV12 decoders & pluggable `CameraBackend` HAL), `rustcv-doctor 0.5.0` (hardware diagnostics & capture soak CLI), and `rustcv-simulation 0.5.0` (hardware-free CI `CameraBackend` generator).
- **Cross-Platform Capture:** Direct Linux V4L2 (`ioctl` + `mmap`), macOS AVFoundation (`bridge.m` native `activeFormat` + discrete UVC FPS negotiation + Accelerate `vImage`), and pure-synchronous Windows Media Foundation—with explicit `CameraConfig::max_fps()` support and verified parity against OpenCV 5.1.0 (e.g., Orbbec Gemini 335 at 60 FPS with 0% drops).
- **WebAssembly & Website:** `wasm32-unknown-unknown` support (~45.1 KiB `+simd128` WASM bundle) directly invoking `rustcv::imgproc::*_into` + `ScratchBuf` for all 7 live browser modes (Color + 6 `imgproc` operators) at [rustcv.org](https://rustcv.org).
- **Production Standards & Benchmarks:** See [PRODUCTION_STANDARDS.md](./PRODUCTION_STANDARDS.md) for the 38-point commercial-grade engineering checklist and [BENCHMARKS.md](./BENCHMARKS.md) for reproducible Criterion `v0.5` SIMD/parallel & `v0.3` scalar benchmarks.

---

## 1. Strategic Focus

RustCV is a **high-performance, pure-Rust computer vision framework** designed to deliver OpenCV-class throughput and zero-copy capture without C++ toolchain dependency hell—while preserving clean interoperability boundaries (`CameraBackend` HAL, `DLPack v1.0`, `F16`, `CHW`, `ndarray`) for downstream AI, edge, and robotics ecosystems:

1. **Core Pure-Rust Computer Vision & Capture**: Zero-copy cross-platform capture (`CameraBackend` HAL), zero-allocation `*_into` core `imgproc`, cross-architecture SIMD/L1-cache/parallel acceleration overtaking OpenCV `5.1.0`, pure-Rust `video-io`, and `wasm32` portability.
2. **Interoperable AI & Edge Ecosystem**: Zero-copy tensor handoff (`DLPack v1.0`, `F16`, `CHW`, `ndarray`) into inference runtimes (`ort`, `candle`, `burn`, PyTorch) and pluggable `AccelBackend` / `CameraBackend` HALs for heterogeneous edge silicon (NVIDIA Jetson, **Huawei Ascend**, **Moore Threads**, **Rockchip RK3588**, **Horizon**, Raspberry Pi). Robotics middleware & dataset bridges (**MCAP / LeRobot**, **ROS 2**, **Zenoh**, **Dora-rs**) live cleanly outside core as **external ecosystem plugins / independent crates** implementing `CameraBackend` (just like [`rustcv-python`](https://github.com/RustCV/rustcv-python)).

```mermaid
flowchart LR
    A["Zero-Copy Capture & Video I/O\n(Pluggable CameraBackend HAL)"] --> B["Core Mat & Operators\n(imgproc + SIMD/Cache/Parallel + Accel HAL)"]
    B --> C["AI & Tensor Interop\n(DLPack / F16 / CHW / ndarray / PyO3)"]
    C --> D["External Ecosystem Plugins\n(GPU / MCAP / LeRobot / ROS 2 / Zenoh / Dora-rs)"]
```

---

## 2. Decoupled Architecture: Dual Pluggable HALs

To guarantee zero lock-in to any OS kernel (V4L2), GUI toolkit (`minifb`), or proprietary hardware SDK (CUDA, CANN, MUSA, RGA), RustCV standardizes **two orthogonal zero-cost HAL boundaries**:

### 2.1 Pluggable Camera HAL (`CameraBackend`)
- **Core HAL Contract (`rustcv-camera/src/hal/`)**: `CameraBackend` trait (`open`, `start`, `stop`, `dequeue(&mut self) -> Result<RawFrame<'_>>`), `CameraControls`, `StreamStats`, `CancelHandle`, `ClockDomain` (dual `sensor_timestamp_us` + `host_arrival_timestamp_us` & monotonic normalization), optional `FrameMetadata` (exposure/gain/readout), and reusable `FrameSlot`.
- **Static by Default, Dynamic When Needed**: `Camera<B: CameraBackend = PlatformBackend>` delivers zero-overhead monomorphization, while `impl CameraBackend for Box<dyn CameraBackend>` enables heterogeneous multi-camera containers.
- **Unified Facade Boundary**: `rustcv::videoio::VideoCapture::from_backend(...)` converges onto `CameraBackend` (bridging/deprecating the legacy `FrameSource` trait so there is only one frame-producer contract). `rustcv_camera::Mat` remains a lightweight BGR24 capture-decode buffer carrying colorimetry metadata, while `rustcv::Mat` is the full multi-type CV/tensor matrix.
- **Built-in vs. External Boundary**:
  - **Built-in (`rustcv-camera/src/backend/`, `cfg`/feature-isolated)**: `linux/` (V4L2), `macos/` (AVFoundation), `windows/` (MSMF), plus `v0.6.0` `uvc/` (pure-Rust `nusb`), `android/` (Camera2 NDK), and experimental `libcamera/`.
  - **External Crates (implementing `CameraBackend`, like [`rustcv-python`](https://github.com/RustCV/rustcv-python))**: Offline dataset replay & robotics middleware bridges (**MCAP**, **LeRobot**, **ROS 2**, **Zenoh**, **Dora-rs**), proprietary vendor SDKs (RealSense, Orbbec, ZED, GigE/GenICam), custom RTOS/microkernel BSPs, and custom IPC/network streams.

### 2.2 Pluggable Compute & Media Accelerator HAL (`AccelBackend`)
- **Unified `MemoryType` & DLPack Contract**: Abstracts `CpuHost`, `CpuPinned`, `DmaBuf(RawFd)`, `WgpuTexture`, `MetalTexture`, `CudaDevice`, `AscendDevice`, and `MusaDevice` without linking any vendor `.so` into core crates.
- **Zero-Vendor-Lock Baseline**: ARM64 NEON + `DMA-BUF` + `wgpu` (Vulkan) covers NVIDIA, AMD, Intel, Apple Silicon, **Moore Threads (Vulkan)**, and ARM64 domestic SoCs out of the box.
- **Optional Vendor Accelerator Plugins** (independent MIT-clean plugin crates or dynamic loading):
  - `rustcv-accel-ascend` (**Huawei Ascend** CANN DVPP hardware decode/preprocess + ACL)
  - `rustcv-accel-rga` (**Rockchip RK3588** `DMA-BUF` → RGA 2D + MPP codecs → RKNN)
  - `rustcv-accel-musa` (**Moore Threads** MUSA device memory + MTVideo)
  - `rustcv-accel-cuda` (**NVIDIA** CUDA / VPI / NVENC)

### 2.3 Target Workspace Layout

```text
RustCV/
├── Cargo.toml                     # Unified version, MSRV (1.88), workspace metadata
├── SECURITY.md / deny.toml        # Vulnerability disclosure & license/advisory policy
├── docs/                          # ROADMAP.md, IMPLEMENTATION_PLAN.md, PRODUCTION_STANDARDS.md, adr/
│
├── rustcv-camera/                 # Zero-copy capture engine + public Camera HAL
│   └── src/
│       ├── hal/                   # CameraBackend, CameraControls, DeviceInfo, FrameSlot, StreamStats
│       ├── backend/               # Built-in cfg/feature-gated: linux/, macos/, windows/, [v0.6: uvc/, android/, libcamera/]
│       ├── decode/                # Stride & colorimetry-aware decoders (parallel, dht, mjpeg, yuv_rgb, tests)
│       └── camera.rs              # Camera<B = PlatformBackend> + open_by_id / from_backend / permission_status
│
├── rustcv/                        # OpenCV-style facade + pure-Rust CV operators (feature-gated)
│   └── src/
│       ├── error.rs               # Structured RustCvError (thiserror)
│       ├── core/                  # Multi-type Mat, MatView (ROI), MatPool, ColorSpace, MemoryType
│       ├── imgproc/               # color, transform, resize, warp, filter, drawing (*_into zero-alloc, wasm32-ready)
│       ├── videoio/               # [feature = "camera"]    VideoCapture (backed by CameraBackend)
│       ├── imgcodecs/             # [feature = "imgcodecs"] imread/imwrite + imdecode/imencode + EXIF orientation
│       └── highgui/               # [feature = "highgui"]   imshow / wait_key
│
├── rustcv-simulation/             # Hardware-free simulated CameraBackend (published on crates.io)
│
├── extensions/                    # (Added from v0.7.0+) Heavy optional crates, never core deps:
│   ├── rustcv-gpu/                #   v0.7.0: AccelBackend HAL, wgpu compute (incl. Moore Threads Vulkan), GPU highgui
│   ├── rustcv-robotics/           #   v0.8.0–v0.9.0: MultiCamSync, Z16/PointCloud, 3D Calib, Fisheye, AprilTag
│   └── [v1.x: rustcv-ffi/, rustcv-accel-*/]  # Stable C ABI & optional vendor/domestic accelerator plugins
│   # Note: Official PyO3 bindings (https://github.com/RustCV/rustcv-python) and dataset/middleware
│   # bridges (MCAP / LeRobot / ROS 2 / Zenoh / Dora-rs) live as independent external crates implementing CameraBackend.
│
└── website/                       # rustcv.org (Astro + Starlight + WASM Demo)
```

---

## 3. Version Milestones (`v0.2.0` → `v0.3.0` → `v0.10.0` → `v1.0.0` → `v1.x`)

**Core Rule:** Releases `v0.3.0`–`v0.10.0` lock the **skeleton and joints** (data model, zero-alloc `*_into` contract, error contract, `CameraBackend` HAL, `Frame` metadata/clocks, `AccelBackend` HAL, `MemoryType`/DLPack, core operators, and production safety gates). Purely additive ecosystem plugins (vendor domestic NPU/GPU plugins, `no_std`, declarative fusion graph, HDR/thermal, industrial protocols, hardware codecs, advanced SLAM/ISP, C ABI) grow cleanly in `v1.x` without ever breaking `v1.0.0`.

```mermaid
flowchart LR
    M2["v0.2.1 (Shipped)\nUnified Engine\nmax_fps + rustcv.org"] --> M3["v0.3.0 (Shipped)\nMat, imgproc (*_into)\nLight Font & Gates"]
    M3 --> M4["v0.4.0 (Shipped)\nPluggable HAL\nHardening & doctor"]
    M4 --> M5["v0.5.x (Shipped)\nNEON/AVX2 + Rayon\nDLPack & YOLO/VLA"]
    M5 --> M6["v0.6.0 (In Progress)\nOpenCV 5.1 Overtake\nCore imgproc, video-io & Backends"]
    M6 --> M7["v0.7.0\nrustcv-gpu & Accel HAL\nDMA-BUF + Vulkan"]
    M7 --> M8["v0.8.0\nMultiCamSync + Health\nZ16 Depth & 3D"]
    M8 --> M9["v0.9.0\n3D Calib, Fisheye\nAprilTag & solve_pnp"]
    M9 --> M10["v0.10.0\nSoak, Fuzz, Miri, SBOM\nAPI Freeze"]
    M10 --> M11["v1.0.0\nProduction LTS"]
    M11 --> M12["v1.x Ecosystem\nAscend / RGA / MUSA\nGraph / ISP / C ABI"]
```

| Milestone | Single Core Theme | Key Deliverables (Pre-1.0 Contract & Foundation) |
| :--- | :--- | :--- |
| **`v0.3.0`** *(Shipped)* | **Core `Mat`, `imgproc` & Decoupled Features** | Explicit MSRV (`1.88`, verified in CI), fine-grained `rustcv` feature gates (`camera`, `highgui`, `imgcodecs`, optional `ttf-font`), removed 8.2 MB `font.ttf` (`~152 KiB` crate + `Font::from_file`), dropped `once_cell` & aligned `image 0.25`/`minifb 0.28`, `RustCvError`, `ColorSpace`/`ColorRange` metadata, multi-type (`u8`/`u16`/`f32`)/multi-channel `Mat` + overflow safety + `MatView` ROI, `imdecode`/`imencode` + `ImageDecodeLimits` + EXIF Orientation (`1`–`8`), `highgui` close/key hardening, 15+ `imgproc` ops with **zero-alloc `*_into` + `ScratchBuf`** (`cvt_color`, `flip`, `rotate`, `resize`, `letterbox`, `warp_affine`, `warp_perspective`, `remap`, `gaussian_blur`, `box_blur`, `sharpen`, `sobel`, `canny`, `threshold`, `CLAHE`, `colormap`, drawing), counting-allocator 0-alloc CI gate, Golden Reference tests, Criterion benchmarks ([BENCHMARKS.md](./BENCHMARKS.md)), 9 examples (8 hardware-free smoke-tested in CI), unified ~42.5 KiB website WASM demo, `SECURITY.md`, `deny.toml` (`cargo-deny`), Rustdoc `-D warnings`, Issue Templates |
| **`v0.4.0`** *(Shipped)* | **Pluggable Camera HAL, Diagnostics & Hardening** | Public `CameraBackend` HAL + `FrameSlot`, converge `VideoCapture::from_backend` with `CameraBackend`, dual timestamps (`sensor_timestamp_us` + `host_arrival_timestamp_us`) + `ClockDomain` + optional `FrameMetadata` (exposure/gain/readout), reserve `PixelFormat::{Y16, P010}`, `Camera::list_devices()` with USB topology/serial (`bus_info`), `open_by_id()`, `Always-Latest` mode, `StreamStats` + optional `tracing`, synchronous `CameraControls`, `CancelHandle` & per-backend timeouts, pre-flight `Camera::permission_status()` / `request_permission()` + cross-platform `PermissionDenied`, `FrameDecodeLimits`, automatic MJPEG missing-DHT Huffman repair, V4L2 `EINTR`/`O_CLOEXEC`/`bytesused`/`STEPWISE`, macOS `AVCaptureDeviceDiscoverySession` + timedwait/format checks, Windows negative-pitch & COM lifecycle fix + disconnect wake, `set_resolution` rollback, strict colorimetry-aware decoders, `rustcv-doctor` diagnostic CLI + initial HCL ([HCL.md](./HCL.md)), `vivid` real V4L2 CI, `cargo-semver-checks`, `aarch64` CI |
| **`v0.5.0`** *(Shipped)* | **SIMD, Parallelism, RISC-V 64 & AI/DLPack Bridge** | ARM64 NEON + x86_64 AVX2 + WASM SIMD128 + RISC-V 64 (`riscv64gc` QEMU CI), bit-exact `0 LSB` SIMD parity, optional bounded `parallel` (`ParallelConfig`/`ParallelPool`) shared across `rustcv` & `rustcv-camera` with 0 steady-state heap allocs, `I16`/zero-dep `F16` `Mat` + `TensorLayout::{Hwc, Chw}`, 64-byte `AlignedBuf` & `MatPool`, `pyr_down`/`pyr_up` & `calc_hist`/`equalize_hist`, `ndarray` + zero-dep CPU **DLPack v1.0** zero-copy tensor interop, single-pass fused VLA/YOLO `blob_from_image_into`, OpenCV migration cheat sheet, dual-track OpenCV `5.1.0` benchmark suite, 4-platform hardware QA reports ([`docs/test-reports/v0.5.0/SUMMARY.md`](./test-reports/v0.5.0/SUMMARY.md)), and standalone official PyO3 bindings ([`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)) |
| **`v0.6.0`** *(In Progress)* | **OpenCV `5.1.0` Performance Overtake (SIMD/L1-Cache/Parallel), Core `imgproc` Expansion, Pure-Rust `video-io` & Non-V4L2 Backends** | (1) **Full SIMD/L1-cache/parallel overtake** over OpenCV `5.1.0` across `pyr_down`/`pyr_up`, `resize`/`blob`, `warp_affine`/`warp_perspective`, `cvt_color` (`BGR -> HSV`, `BGR -> Gray`), `gaussian_blur`, `equalize_hist`, `clahe`, and `canny`; (2) **Core `imgproc` operators**: morphology (`erode`/`dilate`/`morphology_ex`), `connected_components_with_stats`, `find_contours` + geometry metrics, `distance_transform`, `match_template`, RANSAC `find_homography`, `undistort`/`init_undistort_rectify_map`, plus 16-bit PNG (`imgcodecs`); (3) **Pure-Rust `video-io`**: `VideoCapture::from_file`/`VideoWriter` + `EncodedPacket` zero-decode passthrough + `Y16` direct decode; (4) **Non-V4L2 capture backends**: pure-Rust `uvc` (`nusb`), `android` Camera2 NDK, experimental Linux `libcamera` + `rustcv-doctor --backend`. *(Dataset & robotics middleware bridges such as MCAP/LeRobot/ROS 2/Zenoh/Dora-rs are scoped as external ecosystem crates implementing `CameraBackend`.)* |
| **`v0.7.0`** | **GPU Zero-Copy & `AccelBackend` HAL (`extensions/rustcv-gpu`)** | Public `AccelBackend` HAL + `MemoryType` abstraction, GPU **DLPack** zero-copy tensor export, native GPU handle export (`DMABUF`, `IOSurface`, `DXGI`), `wgpu` (Vulkan/Metal/DX12) 4K 60fps compute shaders (validated on NVIDIA, Apple Silicon, and **Moore Threads Vulkan**), GPU-accelerated `highgui` |
| **`v0.8.0`** | **Multi-Camera Robotics & RGB-D (`extensions/rustcv-robotics`)** | `MultiCamSync` approximate-time monotonic frame alignment, 1-to-N zero-copy Fan-Out + `Drop-None` policy, OS hot-plug events + structured device health state machine (`Healthy → Degraded → Reconnecting → Faulted`) with backoff/circuit breaker, `Z16` (`u16`/`f32`) depth & RGB-D → 3D point cloud deprojection, unified 3D coordinate conventions |
| **`v0.9.0`** | **3D Calibration, Fisheye & Fiducials** | Pinhole + **Fisheye** (Kannala-Brandt / Double-Sphere) & **ChArUco** intrinsics calibration, AprilTag/ArUco + 6DoF `solve_pnp`, plus optional Rerun / Foxglove exporters *(ROS 2 / Zenoh / Dora-rs / MCAP / LeRobot bridges live as external ecosystem crates)* |
| **`v0.10.0`** | **Production Hardening, Audits, SBOM & API Freeze** | 72h+ continuous soak & 10,000-cycle hot-reload tests under ASAN/LSAN/TSAN, `cargo-fuzz` decoder targets + Miri audit, end-to-end latency/jitter telemetry, CycloneDX/SPDX SBOM + Sigstore release signing + offline air-gapped build verification, `#![warn(missing_docs)]` on `rustcv-camera` & extensions (already enabled on `rustcv` in `v0.3.0`), deprecation cleanup, initial `extensions/rustcv-py` (PyO3) preview, deployment guides (Docker/`udev`/signing), ADR records, API freeze |
| **`v1.0.0`** | **Production LTS** | Released once `v0.10.x` satisfies every graduation gate below |

### `v1.0.0` Graduation Criteria
- **API & Contract Stability**: Zero breaking changes needed across `Mat`, `RustCvError`, `*_into` zero-alloc signatures, `CameraBackend`, `FrameMetadata`/`ClockDomain`, `AccelBackend`, `MemoryType`, and DLPack over a full `v0.10.x` soak period, gated by `cargo-semver-checks`.
- **Reliability, Real-Time & Memory Safety**: Zero leaks, crashes, or steady-state heap allocations (verified by counting-allocator CI) across 72h+ continuous capture soak tests, 10,000-cycle resolution hot-reload/reconnect tests (ASAN/LSAN/TSAN), `cargo-fuzz` decoder runs, and Miri audits on `Mat`/`MatView`.
- **Real-World & Supply-Chain Validation**: Verified on Linux (x86_64 + `aarch64` + `vivid` CI), macOS, Windows, `wasm32`, and real multi-camera robotics/VLA pipelines (HCL documented); clean `cargo-deny` (MIT/Apache-2.0 & RustSec), SBOM + air-gapped build verification, and published reproducible benchmarks against OpenCV/nokhwa.

---

## 4. Post-1.0 Additive Ecosystem (`v1.x` & Independent Plugins)

Enabled cleanly without breaking `v1.0.0` thanks to the stabilized `CameraBackend` and `AccelBackend` HALs:
- **Domestic & Vendor Compute Plugins**: `rustcv-accel-ascend` (Huawei Ascend CANN DVPP + ACL), `rustcv-accel-rga` (Rockchip RK3588 RGA + MPP + RKNN), `rustcv-accel-musa` (Moore Threads MUSA + MTVideo), `rustcv-accel-cuda` (NVIDIA CUDA/VPI/NVENC), Horizon BPU/VPS.
- **Pipeline Engine, Embedded & Fidelity**: Declarative lazy `Pipeline` fusion graph (CPU tile fusion + single GPU/NPU submission), `#![no_std]` + `alloc` core tier for MCUs/RTOS, bit-exact deterministic mode, Linear-space (`sRGB ↔ Linear`) resampling, HDR tone mapping / radiometric thermal / depth post-processing filters, and `WebP`/`AVIF`/`TIFF`/`EXR` scientific codecs.
- **Hardware Codecs, ISP, Sandbox & Sensor Protocols**: Platform hardware video codecs (`NVENC/NVDEC`, `VideoToolbox`, `VAAPI`, `V4L2 M2M`, `MFT`), full Linux `libcamera`/PipeWire + XDG Desktop Portal (Flatpak/Snap), macOS Continuity Camera / CMIO Virtual Camera, Bayer RAW + ISP (Demosaic/BLC/AWB/Tone Mapping), hardware trigger/Strobe/PTP (IEEE 1588), GenICam/GigE Vision, RealSense/Orbbec/ZED external HAL crates, WebRTC/RTSP/SRT streaming + headless remote preview server, and black-box anomaly flight recorder (ring-buffer MCAP/MP4 dump).
- **External Dataset & Middleware Plugins**: Independent crates implementing `CameraBackend` (and optional `AccelBackend` / `DLPack` bridges) for **MCAP**, **LeRobot**, **ROS 2**, **Zenoh**, and **Dora-rs**—keeping core `rustcv` / `rustcv-camera` dependency-free and purely focused on vision and capture.
- **Advanced Vision, IPC & Ecosystem Interop**: ORB matching, LK optical flow, ByteTrack/SORT multi-object tracking, stereo SGM disparity, hand-eye (`AX = XB`) & Camera-IMU calibration, cross-process zero-copy IPC (`iceoryx2`/`memfd`), full `rustcv-py` (PyO3), stable C ABI (`rustcv-ffi` + `cbindgen`), optional Rust adapters (`image`, `egui`/`bevy`, `arrow`, OpenTelemetry/Prometheus), WASM WebWorker/`OffscreenCanvas` guides, and full production Cookbooks.
