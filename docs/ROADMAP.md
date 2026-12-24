# RustCV Roadmap & Architecture Plan

**Baseline:** `v0.2.0` (Released 2026-12-24 on [crates.io](https://crates.io/crates/rustcv))

- **3-Crate Core Workspace:** `rustcv 0.2.0` (OpenCV-compatible facade + `wasm32`), `rustcv-camera 0.2.0` (synchronous zero-copy capture engine), and `rustcv-simulation` (hardware-free CI test generator, `publish = false`).
- **Cross-Platform Capture:** Direct Linux V4L2 (`ioctl` + `mmap`), macOS AVFoundation (`bridge.m` + Accelerate `vImage`), and pure-synchronous Windows Media Foundation—verified against OpenCV 5.1.0 with zero dropped frames.
- **WebAssembly & Website:** `wasm32-unknown-unknown` support (~47 KB WASM bundle) powering the live 7-operator browser demo at [rustcv.org](https://rustcv.org).
- **Production Standards:** See [PRODUCTION_STANDARDS.md](./PRODUCTION_STANDARDS.md) for the full 28-point commercial-grade engineering checklist and Pre-1.0 vs. Post-1.0 boundaries.

---

## 1. Strategic Focus

Rather than replicating all legacy OpenCV modules, RustCV focuses on two tightly aligned high-impact domains in pure Rust:

1. **General High-Performance Computer Vision**: Zero-copy capture, core `imgproc`, SIMD/GPU acceleration, and `wasm32` portability without C++ dependency hell.
2. **Embodied AI, Robotics & Heterogeneous Edge Compute**: Deterministic low-latency multi-camera perception for humanoid robots, manipulation arms, and heterogeneous edge silicon (NVIDIA Jetson, **Huawei Ascend**, **Moore Threads**, **Rockchip RK3588**, **Horizon**, Raspberry Pi)—bridging directly into VLA/policy models (`ort`, `candle`, `burn`, DLPack) and pure-Rust robotics middleware (`Zenoh`, `Dora-rs`, ROS 2).

```mermaid
flowchart LR
    A["Zero-Copy Capture\n(Pluggable Camera HAL)"] --> B["Core Mat & Operators\n(imgproc + SIMD + Accel HAL)"]
    B --> C["AI & VLA Bridge\n(DLPack / ndarray / ort / PyO3)"]
    C --> D["Control, Viz & Edge\n(highgui / GPU / Zenoh / Dora-rs)"]
```

---

## 2. Decoupled Architecture: Dual Pluggable HALs

To guarantee zero lock-in to any OS kernel (V4L2), GUI toolkit (`minifb`), or proprietary hardware SDK (CUDA, CANN, MUSA, RGA), RustCV standardizes **two orthogonal zero-cost HAL boundaries**:

### 2.1 Pluggable Camera HAL (`CameraBackend`)
- **Core HAL Contract (`rustcv-camera/src/hal/`)**: `CameraBackend` trait (`open`, `start`, `stop`, `dequeue(&mut self) -> Result<RawFrame<'_>>`), `CameraControls`, `StreamStats`, `CancelHandle`, `ClockDomain` (monotonic timestamp normalization), and reusable `FrameSlot`.
- **Static by Default, Dynamic When Needed**: `Camera<B: CameraBackend = PlatformBackend>` delivers zero-overhead monomorphization, while `impl CameraBackend for Box<dyn CameraBackend>` enables heterogeneous multi-camera containers.
- **Unified Facade Boundary**: `rustcv::videoio::VideoCapture::from_backend(...)` converges onto `CameraBackend` (bridging/deprecating the legacy `FrameSource` trait so there is only one frame-producer contract). `rustcv_camera::Mat` remains a lightweight BGR24 capture-decode buffer carrying colorimetry metadata, while `rustcv::Mat` is the full multi-type CV/tensor matrix.
- **Built-in vs. External Boundary**:
  - **Built-in (`rustcv-camera/src/backend/`, `cfg`/feature-isolated)**: `linux/` (V4L2), `macos/` (AVFoundation), `windows/` (MSMF), plus future `android/` (Camera2 NDK), `uvc/` (pure-Rust `nusb`), and experimental `libcamera/`.
  - **External Crates (implementing `CameraBackend`)**: Proprietary vendor SDKs (RealSense, Orbbec, ZED, GigE/GenICam), custom RTOS/microkernel BSPs, and custom IPC/network streams.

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
│       ├── decode.rs              # Stride & colorimetry-aware decoders (splits into decode/ with SIMD in v0.5)
│       └── camera.rs              # Camera<B = PlatformBackend> + open_by_id / from_backend
│
├── rustcv/                        # OpenCV-style facade + pure-Rust CV operators (feature-gated)
│   └── src/
│       ├── error.rs               # Structured RustCvError (thiserror)
│       ├── core/                  # Multi-type Mat, MatView (ROI), MatPool, ColorSpace, MemoryType
│       ├── imgproc/               # color, transform, resize, warp, filter, drawing (wasm32-ready)
│       ├── videoio/               # [feature = "camera"]    VideoCapture (backed by CameraBackend)
│       ├── imgcodecs/             # [feature = "imgcodecs"] imread/imwrite + imdecode/imencode
│       └── highgui/               # [feature = "highgui"]   imshow / wait_key
│
├── rustcv-simulation/             # Hardware-free simulated CameraBackend (publish = false)
│
├── extensions/                    # (Added from v0.7.0+) Heavy optional crates, never core deps:
│   ├── rustcv-gpu/                #   v0.7.0: AccelBackend HAL, wgpu compute (incl. Moore Threads Vulkan), GPU highgui
│   ├── rustcv-robotics/           #   v0.8.0–v0.9.0: MultiCamSync, Z16/PointCloud, Calib, AprilTag, Zenoh/Dora-rs
│   ├── rustcv-py/                 #   v0.10.0+: PyO3 zero-copy NumPy/DLPack Python bindings
│   └── [v1.x: rustcv-ffi/, rustcv-accel-*/]  # Stable C ABI & optional vendor/domestic accelerator plugins
│
└── website/                       # rustcv.org (Astro + Starlight + WASM Demo)
```

---

## 3. Version Milestones (`v0.2.0` → `v0.10.0` → `v1.0.0` → `v1.x`)

**Core Rule:** Releases `v0.3.0`–`v0.10.0` lock the **skeleton and joints** (data model, error contract, `CameraBackend` HAL, `AccelBackend` HAL, `MemoryType`/DLPack, core operators, and production safety gates). Purely additive ecosystem plugins (vendor domestic NPU/GPU plugins, industrial protocols, hardware codecs, advanced SLAM/ISP, C ABI) grow cleanly in `v1.x` without ever breaking `v1.0.0`.

```mermaid
flowchart LR
    M2["v0.2.0 (Released)\nUnified Engine\nWASM + rustcv.org"] --> M3["v0.3.0\nMat, imgproc, Errors\nLight Font & Gates"]
    M3 --> M4["v0.4.0\nPluggable HAL\nHardening & vivid CI"]
    M4 --> M5["v0.5.0\nNEON/AVX2 + Rayon\nDLPack & YOLO/VLA"]
    M5 --> M6["v0.6.0\nVideo/Dataset I/O\nUVC, Android, libcam"]
    M6 --> M7["v0.7.0\nrustcv-gpu & Accel HAL\nDMA-BUF + Vulkan"]
    M7 --> M8["v0.8.0\nMultiCamSync + Fan-Out\nZ16 Depth & 3D"]
    M8 --> M9["v0.9.0\nCalib, AprilTag, 3D\nZenoh / Dora / Rerun"]
    M9 --> M10["v0.10.0\nSoak, Fuzz, Miri\nPyO3 & API Freeze"]
    M10 --> M11["v1.0.0\nProduction LTS"]
    M11 --> M12["v1.x Ecosystem\nAscend / RGA / MUSA\nISP / Stereo / C ABI"]
```

| Milestone | Single Core Theme | Key Deliverables (Pre-1.0 Contract & Foundation) |
| :--- | :--- | :--- |
| **`v0.3.0`** | **Core `Mat`, `imgproc` & Decoupled Features** | Explicit MSRV (`1.88`), fine-grained `rustcv` feature gates (`camera`, `highgui`, `imgcodecs`, optional `ttf-font`), remove legacy `embedded-font` & 8.2 MB `font.ttf` (`<200 KB` crate + `Font::from_file`), drop `once_cell` & align `image`/`minifb`, `RustCvError`, `ColorSpace`/`ColorRange` metadata, multi-type (`u8`/`u16`/`f32`)/multi-channel `Mat` + overflow safety + `MatView` ROI, `imdecode`/`imencode` + `ImageDecodeLimits`, `highgui` close/key hardening, 15+ `imgproc` ops (`cvt_color`, `resize`, `letterbox`, `warp_affine`, `warp_perspective`, `remap`, `gaussian_blur`, `sobel`, `canny`, `threshold`, `CLAHE`, `colormap`, drawing), Golden Reference tests, unified website WASM demo, `wasm32` + headless CI jobs, `SECURITY.md`, Issue Templates |
| **`v0.4.0`** | **Pluggable Camera HAL & Backend Hardening** | Public `CameraBackend` HAL + `FrameSlot`, converge `VideoCapture::from_backend` with `CameraBackend`, `ClockDomain` monotonic timestamp normalization, `Camera::list_devices()` with USB topology/serial (`bus_info`), `open_by_id()`, `Always-Latest` mode, `StreamStats` + optional `tracing`, synchronous `CameraControls`, `CancelHandle` & per-backend timeouts, cross-platform `CameraError::PermissionDenied` (Linux/macOS/Windows), `FrameDecodeLimits`, V4L2 `EINTR`/`O_CLOEXEC`/`bytesused`/`STEPWISE`, macOS `activeFormat` + overflow/null/sort fixes, Windows negative-pitch & COM lifecycle fix + disconnect wake, `set_resolution` rollback, strict colorimetry-aware decoders, `vivid` real V4L2 CI, `cargo-deny`, `cargo-semver-checks`, `aarch64` CI |
| **`v0.5.0`** | **SIMD, Parallelism & AI/DLPack Bridge** | ARM64 NEON (RK3588/Ascend/Jetson/Apple) + x86 AVX2 SIMD + WASM SIMD128, optional `rayon` row-striped parallelism with thread control, `i16`/`f16` `Mat` + `HWC`/`CHW` layout metadata, `MatPool`/aligned allocators, `pyr_down`/`pyr_up` & `calc_hist`/`equalize_hist`, `ndarray` + CPU **DLPack** zero-copy tensor export, fused VLA/YOLO preprocessing, flagship YOLOv8 (`ort`) demo, reproducible Benchmark suite (RustCV vs OpenCV/nokhwa) |
| **`v0.6.0`** | **Video/Dataset Replay & Non-V4L2 Backends** | Optional `video-io` (`VideoCapture::from_file` / `VideoWriter` + encoded passthrough), offline MCAP/LeRobot dataset replay `CameraBackend`, built-in pure-Rust `uvc` (`nusb`), `android` (Camera2 NDK), and experimental Linux `libcamera` HAL backend |
| **`v0.7.0`** | **GPU Zero-Copy & `AccelBackend` HAL (`extensions/rustcv-gpu`)** | Public `AccelBackend` HAL + `MemoryType` abstraction, GPU **DLPack** zero-copy tensor export, native GPU handle export (`DMABUF`, `IOSurface`, `DXGI`), `wgpu` (Vulkan/Metal/DX12) 4K 60fps compute shaders (validated on NVIDIA, Apple Silicon, and **Moore Threads Vulkan**), GPU-accelerated `highgui` |
| **`v0.8.0`** | **Multi-Camera Robotics & RGB-D (`extensions/rustcv-robotics`)** | `MultiCamSync` approximate-time monotonic frame alignment, 1-to-N zero-copy Fan-Out + `Drop-None` policy, OS hot-plug events + USB disconnect watchdog auto-recovery, `Z16` (`u16`/`f32`) depth & RGB-D → 3D point cloud deprojection, unified 3D coordinate conventions |
| **`v0.9.0`** | **3D Calibration, Fiducials & Robotics Bridges** | Checkerboard intrinsics calibration & `undistort`, RANSAC `find_homography`, AprilTag/ArUco + 6DoF `solve_pnp`, morphology (`erode`/`dilate`), `find_contours`, `connected_components_with_stats`, `distance_transform`, **Zenoh** / **Dora-rs** / **ROS 2** / **Rerun** / **Foxglove** integration bridges |
| **`v0.10.0`** | **Production Hardening, Audits & API Freeze** | 72h+ continuous soak & 10,000-cycle hot-reload tests under ASAN/LSAN/TSAN, `cargo-fuzz` decoder targets + Miri audit, end-to-end latency/jitter telemetry, `#![warn(missing_docs)]`, deprecation cleanup, initial `extensions/rustcv-py` (PyO3) preview, deployment guides (Docker/`udev`/signing), ADR records, API freeze |
| **`v1.0.0`** | **Production LTS** | Released once `v0.10.x` satisfies every graduation gate below |

### `v1.0.0` Graduation Criteria
- **API & Contract Stability**: Zero breaking changes needed across `Mat`, `RustCvError`, `CameraBackend`, `AccelBackend`, `MemoryType`, and DLPack over a full `v0.10.x` soak period, gated by `cargo-semver-checks`.
- **Reliability & Memory Safety**: Zero leaks or crashes across 72h+ continuous capture soak tests, 10,000-cycle resolution hot-reload/reconnect tests (ASAN/LSAN/TSAN), `cargo-fuzz` decoder runs, and Miri audits on `Mat`/`MatView`.
- **Real-World & Supply-Chain Validation**: Verified on Linux (x86_64 + `aarch64` + `vivid` CI), macOS, Windows, `wasm32`, and real multi-camera robotics/VLA pipelines; clean `cargo-deny` (MIT/Apache-2.0 & RustSec) and published reproducible benchmarks against OpenCV/nokhwa.

---

## 4. Post-1.0 Additive Ecosystem (`v1.x` & Independent Plugins)

Enabled cleanly without breaking `v1.0.0` thanks to the stabilized `CameraBackend` and `AccelBackend` HALs:
- **Domestic & Vendor Compute Plugins**: `rustcv-accel-ascend` (Huawei Ascend CANN DVPP + ACL), `rustcv-accel-rga` (Rockchip RK3588 RGA + MPP + RKNN), `rustcv-accel-musa` (Moore Threads MUSA + MTVideo), `rustcv-accel-cuda` (NVIDIA CUDA/VPI/NVENC), Horizon BPU/VPS.
- **Hardware Codecs, ISP & Sensor Protocols**: Platform hardware video codecs (`NVENC/NVDEC`, `VideoToolbox`, `VAAPI`, `V4L2 M2M`, `MFT`), full Linux `libcamera`/PipeWire integration, Bayer RAW + ISP (Demosaic/BLC/AWB/Tone Mapping), hardware trigger/Strobe/PTP (IEEE 1588), GenICam/GigE Vision, RealSense/Orbbec/ZED external HAL crates, and WebRTC/RTSP/SRT streaming + headless remote preview server.
- **Advanced Vision, IPC & Interop**: ORB matching, LK optical flow, ByteTrack/SORT multi-object tracking, stereo SGM disparity & hand-eye calibration (`AX = XB`), cross-process zero-copy IPC (`iceoryx2`/`memfd`), full `rustcv-py` (PyO3), stable C ABI (`rustcv-ffi` + `cbindgen`), WASM WebWorker/`OffscreenCanvas` guides, and full production Cookbooks.
