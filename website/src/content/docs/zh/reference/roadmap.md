---
title: 演进路线图与架构愿景
description: RustCV 从 v0.6.0 迈向 v1.0.0 LTS 的产品级路线图：双插件化 HAL、具身智能机器人与异构边缘算力。
---

RustCV 正从高性能、零分配的纯 Rust 跨平台视觉框架（**v0.6.0**，已完成跨架构 NEON/AVX2/WASM-SIMD128 + RISC-V 64 支持、`InlineWorkPool` 多核并行、核心 `imgproc` 扩展、纯 Rust `video-io`、用户态 UVC / Android / `libcamera` 后端、单遍融合 AI/VLA 预处理、CPU DLPack v1.0 与可插拔 `CameraBackend` HAL）持续演进为面向 **通用计算机视觉** 与 **具身智能机器人 / 异构边缘算力** 的生产级视觉基础设施。

> **状态说明**：表中 **v0.2.1** 至 **v0.6.0** 均为当前已发布落地能力（并配套官方 Python 绑定独立仓库 [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)）；**v0.7.0 – v1.0.0** 及 **v1.x** 为规划中的工程里程碑，完整细节维护在仓库的 [`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) 与 [`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)。

## 双插件化零成本 HAL 架构

为彻底避免对任何单一操作系统内核（如 V4L2）、GUI 窗口库或专有硬件 SDK（CUDA、CANN、MUSA、RGA）的深度绑定，RustCV 设计了两层正交的零成本抽象边界：

1. **可插拔相机采集 HAL（`CameraBackend`，已在 `v0.4.0` 落地）**：
   - 默认通过泛型静态分发（`Camera<B = PlatformBackend>`）实现零虚调用开销，同时支持 `Box<dyn CameraBackend>` 动态擦除以容纳异构多摄容器。
   - 内置 OS 原生后端（`linux`、`macos`、`windows`，及规划中的 `uvc`、`android`、`libcamera`），厂商专有 SDK（RealSense、Orbbec、ZED、GigE/GenICam）与自研 RTOS BSP 通过独立外部 crate 实现，核心保持零污染。
2. **可插拔异构计算与媒体加速 HAL（`AccelBackend`，规划 `v0.7.0`）**：
   - 统一 `MemoryType` 内存描述符（`CpuHost`、`CpuPinned`、`DmaBuf`、`WgpuTexture`、`MetalTexture`、`CudaDevice`、`AscendDevice`、`MusaDevice`），配合 **DLPack** 与 PyTorch、ONNX Runtime、TensorRT、Candle、Burn 零拷贝对接。
   - 通过 **ARM64 NEON + `DMA-BUF` + `wgpu` (Vulkan)** 提供零厂商锁定的开箱基线——天然覆盖 NVIDIA、AMD、Intel、Apple Silicon、**摩尔线程 GPU（Vulkan）** 及国产 ARM64 SoC；并在 `v1.x` 通过独立可选插件（`rustcv-accel-ascend`、`rustcv-accel-rga`、`rustcv-accel-musa`、`rustcv-accel-cuda`）按需接入华为昇腾 DVPP/ACL、瑞芯微 RK3588 RGA/MPP、MUSA 与 CUDA。

## 版本里程碑（`v0.6.0` → `v1.0.0` LTS）

| 版本 | 状态 | 核心主题 |
| :--- | :--- | :--- |
| **`v0.2.1`** | **已发布** | 统一 `rustcv-camera` 零拷贝引擎、Linux/macOS/Windows 原生采集、`CameraConfig::max_fps()`、macOS 原生 `activeFormat` 与 UVC 离散帧率协商、初步 `wasm32` 支持、`rustcv-simulation` |
| **`v0.3.x`** | **已发布** | 多类型 `Mat`（`u8`/`u16`/`f32`）、零拷贝 `MatView` ROI、强类型 `RustCvError`、精细 Feature 裁剪（crate ~152 KiB、MSRV `1.88`）、15+ 纯 Rust `imgproc` 算子与全量 `*_into` + `ScratchBuf` 零分配契约、加固版 `imgcodecs` 与 `highgui`、统一 ~42.5 KiB 官网 WASM Demo、统一字典序格式/帧率协商（`v0.3.1`） |
| **`v0.4.0`** | **已发布** | 公开 `CameraBackend` HAL、双时间戳与 `FrameMetadata`、含 USB 拓扑的 `list_devices()` 与 `open_by_id()`、同步 `CameraControls`、`CancelHandle` 与超时控制、权限预检 API、MJPEG 缺 DHT 自动补全、`rustcv-doctor` 诊断工具与 HCL、`vivid` 真驱动 CI、`aarch64` CI 与 `cargo-semver-checks` |
| **`v0.5.x`** | **已发布** | ARM64 NEON + x86_64 AVX2 + WASM SIMD128 + RISC-V 64 QEMU CI、`AlignedBuf` 与 `MatPool`、`I16`/`F16` + `HWC`/`CHW`、金字塔与直方图、CPU **DLPack v1.0** 与 `ndarray`、单遍融合 YOLOv8/VLA `blob_from_image_into`、OpenCV `5.1` 双轨基准、四平台真机 QA 报告、零分配 MJPEG 解码与安全加固（`v0.5.1`）以及官方 Python 绑定（[`rustcv-python`](https://github.com/RustCV/rustcv-python)） |
| **`v0.6.0`** | **当前版本** | 纯 Rust `InlineWorkPool` 多核并行与深度 SIMD 优化（Apple M4 10T 对比 OpenCV `5.1.0` 实现 `22/22` 全胜）、核心 `imgproc` 扩展（形态学、轮廓、连通域、距离变换、模板匹配、单应性估计、去畸变）、16 位 PNG、纯 Rust `video-io` 与 `Y16` 直解、用户态 `uvc`（`nusb`，已实测 Orbbec Gemini 335）、`android`（Camera2 NDK）、实验性 Linux `libcamera`、`tools/fuzz/` 以及 VI v2.0 SVG 品牌升级 |
| **`v0.7.0`** | 规划中 | `extensions/rustcv-gpu`：`AccelBackend` HAL、`MemoryType`、GPU **DLPack**、原生 `DMABUF`/`IOSurface`/`DXGI` 句柄导出、`wgpu` 计算着色器（含摩尔线程 Vulkan）、GPU 加速 `highgui` |
| **`v0.8.0`** | 规划中 | `extensions/rustcv-robotics`：`MultiCamSync` 多摄软同步、1-to-N 零拷贝 Fan-Out、热插拔与设备健康状态机、`Z16` 深度与 RGB-D 3D 点云反投影、统一 3D 坐标系约定 |
| **`v0.9.0`** | 规划中 | 针孔 + 广角鱼眼与 ChArUco 标定、`undistort`、RANSAC `find_homography`、AprilTag/ArUco + 6DoF `solve_pnp`、形态学与轮廓/连通域、**Zenoh** / **Dora-rs** / **ROS 2** / **Rerun** / **Foxglove** 桥接 |
| **`v0.10.0`** | 规划中 | 72h+ 连续耐久测试与万次热重载（ASAN/LSAN/TSAN）、`cargo-fuzz` 与 Miri 审计、CycloneDX/SPDX SBOM 与纯离线构建验证、`extensions/rustcv-py`（PyO3）预览、API 冻结 |
| **`v1.0.0`** | 规划中 | **Production LTS** —— 严格 SemVer 稳定性承诺，通过桌面、边缘与真机机器人全量生产验证 |
| **`v1.x`** | 增量生态 | 独立厂商加速插件（昇腾 DVPP/ACL、RK3588 RGA/MPP、摩尔线程 MUSA、NVIDIA CUDA/NVENC）、声明式算子融合管线 `Pipeline`、`no_std` 嵌入式核心层、Bayer RAW + ISP、双目 SGM 与手眼标定、稳定 C ABI（`rustcv-ffi`） |

## 完整工程规划文档

- 路线图与架构规划：[`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md)
- 38 项商业/产品级工程标准：[`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)
- 近期迭代实施计划：[`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
