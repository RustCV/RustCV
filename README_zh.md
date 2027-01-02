<div align="center">
  <br />
  <img src="https://github.com/user-attachments/assets/867eaf69-4fad-4632-9027-6d3af1384dd4" alt="RustCV" width="440" />
  <br />
  <br />

  [English](https://github.com/RustCV/RustCV/blob/main/README.md) | 简体中文

  ### 高性能纯 Rust 计算机视觉与零拷贝相机采集框架

  [![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
  [![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
  [![Security Verify](https://github.com/RustCV/RustCV/actions/workflows/security-verify.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/security-verify.yml)
  [![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-orange)](#)
  [![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Android%20%7C%20WASM-blue)](#)
  [![Arch](https://img.shields.io/badge/arch-x86__64%20%7C%20ARM64%20%7C%20RISC--V%2064%20%7C%20WASM32-teal)](#)
  [![WASM](https://img.shields.io/badge/wasm32-~47.6%20KiB%20SIMD128-654FF0)](https://rustcv.org/zh/)
  [![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT)

  🌐 [官方网站与浏览器 WASM 实时体验 (rustcv.org)](https://rustcv.org/zh/) · 📊 [OpenCV 5.1.0 性能基准](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) · 🔄 [OpenCV 迁移指南](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md) · 🩺 [硬件兼容表 (HCL)](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · 🗺️ [演进路线图](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · 💬 [Discord 社区](https://discord.gg/HkskXFgWAE)

  **熟悉的 OpenCV 经典开发体验，彻底告别 C++/CMake/FFmpeg 依赖地狱 —— 从零构建的纯 Rust 视觉引擎，兼具零拷贝采集、稳态 0 堆分配 `*_into` 算子，以及多核全面超越原生 C++ OpenCV `5.1.0` 的跨架构 SIMD 并行加速。**
</div>

---

## 📖 项目概览 (Overview)

**RustCV** 是从零构建的高性能纯 Rust 计算机视觉与相机采集框架，并非 C++ FFI 封装，面向桌面实时视觉、边缘 AI / VLA 推理预处理、机器人感知与超轻量 WebAssembly 场景。

- **纯 Rust 原生实现，零 C++ 依赖地狱**：提供熟悉的 `VideoCapture`、`VideoWriter`、`Mat`/`MatView`、`imgproc`、`imgcodecs`、`highgui` API 与强类型 `rustcv::Result<T>`（`RustCvError`），无需安装 `libopencv-dev`、`libclang` 或 `FFmpeg`。
- **稳态 0 堆分配热路径**：所有核心 `imgproc` 与 `videoio` 算子均提供 `*_into` + `&mut ScratchBuf` 零分配复用接口，由自定义全局计数分配器集成测试（[`rustcv/tests/zero_alloc.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/tests/zero_alloc.rs)）在串行与多核模式下强制守门。
- **全面反超原生 C++ OpenCV `5.1.0`**：融合定点 **ARM64 NEON**、**x86_64 AVX2**、**WASM SIMD128** 与 RISC-V 友好的无分支标量内核，以及纯 Rust 调用线程内联参与的自适应自旋-休眠线程池（`InlineWorkPool`，预分配 48 KiB 线程持久 L1 环形缓冲、零 C FFI），在 Apple M4 10 核测试中对原生 C++ OpenCV `5.1.0`（`oneTBB + KleidiCV 26.09`）实现 **`22 / 22` 全胜**。
- **可插拔 HAL 与零拷贝 AI 桥接**：提供零开销 `CameraBackend` HAL（系统原生驱动、用户态 `nusb` UVC、Android NDK、Linux `libcamera` 及外部数据集/中间件插件）与零依赖 CPU **DLPack v1.0** / `F16` / `CHW` / `ndarray` 张量互通。
- **超轻量裁剪与动态安全验证**：发布 crate **0 内嵌二进制资源**，官网 [rustcv.org](https://rustcv.org/zh/) 7 算子浏览器实时 `+simd128` WASM 仅 **~47.6 KiB**，并在 CI 中持续运行 **Miri（`-Zmiri-strict-provenance`）** 与 **6 个 `cargo-fuzz` 模糊测试目标**。

---

## ⚡ 实测性能对比 OpenCV `5.1.0`（Apple M4，10 逻辑核心）

通过 [`tools/bench-opencv/run_compare.py --warmup 20 --iters 100`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) 在完全一致的输入帧与预分配目标缓冲上实测（`--features parallel`，稳态 0 堆分配）。RustCV `10T` 对 **原生 C++ OpenCV `5.1.0`（`clang++ -O3`，`oneTBB + KleidiCV 26.09`）** 与 **Python `cv2 5.1.0` + `NumPy 2.6.0`** 均取得 **`22 / 22`（100%）全胜**（单线程 `16 / 22` 胜出）：

| 基准算子 | 分辨率 | RustCV (`10T`) | OpenCV `5.1.0` C++ (`10T`) | 对比 C++ OpenCV | 对比 Python `cv2` (`10T`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` / `1280×720` | **5.8 µs** / **12.8 µs** | 19.3 µs / 32.7 µs | **快 3.36×** / **2.56×** | **快 4.78×** / **4.45×** |
| `cvt_color` (`BGR → HSV`) | `640×480` / `1280×720` | **32.5 µs** / **91.8 µs** | 108.1 µs / 154.0 µs | **快 3.33×** / **1.68×** | **快 2.94×** / **1.96×** |
| `resize` (`Bilinear → 640×640`) | `640×480` / `1280×720` | **27.0 µs** / **34.3 µs** | 59.6 µs / 60.3 µs | **快 2.20×** / **1.76×** | **快 3.36×** / **2.88×** |
| `warp_affine` (`25° Bilinear`) | `640×480` / `1280×720` | **81.9 µs** / **221.0 µs** | 86.6 µs / 244.9 µs | **快 1.06×** / **1.11×** | **快 1.35×** / **1.17×** |
| `gaussian_blur` (`5×5 BGR`) | `640×480` / `1280×720` | **26.5 µs** / **66.8 µs** | 36.0 µs / 76.6 µs | **快 1.36×** / **1.15×** | **快 3.90×** / **1.70×** |
| `pyr_down` (`5×5 BGR`) | `640×480` / `1280×720` | **18.2 µs** / **49.2 µs** | 25.7 µs / 50.9 µs | **快 1.42×** / **1.03× (持平略快)** | **快 4.25×** / **2.00×** |
| `sobel` (`3×3 L1 Gray`) | `640×480` / `1280×720` | **15.0 µs** / **32.2 µs** | 179.2 µs / 472.1 µs | **快 11.98×** / **14.68×** | **快 11.53×** / **14.11×** |
| `equalize_hist` (`Gray`) | `640×480` / `1280×720` | **34.9 µs** / **77.1 µs** | 393.6 µs / 556.8 µs | **快 11.29×** / **7.22×** | **快 7.84×** / **8.59×** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` / `1280×720` | **49.0 µs** / **64.7 µs** | 350.1 µs / 329.1 µs | **快 7.14×** / **5.09×** | **快 9.54×** / **7.76×** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` / `1280×720` | **45.1 µs** / **68.3 µs** | 317.4 µs / 321.2 µs | **快 7.04×** / **4.70×** | **快 8.93×** / **6.54×** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640`) | `640×480` / `1280×720` | **69.7 µs** / **85.6 µs** | 572.7 µs / 573.5 µs | **快 8.22×** / **6.70×** | **快 4.20×** / **3.70×** |

> 完整 1T/10T 对比数据、Linux `x86_64` 24 线程 AVX2 基准（YOLOv8 `F16` 最高比 Python `cv2` **快 44.2×**）与复现实验参数详见 [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)。

---

## ✨ 核心特性 (Key Capabilities)

- 🦀 **多类型核心矩阵（`Mat`、`MatView`、`AlignedBuf`、`MatPool` 与 `AlignedMatPool`）**：
  - 支持 `U8`、`U16`、`I16`、零依赖 IEEE-754 `F16` 与 `F32`，覆盖 `1`/`3`/`4` 通道及双内存布局（`TensorLayout::{Hwc, Chw}`），携带 `ColorSpace`/`ColorRange` 元数据，内置 64 字节 SIMD 对齐（`AlignedBuf`）、高对齐保留帧池回收（`MatPool` / `AlignedMatPool`）及零拷贝 `Mat::roi(rect)` / `Mat::roi_mut(rect)` 视图。
- ⚡ **跨架构 SIMD、`InlineWorkPool` 多核并行与 25+ 稳态零分配 `imgproc` 算子**：
  - **跨架构 SIMD 与受控多核**：支持运行时检测 **x86_64 AVX2**、基线 **ARM64 NEON**、**WASM SIMD128** 及面向 **RISC-V 64** 优化的无分支分块标量内核（`simd_backend()`）。可选 `parallel` 特性结合无锁 Seqlock `ParallelConfig`、支持机器人 CPU 预算隔离的 `ParallelPool::install`，以及纯 Rust 调用线程内联参与的自适应自旋-休眠池 `InlineWorkPool`（`2 ms` 用户态热保活、`parked_mask` 精准按需唤醒、预分配 48 KiB 持久 L1 工作缓冲区）。
  - **色彩、变换、金字塔与直方图**：零除法 `.rodata` Q17 倒数查表 `cvt_color`（`BGR ↔ RGB/BGRA/Gray`、`BGR → HSV`）、`flip`、`rotate`、16-bit SIMD 单遍融合高斯金字塔（`pyr_down`/`pyr_up`）以及 4-bank 展开直方图与 NEON `vqtbl4q_u8` 寄存器查表 `equalize_hist`（`calc_hist`、`calc_hist_view`）。
  - **缩放与几何变换**：纯 16-bit Q15→Q7 SIMD `resize`（`Nearest`/`Bilinear`，内置 1:1 与 2:1 精确快速通道）、YOLO/VLA `letterbox`（含 `LetterboxInfo` 检测框/点坐标逆映射）、`get_rotation_matrix_2d`、解析扫描线裁剪 Q16 定点 SIMD `warp_affine`、纯整数 Q16 `warp_perspective` 及并行 `F32` 查表 `remap`。
  - **滤波、边缘与局部对比度**：单遍 L1 环形缓冲 `gaussian_blur`（`3×3` 与 2 行融合垂直 NEON `5×5`）、精确 Q24 倒数 `box_blur`、`sharpen`、`sobel`、并行四阶段 `canny`、`threshold`（`Binary`/`Mean`/`Otsu`）、并行分块 `clahe` 与 `apply_color_map`（`Jet`/`Inferno`）。
  - **形态学、二值分析、轮廓、模板匹配与标定**：可分离 SIMD `get_structuring_element`（`Rect`/`Cross`/`Ellipse`）+ `erode`/`dilate`/`morphology_ex`（`Open`/`Close`/`Gradient`/`TopHat`/`BlackHat`）、4/8 连通域 `connected_components_with_stats`、精确线性时间 `distance_transform`（`L1`/`L2`/`C`）、Suzuki-Abe 拓扑 `find_contours` 及几何指标（`contour_area`、`arc_length`、`bounding_rect`、`convex_hull`、`approx_poly_dp`、`draw_contours`）、积分图加速 `match_template`（全 6 种方法）+ `min_max_loc`、确定性 RANSAC `find_homography` 以及 Brown-Conrady 畸变矫正 `init_undistort_rectify_map` / `undistort`。
  - **2D 绘图与文字渲染**：原地绘制 `rectangle`、`line`、`circle`、`polylines`（描边与填充）、零资源内嵌 95 字符 5×7 点阵 `put_text`，以及可选 `ttf-font`（`Font::from_file` / `put_text_with_font`）加载自定义 TrueType/中文字体。
- 🤖 **AI / VLA 零拷贝推理桥接**：
  - **单遍融合预处理**：`blob_from_image_into`（内置 `BlobConfig::{yolov8, imagenet, vla_clip}` 预设）单次遍历完成 `Letterbox/Resize + BGR→RGB + (px * scale - mean) / std + HWC→CHW`（`F32`/`F16`），Apple M4 10T 下 `1280×720 → [1,3,640,640]` YOLOv8 `F16` 仅 **`64.7 µs`（~15,456 FPS）**。
  - **零依赖 CPU DLPack v1.0 与 `ndarray`**：纯 Rust `#[repr(C)]` `DLTensor` / `DLManagedTensor` / `DLManagedTensorVersioned`（`kDLCPU = 1`）零拷贝导出与带 `512 MiB` 广播步长上限的安全导入，外加可选 `ndarray` 3D/4D 零拷贝视图（`as_array_view3`、`as_array_view4`）。
- 🎬 **加固 `imgcodecs`、纯 Rust `video-io` 与 `highgui`**：
  - **8-Bit 与 16-Bit 图像编解码**：文件与内存 `imread`/`imwrite`/`imdecode`/`imencode`（8-bit PNG/JPEG/BMP + 原生 **16-bit `ElementType::U16` PNG** `ImreadMode::Unchanged`）、临时文件原子 `imwrite`、自动应用 **EXIF 方向（`1`–`8`）** 与 `ImageDecodeLimits` 防解压炸弹。
  - **纯 Rust 视频容器（`--features video-io`）**：零 FFmpeg 依赖的 `VideoCapture::from_file`（支持 `seek_frame`、`seek_timestamp_us`、`VideoDecodeLimits`）与 `VideoWriter`，支持 RIFF/AVI（`RawBgr24`/`Mjpeg`）、ISO BMFF/MP4、编号图像序列、零解码 `EncodedPacket`（`Mjpeg`/`H264`/`H265`）码流透传，以及 **`PixelFormat::Y16 → Mat(U16)`** 直接解码（`FrameDecodeExt::decode_into_u16_mat`）。
  - **桌面预览窗口（`highgui`）**：跨平台 `minifb 0.28` 窗口，支持关闭检测（`is_window_open`）、1/3/4 通道步长渲染及与 OpenCV 一致的阻塞 `wait_key(0)`。
- 🎥 **可插拔相机 HAL（`CameraBackend`）与多平台采集驱动**：
  - 零开销 `Camera<B: CameraBackend = PlatformBackend>` + `Box<dyn CameraBackend>`、`list_devices()`（含 USB `bus_info` 拓扑）、`open_by_id()`、权限预检 `permission_status()`、`timeout()` + 跨线程 `CancelHandle`、同步硬件控制 `CameraControls`（曝光/增益/对焦/白平衡）、传感器/主机双时间戳与 `StreamStats`、热切分辨率失败原子回滚、零分配 `YCbCr → BGR` 直解 MJPEG（含缺失 DHT 自动修复），以及 **`rustcv-doctor --backend native|uvc|libcamera`** 诊断工具。
  - 机器人离线数据集回放与中间件桥接（**MCAP**、**LeRobot**、**ROS 2**、**Zenoh**、**Dora-rs**）可作为独立生态 crate 实现 `CameraBackend` 无缝接入，保持核心库纯粹零膨胀。

---

## 🖥️ 平台与采集后端矩阵 (Platform & Capture Matrix)

| 平台 / 架构 | 采集后端与 SIMD 加速 | 状态 | 核心能力亮点 |
| :--- | :--- | :--- | :--- |
| **Linux**（`x86_64`、`aarch64`、`riscv64gc`） | **V4L2**（+ 可选 **`libcamera`** / **`uvc`**）· **AVX2 / NEON / RISC-V 标量** | 🟢 稳定支持 | 直接 `ioctl` + `mmap` + `poll`/`eventfd` 零拷贝采集，V4L2 `CameraControls`，实验性 `libcamera` DMABUF 桥接，`vivid` 与 `qemu-riscv64` CI 实测。 |
| **macOS**（`aarch64`、`x86_64`） | **AVFoundation**（+ 可选 **`uvc`**）· **NEON / AVX2** | 🟢 稳定支持 | 模块化 ObjC 桥接，`AVCaptureDeviceDiscoverySession`，UVC 离散帧率协商，`max_fps()`，Accelerate `vImage`。 |
| **Windows**（`x86_64`） | **Media Foundation (MSMF)**（+ 可选 **`uvc`**）· **AVX2** | 🟢 稳定支持 | 纯同步 MSMF（`YUYV`/`NV12`/`BGRA32`/`MJPEG`），负步长 2D 拷贝保护，USB 拔线断连与 COM 生命周期加固。 |
| **Android**（`aarch64`、`armv7`、`x86_64`） | **Camera2 NDK**（`API >= 24`）· **NEON / AVX2** | 🟢 已支持 | 零 bindgen `libcamera2ndk` + `libmediandk` 原生后端，内置纯 Rust 0-`unsafe` `YUV_420_888 → NV12` 步长安全打包。 |
| **跨平台 USB**（Linux / macOS / Windows） | **纯 Rust UVC 1.1/1.5**（`--features uvc`，`nusb`） | 🟢 已支持 | 用户态 `UvcBackend` 描述符解析、26/34/48B Probe/Commit、有界负载重组器（`YUY2`/`NV12`/`Y16`/`MJPEG`）与 `CameraControls`。 |
| **WebAssembly**（`wasm32-unknown-unknown`） | **WASM SIMD128**（`default-features = false`） | 🟢 稳定支持 | 纯 Rust `Mat`、25+ `imgproc` 算子、融合 `blob` 及可选 `imgcodecs`/`ndarray`（官网 **~47.6 KiB** [在线体验](https://rustcv.org/zh/)）。 |

---

## 📦 安装与特性裁剪 (Installation & Feature Flags)

要求 **Rust 1.88+**（MSRV 由 CI 实测保障）。在 `Cargo.toml` 中按需引入：

```toml
[dependencies]
# 默认桌面完整配置（camera + highgui + imgcodecs）
rustcv = "0.5"

# 高吞吐多核并行 + AI 张量视图 + 纯 Rust 视频容器 + 用户态 UVC
# rustcv = { version = "0.5", features = ["parallel", "ndarray", "video-io", "uvc"] }

# 极简无头边缘设备采集（无 GUI、无图像编解码依赖）
# rustcv = { version = "0.5", default-features = false, features = ["camera"] }

# 超轻量 WebAssembly / 纯核心算法模式（零重量级依赖）
# rustcv = { version = "0.5", default-features = false }
```

> 🐍 **官方 Python 绑定（`rustcv-python`）**：支持通过 `pip install rustcv` 在 Python 中调用 RustCV，提供零拷贝 PEP 3118 NumPy 与 CPU DLPack v1.0 互通及 `import rustcv.cv2 as cv2` 兼容层，详见 [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)。

| Feature | 默认开启 | 说明 |
| :--- | :---: | :--- |
| `camera` | 是 | 跨平台同步零拷贝采集（`videoio` 与 `rustcv-camera` HAL 类型重导出）。 |
| `highgui` | 是 | 跨平台桌面预览窗口（`minifb 0.28`）。 |
| `imgcodecs` | 是 | 8-bit PNG/JPEG/BMP 与 16-bit `U16` PNG 文件及内存编解码（`image 0.25`），含 EXIF 自动旋转与安全上限。 |
| `parallel` | 否 | 受控多核并行加速（`InlineWorkPool` + `ParallelConfig` / `ParallelPool`），`imgproc` 与相机解码共享线程池。 |
| `ndarray` | 否 | 零拷贝 `ndarray` 3D/4D 步长与平面张量视图（`as_array_view3`、`as_array_view4`）。 |
| `video-io` | 否 | 纯 Rust 视频容器读写（`VideoCapture::from_file`、`VideoWriter`、AVI/MP4/图像序列、`EncodedPacket` 码流透传）。 |
| `uvc` | 否 | 纯 Rust 用户态 UVC 1.1/1.5 相机后端（基于 `nusb` 的 `UvcBackend`；自动启用 `camera`）。 |
| `libcamera` | 否 | 实验性 Linux `libcamera` HAL 后端（面向 ISP/MIPI CSI-2 相机的 `LibcameraBackend`；自动启用 `camera`）。 |
| `ttf-font` | 否 | 自定义 TrueType/Unicode/中文字体渲染（`Font::from_file` / `Font::from_bytes` + `put_text_with_font`）。 |
| `turbojpeg` | 否 | 可选 `libjpeg-turbo` C SIMD MJPEG 解码（默认纯 Rust `zune-jpeg` 已支持稳态 0 分配 `YCbCr → BGR` 直解）。 |
| `tracing` | 否 | 结构化 `tracing` 诊断事件转发至 `rustcv-camera`。 |

---

## 🚀 快速开始 (Quick Start)

### 1. 实时相机采集、分辨率热切换与原地 HUD 绘制（`VideoCapture`）

与 [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs) 完全一致：

```rust
use rustcv::{
    highgui,    // 窗口与键盘事件循环
    imgproc,    // 零分配图像处理与 2D 绘图原语
    prelude::*, // 自动引入 VideoCapture, Mat, Result 等
    CameraConfig,
};
use std::time::Instant;

fn main() -> rustcv::Result<()> {
    // 以 640x480 最高硬件帧率打开摄像头（索引 0）
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    // 首帧分配后跨帧原地复用内存（热循环 0 堆分配）
    let mut frame = Mat::empty();
    let mut high_res_mode = false;
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        imgproc::rectangle(
            &mut frame,
            imgproc::Rect::new(200, 150, 240, 240),
            imgproc::Scalar::new(0, 255, 0),
            2,
        );

        frame_count += 1;
        if frame_count % 10 == 0 {
            fps = 10.0 / last_time.elapsed().as_secs_f64();
            last_time = Instant::now();
            frame_count = 0;
        }

        let hud = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &hud,
            imgproc::Point::new(10, 30),
            1.0,
            imgproc::Scalar::new(0, 0, 255),
        );

        highgui::imshow("RustCV Camera", &frame)?;

        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            break; // ESC 或 'q' 退出
        }
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            let _ = cap.set_resolution(w, h); // 失败自动原子回滚至原配置
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

| 640×480 实时管线 | 1280×720 热重载（`max_fps`） |
| :---: | :---: |
| ![RustCV Camera 640x480](https://github.com/user-attachments/assets/bc2f355c-61eb-459c-86b5-756720ec8a48) | ![RustCV Camera 1280x720](https://github.com/user-attachments/assets/bcc37be4-0ae6-41b8-a164-f3cb9d34db9a) |

### 2. 零拷贝原始帧采集与单遍融合 AI 张量导出

```rust
use rustcv::core::mat::{ElementType, Mat};
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::{Camera, CameraConfig};

// A) 直接零拷贝借用内核 mmap / 驱动硬件缓冲区：
let mut cam = Camera::open_with(0, CameraConfig::new().resolution(1280, 720).max_fps())?;
let raw = cam.next_frame()?; // 编译期生命周期绑定到 `cam` — Linux V4L2 mmap 下完全零拷贝
println!("{}x{} {:?} (stride={})", raw.width(), raw.height(), raw.pixel_format(), raw.stride());

// B) 单遍融合 YOLOv8 F16 CHW 预处理 + 零拷贝 DLPack v1.0 视图导出：
let src = Mat::try_new(720, 1280, 3)?;
let mut tensor = Mat::empty();
let cfg = BlobConfig::yolov8(640, 640).with_elem_type(ElementType::F16);
let letterbox_info = blob_from_image_into(&src, &mut tensor, &cfg)?;
let dlpack_view = tensor.as_dlpack_view(true)?; // [1, 3, 640, 640] kDLCPU = 1
```

---

## 🧪 可运行示例、诊断工具与验证命令

每个核心能力均配有独立可运行示例（`rustcv` 中 19 个示例有 **18 个完全免硬件安全运行**，外加 `rustcv-camera` 的 `colorimetry_and_limits_demo`，并在 CI 中自动冒烟测试）：

| 示例 / 工具 | 运行命令 | 核心演示内容 |
| :--- | :--- | :--- |
| **`mat_roi_demo`** | `cargo run --no-default-features --example mat_roi_demo -p rustcv` | 多类型 `Mat`（`U8`/`U16`/`F16`/`F32`）、零拷贝 `MatView` ROI、`ScratchBuf` |
| **`pyramid_hist_demo`** | `cargo run --no-default-features --example pyramid_hist_demo -p rustcv` | 融合高斯金字塔（`pyr_down`/`pyr_up`）、直方图、`AlignedBuf` 与 `MatPool` |
| **`simd_parallel_demo`** | `cargo run --no-default-features --features parallel --example simd_parallel_demo -p rustcv` | `simd_backend()`、`InlineWorkPool` / `ParallelPool`、1T 与多核 `0 LSB` 比特级一致 |
| **`dlpack_blob_demo`** | `cargo run --no-default-features --features parallel,ndarray --example dlpack_blob_demo -p rustcv` | 单遍 YOLOv8/CLIP `blob_from_image_into`（`F32`/`F16`）、CPU DLPack v1.0 与 `ndarray` |
| **`imgcodecs_demo`** | `cargo run --example imgcodecs_demo -p rustcv` | 8-bit PNG/JPEG/BMP 与 16-bit `U16` PNG 编解码、EXIF 方向 `1`–`8`、`ImageDecodeLimits` |
| **`color_transform_demo`** | `cargo run --example color_transform_demo -p rustcv` | 全部 7 种 `cvt_color_into`（含 Q17 LUT HSV）、`flip_into`、`rotate_into` |
| **`drawing_demo`** | `cargo run --example drawing_demo -p rustcv` | `rectangle`、`line`、`circle`、`polylines`、5×7 `put_text`、可选 `--features ttf-font` |
| **`resize_letterbox_demo`** | `cargo run --example resize_letterbox_demo -p rustcv` | 16-bit SIMD `resize_into` + YOLO/VLA `letterbox_into` 检测框坐标逆映射 |
| **`warp_remap_demo`** | `cargo run --example warp_remap_demo -p rustcv` | 解析裁剪 Q16 `warp_affine_into`、`warp_perspective_into`、畸变查表 `remap_into` |
| **`filter_edges_demo`** | `cargo run --example filter_edges_demo -p rustcv` | `gaussian_blur`、`box_blur`、`sharpen`、`sobel`、并行 `canny` 与 `clahe`、`threshold`、伪彩 |
| **`morphology_contours_demo`** | `cargo run --example morphology_contours_demo -p rustcv` | `morphology_ex`、`connected_components_with_stats`、L2 `distance_transform`、`find_contours` |
| **`homography_undistort_demo`** | `cargo run --example homography_undistort_demo -p rustcv` | RANSAC `find_homography`、Brown-Conrady `undistort_into`、`match_template_into` + `min_max_loc` |
| **`video_io_demo`** | `cargo run --features video-io --example video_io_demo -p rustcv` | 纯 Rust AVI/MP4/序列 `VideoWriter` 与 `VideoCapture::from_file` + H.264 `EncodedPacket` 透传 |
| **`simulation_demo`** | `cargo run --example simulation_demo -p rustcv` | 免硬件 `SimulatedCamera`（`CameraBackend`）→ `VideoCapture` 端到端流水线 |
| **`custom_backend_demo`** | `cargo run --example custom_backend_demo -p rustcv` | 可插拔 `CameraBackend` HAL、`FrameSlot` 与异构 `Vec<Camera<Box<dyn CameraBackend>>>` |
| **`cancel_timeout_rollback_demo`** | `cargo run --example cancel_timeout_rollback_demo -p rustcv` | `timeout()`、跨线程 `CancelHandle`、`StreamStats` 与热切分辨率原子回滚 |
| **`colorimetry_and_limits_demo`** | `cargo run --example colorimetry_and_limits_demo -p rustcv-camera` | `BT.601`/`BT.709`/`BT.2020` YUV 矩阵、`FrameDecodeLimits`、MJPEG 缺失 DHT 自动修复 |
| **`list_cameras`** | `cargo run --example list_cameras -p rustcv` | 设备枚举、系统相机权限预检、USB `bus_info` 拓扑与原生模式列表 |
| **`camera_controls_demo`** | `cargo run --example camera_controls_demo -p rustcv` | `open_by_id()` 与同步硬件控制 `CameraControls`（曝光/增益/对焦/白平衡） |
| **`rustcv-doctor`** | `cargo run -p rustcv-doctor --features uvc -- --backend native` | 硬件体检 CLI（`--backend native\|uvc\|libcamera`）与 3 秒实采帧率/抖动/丢帧压测 |
| **`camera_demo`** | `cargo run --release --example camera_demo -p rustcv` | 真实摄像头 `max_fps()` 采集、HUD 叠加、480p ↔ 720p 动态热重载 |

```bash
# 运行全工作区单测、Golden Reference、SIMD/并行 0-LSB 一致性与稳态 0 堆分配门禁
cargo test --workspace --features parallel
cargo test -p rustcv --test zero_alloc --features parallel,ndarray,video-io

# 运行双轨基准测试对比原生 C++ OpenCV 5.1.0 与 Python cv2
python3 tools/bench-opencv/run_compare.py --warmup 20 --iters 100
```

---

## 🏗️ 工作区架构与工程文档

仓库采用版本锁步的 4-crate 纯 Rust 工作区（`rustcv`、`rustcv-camera`、`rustcv-doctor`、`rustcv-simulation`）外加独立隔离的 `fuzz/` libFuzzer 测试套件：

- **架构设计与定点 SIMD 数学证明**：[`docs/ARCHITECTURE.md`](https://github.com/RustCV/RustCV/blob/main/docs/ARCHITECTURE.md) 与 [`ADR-0001`（双 `Mat` 边界契约）](https://github.com/RustCV/RustCV/blob/main/docs/adr/0001-camera-mat-vs-core-mat-boundary.md)
- **性能基准报告（Criterion & 双轨 OpenCV `5.1.0`）**：[`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)
- **OpenCV → RustCV 迁移速查表**：[`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)
- **官方 Python 绑定（`rustcv-python`）**：[`github.com/RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)
- **演进路线图（`v0.6` → `v1.0.0` LTS）**：[`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) 与 [`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
- **38 项生产级工程标准与 Fuzzing**：[`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md) 与 [`fuzz/README.md`](https://github.com/RustCV/RustCV/blob/main/fuzz/README.md)
- **硬件兼容表与四平台真机测试报告**：[`docs/HCL.md`](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) 与 [`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md)
- **更新日志与安全策略**：[`CHANGELOG.md`](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md) 与 [`SECURITY.md`](https://github.com/RustCV/RustCV/blob/main/SECURITY.md)

## 🤝 参与贡献与开源协议 (Contributing & License)

欢迎任何形式的贡献——无论是提交硬件兼容报告、补充 Golden Reference 测试、优化 SIMD 内核，还是开发外部 `CameraBackend` 生态插件！

本项目采用以下双协议开源，使用者可任选其一：

- Apache License, Version 2.0（[`LICENSE-APACHE`](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) 或 <http://www.apache.org/licenses/LICENSE-2.0>）
- MIT 协议（[`LICENSE-MIT`](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT) 或 <http://opensource.org/licenses/MIT>）

除非您明确另作说明，您有意向本项目提交的任何贡献（按 Apache-2.0 协议第 5 条定义），均默认按上述 `MIT OR Apache-2.0` 双协议授权，不附加任何额外条款或条件。

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/10978942-9b9f-4453-bf1c-de31a27641ec" alt="RustCV Mark" width="36" height="36" />
  <br />
  Built with ❤️ in Rust · <a href="https://rustcv.org/zh/">rustcv.org</a>
</div>
