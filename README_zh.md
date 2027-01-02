<div align="center">
 <img src="https://github.com/user-attachments/assets/0ed3f30a-0d0e-4f2d-92c9-3dc1eef30eee" alt="RustCV Logo" width="200" height="200" />

# 📷 RustCV

[English](https://github.com/RustCV/RustCV/blob/main/README.md) | 简体中文

### RustCV：用现代 Rust 重新定义的 OpenCV 兼容视觉处理框架

[![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
[![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
[![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-orange)](#)
[![Platform Linux](https://img.shields.io/badge/platform-Linux-blue)](#)
[![Platform macOS](https://img.shields.io/badge/platform-macOS-lightgrey)](#)
[![Platform Windows](https://img.shields.io/badge/platform-Windows-blueviolet)](#)
[![Arch](https://img.shields.io/badge/arch-x86__64%20%7C%20ARM64%20%7C%20RISC--V%2064%20%7C%20WASM32-teal)](#)
[![WASM](https://img.shields.io/badge/wasm32-~45.1%20KiB%20SIMD128-654FF0)](https://rustcv.org/zh/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT)

🌐 [官方网站与浏览器 WASM 实时体验 (rustcv.org)](https://rustcv.org/zh/) · 🩺 [硬件兼容表 (HCL)](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · 📊 [性能基准](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) · 🔄 [OpenCV 迁移指南](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md) · 🗺️ [路线图](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · 💬 [Discord 社区](https://discord.gg/HkskXFgWAE)

**RustCV 是 OpenCV 在 Rust 时代的精神续作。**
它提供统一的门面层（Facade），让你用最熟悉的 API 风格，享受 Rust 的内存安全、零拷贝采集与零堆分配图像处理性能。

</div>

---

## 📖 简介 (Introduction)

**RustCV** 旨在解决 Rust 生态中机器视觉库碎片化的问题，面向通用计算机视觉、WebAssembly 与具身智能机器人场景。它不是简单的 C++ FFI 绑定，而是从零构建的纯 Rust 实现。

- **对标 OpenCV 与强类型错误**：提供经典的 `VideoCapture`、`Mat`/`MatView`、`imgproc`、`imgcodecs`、`highgui` API，公开接口统一返回结构化 `rustcv::Result<T>`（`RustCvError`）。
- **稳态零堆分配算子**：所有核心 `imgproc` 算子均成对提供易用封装与 `*_into` + `&mut ScratchBuf` 零分配复用接口，并由自定义计数分配器测试（`rustcv/tests/zero_alloc.rs`）在 CI 中强制守门。
- **零开销同步采集引擎**：底层直接基于 `rustcv-camera`，无隐藏异步运行时或后台通道拷贝。
- **模块化轻量化裁剪**：通过精细化 Cargo Feature 裁剪与**零内置二进制字体/资源**（纯 Rust 源码打包，彻底告别 `v0.2.1` 8.3 MB 内嵌字体），官网 [rustcv.org](https://rustcv.org/zh/) 的 7 算子浏览器实时 SIMD128 WASM 模块仅 **~45.1 KiB**。

## ✨ 核心特性 (Key Features)

- 🦀 **纯 Rust 核心矩阵（`Mat`、`MatView`、`AlignedBuf` 与 `MatPool`）**：
  - 支持多类型（`U8`/`U16`/`I16`/零依赖 IEEE-754 `F16`/`F32`）、多通道（`1`/`3`/`4`）与双布局（`TensorLayout::{Hwc, Chw}`），携带 `ColorSpace`/`ColorRange` 元信息，支持 64 字节 SIMD 对齐（`AlignedBuf`）、帧缓冲池回收（`MatPool`）与零拷贝 `Mat::roi(rect)` / `Mat::roi_mut(rect)` 视图。
- ⚡ **跨架构 SIMD、可控多核并行与 18+ 稳态零分配 `imgproc` 算子**：
  - **跨架构 SIMD 与并行**：原生支持 **ARM64 NEON**、**x86_64 AVX2**、**WASM SIMD128** 以及面向 **RISC-V 64** 优化的无分支标量内核（`simd_backend()`）；可选受控多核 `parallel`（`ParallelConfig` / `ParallelPool`），与相机解码共享同一受限线程池且保持**稳态 0 堆分配**。
  - **色彩、变换、金字塔与直方图**：`cvt_color`（7 种转换）、`flip`、`rotate`、高斯金字塔（`pyr_down`/`pyr_up`）以及直方图与均衡化（`calc_hist`/`calc_hist_view`/`equalize_hist`）。
  - **缩放与几何映射**：`resize`（`Nearest`/`Bilinear`）、YOLO/VLA `letterbox`（含 `LetterboxInfo` 检测框坐标反映射）、`get_rotation_matrix_2d`、`warp_affine`、`warp_perspective` 与 `F32` 查表 `remap`。
  - **滤波、边缘与对比度**：可分离 `gaussian_blur`（`3×3`/`5×5`）、`box_blur`、`sharpen`、`sobel`、完整四阶段 `canny`、`threshold`（`Binary`/`Mean`/`Otsu`）、`clahe` 与 `apply_color_map`（`Jet`/`Inferno`）。
  - **形态学、轮廓、模板匹配与标定**：可分离 SIMD `erode`/`dilate`/`morphology_ex`、`connected_components_with_stats`、精确 `distance_transform`（`L1`/`L2`/`C`）、Suzuki-Abe `find_contours` 及几何指标、`match_template` + `min_max_loc`、RANSAC `find_homography` 与 Brown-Conrady `undistort`。
  - **2D 绘图原语**：`rectangle`、`line`、`circle`、`polylines`（空心与实心填充）、内置零负担 95 字符 5×7 点阵 `put_text`，并支持可选 `ttf-font` 加载自定义 TrueType/中文字体。
- 🤖 **AI / VLA 零拷贝推理桥接**：
  - **单遍融合预处理**：`blob_from_image_into`（内置 `BlobConfig::{yolov8, imagenet, vla_clip}` 预设）单次遍历融合 `Letterbox/Resize + BGR→RGB + (px * scale - mean) / std + HWC→CHW`（支持 `F32`/`F16`），Apple M4 上 720p→640×640 YOLOv8 仅 ~326 µs（~3,067 FPS）。
  - **零依赖 CPU DLPack v1.0 与 `ndarray`**：纯 Rust `#[repr(C)]` `DLTensor` / `DLManagedTensor` / `DLManagedTensorVersioned`（`kDLCPU = 1`）零拷贝导出与校验导入，外加可选 `features = ["ndarray"]` 步长感知 3D/4D 零拷贝视图（`as_array_view3`/`as_array_view4`）。
- 🖼️ **生产级加固 `imgcodecs`、纯 Rust `video-io` 与 `highgui`**：
  - 文件与内存编解码 `imread`/`imwrite`/`imdecode`/`imencode`（8-bit PNG/JPEG/BMP 与 16-bit `U16` PNG、1/3/4 通道 Stride 支持），自动应用 **EXIF 旋转方向（`1`–`8`）**，内置 `ImageDecodeLimits` 防解压炸弹。
  - 可选 `video-io` 特性：纯 Rust `VideoCapture::from_file`、`VideoWriter`、AVI/MP4/图像序列容器与零解码 `EncodedPacket`（`Mjpeg`/`H264`/`H265`）透传（零 C/FFmpeg 依赖）。
  - 跨平台 `minifb 0.28` 预览窗口，支持窗口关闭检测（`is_window_open`）、步长渲染与完整键盘映射。
- 🎥 **可插拔相机 HAL（`CameraBackend`）与生产级加固驱动**：
  - 公开零开销 `CameraBackend` trait（`Camera<B = PlatformBackend>` + `Box<dyn CameraBackend>`）、`Camera::list_devices()`（含 USB `bus_info` 拓扑）与 `open_by_id()`、权限预检 `permission_status()`、`timeout()` + 跨线程 `CancelHandle`、同步硬件控制 `CameraControls`（曝光/增益/对焦/白平衡）、双时间戳与 `StreamStats`、热切分辨率失败自动回滚、色彩空间感知解码 + MJPEG 缺失 DHT 自动修复，以及一键体检工具 **`rustcv-doctor`**。
  - **Linux（`x86_64` / `aarch64` / `riscv64gc`）**：直接 `V4L2` `ioctl` + `mmap` + `poll`/`eventfd` 取消唤醒（无 `libv4l` C 依赖）、`max_fps()`、防低光降帧与 V4L2 硬件控制，以及可选实验性 `libcamera` HAL 后端（`--features libcamera`）。
  - **macOS（`aarch64` / `x86_64`）**：原生 `AVFoundation` ObjC 桥接（`AVCaptureDeviceDiscoverySession`、`pthread_cond_timedwait`、精选 `activeFormat` 与 UVC 离散帧率协商、`vImage` 回退）。
  - **Windows（`x86_64`）**：原生同步 `MediaFoundation`（MSMF），支持 `FrameSlot` 超时/拔线断连唤醒、负步长 2D 拷贝与 `IAMCameraControl`/`IAMVideoProcAmp` 控制。
  - **Android（`aarch64` / `armv7` / `x86_64`）**：原生 Camera2 NDK 后端（`libcamera2ndk` + `libmediandk`，API >= 24）与纯 Rust `YUV_420_888 → NV12` 打包器。
  - **用户态 UVC（`--features uvc`）**：基于 `nusb` 的跨平台纯 Rust USB Video Class 1.1/1.5 后端（`UvcBackend`）。
  - **WebAssembly（`wasm32`）**：核心 `Mat` + `imgproc` 关闭默认特性后编译为 `< 50 KiB` `+simd128` WASM（[在线体验](https://rustcv.org/zh/)）。

## 🖥️ 平台与架构支持 (Platform & Architecture Support)

| 平台 / 架构 | 后端与加速技术 | 状态 | 核心能力 |
| :--- | :--- | :--- | :--- |
| **Linux**（`x86_64`、`aarch64`、`riscv64gc`） | **V4L2** + **AVX2 / NEON / RISC-V 标量** | 🟢 稳定支持 | 直接 `ioctl` + `mmap` 零拷贝采集，SIMD YUYV/NV12/MJPEG 解码，硬件控制，RISC-V 64 QEMU CI 实测。 |
| **macOS**（`aarch64`、`x86_64`） | **AVFoundation** + **NEON / AVX2** | 🟢 稳定支持 | 薄 ObjC 桥接，原生 `activeFormat` 与 UVC 离散帧率协商，`max_fps()`，动态热重载。 |
| **Windows**（`x86_64`） | **MSMF** + **AVX2** | 🟢 稳定支持 | 纯同步 Media Foundation（`YUYV`/`NV12`/`BGRA32`/`MJPEG`），2D Stride 拷贝，`max_fps()`，动态热重载。 |
| **Web**（`wasm32-unknown-unknown`） | **WASM (`+simd128`)** | 🟢 已支持 | 纯 Rust `Mat`、`imgproc`、融合 `blob` 及可选 `imgcodecs`/`ndarray`（官网 ~47.6 KiB [在线体验](https://rustcv.org/zh/)）。 |

## 📦 安装与特性裁剪 (Installation & Features)

要求 **Rust 1.88+**（MSRV 由 CI 实测保障）。在 `Cargo.toml` 中按需引入：

```toml
[dependencies]
# 默认桌面完整配置（camera + highgui + imgcodecs）
rustcv = "0.5"

# 可选：启用多核并行、ndarray 视图、SIMD TurboJPEG 解码或自定义 TrueType 字体渲染
# rustcv = { version = "0.5", features = ["parallel", "ndarray", "turbojpeg", "ttf-font"] }

# 极简无头边缘设备采集（无 GUI、无图像编解码依赖）
# rustcv = { version = "0.5", default-features = false, features = ["camera"] }

# 超轻量 WebAssembly / 纯核心算法模式（零额外重量级依赖）
# rustcv = { version = "0.5", default-features = false }
```

> 🐍 **官方 Python 绑定（`rustcv-python`）**：现已支持通过 `pip install rustcv` 在 Python 中调用 RustCV，提供零拷贝 PEP 3118 NumPy 与 CPU DLPack v1.0 互通及一行替换 `import rustcv.cv2 as cv2` 的 OpenCV 兼容层，详见 [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)。

| Feature | 默认开启 | 说明 |
| :--- | :---: | :--- |
| `camera` | 是 | 跨平台同步零拷贝采集（`videoio` 与 `rustcv-camera` 类型重导出）。 |
| `highgui` | 是 | 跨平台桌面预览窗口（`minifb 0.28`）。 |
| `imgcodecs` | 是 | PNG/JPEG/BMP 文件与内存编解码（`image 0.25`，含 16-bit PNG `U16`），含 EXIF 自动校正与安全限制。 |
| `video-io` | 否 | 纯 Rust 视频容器读写（`VideoCapture::from_file`、`VideoWriter`、AVI/MP4/图像序列、`EncodedPacket` 透传；自动启用 `camera` + `imgcodecs`）。 |
| `uvc` | 否 | 纯 Rust 用户态 UVC 1.1/1.5 相机后端（基于 `nusb` 的 `UvcBackend`；自动启用 `camera`）。 |
| `libcamera` | 否 | 实验性 Linux `libcamera` HAL 后端（面向 ISP/MIPI CSI-2 相机的 `LibcameraBackend`；自动启用 `camera`）。 |
| `ttf-font` | 否 | 可选 TrueType 字体加载（`Font::from_file` / `Font::from_bytes` + `put_text_with_font`）。 |
| `parallel` | 否 | 可选受控多核 Rayon 并行加速（`ParallelConfig` / `ParallelPool`），`imgproc` 与相机解码共享线程池。 |
| `ndarray` | 否 | 可选零拷贝 `ndarray` 3D/4D 视图（`as_array_view3`、`as_array_view4`、可变及 ROI 视图）。 |
| `turbojpeg` | 否 | 可选 `libjpeg-turbo` SIMD 加速 MJPEG 解码（自动启用 `camera`）。 |
| `tracing` | 否 | 可选结构化 `tracing` 诊断日志转发至 `rustcv-camera`（自动启用 `camera`）。 |

> 从旧版本升级请查阅 [`v0.4 → v0.5` 迁移指南](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md#migration-guide-v04--v05) 与 [`v0.2 → v0.3` 迁移指南](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md#migration-guide-v02--v03)。

## 🚀 快速开始 (Quick Start)

以下完整示例演示 **最高硬件帧率采集（`max_fps`）**、**动态分辨率热切换（480p ↔ 720p）** 与 **原地 HUD 绘制**（与 [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs) 一致）：

```rust
use rustcv::{
    highgui,    // 窗口与事件循环
    imgproc,    // 图像处理与绘图原语
    prelude::*, // 自动引入 VideoCapture, Mat, Result 等
    CameraConfig,
};
use std::time::Instant;

fn main() -> rustcv::Result<()> {
    // 1. 以 640x480 最高硬件帧率打开摄像头（索引 0）
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    // 2. 预分配空 Mat（首帧后跨帧复用内存，热循环零分配）
    let mut frame = Mat::empty();
    let mut high_res_mode = false;
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    // 3. 经典 OpenCV 风格主循环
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

        let hud_text = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &hud_text,
            imgproc::Point::new(10, 30),
            1.0,
            imgproc::Scalar::new(0, 0, 255),
        );

        highgui::imshow("RustCV Camera", &frame)?;

        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            break; // ESC 或 Q 键退出
        }
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            let _ = cap.set_resolution(w, h);
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

### 桌面端实拍效果（480p 与 720p 热重载对比）

| 640×480 实时管线 | 1280×720 热重载（`max_fps`） |
| :---: | :---: |
| ![RustCV Camera 640x480](https://github.com/user-attachments/assets/bc2f355c-61eb-459c-86b5-756720ec8a48) | ![RustCV Camera 1280x720](https://github.com/user-attachments/assets/bcc37be4-0ae6-41b8-a164-f3cb9d34db9a) |

### 零拷贝原生 Rust API

如需直接零拷贝访问底层硬件/mmap 缓冲区，可直接使用 `rustcv::Camera`（由 `rustcv-camera` 重导出）：

```rust
use rustcv::{Camera, CameraConfig};

let mut cam = Camera::open_with(0, CameraConfig::new().resolution(1280, 720).max_fps())?;
while let Ok(frame) = cam.next_frame() {
    // 生命周期在编译期绑定到 `cam` — Linux V4L2 mmap 下完全零拷贝
    println!(
        "{}x{} {:?} (stride: {}, {} bytes)",
        frame.width(),
        frame.height(),
        frame.pixel_format(),
        frame.stride(),
        frame.data().len(),
    );
}
```

## 🧪 逐功能可运行示例、测试与基准

每个核心模块均配有独立可运行 Example（`rustcv` 中 19 个示例有 **18 个完全无硬件安全运行**，外加 `rustcv-camera` 的 `colorimetry_and_limits_demo`，并全部在 CI 中自动冒烟验证）：

| 示例名称 | 运行命令 | 核心演示内容 |
| :--- | :--- | :--- |
| **`mat_roi_demo`** | `cargo run --no-default-features --example mat_roi_demo -p rustcv` | 多类型 `Mat`（`U8`/`U16`/`F32`）、零拷贝 `MatView` ROI、`ScratchBuf` 与溢出防护 |
| **`pyramid_hist_demo`** | `cargo run --no-default-features --example pyramid_hist_demo -p rustcv` | 高斯金字塔（`pyr_down`/`pyr_up`）、直方图与均衡化、64B `AlignedBuf` 与 `MatPool` |
| **`simd_parallel_demo`** | `cargo run --no-default-features --features parallel --example simd_parallel_demo -p rustcv` | `simd_backend()`、受控 `ParallelConfig` / `ParallelPool`、单核与 4 核比特级一致 |
| **`dlpack_blob_demo`** | `cargo run --no-default-features --features parallel,ndarray --example dlpack_blob_demo -p rustcv` | 单遍 YOLOv8/CLIP `blob_from_image_into`（`F32`/`F16`）、CPU DLPack v1.0 与 `ndarray` |
| **`imgcodecs_demo`** | `cargo run --example imgcodecs_demo -p rustcv` | PNG/JPEG/BMP 文件与内存编解码、EXIF 方向自动校正、`ImageDecodeLimits` |
| **`color_transform_demo`** | `cargo run --example color_transform_demo -p rustcv` | 全部 7 种 `cvt_color_into`、`flip_into`、`rotate_into` 稳态复用 |
| **`drawing_demo`** | `cargo run --example drawing_demo -p rustcv` | `rectangle`、`line`、`circle`、`polylines`、5×7 `put_text`、可选 `--features ttf-font` |
| **`resize_letterbox_demo`** | `cargo run --example resize_letterbox_demo -p rustcv` | `resize_into`（Nearest/Bilinear）+ YOLO/VLA `letterbox_into` 坐标反映射 |
| **`warp_remap_demo`** | `cargo run --example warp_remap_demo -p rustcv` | `warp_affine_into`、`warp_perspective_into`、桶形畸变 LUT `remap_into` |
| **`filter_edges_demo`** | `cargo run --example filter_edges_demo -p rustcv` | `gaussian_blur`、`box_blur`、`sharpen`、`sobel`、`canny`、`threshold`（Otsu）、`clahe`、伪彩 |
| **`morphology_contours_demo`** | `cargo run --example morphology_contours_demo -p rustcv` | `morphology_ex`、`connected_components_with_stats`、L2 `distance_transform`、Suzuki-Abe `find_contours` |
| **`homography_undistort_demo`** | `cargo run --example homography_undistort_demo -p rustcv` | RANSAC `find_homography`、Brown-Conrady `undistort_into`、`match_template_into` + `min_max_loc` |
| **`video_io_demo`** | `cargo run --features video-io --example video_io_demo -p rustcv` | 纯 Rust AVI/MP4/图像序列 `VideoWriter` 与 `VideoCapture::from_file`、H.264 `EncodedPacket` 透传 |
| **`simulation_demo`** | `cargo run --example simulation_demo -p rustcv` | 无硬件 `SimulatedCamera`（`CameraBackend`）→ `VideoCapture` 端到端采集与保存 |
| **`custom_backend_demo`** | `cargo run --example custom_backend_demo -p rustcv` | 可插拔 `CameraBackend` HAL、`FrameSlot` 与异构 `Vec<Camera<Box<dyn CameraBackend>>>` |
| **`cancel_timeout_rollback_demo`** | `cargo run --example cancel_timeout_rollback_demo -p rustcv` | `timeout()`、跨线程 `CancelHandle`、`StreamStats` 与热切分辨率原子回滚 |
| **`colorimetry_and_limits_demo`** | `cargo run --example colorimetry_and_limits_demo -p rustcv-camera` | `BT.601`/`BT.709`/`BT.2020` 色彩矩阵、`FrameDecodeLimits`、MJPEG 缺 DHT 自动修复 |
| **`list_cameras`** | `cargo run --example list_cameras -p rustcv` | 设备发现、系统相机权限检查、USB `bus_info` 拓扑与原生模式列表 |
| **`camera_controls_demo`** | `cargo run --example camera_controls_demo -p rustcv` | `open_by_id()` 与同步硬件控制 `CameraControls`（曝光/增益/对焦/白平衡） |
| **`rustcv-doctor`** | `cargo install rustcv-doctor && rustcv-doctor` | 一键硬件体检与 3 秒实采帧率/抖动/丢帧诊断工具 |
| **`camera_demo`** | `cargo run --release --example camera_demo -p rustcv` | 真实摄像头 `max_fps()` 采集、HUD 渲染、480p ↔ 720p 热重载 |

```bash
# 运行全部单元测试、Golden Reference 与稳态 0 堆分配门禁测试
cargo test --workspace

# 运行 Criterion 性能基准测试（公开基线数据见 docs/BENCHMARKS.md）
cargo bench -p rustcv --bench imgproc
```

## 🏗️ 架构与工程文档

RustCV 采用**门面模式 (Facade Pattern)**，底层由 `rustcv-camera` 驱动，正面向通用视觉、具身智能机器人与异构边缘算力演进双插件化 HAL（`CameraBackend` + `AccelBackend`）。

- **架构与核心设计文档（`v0.5`）**：[`docs/ARCHITECTURE.md`](https://github.com/RustCV/RustCV/blob/main/docs/ARCHITECTURE.md)（内存模型、定点 SIMD 推导、共享线程池、融合 AI 预处理与 DLPack v1.0 架构详述）
- **官方 Python 绑定（`rustcv-python`）**：[`github.com/RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)（零拷贝 NumPy / CPU DLPack v1.0 互通与 `rustcv.cv2` OpenCV 兼容层）
- **硬件兼容清单（HCL）**：[`docs/HCL.md`](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md)
- **跨平台真机测试报告（`v0.5.0`）**：[`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md)（Linux `x86_64`、macOS `aarch64`/`x86_64`、Windows `x86_64` 四平台实机压测与热插拔恢复报告；历史归档：[`v0.4.0`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md)）
- **性能基准（`v0.5` SIMD 与并行 vs. OpenCV `5.1` 及 `v0.3` 标量基线）**：[`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)
- **OpenCV → RustCV 迁移速查表**：[`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)
- **演进路线图（`v0.5.0` → `v1.0.0` LTS）**：[`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md)
- **38 项商业/产品级工程标准**：[`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)
- **近期迭代实施计划**：[`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
- **更新日志与迁移指南**：[`CHANGELOG.md`](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md)
- **安全披露策略**：[`SECURITY.md`](https://github.com/RustCV/RustCV/blob/main/SECURITY.md)

## 🤝 贡献 (Contributing)

欢迎任何形式的贡献！无论是提交硬件兼容报告、补全 Golden Reference 测试，还是实现全新视觉算子，都非常欢迎参与。

## 📄 许可证 (License)

本项目采用以下双协议开源，使用者可任选其一：

- Apache License, Version 2.0（详见 [`LICENSE-APACHE`](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) 或 http://www.apache.org/licenses/LICENSE-2.0）
- MIT 协议（详见 [`LICENSE-MIT`](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT) 或 http://opensource.org/licenses/MIT）

### 贡献条款 (Contribution)

除非您明确另作说明，您有意向本项目提交的任何贡献（按 Apache-2.0 协议第 5 条定义），均默认按上述 `MIT OR Apache-2.0` 双协议授权，不附加任何额外条款或条件。

---

<div align="center">
    Built with ❤️ in Rust · <a href="https://rustcv.org/zh/">rustcv.org</a>
</div>
