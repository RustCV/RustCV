<div align="center">
  <br />
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-lockup-light.svg" />
    <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-lockup-light.svg" alt="RustCV" width="420" />
  </picture>
  <br />
  <br />

  [English](https://github.com/RustCV/RustCV/blob/main/README.md) | 简体中文

  ### 纯 Rust 编写的计算机视觉与摄像头采集库

  [![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
  [![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
  [![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-orange)](#安装)
  [![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Android%20%7C%20WASM-blue)](#平台支持)
  [![WebAssembly](https://img.shields.io/badge/WebAssembly-SIMD128-654FF0)](https://rustcv.org)
  [![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#参与贡献与许可证)

  [官网与在线演示 (rustcv.org)](https://rustcv.org) · [基准测试](#基准测试) · [硬件兼容性](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · [路线图](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · [Discord](https://discord.gg/HkskXFgWAE)
</div>

---

## 简介

**RustCV** 让你用纯 Rust 完成摄像头与视频文件采集、图像处理和 AI 模型输入张量预处理——无需安装外部 C++ 视觉库或 FFmpeg。

- **Cargo 直接构建**：在 `Cargo.toml` 中添加 `rustcv`，即可在 Linux、macOS、Windows、Android 或 WebAssembly 上原生编译。
- **可预测的帧循环**：核心图像算子提供 `*_into` 接口以复用预分配缓冲区，让稳态处理循环避免每帧堆内存分配。
- **CPU 硬件加速**：自动启用 SIMD 加速（x86_64 AVX2、ARM64 NEON、WASM SIMD128），并可选开启受控的多核并行（`--features parallel`）。
- **从边缘设备到浏览器按需裁剪**：关闭桌面特性即可构建精简的无头版本或 WebAssembly（`SIMD128`）模块，也可使用官方 Python 包（`rustcv-python`）。

## 能做什么

- **摄像头采集与视频文件**：枚举设备、检查系统摄像头权限、调节曝光/对焦/白平衡，通过各平台原生后端（以及可选的用户态 USB/UVC 或 Linux `libcamera`）采集实时画面，并支持读写 AVI、MP4 和图像序列文件（`--features video-io`）。
- **图像处理与分析**：读写 PNG、JPEG 与 BMP 图像（含 16 位 PNG 及 EXIF 自动方向校正），支持色彩空间转换、缩放、等比填充（letterbox）、旋转、仿射/透视变换、模糊、边缘检测（Sobel/Canny）、阈值分割、局部对比度增强（CLAHE）、形态学操作、轮廓与连通域分析、模板匹配、镜头畸变校正，以及图形和文字绘制。
- **AI 与模型预处理**：将等比填充（letterbox）/缩放、色彩转换、归一化与 HWC 到 CHW 排布转换（`F32` 或 `F16`）融合到单次遍历中，并通过 CPU DLPack v1.0 或 `ndarray` 零拷贝共享缓冲区。
- **硬件诊断与无相机测试**：使用 `rustcv-doctor` 检查系统摄像头能力与帧抖动；使用 `rustcv-simulation` 在没有物理摄像头的 CI 环境中测试采集流水线。

## 安装

需要 **Rust 1.88+**。在 `Cargo.toml` 中添加 `rustcv`：

```toml
[dependencies]
# 默认桌面配置（摄像头采集 + 预览窗口 + 图像编解码）
rustcv = "0.5"

# 多核并行加速 + ndarray 视图 + 视频文件读写 + 用户态 USB/UVC
# rustcv = { version = "0.5", features = ["parallel", "ndarray", "video-io", "uvc"] }

# 精简无头采集（不含 GUI 窗口和图像编解码）
# rustcv = { version = "0.5", default-features = false, features = ["camera"] }

# WebAssembly / 仅核心图像处理
# rustcv = { version = "0.5", default-features = false }
```

Python 用户可通过 `pip install rustcv` 安装官方绑定（详见 [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)）。

| 特性（Feature） | 默认开启 | 说明 |
| :--- | :---: | :--- |
| `camera` | 是 | 实时摄像头采集（`VideoCapture`、`Camera`、设备枚举与参数控制）。 |
| `highgui` | 是 | 跨平台桌面预览窗口（`imshow`、`wait_key`）。 |
| `imgcodecs` | 是 | PNG、JPEG、BMP 文件与内存编解码（支持 16 位 PNG 与 EXIF 方向）。 |
| `parallel` | 否 | 面向图像处理与摄像头解码的可选受控多核 CPU 加速。 |
| `ndarray` | 否 | 在 `Mat` 缓冲区上提供零拷贝的 `ndarray` 3D/4D 张量视图。 |
| `video-io` | 否 | 视频文件与图像序列读写（`AVI`、`MP4` 及压缩包直通；自动开启 `camera` 和 `imgcodecs`）。 |
| `uvc` | 否 | 基于 `nusb` 的纯 Rust 用户态 USB/UVC 摄像头后端（自动开启 `camera`）。 |
| `libcamera` | 否 | 面向 ISP 和 MIPI CSI-2 摄像头的实验性 Linux `libcamera` 后端（自动开启 `camera`）。 |
| `ttf-font` | 否 | 支持加载 TrueType/OpenType 字体进行自定义文字绘制（`put_text_with_font`）。 |
| `turbojpeg` | 否 | 可选的 `libjpeg-turbo` MJPEG 解码器（默认已使用纯 Rust JPEG 解码；自动开启 `camera`）。 |
| `tracing` | 否 | 转发来自 `rustcv-camera` 的结构化 `tracing` 诊断日志（自动开启 `camera`）。 |

## 使用

### 1. 采集并预览实时摄像头画面

```rust
use rustcv::{highgui, imgproc, prelude::*, CameraConfig};

fn main() -> rustcv::Result<()> {
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;
    let mut frame = Mat::empty();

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
        imgproc::put_text(
            &mut frame,
            &format!("{}x{}", frame.cols, frame.rows),
            imgproc::Point::new(10, 30),
            1.0,
            imgproc::Scalar::new(0, 0, 255),
        );

        highgui::imshow("RustCV Camera", &frame)?;
        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            break; // 按 ESC 或 'q' 退出
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

带实时帧率显示和 `480p ↔ 720p` 分辨率切换的完整示例见 [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs)。

| 640×480 实时采集 | 1280×720 实时采集 |
| :---: | :---: |
| ![RustCV Camera 640x480](https://github.com/user-attachments/assets/bc2f355c-61eb-459c-86b5-756720ec8a48) | ![RustCV Camera 1280x720](https://github.com/user-attachments/assets/bcc37be4-0ae6-41b8-a164-f3cb9d34db9a) |

### 2. 复用缓冲区进行图像处理

```rust
use rustcv::imgcodecs;
use rustcv::imgproc::{self, BlurKernel, ColorConversionCode};
use rustcv::prelude::*;

fn main() -> rustcv::Result<()> {
    let src = imgcodecs::imread("input.jpg")?;
    let (mut gray, mut blurred, mut edges) = (Mat::empty(), Mat::empty(), Mat::empty());
    let mut scratch = ScratchBuf::new();

    imgproc::cvt_color_into(&src, &mut gray, ColorConversionCode::BgrToGray)?;
    imgproc::gaussian_blur_into(&gray, &mut blurred, BlurKernel::Size5, &mut scratch)?;
    imgproc::canny_into(&blurred, &mut edges, 40, 120, &mut scratch)?;

    imgcodecs::imwrite("edges.png", &edges)?;
    Ok(())
}
```

### 3. 准备 AI 模型输入张量（YOLOv8 F16 + DLPack）

```rust
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::prelude::*;

fn main() -> rustcv::Result<()> {
    let frame = Mat::try_new(720, 1280, 3)?;
    let mut tensor = Mat::empty();
    let cfg = BlobConfig::yolov8(640, 640).with_elem_type(ElementType::F16);

    let _letterbox = blob_from_image_into(&frame, &mut tensor, &cfg)?;
    let _dlpack = tensor.as_dlpack_view(true)?; // [1, 3, 640, 640] CPU 张量
    Ok(())
}
```

读取视频文件可使用 `VideoCapture::from_file("clip.mp4")?`（需开启 `--features video-io`）；需要直接访问驱动原始帧时可使用 `Camera::open_with(0, config)?`。

## 平台支持

| 平台 | 原生采集后端 | 可选采集后端 | CPU 加速 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Linux**（`x86_64`、`aarch64`、`riscv64`） | V4L2 | `uvc`、`libcamera` | AVX2、NEON、标量 | 稳定 |
| **macOS**（`aarch64`、`x86_64`） | AVFoundation | `uvc` | NEON、AVX2 | 稳定 |
| **Windows**（`x86_64`） | Media Foundation | `uvc` | AVX2 | 稳定 |
| **Android**（`API 24+`） | Camera2 NDK | — | NEON、AVX2 | 已支持 |
| **WebAssembly**（`wasm32-unknown-unknown`） | —（仅图像核心） | — | WASM SIMD128 | 稳定 |

## 基准测试

以下数据均在 **Apple M4（10 逻辑 CPU，macOS 26.5.2）** 上使用 `--warmup 20 --iters 100`、`--features parallel`、相同输入帧及预分配输出缓冲区实测，对比对象为原生 **C++ OpenCV `5.1.0`**（`clang++ -O3`）和 **Python `cv2 5.1.0` + `NumPy 2.6.0`**。

在全部 **22 组测试项**（`640×480` 与 `1280×720`）中：
- **10 线程**：对比 C++ OpenCV 有 **`22 / 22`** 项耗时更短（`1.03×`–`14.68×`），对比 Python `cv2` 有 **`22 / 22`** 项耗时更短（`1.17×`–`14.11×`）。
- **1 线程**：对比 C++ OpenCV 有 **`16 / 22`** 项耗时更短（其余 6 项在 `0.79×`–`0.94×` 之间）。

代表性 **`1280×720`** 数据（耗时越低越好；比值 `> 1.00×` 表示 RustCV 耗时更短）：

| 算子 | RustCV (1T) | OpenCV C++ (1T) | 1T 比值 | RustCV (10T) | OpenCV C++ (10T) | 10T 比值 | vs. Python `cv2` (10T) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | 40.6 µs | 92.0 µs | 2.27× | 12.8 µs | 32.7 µs | 2.56× | 4.45× |
| `cvt_color` (`BGR → HSV`) | 513.5 µs | 627.6 µs | 1.22× | 91.8 µs | 154.0 µs | 1.68× | 1.96× |
| `resize` (`Bilinear → 640×640`) | 91.8 µs | 131.6 µs | 1.43× | 34.3 µs | 60.3 µs | 1.76× | 2.88× |
| `warp_affine` (`25° Bilinear`) | 876.4 µs | 1.28 ms | 1.46× | 221.0 µs | 244.9 µs | 1.11× | 1.17× |
| `gaussian_blur` (`5×5 BGR`) | 314.5 µs | 280.5 µs | 0.89× | 66.8 µs | 76.6 µs | 1.15× | 1.70× |
| `pyr_down` (`5×5 BGR`) | 199.9 µs | 188.0 µs | 0.94× | 49.2 µs | 50.9 µs | 1.03× | 2.00× |
| `sobel` (`3×3 L1 Gray`) | 135.0 µs | 460.2 µs | 3.41× | 32.2 µs | 472.1 µs | 14.68× | 14.11× |
| `equalize_hist` (`Gray`) | 245.2 µs | 497.3 µs | 2.03× | 77.1 µs | 556.8 µs | 7.22× | 8.59× |
| `YOLOv8 F16` (`Letterbox+CHW`) | 266.0 µs | 405.8 µs | 1.53× | 64.7 µs | 329.1 µs | 5.09× | 7.76× |
| `blobFromImage F32` (`640×640`) | 407.7 µs | 622.8 µs | 1.53× | 85.6 µs | 573.5 µs | 6.70× | 3.70× |

本地复现命令：

```bash
python3 tools/bench-opencv/run_compare.py --warmup 20 --iters 100
```

完整的 `640×480` 数据、Linux `x86_64` 测试结果与测试方法见 [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)。

## 示例、诊断与文档

`rustcv/examples/` 中的 19 个示例有 18 个无需摄像头硬件即可运行：

```bash
cargo run --example filter_edges_demo -p rustcv              # 模糊、边缘检测、阈值与 CLAHE
cargo run --features video-io --example video_io_demo -p rustcv  # AVI/MP4/图像序列读写
cargo run --release --example camera_demo -p rustcv          # 实时摄像头预览与分辨率切换
cargo run -p rustcv-doctor --features uvc -- --backend native # 硬件能力与帧抖动诊断
cargo test --workspace --features parallel && cargo test -p rustcv --test zero_alloc --features parallel,ndarray,video-io
```

相关文档：
- [架构说明](https://github.com/RustCV/RustCV/blob/main/docs/ARCHITECTURE.md) · [基准测试](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) · [OpenCV 迁移指南](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)
- [硬件兼容性](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · [路线图](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · [更新日志](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md) · [安全策略](https://github.com/RustCV/RustCV/blob/main/SECURITY.md)
- [Python 绑定（`RustCV/rustcv-python`）](https://github.com/RustCV/rustcv-python)

## 参与贡献与许可证

欢迎提交问题反馈、硬件兼容性测试报告、文档改进与 Pull Request。

本项目采用双重许可，你可任选其一：[Apache License, Version 2.0](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) 或 [MIT License](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT)。

---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" />
    <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" alt="RustCV Mark" width="36" height="36" />
  </picture>
  <br />
  <a href="https://rustcv.org">rustcv.org</a>
</div>
