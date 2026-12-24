<div align="center">
 <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/logo.png" alt="RustCV Logo" width="200" height="auto" />

# 📷 RustCV

[English](https://github.com/RustCV/RustCV/blob/main/README.md) | 简体中文

### RustCV：用现代 Rust 重新定义的 OpenCV 兼容视觉处理框架

[![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
[![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
[![Platform Linux](https://img.shields.io/badge/platform-Linux-blue)](#)
[![Platform macOS](https://img.shields.io/badge/platform-macOS-lightgrey)](#)
[![Platform Windows](https://img.shields.io/badge/platform-Windows-blueviolet)](#)
[![WASM](https://img.shields.io/badge/wasm32-supported-654FF0)](https://rustcv.org/zh/)
[![License](https://img.shields.io/badge/license-MIT-yellow)](https://github.com/RustCV/RustCV/blob/main/LICENSE)

🌐 [官方网站与浏览器 WASM 实时体验 (rustcv.org)](https://rustcv.org/zh/) · 🗺️ [路线图](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · 📋 [产品级标准](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md) · 💬 [Discord 社区](https://discord.gg/HkskXFgWAE)

**RustCV 是 OpenCV 在 Rust 时代的精神续作。**
它提供了一个统一的门面层（Facade），让你用最熟悉的 API 风格，享受 Rust 带来的内存安全与零拷贝高性能。

</div>

---

## 📖 简介 (Introduction)

**RustCV** 旨在解决 Rust 生态中机器视觉库碎片化的问题，面向通用计算机视觉、WebAssembly 与具身智能机器人场景。它不是简单的 FFI 绑定，而是从零构建的纯 Rust 实现。

- **对标 OpenCV**：提供 `VideoCapture`、`Mat`、`imshow` 等经典 API，极大降低迁移成本。
- **零开销同步引擎**：底层直接基于 `rustcv-camera` 零拷贝采集引擎，无隐藏异步运行时或跨线程帧拷贝开销。
- **开箱即用**：编译期自动按 `target_os` 选中对应原生驱动（`V4L2`、`AVFoundation`、`MediaFoundation`），同时支持将 `Mat` / `imgproc` / `imgcodecs` 编译至 `wasm32-unknown-unknown`。

## ✨ 核心特性 (Key Features)

- 🦀 **Rust Native**：纯 Rust 编写，无 C++ 依赖地狱。
- ⚡ **极致性能**：
  - **零拷贝采集**：`rustcv-camera` 直接借用硬件/mmap 缓冲区并通过编译期生命周期保障安全，`Mat` 内存跨帧复用（首帧之后热循环零堆分配）。
  - **灵活帧率策略**：`Camera::open(0)` 默认采用稳健的 `30fps`（兼顾弱光画质与多摄 USB 带宽），同时提供 `CameraConfig::new().max_fps()` 一键解锁目标分辨率下的硬件最高帧率（如 60fps+）。
  - **Stride 感知解码器**：完整支持 `YUYV`、`NV12`、`BGRA32`、`RGB24`、`BGR24` 以及 `MJPEG`（跨帧复用 `turbojpeg::Decompressor`，未开启时自动回退至纯 Rust `jpeg-decoder`）。
- 🎨 **全平台原生驱动体系**：
  - **Linux**：直接 `V4L2` `ioctl` + `mmap` 环形缓冲区（无 `libv4l` C 库依赖）。
  - **macOS**：原生 `AVFoundation` Objective-C 桥接，直接精选原生 `activeFormat` 并精确协商 UVC 离散帧率（分辨率匹配时零缩放开销，不匹配时回退至 Accelerate `vImage` 硬件缩放）。
  - **Windows**：原生同步 `MediaFoundation` (MSMF) 驱动集成，完整支持 2D Stride 拷贝。
  - **WebAssembly**：`Mat`、`imgproc`、`imgcodecs` 可编译为约 47 KB 的 WASM 模块，驱动官网 [rustcv.org](https://rustcv.org/zh/) 的 7 算子浏览器实时体验。
- 🛠️ **动态热重载与强类型**：拒绝魔法数字，提供 `cap.set_resolution(1280, 720)` 等强类型 API，支持在不丢失摄像头句柄的情况下热切换硬件分辨率并保留原有帧率策略。

## 🖥️ 平台支持 (Platform Support)

| 平台        | 后端技术            | 状态        | 核心能力                                                                                               |
| :---------- | :------------------ | :---------- | :----------------------------------------------------------------------------------------------------- |
| **Linux**   | **V4L2**            | 🟢 稳定支持 | 直接 `ioctl` + `mmap` 零拷贝采集，YUYV/NV12/MJPEG 解码，防低光降帧，`max_fps()`，动态分辨率热重载。     |
| **macOS**   | **AVFoundation**    | 🟢 稳定支持 | 薄 ObjC 桥接，原生 `activeFormat` 与 UVC 离散帧率协商，`max_fps()`，`vImage` 回退缩放，动态热重载。     |
| **Windows** | **MSMF**            | 🟢 稳定支持 | 纯同步 Media Foundation（`YUYV`/`NV12`/`BGRA32`/`MJPEG`），2D Stride 拷贝，`max_fps()`，动态热重载。   |
| **Web**     | **WASM (`wasm32`)** | 🟢 已支持   | 纯 Rust `Mat`、`imgproc`、`imgcodecs` 原生支持 `wasm32-unknown-unknown`（[在线体验](https://rustcv.org/zh/)）。 |

## 📦 安装 (Installation)

在你的 `Cargo.toml` 中添加依赖：

```toml
[dependencies]
rustcv = "0.2"

# 可选：如果希望启用高速 SIMD TurboJPEG 解码
# rustcv = { version = "0.2", features = ["turbojpeg"] }
```

> **注意：** `rustcv-camera` 会在编译期根据 `target_os` 自动编译对应的原生后端（`V4L2` / `AVFoundation` / `MediaFoundation`），无需任何手动 feature 配置即可跨平台编译通过！

## 🚀 快速开始 (Quick Start)

以下是一个具备 **最高硬件帧率采集（`max_fps`）**、**动态分辨率热切换（480p ↔ 720p）** 与 **原地帧率 HUD 绘制** 的完整实战用例（与 [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs) 保持一致）：

```rust
use anyhow::Result;
use rustcv::{
    highgui,    // 窗口与事件循环
    imgproc,    // 图像处理与绘图原语
    prelude::*, // 自动引入 VideoCapture, Mat 等核心组件
    CameraConfig,
};
use std::time::Instant;

fn main() -> Result<()> {
    // 1. 直接按 640x480 最高硬件帧率打开摄像头 (索引 0)
    //    （如需稳健 30fps 默认档，可改用 `.fps(30)` 或 `VideoCapture::new(0)`）
    println!("Opening camera (640x480 @ max FPS)...");
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    // 2. 预分配空 Mat（首帧后自动复用内部缓冲，热循环零分配）
    let mut frame = Mat::empty();
    let mut high_res_mode = false;

    // 帧率统计器
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle 480p/720p, ESC or Q to exit.");

    // 3. 经典 OpenCV 风格的主循环读取
    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        // --- 图像处理 (零拷贝/In-place 原地修改) ---
        imgproc::rectangle(
            &mut frame,
            imgproc::Rect::new(200, 150, 240, 240),
            imgproc::Scalar::new(0, 255, 0), // 绿色 (BGR)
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
            imgproc::Scalar::new(0, 0, 255), // 红色 (BGR)
        );

        // --- 跨平台窗口显示 ---
        highgui::imshow("RustCV Camera", &frame)?;

        // --- 键盘事件与动态控制 ---
        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            // ESC 或 Q 键退出
            break;
        }

        // 按下空格键：在 640x480 与 1280x720 之间动态热切换（自动保留 max_fps 策略）
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            println!("Hot reloading resolution to {}x{}...", w, h);

            if let Err(e) = cap.set_resolution(w, h) {
                eprintln!("Failed to reload: {}", e);
            }
        }
    }

    // 4. 清理资源
    highgui::destroy_all_windows()?;
    Ok(())
}
```

使用 release 模式运行示例：

```bash
cargo run --release --example camera_demo -p rustcv
```

### 桌面端实拍效果（480p 与 720p 热重载对比）

| 640×480 实时管线 | 1280×720 热重载（`max_fps`） |
| :---: | :---: |
| ![RustCV Camera 640x480](https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/demo.png) | ![RustCV Camera 1280x720](https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/1280x720.png) |

### 零拷贝原生 Rust API

如果你不需要自动解码为 BGR、希望直接零拷贝访问底层采集缓冲区，可以直接使用 `rustcv::Camera`（由 `rustcv-camera` 重导出）：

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

## 🧪 无硬件测试与仿真 (Testing & Simulation)

仓库内置 `rustcv-simulation` 模拟帧源，支持在无物理摄像头的 CI 环境中完整验证 `VideoCapture` → 带 Stride Padding 的像素解码 → `Mat` → `imgproc` → `highgui` / `imgcodecs` 端到端管线：

```bash
# 运行全部单元测试与端到端仿真测试
cargo test --workspace --lib

# 运行独立的无硬件仿真演示示例
cargo run --example simulation_demo -p rustcv
```

## 🏗️ 架构与路线图 (Architecture & Roadmap)

RustCV 采用**门面模式 (Facade Pattern)**，底层由 `rustcv-camera` 驱动，并正面向通用视觉、具身智能机器人与异构边缘算力演进双插件化 HAL（`CameraBackend` + `AccelBackend`）。

```mermaid
graph TD
    User[User Application] --> RustCV[Crate: rustcv]

    subgraph "RustCV Facade"
        API[VideoCapture / imgproc / highgui / imgcodecs]
        Mat[Mat Owned/Strided]
    end

    RustCV --> API
    API --> Engine[Crate: rustcv-camera]

    subgraph "rustcv-camera (Compile-Time OS Gates)"
        V4L2[Linux: V4L2 ioctl + mmap]
        AVF[macOS: AVFoundation + vImage]
        MSMF[Windows: MediaFoundation]
        Decode[Stride-Aware Decoders + TurboJPEG/Fallback]
    end

    Engine --> V4L2
    Engine --> AVF
    Engine --> MSMF
    Engine --> Decode

    Sim[Crate: rustcv-simulation] -. "无硬件端到端测试" .-> API

    style User fill:#f9f,stroke:#333,stroke-width:2px
    style RustCV fill:#bbf,stroke:#333,stroke-width:2px
```

- **演进路线图（`v0.3.0` → `v1.0.0` LTS）**：[`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md)
- **38 项产品级/商业级工程标准**：[`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)
- **近期迭代实施计划**：[`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
- **更新日志**：[`CHANGELOG.md`](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md)

## 🤝 贡献 (Contributing)

我们欢迎任何形式的贡献！无论是提交 Issue、补全代码测试，还是移植全新的视觉算法，都非常欢迎！

1. Fork 本仓库
2. 创建你的 Feature 分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 提交 Pull Request

## 📄 许可证 (License)

Distributed under the MIT License. See [`LICENSE`](https://github.com/RustCV/RustCV/blob/main/LICENSE) for more information.

---

<div align="center">
    Built with ❤️ in Rust · <a href="https://rustcv.org/zh/">rustcv.org</a>
</div>
