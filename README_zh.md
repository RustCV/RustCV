<div align="center">
 <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/logo.png" alt="RustCV Logo" width="200" height="auto" />

# 📷 RustCV

[English](https://github.com/RustCV/RustCV/blob/main/README.md) | 简体中文

### RustCV：用现代 Rust 重新定义的 OpenCV 兼容视觉处理框架

[![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
[![Platform Linux](https://img.shields.io/badge/platform-Linux-blue)](#)
[![Platform macOS](https://img.shields.io/badge/platform-macOS-lightgrey)](#)
[![Platform Windows](https://img.shields.io/badge/platform-Windows-blueviolet)](#)
[![License](https://img.shields.io/badge/license-MIT-yellow)](https://github.com/RustCV/RustCV/blob/main/LICENSE)
[![Rust](https://img.shields.io/badge/rust-edition%202021-orange)](https://www.rust-lang.org/)

🔗 [加入Discord社区](https://discord.gg/HkskXFgWAE)

**RustCV 是 OpenCV 在 Rust 时代的精神续作。**
它提供了一个统一的门面层（Facade），让你用最熟悉的 API 风格，享受 Rust 带来的内存安全与零拷贝高性能。

</div>

---

## 📖 简介 (Introduction)

**RustCV** 旨在解决 Rust 生态中机器视觉库碎片化的问题。它不是简单的 FFI 绑定，而是从零构建的纯 Rust 实现。

- **对标 OpenCV**：提供 `VideoCapture`, `Mat`, `imshow` 等经典 API，极大降低迁移成本。
- **零开销同步引擎**：底层直接基于 `rustcv-camera` 零拷贝采集引擎，无隐藏异步运行时或跨线程帧拷贝开销。
- **开箱即用**：编译期自动按 `target_os` 选中对应原生驱动（`V4L2`、`AVFoundation`、`MediaFoundation`），真正做到“零配置跨平台”。

## ✨ 核心特性 (Key Features)

- 🦀 **Rust Native**: 纯 Rust 编写，无 C++ 依赖地狱。
- ⚡ **极致性能**:
  - **零拷贝采集**：`rustcv-camera` 直接借用硬件/mmap 缓冲区并通过编译期生命周期保障安全，`Mat` 内存跨帧复用（首帧之后热循环零堆分配）。
  - **Stride 感知解码器**：完整支持 `YUYV`、`NV12`、`BGRA32`、`RGB24`、`BGR24` 以及 `MJPEG`（跨帧复用 `turbojpeg::Decompressor`，未开启时自动回退至纯 Rust `jpeg-decoder`）。
- 🎨 **全平台原生驱动体系**:
  - **Linux**: 直接 `V4L2` ioctl + mmap 环形缓冲区。
  - **macOS**: 原生 `AVFoundation` Objective-C 桥接（`32BGRA` + Accelerate `vImage` 硬件缩放）。
  - **Windows**: 原生同步 `MediaFoundation` (MSMF) 驱动集成。
- 🛠️ **动态热重载与强类型**: 拒绝魔法数字，提供 `cap.set_resolution(1280, 720)` 等强类型 API，支持在不丢失摄像头句柄的情况下热切换硬件分辨率。

## 🖥️ 平台支持 (Platform Support)

本项目现已完成三大主流桌面操作系统的核心底层驱动适配：

| 平台        | 后端技术         | 状态        | 核心能力                                                                                       |
| :---------- | :--------------- | :---------- | :--------------------------------------------------------------------------------------------- |
| **Linux**   | **V4L2**         | 🟢 稳定支持 | 直接 `ioctl` + `mmap` 零拷贝采集，YUYV/NV12/MJPEG 解码，自动防低光照降帧，动态分辨率热重载。     |
| **macOS**   | **AVFoundation** | 🟢 稳定支持 | 薄 Objective-C 桥接，`32BGRA` 输出，Accelerate `vImage` 硬件缩放，动态分辨率热重载。             |
| **Windows** | **MSMF**         | 🟢 稳定支持 | 纯同步 Media Foundation（`YUYV`/`NV12`/`BGRA32`/`MJPEG`），2D Stride 拷贝与动态分辨率热重载。   |

## 📦 安装 (Installation)

在你的 `Cargo.toml` 中添加依赖：

```toml
[dependencies]
rustcv = "0.2"

# 可选：如果希望启用高速硬件级别的 JPEG 解码
# rustcv = { version = "0.2", features = ["turbojpeg"] }
```

> **注意：** `rustcv-camera` 会在编译期根据 `target_os` 自动编译对应的原生后端（`V4L2` / `AVFoundation` / `MediaFoundation`），无需任何手动 feature 配置即可跨平台编译通过！

## 🚀 快速开始 (Quick Start)

这是最激动人心的部分。看看代码是多么简洁，以下是一个具备**动态分辨率热切换**与**帧率检测**的完整实战用例：

```rust
use anyhow::Result;
use rustcv::{
    highgui,    // 窗口与事件循环
    imgproc,    // 图像处理与绘图原语
    prelude::*, // 自动引入 VideoCapture, Mat 等核心组件
};
use std::time::Instant;

fn main() -> Result<()> {
    // 1. 打开默认摄像头 (索引 0)
    println!("Opening camera...");
    let mut cap = VideoCapture::new(0)?;

    // 2. 配置初始分辨率 (同步阻塞调用，确保硬件完成重置)
    cap.set_resolution(640, 480)?;
    
    // 预分配用于承载图像帧的内存矩阵
    let mut frame = Mat::empty();
    let mut high_res_mode = false;

    // 帧率统计器
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle resolution. Press ESC to exit.");

    // 3. 经典 OpenCV 风格的主循环读取
    while cap.read(&mut frame)? {
        if frame.is_empty() { continue; }

        // --- 图像处理 (零拷贝/In-place 修改) ---
        // 绘制一个静态追踪框
        imgproc::rectangle(
            &mut frame,
            imgproc::Rect::new(200, 150, 240, 240),
            imgproc::Scalar::new(0, 255, 0), // 绿色 (BGR)
            2,
        );

        // 每十帧更新一次计算出的 FPS
        frame_count += 1;
        if frame_count % 10 == 0 {
            fps = 10.0 / last_time.elapsed().as_secs_f64();
            last_time = Instant::now();
            frame_count = 0;
        }

        // 渲染 HUD 文字（红色）
        let hud_text = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &hud_text,
            imgproc::Point::new(10, 30),
            1.0, 
            imgproc::Scalar::new(0, 0, 255), 
        );

        // --- 跨平台窗口显示 ---
        highgui::imshow("RustCV Camera Pipeline", &frame)?;

        // --- 键盘事件与动态控制 ---
        let key = highgui::wait_key(1)?;
        if key == 27 { // ESC 键退出
            break;
        }

        // 按下空格键：动态修改硬件采集分辨率（热重载底层硬件管道）
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            println!("🔄 Hot Reloading hardware resolution to {}x{}...", w, h);
            
            if let Err(e) = cap.set_resolution(w, h) {
                eprintln!("❌ Failed to reload: {}", e);
            }
        }
    }

    // 4. 清理资源 (底层管线会自动妥善 Drop，手动调用更加规范)
    highgui::destroy_all_windows()?;
    Ok(())
}
```

运行示例：

```bash
cargo run --example camera_demo -p rustcv
```

### 零拷贝原生 Rust API

如果你不需要自动解码为 BGR、希望直接零拷贝访问底层采集缓冲区，可以直接使用 `rustcv::Camera`（由 `rustcv-camera` 重导出）：

```rust
use rustcv::Camera;

let mut cam = Camera::open(0)?;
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

![RustCV Camera](https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/demo.png)

## 🧪 无硬件测试与仿真 (Testing & Simulation)

仓库内置 `rustcv-simulation` 模拟帧源，支持在无物理摄像头的 CI 环境中完整验证 `VideoCapture` → 带 Stride Padding 的像素解码 → `Mat` → `imgproc` → `highgui` / `imgcodecs` 端到端管线：

```bash
cargo test --workspace --lib
```

## 🏗️ 架构 (Architecture)

RustCV 采用**门面模式 (Facade Pattern)** 设计，底层模块化，上层统一化。它会在编译期根据操作系统的宏来强制包含正确的实现后端，从而确保多平台下的绝对可靠性。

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

## 🤝 贡献 (Contributing)

我们欢迎任何形式的贡献！无论是提交 Issue、补全代码测试，还是移植全新的视觉算法，都非常欢迎！

1.  Fork 本仓库
2.  创建你的 Feature 分支 (`git checkout -b feature/AmazingFeature`)
3.  提交更改 (`git commit -m 'Add some AmazingFeature'`)
4.  推送到分支 (`git push origin feature/AmazingFeature`)
5.  提交 Pull Request

## 📄 许可证 (License)

Distributed under the MIT License. See [`LICENSE`](https://github.com/RustCV/RustCV/blob/main/LICENSE) for more information.

---

<div align="center">
    Build with ❤️ in Rust
</div>
