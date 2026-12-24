<div align="center">
 <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/logo.png" alt="RustCV Logo" width="200" height="auto" />

# 📷 RustCV

English | [简体中文](https://github.com/RustCV/RustCV/blob/main/README_zh.md)

### RustCV: A Modern, OpenCV-Compatible Vision Framework for the Rust Era

[![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
[![Platform Linux](https://img.shields.io/badge/platform-Linux-blue)](#)
[![Platform macOS](https://img.shields.io/badge/platform-macOS-lightgrey)](#)
[![Platform Windows](https://img.shields.io/badge/platform-Windows-blueviolet)](#)
[![License](https://img.shields.io/badge/license-MIT-yellow)](https://github.com/RustCV/RustCV/blob/main/LICENSE)
[![Rust](https://img.shields.io/badge/rust-edition%202021-orange)](https://www.rust-lang.org/)

🔗 [Join the Discord](https://discord.gg/HkskXFgWAE)

**RustCV is the spiritual successor to OpenCV in the Rust ecosystem.**
It provides a unified Facade layer, allowing you to enjoy Rust's memory safety and zero-copy performance using the familiar classical API style.

</div>

---

## 📖 Introduction

**RustCV** is a high-performance, native Rust computer vision library aimed at solving ecosystem fragmentation. It is *not* a simple FFI binding, but a ground-up pure Rust implementation.

- **OpenCV Parity**: Provides familiar APIs such as `VideoCapture`, `Mat`, and `imshow`, significantly reducing migration costs for developers coming from C++.
- **Zero-Overhead Synchronous Engine**: Powered directly by `rustcv-camera` with compile-time lifetime zero-copy frame access—no hidden async runtime or background channel copies.
- **Out-of-the-box**: Selects the native OS camera backend at compile time (`V4L2`, `AVFoundation`, `MediaFoundation`) with zero feature configuration required.

## ✨ Key Features

- **🦀 Rust Native**: Written entirely in Rust. Say goodbye to C++ shared library "dependency hell" and complex CMake configurations.
- **⚡ Extreme Performance**:
  - **Zero-Copy Capture**: `rustcv-camera` borrows directly from hardware/mmap buffers with compile-time lifetime safety and reusable `Mat` allocations (zero per-frame heap allocation after the first frame).
  - **Stride-Aware Decoders**: Supports `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and `MJPEG` (reusable `turbojpeg::Decompressor` with pure-Rust `jpeg-decoder` fallback).
- **🎨 Full Native Driver Architecture**:
  - **Linux**: Direct `V4L2` ioctl + mmap ring buffers.
  - **macOS**: Native `AVFoundation` Objective-C bridge (`32BGRA` + Accelerate `vImage` scaling).
  - **Windows**: Native synchronous `MediaFoundation` (MSMF) driver integration.
- **🛠️ Dynamic Hot-Reloading & Strong Types**: No more "magic numbers." Use ergonomic APIs like `cap.set_resolution(1280, 720)` to hot-swap hardware resolution on the fly without dropping camera handles.

## 🖥️ Platform Support

The project has successfully completed the core backend driver adaptation for all three major desktop operating systems:

| Platform    | Backend Technology | Status           | Core Capabilities                                                                                                       |
| :---------- | :----------------- | :--------------- | :---------------------------------------------------------------------------------------------------------------------- |
| **Linux**   | **V4L2**           | 🟢 Stable Support | Direct `ioctl` + `mmap` zero-copy capture, YUYV/NV12/MJPEG decoding, low-light FPS lock, dynamic resolution hot-reload. |
| **macOS**   | **AVFoundation**   | 🟢 Stable Support | Thin Objective-C bridge, `32BGRA` output, Accelerate `vImage` hardware scaling, dynamic resolution hot-reload.          |
| **Windows** | **MSMF**           | 🟢 Stable Support | Pure synchronous Media Foundation (`YUYV`/`NV12`/`BGRA32`/`MJPEG`), 2D stride copy, dynamic resolution hot-reload.      |

## 📦 Installation

Add RustCV to your `Cargo.toml`:

```toml
[dependencies]
rustcv = "0.2"

# Optional: Enable high-speed hardware-level JPEG decoding
# rustcv = { version = "0.2", features = ["turbojpeg"] }
```

> **Note:** `rustcv-camera` automatically compiles the native backend (`V4L2`, `AVFoundation`, or `MediaFoundation`) based on `target_os`. No manual feature configuration is required!

## 🚀 Quick Start

This is the most exciting part. See how clean the code is. Below is a complete, practical example featuring **dynamic resolution hot-reloading** and **FPS monitoring**:

```rust
use anyhow::Result;
use rustcv::{
    highgui,    // Windowing and Event Loop
    imgproc,    // Image Processing and Drawing Primitives
    prelude::*, // Auto-import VideoCapture, Mat, etc.
};
use std::time::Instant;

fn main() -> Result<()> {
    // 1. Open the default camera (index 0)
    println!("Opening camera...");
    let mut cap = VideoCapture::new(0)?;

    // 2. Configure initial hardware resolution (Synchronous blocking call)
    cap.set_resolution(640, 480)?;
    
    // Pre-allocate the memory matrix for image frames
    let mut frame = Mat::empty();
    let mut high_res_mode = false;

    // FPS Tracker
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle resolution. Press ESC to exit.");

    // 3. Classic OpenCV-style main read loop
    while cap.read(&mut frame)? {
        if frame.is_empty() { continue; }

        // --- Image Processing (Zero-Copy / In-place modification) ---
        // Draw a static tracking rectangle
        imgproc::rectangle(
            &mut frame,
            imgproc::Rect::new(200, 150, 240, 240),
            imgproc::Scalar::new(0, 255, 0), // Green (BGR)
            2,
        );

        // Update calculated FPS every 10 frames
        frame_count += 1;
        if frame_count % 10 == 0 {
            fps = 10.0 / last_time.elapsed().as_secs_f64();
            last_time = Instant::now();
            frame_count = 0;
        }

        // Render HUD Text (Red)
        let hud_text = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &hud_text,
            imgproc::Point::new(10, 30),
            1.0, 
            imgproc::Scalar::new(0, 0, 255), 
        );

        // --- Cross-Platform Window Display ---
        highgui::imshow("RustCV Camera Pipeline", &frame)?;

        // --- Keyboard Events & Dynamic Control ---
        let key = highgui::wait_key(1)?;
        if key == 27 { // ESC to exit
            break;
        }

        // Spacebar: Dynamically change hardware capture resolution (Hot reloading)
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            println!("🔄 Hot Reloading hardware resolution to {}x{}...", w, h);
            
            if let Err(e) = cap.set_resolution(w, h) {
                eprintln!("❌ Failed to reload: {}", e);
            }
        }
    }

    // 4. Cleanup resources (The underlying pipeline Drops automatically, explicit call is cleaner)
    highgui::destroy_all_windows()?;
    Ok(())
}
```

Run the example:

```bash
cargo run --example camera_demo -p rustcv
```

### Zero-Copy Native Rust API

When you need raw, allocation-free access to kernel/hardware buffers without automatic BGR decoding, use `rustcv::Camera` directly (re-exported from `rustcv-camera`):

```rust
use rustcv::Camera;

let mut cam = Camera::open(0)?;
while let Ok(frame) = cam.next_frame() {
    // Compile-time lifetime bound to `cam` — zero copy on Linux V4L2 mmap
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

## 🧪 Hardware-Free Testing & Simulation

RustCV ships with `rustcv-simulation`, allowing full end-to-end testing (`VideoCapture` → pixel decoding with stride padding → `Mat` → `imgproc` → `highgui` / `imgcodecs`) in CI without any physical camera attached:

```bash
cargo test --workspace --lib
```

## 🏗️ Architecture

RustCV is designed around the **Facade Pattern**. The backend is highly modular while the frontend remains completely unified. It enforces the inclusion of the correct implementation backend at compile time using OS macros, ensuring absolute reliability across multiple platforms.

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

    Sim[Crate: rustcv-simulation] -. "Hardware-free Testing" .-> API

    style User fill:#f9f,stroke:#333,stroke-width:2px
    style RustCV fill:#bbf,stroke:#333,stroke-width:2px
```

## 🤝 Contributing

We welcome all forms of contribution! Whether it's reporting an Issue, completing code tests, or porting entirely new vision algorithms, you are very welcome!

1. Fork the repository.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

## 📄 License

Distributed under the MIT License. See [`LICENSE`](https://github.com/RustCV/RustCV/blob/main/LICENSE) for more information.

---

<div align="center">
    Build with ❤️ in Rust
</div>
