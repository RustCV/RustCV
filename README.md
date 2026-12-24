<div align="center">
 <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/logo.png" alt="RustCV Logo" width="200" height="auto" />

# 📷 RustCV

English | [简体中文](https://github.com/RustCV/RustCV/blob/main/README_zh.md)

### RustCV: A Modern, OpenCV-Compatible Vision Framework for the Rust Era

[![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
[![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
[![Platform Linux](https://img.shields.io/badge/platform-Linux-blue)](#)
[![Platform macOS](https://img.shields.io/badge/platform-macOS-lightgrey)](#)
[![Platform Windows](https://img.shields.io/badge/platform-Windows-blueviolet)](#)
[![WASM](https://img.shields.io/badge/wasm32-supported-654FF0)](https://rustcv.org)
[![License](https://img.shields.io/badge/license-MIT-yellow)](https://github.com/RustCV/RustCV/blob/main/LICENSE)

🌐 [Website & Live WASM Demo (rustcv.org)](https://rustcv.org) · 🗺️ [Roadmap](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · 📋 [Production Standards](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md) · 💬 [Discord](https://discord.gg/HkskXFgWAE)

**RustCV is the spiritual successor to OpenCV in the Rust ecosystem.**
It provides a unified Facade layer, allowing you to enjoy Rust's memory safety and zero-copy performance using the familiar classical API style.

</div>

---

## 📖 Introduction

**RustCV** is a high-performance, native Rust computer vision library aimed at solving ecosystem fragmentation across general computer vision, WebAssembly, and embodied AI robotics. It is *not* a simple FFI binding, but a ground-up pure Rust implementation.

- **OpenCV Parity**: Provides familiar APIs such as `VideoCapture`, `Mat`, and `imshow`, significantly reducing migration costs for developers coming from C++.
- **Zero-Overhead Synchronous Engine**: Powered directly by `rustcv-camera` with compile-time lifetime zero-copy frame access—no hidden async runtime or background channel copies.
- **Out-of-the-box**: Selects the native OS camera backend at compile time (`V4L2`, `AVFoundation`, `MediaFoundation`) with zero feature configuration required, and compiles `Mat` / `imgproc` / `imgcodecs` cleanly to `wasm32-unknown-unknown`.

## ✨ Key Features

- **🦀 Rust Native**: Written entirely in Rust. Say goodbye to C++ shared library "dependency hell" and complex CMake configurations.
- **⚡ Extreme Performance**:
  - **Zero-Copy Capture**: `rustcv-camera` borrows directly from hardware/mmap buffers with compile-time lifetime safety and reusable `Mat` allocations (zero per-frame heap allocation after the first frame).
  - **Explicit FPS Control**: Safe `30fps` default via `Camera::open(0)` for low-light and multi-camera USB stability, plus opt-in `CameraConfig::new().max_fps()` to unlock full hardware frame rates (e.g., 60fps+) at your target resolution.
  - **Stride-Aware Decoders**: Supports `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and `MJPEG` (reusable `turbojpeg::Decompressor` with pure-Rust `jpeg-decoder` fallback).
- **🎨 Full Native Driver Architecture**:
  - **Linux**: Direct `V4L2` `ioctl` + `mmap` ring buffers (no `libv4l` C dependency).
  - **macOS**: Native `AVFoundation` Objective-C bridge with direct `activeFormat` + UVC discrete FPS negotiation (`32BGRA`, zero scaling overhead when native resolution matches, Accelerate `vImage` fallback).
  - **Windows**: Native synchronous `MediaFoundation` (MSMF) driver integration with 2D stride copy.
  - **WebAssembly**: `Mat`, `imgproc`, and `imgcodecs` compile to a ~47 KB WASM bundle powering the live 7-operator browser demo at [rustcv.org](https://rustcv.org).
- **🛠️ Dynamic Hot-Reloading & Strong Types**: No more "magic numbers." Use ergonomic APIs like `cap.set_resolution(1280, 720)` to hot-swap hardware resolution on the fly while preserving your FPS/format policy.

## 🖥️ Platform Support

| Platform    | Backend Technology | Status           | Core Capabilities                                                                                                                      |
| :---------- | :----------------- | :--------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| **Linux**   | **V4L2**           | 🟢 Stable Support | Direct `ioctl` + `mmap` zero-copy capture, YUYV/NV12/MJPEG decoding, low-light FPS lock, `max_fps()`, dynamic resolution hot-reload.   |
| **macOS**   | **AVFoundation**   | 🟢 Stable Support | Thin ObjC bridge, native `activeFormat` & UVC discrete FPS negotiation, `max_fps()`, Accelerate `vImage` fallback, dynamic hot-reload. |
| **Windows** | **MSMF**           | 🟢 Stable Support | Pure synchronous Media Foundation (`YUYV`/`NV12`/`BGRA32`/`MJPEG`), 2D stride copy, `max_fps()`, dynamic resolution hot-reload.        |
| **Web**     | **WASM (`wasm32`)** | 🟢 Supported      | Pure-Rust `Mat`, `imgproc`, and `imgcodecs` compile cleanly to `wasm32-unknown-unknown` ([Live Demo](https://rustcv.org)).             |

## 📦 Installation

Add RustCV to your `Cargo.toml`:

```toml
[dependencies]
rustcv = "0.2"

# Optional: Enable high-speed SIMD TurboJPEG decoding
# rustcv = { version = "0.2", features = ["turbojpeg"] }
```

> **Note:** `rustcv-camera` automatically compiles the native backend (`V4L2`, `AVFoundation`, or `MediaFoundation`) based on `target_os`. No manual feature configuration is required!

## 🚀 Quick Start

Below is a complete, practical example featuring **max-FPS hardware capture**, **dynamic resolution hot-reloading (480p ↔ 720p)**, and **in-place FPS HUD rendering** (matches [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs)):

```rust
use anyhow::Result;
use rustcv::{
    highgui,    // Windowing and Event Loop
    imgproc,    // Image Processing and Drawing Primitives
    prelude::*, // Auto-import VideoCapture, Mat, etc.
    CameraConfig,
};
use std::time::Instant;

fn main() -> Result<()> {
    // 1. Open camera 0 at 640x480 using the highest supported hardware FPS
    //    (use `.fps(30)` or `VideoCapture::new(0)` for the safe 30fps default)
    println!("Opening camera (640x480 @ max FPS)...");
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    // 2. Pre-allocate an empty Mat (buffer is reused after the first frame)
    let mut frame = Mat::empty();
    let mut high_res_mode = false;

    // FPS Tracker
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle 480p/720p, ESC or Q to exit.");

    // 3. Classic OpenCV-style main read loop
    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        // --- Image Processing (Zero-Copy / In-place modification) ---
        imgproc::rectangle(
            &mut frame,
            imgproc::Rect::new(200, 150, 240, 240),
            imgproc::Scalar::new(0, 255, 0), // Green (BGR)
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
            imgproc::Scalar::new(0, 0, 255), // Red (BGR)
        );

        // --- Cross-Platform Window Display ---
        highgui::imshow("RustCV Camera", &frame)?;

        // --- Keyboard Events & Dynamic Control ---
        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            // ESC or 'q'
            break;
        }

        // Spacebar: Dynamically hot-reload between 640x480 and 1280x720 (preserving max_fps)
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            println!("Hot reloading resolution to {}x{}...", w, h);

            if let Err(e) = cap.set_resolution(w, h) {
                eprintln!("Failed to reload: {}", e);
            }
        }
    }

    // 4. Cleanup resources
    highgui::destroy_all_windows()?;
    Ok(())
}
```

Run the example in release mode:

```bash
cargo run --release --example camera_demo -p rustcv
```

### Live Capture Showcase (480p & 720p Hot-Reload)

| 640×480 Live Pipeline | 1280×720 Hot-Reloaded (`max_fps`) |
| :---: | :---: |
| ![RustCV Camera 640x480](https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/demo.png) | ![RustCV Camera 1280x720](https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/1280x720.png) |

### Zero-Copy Native Rust API

When you need raw, allocation-free access to kernel/hardware buffers without automatic BGR decoding, use `rustcv::Camera` directly (re-exported from `rustcv-camera`):

```rust
use rustcv::{Camera, CameraConfig};

let mut cam = Camera::open_with(0, CameraConfig::new().resolution(1280, 720).max_fps())?;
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

## 🧪 Hardware-Free Testing & Simulation

RustCV ships with `rustcv-simulation`, allowing full end-to-end testing (`VideoCapture` → pixel decoding with stride padding → `Mat` → `imgproc` → `highgui` / `imgcodecs`) in CI without any physical camera attached:

```bash
# Run unit & end-to-end simulation tests
cargo test --workspace --lib

# Run the standalone hardware-free simulation demo
cargo run --example simulation_demo -p rustcv
```

## 🏗️ Architecture & Roadmap

RustCV is designed around the **Facade Pattern** backed by `rustcv-camera`, and is evolving toward dual pluggable HALs (`CameraBackend` + `AccelBackend`) for general computer vision, embodied AI robotics, and heterogeneous edge compute.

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

- **Roadmap (`v0.3.0` → `v1.0.0` LTS)**: [`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md)
- **38-Point Production Standards**: [`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)
- **Near-Term Implementation Plan**: [`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
- **Changelog**: [`CHANGELOG.md`](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md)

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
    Built with ❤️ in Rust · <a href="https://rustcv.org">rustcv.org</a>
</div>
