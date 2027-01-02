<div align="center">
  <br />
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-lockup-light.svg" />
    <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-lockup-light.svg" alt="RustCV" width="420" />
  </picture>
  <br />
  <br />

  English | [简体中文](https://github.com/RustCV/RustCV/blob/main/README_zh.md)

  ### A pure-Rust computer vision and camera capture library

  [![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
  [![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
  [![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-orange)](#installation)
  [![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Android%20%7C%20WASM-blue)](#platform-support)
  [![WebAssembly](https://img.shields.io/badge/WebAssembly-SIMD128-654FF0)](https://rustcv.org)
  [![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#contributing--license)

  [Website & Live Demo (rustcv.org)](https://rustcv.org) · [Benchmarks](#benchmarks) · [Hardware Compatibility](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · [Roadmap](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · [Discord](https://discord.gg/HkskXFgWAE)
</div>

---

## Overview

**RustCV** lets you capture video from cameras or files, process images, and prepare tensors for AI models in pure Rust—without installing external C++ vision libraries or FFmpeg.

- **Simple Cargo build**: Add `rustcv` to `Cargo.toml` and build natively on Linux, macOS, Windows, Android, or WebAssembly.
- **Predictable frame loops**: Core image operators provide `*_into` variants that reuse pre-allocated buffers, keeping steady-state pipelines free of per-frame heap allocations.
- **Hardware-accelerated on CPU**: Automatic SIMD acceleration (x86_64 AVX2, ARM64 NEON, WASM SIMD128) and optional bounded multi-core parallelism (`--features parallel`).
- **Modular from edge to browser**: Disable desktop features for minimal headless or WebAssembly (`SIMD128`) builds, or use the official Python package (`rustcv-python`).

## What You Can Do

- **Camera Capture & Video Files**: Discover devices, check OS camera permissions, control exposure, focus, and white balance, capture live frames through native OS backends (plus optional userspace USB/UVC or Linux `libcamera`), and read or write AVI, MP4, and image-sequence files (`--features video-io`).
- **Image Processing & Analysis**: Read and write PNG, JPEG, and BMP images (including 16-bit PNGs with EXIF auto-orientation), convert color spaces, resize, letterbox, rotate, warp, blur, detect edges (Sobel/Canny), threshold, enhance contrast (CLAHE), run morphological operations, find contours and connected components, match templates, undistort lenses, and draw shapes or text.
- **AI & Model Preprocessing**: Combine letterbox/resize, color conversion, normalization, and HWC-to-CHW layout conversion (`F32` or `F16`) into a single pass, and share buffers with zero copy via CPU DLPack v1.0 or `ndarray`.
- **Diagnostics & Hardware-Free Testing**: Inspect system camera capabilities and frame jitter with `rustcv-doctor`, or test capture pipelines in CI without a physical webcam using `rustcv-simulation`.

## Installation

Requires **Rust 1.88+**. Add `rustcv` to your `Cargo.toml`:

```toml
[dependencies]
# Default desktop setup (camera + desktop window preview + image codecs)
rustcv = "0.5"

# Multi-core CPU acceleration + ndarray views + video files + userspace USB/UVC
# rustcv = { version = "0.5", features = ["parallel", "ndarray", "video-io", "uvc"] }

# Minimal headless camera capture (no GUI window, no image codecs)
# rustcv = { version = "0.5", default-features = false, features = ["camera"] }

# WebAssembly / core image processing only
# rustcv = { version = "0.5", default-features = false }
```

For Python, install the official bindings with `pip install rustcv` (see [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)).

| Feature | Default | What It Enables |
| :--- | :---: | :--- |
| `camera` | Yes | Live camera capture (`VideoCapture`, `Camera`, device discovery, and controls). |
| `highgui` | Yes | Cross-platform desktop preview windows (`imshow`, `wait_key`). |
| `imgcodecs` | Yes | PNG, JPEG, and BMP file/memory reading and writing (including 16-bit PNGs and EXIF orientation). |
| `parallel` | No | Optional bounded multi-core CPU acceleration across image processing and camera decoding. |
| `ndarray` | No | Zero-copy `ndarray` 3D/4D tensor views over `Mat` buffers. |
| `video-io` | No | Video file and image-sequence reading/writing (`AVI`, `MP4`, and encoded packet passthrough; enables `camera` and `imgcodecs`). |
| `uvc` | No | Pure-Rust userspace USB/UVC camera backend via `nusb` (enables `camera`). |
| `libcamera` | No | Experimental Linux `libcamera` backend for ISP and MIPI CSI-2 cameras (enables `camera`). |
| `ttf-font` | No | TrueType/OpenType font loading for custom text rendering (`put_text_with_font`). |
| `turbojpeg` | No | Optional `libjpeg-turbo` MJPEG decoder (pure-Rust JPEG decoding is enabled by default; enables `camera`). |
| `tracing` | No | Structured `tracing` diagnostics forwarded from `rustcv-camera` (enables `camera`). |

## Usage

### 1. Capture and Preview Live Camera Video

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
            break; // ESC or 'q'
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

See [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs) for the full version with live FPS display and `480p ↔ 720p` resolution switching.

| 640×480 Live Capture | 1280×720 Live Capture |
| :---: | :---: |
| ![RustCV Camera 640x480](https://github.com/user-attachments/assets/bc2f355c-61eb-459c-86b5-756720ec8a48) | ![RustCV Camera 1280x720](https://github.com/user-attachments/assets/bcc37be4-0ae6-41b8-a164-f3cb9d34db9a) |

### 2. Process an Image with Buffer Reuse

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

### 3. Prepare an AI Input Tensor (YOLOv8 F16 + DLPack)

```rust
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::prelude::*;

fn main() -> rustcv::Result<()> {
    let frame = Mat::try_new(720, 1280, 3)?;
    let mut tensor = Mat::empty();
    let cfg = BlobConfig::yolov8(640, 640).with_elem_type(ElementType::F16);

    let _letterbox = blob_from_image_into(&frame, &mut tensor, &cfg)?;
    let _dlpack = tensor.as_dlpack_view(true)?; // [1, 3, 640, 640] CPU tensor
    Ok(())
}
```

For video files, use `VideoCapture::from_file("clip.mp4")?` (with `--features video-io`). For direct access to raw driver frames, use `Camera::open_with(0, config)?`.

## Platform Support

| Platform | Native Capture | Optional Capture | CPU Acceleration | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Linux** (`x86_64`, `aarch64`, `riscv64`) | V4L2 | `uvc`, `libcamera` | AVX2, NEON, scalar | Stable |
| **macOS** (`aarch64`, `x86_64`) | AVFoundation | `uvc` | NEON, AVX2 | Stable |
| **Windows** (`x86_64`) | Media Foundation | `uvc` | AVX2 | Stable |
| **Android** (`API 24+`) | Camera2 NDK | — | NEON, AVX2 | Supported |
| **WebAssembly** (`wasm32-unknown-unknown`) | — (image core only) | — | WASM SIMD128 | Stable |

## Benchmarks

All numbers below were measured on **Apple M4 (10 logical CPUs, macOS 26.5.2)** with `--warmup 20 --iters 100`, `--features parallel`, identical input frames, and pre-allocated output buffers, comparing RustCV against native **C++ OpenCV `5.1.0`** (`clang++ -O3`) and **Python `cv2 5.1.0` + `NumPy 2.6.0`**.

Across all **22 measured cases** (`640×480` and `1280×720`):
- **10 threads**: RustCV was faster in **`22 / 22`** cases vs. C++ OpenCV (`1.03×`–`14.68×`) and **`22 / 22`** vs. Python `cv2` (`1.17×`–`14.11×`).
- **1 thread**: RustCV was faster in **`16 / 22`** cases vs. C++ OpenCV (`0.79×`–`0.94×` on the remaining 6).

Representative **`1280×720`** results (lower time is better; ratios `> 1.00×` mean RustCV finished sooner):

| Operator | RustCV (1T) | OpenCV C++ (1T) | 1T Ratio | RustCV (10T) | OpenCV C++ (10T) | 10T Ratio | vs. Python `cv2` (10T) |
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

Reproduce locally:

```bash
python3 tools/bench-opencv/run_compare.py --warmup 20 --iters 100
```

See [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) for the full `640×480` results, Linux `x86_64` numbers, and benchmark methodology.

## Examples, Diagnostics & Documentation

18 of the 19 examples in `rustcv/examples/` run without camera hardware:

```bash
cargo run --example filter_edges_demo -p rustcv              # Blurring, edges, thresholding, CLAHE
cargo run --features video-io --example video_io_demo -p rustcv  # AVI/MP4/sequence read & write
cargo run --release --example camera_demo -p rustcv          # Live webcam preview & resolution switch
cargo run -p rustcv-doctor --features uvc -- --backend native # Hardware & jitter diagnostics
cargo test --workspace --features parallel && cargo test -p rustcv --test zero_alloc --features parallel,ndarray,video-io
```

Documentation:
- [Architecture](https://github.com/RustCV/RustCV/blob/main/docs/ARCHITECTURE.md) · [Benchmarks](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) · [OpenCV Migration Guide](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)
- [Hardware Compatibility](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · [Roadmap](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · [Changelog](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md) · [Security](https://github.com/RustCV/RustCV/blob/main/SECURITY.md)
- [Python Bindings (`RustCV/rustcv-python`)](https://github.com/RustCV/rustcv-python)

## Contributing & License

Contributions—bug reports, hardware compatibility tests, documentation improvements, and pull requests—are welcome.

Dual-licensed under either [Apache License, Version 2.0](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or [MIT License](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT), at your option.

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
