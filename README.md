<div align="center">
 <img src="https://github.com/user-attachments/assets/0ed3f30a-0d0e-4f2d-92c9-3dc1eef30eee" alt="RustCV Logo" width="200" height="200" />

# 📷 RustCV

English | [简体中文](https://github.com/RustCV/RustCV/blob/main/README_zh.md)

### RustCV: A Modern, OpenCV-Compatible Vision Framework for the Rust Era

[![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
[![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
[![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-orange)](#)
[![Platform Linux](https://img.shields.io/badge/platform-Linux-blue)](#)
[![Platform macOS](https://img.shields.io/badge/platform-macOS-lightgrey)](#)
[![Platform Windows](https://img.shields.io/badge/platform-Windows-blueviolet)](#)
[![Arch](https://img.shields.io/badge/arch-x86__64%20%7C%20ARM64%20%7C%20RISC--V%2064%20%7C%20WASM32-teal)](#)
[![WASM](https://img.shields.io/badge/wasm32-~45.1%20KiB%20SIMD128-654FF0)](https://rustcv.org)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT)

🌐 [Website & Live WASM Demo (rustcv.org)](https://rustcv.org) · 🩺 [Hardware Compatibility List](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · 📊 [Benchmarks](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) · 🔄 [OpenCV Migration](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md) · 🗺️ [Roadmap](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · 💬 [Discord](https://discord.gg/HkskXFgWAE)

**RustCV is the spiritual successor to OpenCV in the Rust ecosystem.**
It provides a unified Facade layer, allowing you to enjoy Rust's memory safety, zero-copy capture, and zero-allocation image processing using the familiar classical API style.

</div>

---

## 📖 Introduction

**RustCV** is a high-performance, native Rust computer vision library aimed at solving ecosystem fragmentation across general computer vision, WebAssembly, and embodied AI robotics. It is *not* a simple FFI binding, but a ground-up pure-Rust implementation.

- **OpenCV Parity & Typed Errors**: Familiar `VideoCapture`, `Mat`/`MatView`, `imgproc`, `imgcodecs`, and `highgui` APIs backed by structured `rustcv::Result<T>` (`RustCvError`).
- **Zero-Allocation Hot Paths**: Every core `imgproc` operator pairs an ergonomic wrapper with a `*_into` + `&mut ScratchBuf` steady-state counterpart—verified to perform **0 heap allocations** in CI (`rustcv/tests/zero_alloc.rs`).
- **Zero-Overhead Synchronous Capture**: Powered directly by `rustcv-camera` with compile-time lifetime zero-copy frame access—no hidden async runtime or background channel copies.
- **Modular & Ultra-Lightweight**: Fine-grained feature gates ship **zero bundled binary assets** (pure Rust source only, down from 8.3 MB in `v0.2.1`) and power the live 7-operator browser demo at [rustcv.org](https://rustcv.org) in **~45.1 KiB of SIMD128 WebAssembly**.

## ✨ Key Features

- **🦀 Pure Rust Core (`Mat`, `MatView`, `AlignedBuf` & `MatPool`)**:
  - Multi-type (`U8`, `U16`, `I16`, zero-dep IEEE-754 `F16`, `F32`), multi-channel (`1`, `3`, `4`), and dual-layout (`TensorLayout::{Hwc, Chw}`) `Mat` with `ColorSpace`/`ColorRange` metadata, 64-byte SIMD alignment (`AlignedBuf`), best-fit frame recycling (`MatPool`), and zero-copy `Mat::roi(rect)` / `Mat::roi_mut(rect)` views.
- **⚡ Cross-Arch SIMD, Controllable Parallelism & 18+ Zero-Alloc `imgproc` Operators**:
  - **SIMD & Multi-Core**: Native **ARM64 NEON**, **x86_64 AVX2**, **WASM SIMD128**, and RISC-V-friendly branchless scalar kernels (`simd_backend()`), plus opt-in bounded Rayon parallelism (`ParallelConfig` / `ParallelPool`) shared across `imgproc` and camera decoding with **0 steady-state heap allocations**.
  - **Color, Transforms & Pyramids**: `cvt_color` (7 modes), `flip`, `rotate`, Gaussian pyramids (`pyr_down`, `pyr_up`), and histograms (`calc_hist`, `calc_hist_view`, `equalize_hist`).
  - **Resize & Geometry**: `resize` (`Nearest`/`Bilinear`), YOLO/VLA `letterbox` (with `LetterboxInfo` inverse box/point mapping), `get_rotation_matrix_2d`, `warp_affine`, `warp_perspective`, and `F32` lookup-table `remap`.
  - **Filtering, Edges & Contrast**: Separable `gaussian_blur` (`3×3`/`5×5`), `box_blur`, `sharpen`, `sobel`, 4-stage `canny`, `threshold` (`Binary`/`Mean`/`Otsu`), `clahe`, and `apply_color_map` (`Jet`/`Inferno`).
  - **Morphology, Contours, Matching & Calibration**: Separable SIMD `erode`/`dilate`/`morphology_ex`, `connected_components_with_stats`, exact `distance_transform` (`L1`/`L2`/`C`), Suzuki-Abe `find_contours` + geometry metrics, `match_template` + `min_max_loc`, RANSAC `find_homography`, and Brown-Conrady `undistort`.
  - **2D Drawing**: `rectangle`, `line`, `circle`, `polylines` (filled & stroked), built-in 95-char 5×7 ASCII `put_text`, plus optional `ttf-font` (`Font::from_file` / `put_text_with_font`).
- **🤖 AI / VLA Zero-Copy Inference Bridge**:
  - **Single-Pass Fused Preprocessing**: `blob_from_image_into` (`BlobConfig::{yolov8, imagenet, vla_clip}`) fuses `Letterbox/Resize + BGR→RGB + (px * scale - mean) / std + HWC→CHW` (`F32`/`F16`) in one cache-resident pass (~326 µs / 3,067 FPS for 720p→640×640 YOLOv8 on Apple M4).
  - **Zero-Dependency CPU DLPack v1.0 & `ndarray`**: Standard `#[repr(C)]` `DLTensor` / `DLManagedTensor` / `DLManagedTensorVersioned` (`kDLCPU = 1`) zero-copy export & validated import, plus optional `features = ["ndarray"]` strided 3D/4D views (`as_array_view3`, `as_array_view4`).
- **🖼️ Hardened `imgcodecs`, Pure-Rust `video-io` & `highgui`**:
  - File & in-memory `imread`/`imwrite`/`imdecode`/`imencode` (8-bit PNG/JPEG/BMP + 16-bit `U16` PNG, 1/3/4ch strided), automatic **EXIF Orientation (`1`–`8`)**, and `ImageDecodeLimits` decompression-bomb defense.
  - Opt-in `video-io` feature: pure-Rust `VideoCapture::from_file`, `VideoWriter`, AVI/MP4/image-sequence containers, and zero-decode `EncodedPacket` (`Mjpeg`/`H264`/`H265`) passthrough (zero C/FFmpeg dependency).
  - Cross-platform `minifb 0.28` preview windows with close detection (`is_window_open`), stride support, and expanded keyboard mapping.
- **🎥 Pluggable Camera HAL (`CameraBackend`) & Hardened Native Drivers**:
  - Public `CameraBackend` trait (`Camera<B = PlatformBackend>` + `Box<dyn CameraBackend>`), `Camera::list_devices()` with USB `bus_info` topology & `open_by_id()`, pre-flight `permission_status()`, `timeout()` + cross-thread `CancelHandle`, synchronous `CameraControls` (exposure/gain/focus/WB), dual timestamps + `StreamStats`, atomic `set_resolution` rollback, colorimetry-aware decoders, automatic MJPEG missing-DHT repair, and the **`rustcv-doctor`** diagnostic CLI.
  - **Linux (`x86_64` / `aarch64` / `riscv64gc`)**: Direct `V4L2` `ioctl` + `mmap` + `poll`/`eventfd` cancellation (no `libv4l` C dependency), `max_fps()`, low-light FPS lock, V4L2 `CameraControls`, plus optional experimental `libcamera` HAL backend (`--features libcamera`).
  - **macOS (`aarch64` / `x86_64`)**: Native `AVFoundation` Objective-C bridge (`AVCaptureDeviceDiscoverySession`, `pthread_cond_timedwait`, `activeFormat` + UVC discrete FPS negotiation, Accelerate `vImage` fallback).
  - **Windows (`x86_64`)**: Native synchronous `MediaFoundation` (MSMF) with `FrameSlot` timeout/disconnect safety, negative-pitch 2D stride copy, and `IAMCameraControl`/`IAMVideoProcAmp` controls.
  - **Android (`aarch64` / `armv7` / `x86_64`)**: Native Camera2 NDK backend (`libcamera2ndk` + `libmediandk`, API >= 24) with pure-Rust `YUV_420_888 → NV12` packing.
  - **Userspace UVC (`--features uvc`)**: Pure-Rust USB Video Class 1.1/1.5 backend (`UvcBackend` via `nusb`) across Linux, macOS, and Windows.
  - **WebAssembly (`wasm32`)**: Core `Mat` + `imgproc` compile with `default-features = false` to `< 50 KiB` `+simd128` WASM ([Live Demo](https://rustcv.org)).

## 🖥️ Platform & Architecture Support

| Platform / Arch | Backend / Acceleration | Status | Core Capabilities |
| :--- | :--- | :--- | :--- |
| **Linux** (`x86_64`, `aarch64`, `riscv64gc`) | **V4L2** + **AVX2 / NEON / RISC-V scalar** | 🟢 Stable Support | Direct `ioctl` + `mmap` zero-copy capture, SIMD YUYV/NV12/MJPEG decode, `CameraControls`, RISC-V 64 QEMU-verified CI. |
| **macOS** (`aarch64`, `x86_64`) | **AVFoundation** + **NEON / AVX2** | 🟢 Stable Support | Thin ObjC bridge, native `activeFormat` & UVC discrete FPS negotiation, `max_fps()`, dynamic hot-reload. |
| **Windows** (`x86_64`) | **MSMF** + **AVX2** | 🟢 Stable Support | Pure synchronous Media Foundation (`YUYV`/`NV12`/`BGRA32`/`MJPEG`), 2D stride copy, `max_fps()`, dynamic hot-reload. |
| **Web** (`wasm32-unknown-unknown`) | **WASM (`+simd128`)** | 🟢 Supported | Pure-Rust `Mat`, `imgproc`, fused `blob`, and optional `imgcodecs`/`ndarray` (`~47.6 KiB` live demo at [rustcv.org](https://rustcv.org)). |

## 📦 Installation & Feature Flags

Requires **Rust 1.88+** (MSRV verified in CI). Add `rustcv` to your `Cargo.toml`:

```toml
[dependencies]
# Default desktop configuration (camera + highgui + imgcodecs)
rustcv = "0.5"

# Optional: multi-core parallelism, ndarray views, SIMD TurboJPEG, or custom TrueType fonts
# rustcv = { version = "0.5", features = ["parallel", "ndarray", "turbojpeg", "ttf-font"] }

# Minimal headless edge capture (no GUI, no image codecs)
# rustcv = { version = "0.5", default-features = false, features = ["camera"] }

# Compact WebAssembly / pure core + imgproc (zero extra deps)
# rustcv = { version = "0.5", default-features = false }
```

> 🐍 **Official Python Bindings (`rustcv-python`)**: Use RustCV from Python (`pip install rustcv`) with zero-copy PEP 3118 NumPy & CPU DLPack v1.0 interop plus a drop-in `import rustcv.cv2 as cv2` OpenCV migration shim — see [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python).

| Feature | Default | Description |
| :--- | :---: | :--- |
| `camera` | Yes | Synchronous zero-copy capture (`videoio` + re-exported `rustcv-camera` types). |
| `highgui` | Yes | Cross-platform desktop preview windows (`minifb 0.28`). |
| `imgcodecs` | Yes | PNG/JPEG/BMP file & memory codecs (`image 0.25`, incl. 16-bit PNG `U16`) with EXIF orientation & decode limits. |
| `video-io` | No | Pure-Rust video container reading/writing (`VideoCapture::from_file`, `VideoWriter`, AVI/MP4/image-sequence, `EncodedPacket` passthrough; enables `camera` + `imgcodecs`). |
| `uvc` | No | Pure-Rust userspace UVC 1.1/1.5 camera backend (`UvcBackend` via `nusb`; enables `camera`). |
| `libcamera` | No | Experimental Linux `libcamera` HAL backend (`LibcameraBackend` for ISP/MIPI CSI-2 cameras; enables `camera`). |
| `ttf-font` | No | Optional TrueType font loading (`Font::from_file` / `Font::from_bytes` + `put_text_with_font`). |
| `parallel` | No | Optional controllable multi-core Rayon acceleration (`ParallelConfig` / `ParallelPool`) shared across `imgproc` & camera decode. |
| `ndarray` | No | Optional zero-copy `ndarray` 3D/4D views (`as_array_view3`, `as_array_view4`, mutable & ROI views). |
| `turbojpeg` | No | Optional SIMD-accelerated MJPEG decoding via `libjpeg-turbo` (enables `camera`). |
| `tracing` | No | Optional structured `tracing` diagnostics forwarded to `rustcv-camera` (enables `camera`). |

> Upgrading from an earlier release? See the [`v0.4 → v0.5` Migration Guide](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md#migration-guide-v04--v05) and [`v0.2 → v0.3` Migration Guide](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md#migration-guide-v02--v03).

## 🚀 Quick Start

Below is a complete example featuring **max-FPS hardware capture**, **dynamic resolution hot-reloading (480p ↔ 720p)**, and **in-place HUD rendering** (matches [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs)):

```rust
use rustcv::{
    highgui,    // Windowing and Event Loop
    imgproc,    // Image Processing and Drawing Primitives
    prelude::*, // Auto-import VideoCapture, Mat, Result, etc.
    CameraConfig,
};
use std::time::Instant;

fn main() -> rustcv::Result<()> {
    // 1. Open camera 0 at 640x480 using the highest supported hardware FPS
    //    (use `.fps(30)` or `VideoCapture::new(0)` for the safe 30fps default)
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    // 2. Pre-allocate an empty Mat (buffer is reused after the first frame)
    let mut frame = Mat::empty();
    let mut high_res_mode = false;
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    // 3. Classic OpenCV-style main read loop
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
            break; // ESC or 'q'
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

### Live Capture Showcase (480p & 720p Hot-Reload)

| 640×480 Live Pipeline | 1280×720 Hot-Reloaded (`max_fps`) |
| :---: | :---: |
| ![RustCV Camera 640x480](https://github.com/user-attachments/assets/bc2f355c-61eb-459c-86b5-756720ec8a48) | ![RustCV Camera 1280x720](https://github.com/user-attachments/assets/bcc37be4-0ae6-41b8-a164-f3cb9d34db9a) |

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

## 🧪 Runnable Examples, Tests & Benchmarks

Every core capability ships with a dedicated runnable example (18 of 19 in `rustcv` plus `colorimetry_and_limits_demo` in `rustcv-camera` are **100% hardware-free safe** and smoke-tested in CI):

| Example | Command | Focus |
| :--- | :--- | :--- |
| **`mat_roi_demo`** | `cargo run --no-default-features --example mat_roi_demo -p rustcv` | Multi-type `Mat` (`U8`/`U16`/`F32`), zero-copy `MatView` ROI, `ScratchBuf`, overflow guards |
| **`pyramid_hist_demo`** | `cargo run --no-default-features --example pyramid_hist_demo -p rustcv` | Gaussian pyramids (`pyr_down`/`pyr_up`), histograms / equalization, 64B `AlignedBuf` & `MatPool` |
| **`simd_parallel_demo`** | `cargo run --no-default-features --features parallel --example simd_parallel_demo -p rustcv` | `simd_backend()`, bounded `ParallelConfig` / `ParallelPool`, bit-exact 1T vs 4T parity |
| **`dlpack_blob_demo`** | `cargo run --no-default-features --features parallel,ndarray --example dlpack_blob_demo -p rustcv` | Single-pass YOLOv8/CLIP `blob_from_image_into` (`F32`/`F16`), CPU DLPack v1.0 & `ndarray` |
| **`imgcodecs_demo`** | `cargo run --example imgcodecs_demo -p rustcv` | PNG/JPEG/BMP file & memory codecs, EXIF Orientation `1`–`8`, `ImageDecodeLimits` |
| **`color_transform_demo`** | `cargo run --example color_transform_demo -p rustcv` | All 7 `cvt_color_into` conversions, `flip_into`, `rotate_into` with steady-state reuse |
| **`drawing_demo`** | `cargo run --example drawing_demo -p rustcv` | `rectangle`, `line`, `circle`, `polylines`, 5×7 `put_text`, optional `--features ttf-font` |
| **`resize_letterbox_demo`** | `cargo run --example resize_letterbox_demo -p rustcv` | `resize_into` (`Nearest`/`Bilinear`) + YOLO/VLA `letterbox_into` inverse box projection |
| **`warp_remap_demo`** | `cargo run --example warp_remap_demo -p rustcv` | `warp_affine_into`, `warp_perspective_into`, radial lens distortion `remap_into` |
| **`filter_edges_demo`** | `cargo run --example filter_edges_demo -p rustcv` | `gaussian_blur`, `box_blur`, `sharpen`, `sobel`, `canny`, `threshold` (Otsu), `clahe`, colormaps |
| **`morphology_contours_demo`** | `cargo run --example morphology_contours_demo -p rustcv` | `morphology_ex`, `connected_components_with_stats`, L2 `distance_transform`, Suzuki-Abe `find_contours` |
| **`homography_undistort_demo`** | `cargo run --example homography_undistort_demo -p rustcv` | RANSAC `find_homography`, Brown-Conrady `undistort_into`, `match_template_into` + `min_max_loc` |
| **`video_io_demo`** | `cargo run --features video-io --example video_io_demo -p rustcv` | Pure-Rust AVI/MP4/sequence `VideoWriter` & `VideoCapture::from_file` + H.264 `EncodedPacket` passthrough |
| **`simulation_demo`** | `cargo run --example simulation_demo -p rustcv` | Hardware-free `SimulatedCamera` (`CameraBackend`) → `VideoCapture` end-to-end capture & save |
| **`custom_backend_demo`** | `cargo run --example custom_backend_demo -p rustcv` | Pluggable `CameraBackend` HAL, `FrameSlot`, and heterogeneous `Vec<Camera<Box<dyn CameraBackend>>>` |
| **`cancel_timeout_rollback_demo`** | `cargo run --example cancel_timeout_rollback_demo -p rustcv` | `timeout()`, cross-thread `CancelHandle`, `StreamStats`, and atomic `set_resolution` rollback |
| **`colorimetry_and_limits_demo`** | `cargo run --example colorimetry_and_limits_demo -p rustcv-camera` | `BT.601`/`BT.709`/`BT.2020` YUV matrices, `FrameDecodeLimits`, Annex K MJPEG DHT repair |
| **`list_cameras`** | `cargo run --example list_cameras -p rustcv` | Device discovery, OS camera permissions, USB `bus_info` topology & native modes |
| **`camera_controls_demo`** | `cargo run --example camera_controls_demo -p rustcv` | `open_by_id()` and synchronous `CameraControls` (exposure, gain, focus, white balance) |
| **`rustcv-doctor`** | `cargo install rustcv-doctor && rustcv-doctor` | One-command hardware diagnostic & 3-second real capture jitter/drop profiler |
| **`camera_demo`** | `cargo run --release --example camera_demo -p rustcv` | Live webcam capture (`max_fps()`), HUD overlay, 480p ↔ 720p hot-reload |

```bash
# Run full unit, Golden Reference, and 0-heap-allocation integration tests
cargo test --workspace

# Run Criterion benchmarks (see docs/BENCHMARKS.md for v0.5 SIMD/parallel & v0.3 scalar baselines)
cargo bench -p rustcv --bench imgproc
```

## 🏗️ Architecture & Documentation

RustCV is designed around the **Facade Pattern** backed by `rustcv-camera`, and is evolving toward dual pluggable HALs (`CameraBackend` + `AccelBackend`) for general computer vision, embodied AI robotics, and heterogeneous edge compute.

- **Architecture & Engineering Design (`v0.5`)**: [`docs/ARCHITECTURE.md`](https://github.com/RustCV/RustCV/blob/main/docs/ARCHITECTURE.md) (memory model, fixed-point SIMD proofs, parallel pooling, fused AI blob & DLPack v1.0)
- **Official Python Bindings (`rustcv-python`)**: [`github.com/RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python) (zero-copy NumPy & CPU DLPack v1.0 + `rustcv.cv2` OpenCV compatibility shim)
- **Hardware Compatibility List (HCL)**: [`docs/HCL.md`](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md)
- **Cross-Platform Hardware QA Reports (`v0.5.0`)**: [`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md) (Linux `x86_64`, macOS `aarch64` & `x86_64`, and Windows `x86_64` real-machine verification; previous: [`v0.4.0`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md))
- **Benchmarks (`v0.5` SIMD & Parallel vs. OpenCV `5.1` & `v0.3` Scalar)**: [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)
- **OpenCV → RustCV Migration Guide**: [`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)
- **Roadmap (`v0.5.0` → `v1.0.0` LTS)**: [`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md)
- **38-Point Production Standards**: [`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md)
- **Near-Term Implementation Plan**: [`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
- **Changelog & Migration Guide**: [`CHANGELOG.md`](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md)
- **Security Policy**: [`SECURITY.md`](https://github.com/RustCV/RustCV/blob/main/SECURITY.md)

## 🤝 Contributing

We welcome all forms of contribution! Whether it's reporting an Issue, adding Golden Reference tests, or implementing new vision operators, check out our issue templates and pull request guidelines.

## 📄 License

Licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([`LICENSE-MIT`](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

---

<div align="center">
    Built with ❤️ in Rust · <a href="https://rustcv.org">rustcv.org</a>
</div>
