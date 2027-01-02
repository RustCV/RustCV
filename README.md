<div align="center">
  <br />
  <img src="https://github.com/user-attachments/assets/867eaf69-4fad-4632-9027-6d3af1384dd4" alt="RustCV" width="440" />
  <br />
  <br />

  English | [简体中文](https://github.com/RustCV/RustCV/blob/main/README_zh.md)

  ### A High-Performance, Pure-Rust Computer Vision & Capture Framework

  [![Crates.io](https://img.shields.io/crates/v/rustcv.svg)](https://crates.io/crates/rustcv)
  [![CI](https://github.com/RustCV/RustCV/actions/workflows/ci.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/ci.yml)
  [![Security Verify](https://github.com/RustCV/RustCV/actions/workflows/security-verify.yml/badge.svg)](https://github.com/RustCV/RustCV/actions/workflows/security-verify.yml)
  [![MSRV 1.88](https://img.shields.io/badge/MSRV-1.88-orange)](#)
  [![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Android%20%7C%20WASM-blue)](#)
  [![Arch](https://img.shields.io/badge/arch-x86__64%20%7C%20ARM64%20%7C%20RISC--V%2064%20%7C%20WASM32-teal)](#)
  [![WASM](https://img.shields.io/badge/wasm32-~47.6%20KiB%20SIMD128-654FF0)](https://rustcv.org)
  [![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT)

  🌐 [Website & Live WASM Demo (rustcv.org)](https://rustcv.org) · 📊 [OpenCV 5.1.0 Benchmarks](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) · 🔄 [OpenCV Migration](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md) · 🩺 [Hardware Compatibility](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) · 🗺️ [Roadmap](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) · 💬 [Discord](https://discord.gg/HkskXFgWAE)

  **OpenCV-familiar ergonomics without C++/CMake/FFmpeg toolchain dependency hell — built from the ground up in pure Rust with zero-copy capture, zero-allocation `*_into` operators, and cross-architecture SIMD + multi-core acceleration overtaking OpenCV `5.1.0`.**
</div>

---

## 📖 Overview

**RustCV** is a ground-up, pure-Rust computer vision and camera capture framework designed for real-time desktop vision, edge AI / VLA inference pipelines, robotics perception, and ultra-compact WebAssembly applications.

- **Pure-Rust Vision Core, Zero C++ Dependency Hell**: Familiar `VideoCapture`, `VideoWriter`, `Mat`/`MatView`, `imgproc`, `imgcodecs`, and `highgui` APIs backed by strongly typed `rustcv::Result<T>` (`RustCvError`)—no `libopencv-dev`, `libclang`, or `FFmpeg` required.
- **Zero Steady-State Heap Allocations**: Every core `imgproc` and `videoio` operator pairs an ergonomic wrapper with a `*_into` + `&mut ScratchBuf` steady-state counterpart, enforced by a custom global counting-allocator test ([`rustcv/tests/zero_alloc.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/tests/zero_alloc.rs)) across sequential and multi-core runs.
- **Faster Than Native C++ OpenCV `5.1.0`**: Combines fixed-point **ARM64 NEON**, **x86_64 AVX2**, **WASM SIMD128**, and RISC-V-friendly scalar kernels with a pure-Rust caller-participating adaptive spin-then-park thread pool (`InlineWorkPool`, 48 KiB persistent per-worker L1 scratch buffers, zero C FFI), achieving a **`22 / 22` multi-core clean sweep** against Native C++ OpenCV `5.1.0` (`oneTBB + KleidiCV 26.09`) on Apple M4.
- **Pluggable HALs & Zero-Copy AI Bridge**: Clean `CameraBackend` HAL (native OS drivers, userspace `nusb` UVC, Android NDK, Linux `libcamera`, or external dataset/middleware plugins) and zero-dependency CPU **DLPack v1.0** / `F16` / `CHW` / `ndarray` tensor handoff.
- **Ultra-Compact & Dynamically Audited**: Ships **0 bundled binary assets** in published crates, powers a **~47.6 KiB** `+simd128` live browser demo at [rustcv.org](https://rustcv.org), and is continuously verified under **Miri (`-Zmiri-strict-provenance`)** and **6 `cargo-fuzz` targets**.

---

## ⚡ Performance vs. OpenCV `5.1.0` (Apple M4, 10 Logical CPUs)

Measured with [`tools/bench-opencv/run_compare.py --warmup 20 --iters 100`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md) on identical frames and pre-allocated buffers (`--features parallel`, 0 steady-state heap allocations). RustCV `10T` wins **`22 / 22` (100%)** benchmarks against both **Native C++ OpenCV `5.1.0` (`clang++ -O3`, `oneTBB + KleidiCV 26.09`)** and **Python `cv2 5.1.0` + `NumPy 2.6.0`** (`16 / 22` wins single-threaded):

| Operator | Resolution | RustCV (`10T`) | OpenCV `5.1.0` C++ (`10T`) | vs. C++ OpenCV | vs. Python `cv2` (`10T`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` / `1280×720` | **5.8 µs** / **12.8 µs** | 19.3 µs / 32.7 µs | **3.36×** / **2.56× faster** | **4.78×** / **4.45× faster** |
| `cvt_color` (`BGR → HSV`) | `640×480` / `1280×720` | **32.5 µs** / **91.8 µs** | 108.1 µs / 154.0 µs | **3.33×** / **1.68× faster** | **2.94×** / **1.96× faster** |
| `resize` (`Bilinear → 640×640`) | `640×480` / `1280×720` | **27.0 µs** / **34.3 µs** | 59.6 µs / 60.3 µs | **2.20×** / **1.76× faster** | **3.36×** / **2.88× faster** |
| `warp_affine` (`25° Bilinear`) | `640×480` / `1280×720` | **81.9 µs** / **221.0 µs** | 86.6 µs / 244.9 µs | **1.06×** / **1.11× faster** | **1.35×** / **1.17× faster** |
| `gaussian_blur` (`5×5 BGR`) | `640×480` / `1280×720` | **26.5 µs** / **66.8 µs** | 36.0 µs / 76.6 µs | **1.36×** / **1.15× faster** | **3.90×** / **1.70× faster** |
| `pyr_down` (`5×5 BGR`) | `640×480` / `1280×720` | **18.2 µs** / **49.2 µs** | 25.7 µs / 50.9 µs | **1.42×** / **1.03× (parity)** | **4.25×** / **2.00× faster** |
| `sobel` (`3×3 L1 Gray`) | `640×480` / `1280×720` | **15.0 µs** / **32.2 µs** | 179.2 µs / 472.1 µs | **11.98×** / **14.68× faster** | **11.53×** / **14.11× faster** |
| `equalize_hist` (`Gray`) | `640×480` / `1280×720` | **34.9 µs** / **77.1 µs** | 393.6 µs / 556.8 µs | **11.29×** / **7.22× faster** | **7.84×** / **8.59× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` / `1280×720` | **49.0 µs** / **64.7 µs** | 350.1 µs / 329.1 µs | **7.14×** / **5.09× faster** | **9.54×** / **7.76× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` / `1280×720` | **45.1 µs** / **68.3 µs** | 317.4 µs / 321.2 µs | **7.04×** / **4.70× faster** | **8.93×** / **6.54× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640`) | `640×480` / `1280×720` | **69.7 µs** / **85.6 µs** | 572.7 µs / 573.5 µs | **8.22×** / **6.70× faster** | **4.20×** / **3.70× faster** |

> Full 1T/10T tables, Linux `x86_64` 24-thread AVX2 numbers (**up to 44.2× faster** than Python `cv2` on YOLOv8 `F16`), and methodology: [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md).

---

## ✨ Key Capabilities

- **🦀 Multi-Type Core (`Mat`, `MatView`, `AlignedBuf`, `MatPool` & `AlignedMatPool`)**:
  - Supports `U8`, `U16`, `I16`, zero-dep IEEE-754 `F16`, and `F32` across `1`, `3`, or `4` channels and dual layouts (`TensorLayout::{Hwc, Chw}`), carrying `ColorSpace`/`ColorRange` metadata, 64-byte SIMD alignment (`AlignedBuf`), best-fit aligned buffer recycling (`MatPool` / `AlignedMatPool`), and zero-copy `Mat::roi(rect)` / `Mat::roi_mut(rect)` views.
- **⚡ Cross-Arch SIMD, `InlineWorkPool` Parallelism & 25+ Zero-Alloc `imgproc` Operators**:
  - **SIMD & Controllable Multi-Core**: Runtime-detected **x86_64 AVX2**, baseline **ARM64 NEON**, **WASM SIMD128**, and RISC-V-friendly branchless chunked scalar kernels (`simd_backend()`). Opt-in `parallel` combines a lock-free seqlock `ParallelConfig`, scoped `ParallelPool::install` (CPU-budget isolation for robotics), and a pure-Rust caller-participating spin-then-park `InlineWorkPool` (`2 ms` hot spin keep-alive, targeted `parked_mask` wakeups, pre-allocated 48 KiB L1 worker ring buffers).
  - **Color, Transforms, Pyramids & Histograms**: Division-free `.rodata` Q17 LUT `cvt_color` (`BGR ↔ RGB/BGRA/Gray`, `BGR → HSV`), `flip`, `rotate`, fused 16-bit SIMD Gaussian pyramids (`pyr_down`, `pyr_up`), and 4-bank unrolled histograms / NEON `vqtbl4q_u8` LUT `equalize_hist` (`calc_hist`, `calc_hist_view`).
  - **Resize & Geometric Warping**: Pure 16-bit Q15→Q7 SIMD `resize` (`Nearest`/`Bilinear`, with exact 1:1 & 2:1 fast paths), YOLO/VLA `letterbox` (`LetterboxInfo` inverse box/point mapping), `get_rotation_matrix_2d`, analytical scanline-clipped Q16 SIMD `warp_affine`, integer Q16 `warp_perspective`, and parallel `F32` LUT `remap`.
  - **Filtering, Edges & Local Contrast**: Single-pass L1 ring-buffer `gaussian_blur` (`3×3` & 2-row fused vertical NEON `5×5`), exact Q24 reciprocal `box_blur`, `sharpen`, `sobel`, parallel 4-stage `canny`, `threshold` (`Binary`/`Mean`/`Otsu`), parallel tile `clahe`, and `apply_color_map` (`Jet`/`Inferno`).
  - **Morphology, Binary Analysis, Contours, Matching & Calibration**: Separable SIMD `get_structuring_element` (`Rect`/`Cross`/`Ellipse`) + `erode`/`dilate`/`morphology_ex` (`Open`/`Close`/`Gradient`/`TopHat`/`BlackHat`), 4/8-way `connected_components_with_stats`, exact linear-time `distance_transform` (`L1`/`L2`/`C`), Suzuki-Abe `find_contours` + geometry (`contour_area`, `arc_length`, `bounding_rect`, `convex_hull`, `approx_poly_dp`, `draw_contours`), summed-area-table `match_template` (all 6 methods) + `min_max_loc`, deterministic RANSAC `find_homography`, and Brown-Conrady `init_undistort_rectify_map` / `undistort`.
  - **2D Drawing & Typography**: In-place `rectangle`, `line`, `circle`, `polylines` (stroked & filled), zero-asset 95-char 5×7 ASCII `put_text`, and optional `ttf-font` (`Font::from_file` / `put_text_with_font`).
- **🤖 AI / VLA Zero-Copy Inference Bridge**:
  - **Single-Pass Fused Preprocessing**: `blob_from_image_into` (`BlobConfig::{yolov8, imagenet, vla_clip}`) fuses `Letterbox/Resize + BGR→RGB + (px * scale - mean) / std + HWC→CHW` (`F32`/`F16`) in one cache-resident pass (**`64.7 µs` / ~15,456 FPS** for `1280×720 → [1,3,640,640]` YOLOv8 `F16` on Apple M4 10T).
  - **Zero-Dependency CPU DLPack v1.0 & `ndarray`**: Standard `#[repr(C)]` `DLTensor` / `DLManagedTensor` / `DLManagedTensorVersioned` (`kDLCPU = 1`) zero-copy export & bounded import (`512 MiB` broadcast-stride cap), plus optional `ndarray` 3D/4D views (`as_array_view3`, `as_array_view4`).
- **🎬 Hardened `imgcodecs`, Pure-Rust `video-io` & `highgui`**:
  - **8-Bit & 16-Bit Image Codecs**: File & in-memory `imread`/`imwrite`/`imdecode`/`imencode` (8-bit PNG/JPEG/BMP + native **16-bit `ElementType::U16` PNG** via `ImreadMode::Unchanged`), atomic temp-file `imwrite`, automatic **EXIF Orientation (`1`–`8`)**, and `ImageDecodeLimits` decompression-bomb defense.
  - **Pure-Rust Video Containers (`--features video-io`)**: Zero-FFmpeg `VideoCapture::from_file` (with `seek_frame`, `seek_timestamp_us`, `VideoDecodeLimits`) and `VideoWriter` supporting RIFF/AVI (`RawBgr24`/`Mjpeg`), ISO BMFF/MP4, numbered image sequences, zero-decode `EncodedPacket` (`Mjpeg`/`H264`/`H265`) passthrough, and direct **`PixelFormat::Y16 → Mat(U16)`** decoding (`FrameDecodeExt::decode_into_u16_mat`).
  - **Desktop Preview (`highgui`)**: Cross-platform `minifb 0.28` windows with close detection (`is_window_open`), strided 1/3/4-channel rendering, and OpenCV-compatible blocking `wait_key(0)`.
- **🎥 Pluggable Camera HAL (`CameraBackend`) & Multi-Platform Capture**:
  - Zero-cost `Camera<B: CameraBackend = PlatformBackend>` + `Box<dyn CameraBackend>`, `list_devices()` with USB `bus_info` topology, `open_by_id()`, pre-flight `permission_status()`, `timeout()` + `CancelHandle`, synchronous `CameraControls` (exposure/gain/focus/WB), dual sensor/host timestamps + `StreamStats`, atomic `set_resolution` rollback, zero-alloc direct `YCbCr → BGR` MJPEG decoding with Annex K DHT repair, and **`rustcv-doctor --backend native|uvc|libcamera`**.
  - External robotics middleware & dataset replay bridges (**MCAP**, **LeRobot**, **ROS 2**, **Zenoh**, **Dora-rs**) plug cleanly into `CameraBackend` as independent ecosystem crates without bloating core dependencies.

---

## 🖥️ Platform & Capture Backend Matrix

| Platform / Architecture | Capture Backend & SIMD | Status | Highlights |
| :--- | :--- | :--- | :--- |
| **Linux** (`x86_64`, `aarch64`, `riscv64gc`) | **V4L2** (+ opt-in **`libcamera`** / **`uvc`**) · **AVX2 / NEON / RISC-V scalar** | 🟢 Stable | Direct `ioctl` + `mmap` + `poll`/`eventfd` zero-copy capture, V4L2 `CameraControls`, experimental `libcamera` DMABUF bridge, `vivid` & `qemu-riscv64` CI. |
| **macOS** (`aarch64`, `x86_64`) | **AVFoundation** (+ opt-in **`uvc`**) · **NEON / AVX2** | 🟢 Stable | Modular ObjC bridge, `AVCaptureDeviceDiscoverySession`, discrete UVC FPS negotiation, `max_fps()`, Accelerate `vImage`. |
| **Windows** (`x86_64`) | **Media Foundation (MSMF)** (+ opt-in **`uvc`**) · **AVX2** | 🟢 Stable | Synchronous MSMF (`YUYV`/`NV12`/`BGRA32`/`MJPEG`), negative-pitch 2D stride safety, USB disconnect & COM lifecycle hardening. |
| **Android** (`aarch64`, `armv7`, `x86_64`) | **Camera2 NDK** (`API >= 24`) · **NEON / AVX2** | 🟢 Supported | Zero-bindgen `libcamera2ndk` + `libmediandk` backend with pure-Rust `YUV_420_888 → NV12` stride-safe packing. |
| **Cross-Platform USB** (Linux / macOS / Windows) | **Pure-Rust UVC 1.1/1.5** (`--features uvc`, `nusb`) | 🟢 Supported | Userspace `UvcBackend` descriptor parser, 26/34/48B Probe/Commit, bounded payload reassembler (`YUY2`/`NV12`/`Y16`/`MJPEG`), and `CameraControls`. |
| **WebAssembly** (`wasm32-unknown-unknown`) | **WASM SIMD128** (`default-features = false`) | 🟢 Stable | Pure-Rust `Mat`, 25+ `imgproc` ops, fused `blob`, and optional `imgcodecs`/`ndarray` (**~47.6 KiB** live demo at [rustcv.org](https://rustcv.org)). |

---

## 📦 Installation & Feature Flags

Requires **Rust 1.88+** (MSRV verified in CI). Add `rustcv` to your `Cargo.toml`:

```toml
[dependencies]
# Default desktop configuration (camera + highgui + imgcodecs)
rustcv = "0.5"

# High-throughput multi-core + AI tensor views + pure-Rust video containers + userspace UVC
# rustcv = { version = "0.5", features = ["parallel", "ndarray", "video-io", "uvc"] }

# Minimal headless edge capture (no GUI, no image codecs)
# rustcv = { version = "0.5", default-features = false, features = ["camera"] }

# Ultra-compact WebAssembly / pure core + imgproc (zero heavy dependencies)
# rustcv = { version = "0.5", default-features = false }
```

> 🐍 **Official Python Bindings (`rustcv-python`)**: Install via `pip install rustcv` for zero-copy PEP 3118 NumPy & CPU DLPack v1.0 interop plus a drop-in `import rustcv.cv2 as cv2` compatibility shim — see [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python).

| Feature | Default | Description |
| :--- | :---: | :--- |
| `camera` | Yes | Synchronous zero-copy capture (`videoio` + re-exported `rustcv-camera` HAL types). |
| `highgui` | Yes | Cross-platform desktop preview windows (`minifb 0.28`). |
| `imgcodecs` | Yes | 8-bit PNG/JPEG/BMP & 16-bit `U16` PNG file/memory codecs (`image 0.25`) with EXIF orientation & decode limits. |
| `parallel` | No | Controllable multi-core parallelism (`InlineWorkPool` + `ParallelConfig` / `ParallelPool`) shared across `imgproc` & camera decode. |
| `ndarray` | No | Zero-copy `ndarray` 3D/4D strided & planar tensor views (`as_array_view3`, `as_array_view4`). |
| `video-io` | No | Pure-Rust video container reader/writer (`VideoCapture::from_file`, `VideoWriter`, AVI/MP4/sequence, `EncodedPacket` passthrough). |
| `uvc` | No | Pure-Rust userspace UVC 1.1/1.5 camera backend (`UvcBackend` via `nusb`; enables `camera`). |
| `libcamera` | No | Experimental Linux `libcamera` HAL backend (`LibcameraBackend` for ISP/MIPI CSI-2 cameras; enables `camera`). |
| `ttf-font` | No | Custom TrueType/Unicode font rendering (`Font::from_file` / `Font::from_bytes` + `put_text_with_font`). |
| `turbojpeg` | No | Optional `libjpeg-turbo` C SIMD MJPEG decoder (default `zune-jpeg` already decodes `YCbCr → BGR` directly with 0 steady-state allocs). |
| `tracing` | No | Structured `tracing` diagnostics forwarded to `rustcv-camera`. |

---

## 🚀 Quick Start

### 1. Live Camera Capture, Hot-Reload & In-Place HUD (`VideoCapture`)

Matches [`rustcv/examples/camera_demo.rs`](https://github.com/RustCV/RustCV/blob/main/rustcv/examples/camera_demo.rs):

```rust
use rustcv::{
    highgui,    // Windowing and keyboard event loop
    imgproc,    // Zero-alloc image processing and 2D drawing
    prelude::*, // VideoCapture, Mat, Result, etc.
    CameraConfig,
};
use std::time::Instant;

fn main() -> rustcv::Result<()> {
    // Open camera 0 at 640x480 using the highest supported hardware FPS
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    // Backing buffer is allocated once and reused across frames (0 steady-state allocs)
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
            break; // ESC or 'q'
        }
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode { (1280, 720) } else { (640, 480) };
            let _ = cap.set_resolution(w, h); // Atomic rollback on failure
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

| 640×480 Live Pipeline | 1280×720 Hot-Reloaded (`max_fps`) |
| :---: | :---: |
| ![RustCV Camera 640x480](https://github.com/user-attachments/assets/bc2f355c-61eb-459c-86b5-756720ec8a48) | ![RustCV Camera 1280x720](https://github.com/user-attachments/assets/bcc37be4-0ae6-41b8-a164-f3cb9d34db9a) |

### 2. Zero-Copy Raw Hardware Capture & Single-Pass AI Tensor Export

```rust
use rustcv::core::mat::{ElementType, Mat};
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::{Camera, CameraConfig};

// A) Direct zero-copy borrowed access to kernel mmap / driver buffers:
let mut cam = Camera::open_with(0, CameraConfig::new().resolution(1280, 720).max_fps())?;
let raw = cam.next_frame()?; // Lifetime tied to `cam` — zero copy on Linux V4L2 mmap
println!("{}x{} {:?} (stride={})", raw.width(), raw.height(), raw.pixel_format(), raw.stride());

// B) Fused single-pass YOLOv8 F16 CHW preprocessing + zero-copy DLPack v1.0 view:
let src = Mat::try_new(720, 1280, 3)?;
let mut tensor = Mat::empty();
let cfg = BlobConfig::yolov8(640, 640).with_elem_type(ElementType::F16);
let letterbox_info = blob_from_image_into(&src, &mut tensor, &cfg)?;
let dlpack_view = tensor.as_dlpack_view(true)?; // [1, 3, 640, 640] kDLCPU = 1
```

---

## 🧪 Runnable Examples, Diagnostics & Verification

Every feature ships with a dedicated example (18 of 19 in `rustcv` plus `colorimetry_and_limits_demo` in `rustcv-camera` are **100% hardware-free** and smoke-tested in CI):

| Example / Tool | Command | Focus |
| :--- | :--- | :--- |
| **`mat_roi_demo`** | `cargo run --no-default-features --example mat_roi_demo -p rustcv` | Multi-type `Mat` (`U8`/`U16`/`F16`/`F32`), zero-copy `MatView` ROI, `ScratchBuf` |
| **`pyramid_hist_demo`** | `cargo run --no-default-features --example pyramid_hist_demo -p rustcv` | Fused Gaussian pyramids (`pyr_down`/`pyr_up`), histograms, `AlignedBuf` & `MatPool` |
| **`simd_parallel_demo`** | `cargo run --no-default-features --features parallel --example simd_parallel_demo -p rustcv` | `simd_backend()`, `InlineWorkPool` / `ParallelPool`, bit-exact `0 LSB` 1T vs. MT parity |
| **`dlpack_blob_demo`** | `cargo run --no-default-features --features parallel,ndarray --example dlpack_blob_demo -p rustcv` | Fused YOLOv8/CLIP `blob_from_image_into` (`F32`/`F16`), CPU DLPack v1.0 & `ndarray` |
| **`imgcodecs_demo`** | `cargo run --example imgcodecs_demo -p rustcv` | 8-bit PNG/JPEG/BMP & 16-bit `U16` PNG codecs, EXIF Orientation `1`–`8`, `ImageDecodeLimits` |
| **`color_transform_demo`** | `cargo run --example color_transform_demo -p rustcv` | All 7 `cvt_color_into` modes (incl. Q17 LUT HSV), `flip_into`, `rotate_into` |
| **`drawing_demo`** | `cargo run --example drawing_demo -p rustcv` | `rectangle`, `line`, `circle`, `polylines`, 5×7 `put_text`, optional `--features ttf-font` |
| **`resize_letterbox_demo`** | `cargo run --example resize_letterbox_demo -p rustcv` | 16-bit SIMD `resize_into` + YOLO/VLA `letterbox_into` inverse box projection |
| **`warp_remap_demo`** | `cargo run --example warp_remap_demo -p rustcv` | Analytical-clipped Q16 `warp_affine_into`, `warp_perspective_into`, `remap_into` |
| **`filter_edges_demo`** | `cargo run --example filter_edges_demo -p rustcv` | `gaussian_blur`, `box_blur`, `sharpen`, `sobel`, parallel `canny` & `clahe`, `threshold`, colormaps |
| **`morphology_contours_demo`** | `cargo run --example morphology_contours_demo -p rustcv` | `morphology_ex`, `connected_components_with_stats`, L2 `distance_transform`, `find_contours` |
| **`homography_undistort_demo`** | `cargo run --example homography_undistort_demo -p rustcv` | RANSAC `find_homography`, Brown-Conrady `undistort_into`, `match_template_into` + `min_max_loc` |
| **`video_io_demo`** | `cargo run --features video-io --example video_io_demo -p rustcv` | Pure-Rust AVI/MP4/sequence `VideoWriter` & `VideoCapture::from_file` + H.264 `EncodedPacket` |
| **`simulation_demo`** | `cargo run --example simulation_demo -p rustcv` | Hardware-free `SimulatedCamera` (`CameraBackend`) → `VideoCapture` pipeline |
| **`custom_backend_demo`** | `cargo run --example custom_backend_demo -p rustcv` | Pluggable `CameraBackend` HAL, `FrameSlot`, heterogeneous `Vec<Camera<Box<dyn CameraBackend>>>` |
| **`cancel_timeout_rollback_demo`** | `cargo run --example cancel_timeout_rollback_demo -p rustcv` | `timeout()`, cross-thread `CancelHandle`, `StreamStats`, atomic `set_resolution` rollback |
| **`colorimetry_and_limits_demo`** | `cargo run --example colorimetry_and_limits_demo -p rustcv-camera` | `BT.601`/`BT.709`/`BT.2020` YUV matrices, `FrameDecodeLimits`, Annex K MJPEG DHT repair |
| **`list_cameras`** | `cargo run --example list_cameras -p rustcv` | Device discovery, OS camera permissions, USB `bus_info` topology & native modes |
| **`camera_controls_demo`** | `cargo run --example camera_controls_demo -p rustcv` | `open_by_id()` and synchronous `CameraControls` (exposure, gain, focus, white balance) |
| **`rustcv-doctor`** | `cargo run -p rustcv-doctor --features uvc -- --backend native` | Hardware diagnostic CLI (`--backend native\|uvc\|libcamera`) & 3-second capture jitter/drop soak |
| **`camera_demo`** | `cargo run --release --example camera_demo -p rustcv` | Live webcam capture (`max_fps()`), HUD overlay, 480p ↔ 720p hot-reload |

```bash
# Run full unit, Golden Reference, SIMD/parallel 0-LSB parity, and 0-heap-allocation tests
cargo test --workspace --features parallel
cargo test -p rustcv --test zero_alloc --features parallel,ndarray,video-io

# Run dual-track head-to-head benchmarks against Native C++ OpenCV 5.1.0 & Python cv2
python3 tools/bench-opencv/run_compare.py --warmup 20 --iters 100
```

---

## 🏗️ Workspace & Engineering Documentation

The repository is organized as a lockstep 4-crate pure-Rust workspace (`rustcv`, `rustcv-camera`, `rustcv-doctor`, `rustcv-simulation`) plus an isolated `fuzz/` libFuzzer suite:

- **Architecture & Fixed-Point SIMD Proofs**: [`docs/ARCHITECTURE.md`](https://github.com/RustCV/RustCV/blob/main/docs/ARCHITECTURE.md) & [`ADR-0001` (Dual `Mat` Boundary)](https://github.com/RustCV/RustCV/blob/main/docs/adr/0001-camera-mat-vs-core-mat-boundary.md)
- **Benchmarks (Criterion & Dual-Track OpenCV `5.1.0`)**: [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)
- **OpenCV → RustCV Migration Guide**: [`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)
- **Official Python Bindings (`rustcv-python`)**: [`github.com/RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)
- **Roadmap (`v0.6` → `v1.0.0` LTS)**: [`docs/ROADMAP.md`](https://github.com/RustCV/RustCV/blob/main/docs/ROADMAP.md) & [`docs/IMPLEMENTATION_PLAN.md`](https://github.com/RustCV/RustCV/blob/main/docs/IMPLEMENTATION_PLAN.md)
- **38-Point Production Standards & Fuzzing**: [`docs/PRODUCTION_STANDARDS.md`](https://github.com/RustCV/RustCV/blob/main/docs/PRODUCTION_STANDARDS.md) & [`fuzz/README.md`](https://github.com/RustCV/RustCV/blob/main/fuzz/README.md)
- **Hardware Compatibility & Real-Machine QA Reports**: [`docs/HCL.md`](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md) & [`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md)
- **Changelog & Security Policy**: [`CHANGELOG.md`](https://github.com/RustCV/RustCV/blob/main/CHANGELOG.md) & [`SECURITY.md`](https://github.com/RustCV/RustCV/blob/main/SECURITY.md)

## 🤝 Contributing & License

Contributions of all kinds—hardware compatibility reports, Golden Reference tests, SIMD kernels, and external `CameraBackend` plugins—are welcome!

Dual-licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([`LICENSE-MIT`](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/10978942-9b9f-4453-bf1c-de31a27641ec" alt="RustCV Mark" width="36" height="36" />
  <br />
  Built with ❤️ in Rust · <a href="https://rustcv.org">rustcv.org</a>
</div>
