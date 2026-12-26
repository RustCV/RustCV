# `rustcv-camera`

Cross-platform, synchronous, zero-copy camera capture engine powering [RustCV](https://github.com/RustCV/RustCV) ([rustcv.org](https://rustcv.org)).

## Features

- **Zero-Copy Frame Access**: `Camera::next_frame()` returns `Frame<'_>` with a compile-time lifetime tied to the backend buffer (direct kernel `mmap` slice on Linux V4L2).
- **Zero Async Runtime Overhead**: Pure synchronous blocking capture—no Tokio, no background channel frame copies.
- **Explicit Frame-Rate Control**: `Camera::open(0)` keeps a safe `640x480 @ 30fps` default (low-light & multi-camera USB friendly), while `CameraConfig::new().max_fps()` selects the highest hardware FPS supported at the negotiated resolution.
- **Cross-Platform Native Backends** (selected automatically via `target_os`):
  - **Linux**: Direct V4L2 `ioctl` + `mmap` ring buffers (no `libv4l` C dependency), `VIDIOC_ENUM_FRAMEINTERVALS` max-FPS negotiation, auto-disables `exposure_dynamic_framerate` to prevent low-light FPS drops.
  - **macOS**: Thin Objective-C/ARC AVFoundation bridge (`bridge.m`), native `AVCaptureDeviceFormat` & discrete UVC FPS negotiation (`32BGRA`, zero scaling when native resolution matches, Accelerate `vImage` fallback).
  - **Windows**: Pure-synchronous Media Foundation (`IMFSourceReaderCallback` + `Mutex`/`Condvar`) with 2D stride handling and `max_fps()` negotiation.
- **Stride-Aware Decoding**: Built-in `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and `MJPEG` decoders.
  - Optional `turbojpeg` feature reuses a single `turbojpeg::Decompressor` across frames for SIMD-accelerated JPEG decoding.
  - Without `turbojpeg`, falls back to pure-Rust `jpeg-decoder`; format negotiation prioritizes resolution and achievable FPS first, using uncompressed `YUYV`/`NV12` as a tie-breaker on equal FPS.
- **Dynamic Resolution Hot-Reload**: `set_resolution(width, height)` cleanly stops, releases, and re-opens the hardware stream while preserving your FPS/format policy.

## Quick Start

### Rust-Idiomatic Zero-Copy API

```rust
use rustcv_camera::{Camera, CameraConfig};

fn main() -> rustcv_camera::Result<()> {
    // Open at 1280x720 using the highest supported hardware FPS (or `.fps(30)` for fixed 30fps)
    let config = CameraConfig::new().resolution(1280, 720).max_fps();
    let mut cam = Camera::open_with(0, config)?;

    for _ in 0..100 {
        let frame = cam.next_frame()?;
        println!(
            "#{} {}x{} {:?} stride={} bytes={}",
            frame.sequence(),
            frame.width(),
            frame.height(),
            frame.pixel_format(),
            frame.stride(),
            frame.data().len(),
        );
    }
    Ok(())
}
```

### OpenCV-Compatible API (Reusable `Mat`)

```rust
use rustcv_camera::{CameraConfig, Mat, VideoCapture};

fn main() -> rustcv_camera::Result<()> {
    let mut cap = VideoCapture::open_with(0, CameraConfig::new().resolution(640, 480).max_fps())?;
    let mut mat = Mat::new();

    while cap.read(&mut mat)? {
        println!("{}x{} BGR", mat.cols(), mat.rows());
    }
    Ok(())
}
```

## Optional Features

```toml
[dependencies]
# Default: pure-Rust JPEG fallback, zero C library dependencies on Linux
rustcv-camera = "0.3"

# Optional: SIMD-accelerated TurboJPEG MJPEG decoding
# rustcv-camera = { version = "0.3", features = ["turbojpeg"] }
```

## Examples & Tests

```bash
# Run unit tests (no camera hardware required)
cargo test -p rustcv-camera --lib

# Run live camera demos (requires camera hardware)
cargo run --release --example raw_camera_demo -p rustcv-camera
cargo run --release --example zero_copy_demo -p rustcv-camera
cargo run --release --example zero_copy_demo -p rustcv-camera -- 1280 720
cargo run --release --example resolution_bench -p rustcv-camera
```
