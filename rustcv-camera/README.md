# `rustcv-camera`

Cross-platform, synchronous, zero-copy camera capture engine powering [RustCV](../README.md).

## Features

- **Zero-Copy Frame Access**: `Camera::next_frame()` returns `Frame<'_>` with a compile-time lifetime tied to the backend buffer (direct kernel `mmap` slice on Linux V4L2).
- **Zero Async Runtime Overhead**: Pure synchronous blocking capture—no Tokio, no background channel frame copies.
- **Cross-Platform Native Backends** (selected automatically via `target_os`):
  - **Linux**: Direct V4L2 `ioctl` + `mmap` ring buffers (no `libv4l` C dependency), auto-disables `exposure_dynamic_framerate` to prevent low-light FPS drops.
  - **macOS**: Thin Objective-C/ARC AVFoundation bridge (`bridge.m`), `32BGRA` output with Accelerate `vImage` hardware scaling.
  - **Windows**: Pure-synchronous Media Foundation (`IMFSourceReaderCallback` + `Mutex`/`Condvar`) with 2D stride handling.
- **Stride-Aware Decoding**: Built-in `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and `MJPEG` decoders.
  - Optional `turbojpeg` feature reuses a single `turbojpeg::Decompressor` across frames for SIMD-accelerated JPEG decoding.
  - Without `turbojpeg`, falls back to pure-Rust `jpeg-decoder` (and prefers uncompressed formats during negotiation).
- **Dynamic Resolution Hot-Reload**: `set_resolution(width, height)` cleanly stops, releases, and re-opens the hardware stream.

## Quick Start

### Rust-Idiomatic Zero-Copy API

```rust
use rustcv_camera::{Camera, CameraConfig};

fn main() -> rustcv_camera::Result<()> {
    let mut cam = Camera::open_with(0, CameraConfig::new().resolution(1280, 720).fps(30))?;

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
use rustcv_camera::{Mat, VideoCapture};

fn main() -> rustcv_camera::Result<()> {
    let mut cap = VideoCapture::open(0)?;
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
rustcv-camera = "0.2"

# Optional: SIMD-accelerated TurboJPEG MJPEG decoding
# rustcv-camera = { version = "0.2", features = ["turbojpeg"] }
```

## Examples & Tests

```bash
# Run unit tests (no camera hardware required)
cargo test -p rustcv-camera --lib

# Run live camera demos (requires camera hardware)
cargo run --example camera_demo -p rustcv-camera
cargo run --example zero_copy_demo -p rustcv-camera
```
