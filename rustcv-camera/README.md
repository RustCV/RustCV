<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" />
    <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" alt="RustCV Mark" width="72" height="72" />
  </picture>

  # `rustcv-camera`

  Cross-platform camera capture library and pluggable `CameraBackend` interface powering [**RustCV**](https://github.com/RustCV/RustCV) ([rustcv.org](https://rustcv.org)).
</div>

---

## Overview

`rustcv-camera` provides a unified Rust API for discovering cameras, reading live frames, controlling hardware settings, and decoding common pixel formats across desktop and mobile platforms.

- **Pluggable `CameraBackend` trait**: Swap between native OS drivers, userspace USB/UVC, synthetic test cameras, or custom backends through a single interface.
- **Built-in platform backends**: Supports Linux (`V4L2`), macOS (`AVFoundation`), Windows (`Media Foundation`), and Android (`Camera2`), plus optional pure-Rust USB/UVC (`--features uvc` via `nusb`) and experimental Linux `libcamera` (`--features libcamera`).
- **Format decoding & colorimetry**: Converts `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and `MJPEG` into BGR frames while respecting `BT.601`, `BT.709`, and `BT.2020` color spaces and ranges and decode size limits; also exposes raw `Y16`, `H264`, and `H265` transport.
- **Operational controls**: Includes device discovery (`list_devices`, `open_by_id`), OS permission checks, camera controls (exposure, gain, focus, white balance), timeouts, cross-thread cancellation (`CancelHandle`), sensor/host timestamps, stream statistics, and resolution-change rollback on error.

## Installation & Optional Features

```toml
[dependencies]
# Default: native OS backend with pure-Rust MJPEG and SIMD YUV decoding
rustcv-camera = "0.6"

# Optional features: userspace USB/UVC, Linux libcamera, parallel decode, turbojpeg, tracing
# rustcv-camera = { version = "0.6", features = ["uvc", "parallel", "turbojpeg", "tracing"] }
```

## Usage

### Device Discovery & Raw Frame Capture

```rust
use rustcv_camera::{Camera, CameraConfig};
use std::time::Duration;

fn main() -> rustcv_camera::Result<()> {
    println!("Permission: {:?}", Camera::permission_status());
    for dev in Camera::list_devices()? {
        println!("[{}] {} (id={}, bus={:?})", dev.index, dev.name, dev.id, dev.bus_info);
    }

    let config = CameraConfig::new()
        .resolution(1280, 720)
        .max_fps()
        .timeout(Duration::from_secs(2));
    let mut cam = Camera::open_with(0, config)?;

    for _ in 0..100 {
        let frame = cam.next_frame()?;
        println!(
            "#{} {}x{} {:?} sensor={}us host={}us",
            frame.sequence(),
            frame.width(),
            frame.height(),
            frame.pixel_format(),
            frame.sensor_timestamp_us(),
            frame.host_arrival_timestamp_us(),
        );
    }

    println!("Stats: {:?}", cam.stats());
    Ok(())
}
```

### Decoded BGR Frame Capture (`VideoCapture`)

```rust
use rustcv_camera::{CameraConfig, Mat, VideoCapture};

fn main() -> rustcv_camera::Result<()> {
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::open_with(0, config)?;
    let mut mat = Mat::new();

    while cap.read(&mut mat)? {
        println!("{}x{} BGR ({:?})", mat.cols(), mat.rows(), mat.color_space());
    }
    Ok(())
}
```

## Diagnostics, Examples & Tests

```bash
cargo test -p rustcv-camera --features uvc
cargo run -p rustcv-doctor --features uvc -- --backend native
cargo run --release --example raw_camera_demo -p rustcv-camera
cargo run --release --example zero_copy_demo -p rustcv-camera
cargo run --release --example resolution_bench -p rustcv-camera
```

## License

Dual-licensed under either [Apache License, Version 2.0](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or [MIT License](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT), at your option.
