<div align="center">
  <img src="https://github.com/user-attachments/assets/10978942-9b9f-4453-bf1c-de31a27641ec" alt="RustCV Mark" width="72" height="72" />

  # `rustcv-camera`

  Cross-platform, synchronous, zero-copy camera capture engine and pluggable `CameraBackend` HAL powering [**RustCV**](https://github.com/RustCV/RustCV) ([rustcv.org](https://rustcv.org)).
</div>

---

## Features

- **Pluggable Zero-Cost Camera HAL (`hal::CameraBackend`)**: `Camera<B: CameraBackend = PlatformBackend>` delivers zero-overhead static dispatch for native OS drivers while `impl CameraBackend for Box<dyn CameraBackend>` enables heterogeneous multi-camera containers and external ecosystem plugins (MCAP, LeRobot, ROS 2, Zenoh, Dora-rs, vendor SDKs).
- **6 Built-In Native & Userspace Capture Backends**:
  - **Linux (`V4L2`)**: Direct `ioctl` + `mmap` + `poll`/`eventfd` zero-copy capture with bounded queue/cancellation recovery and V4L2 `CameraControls`.
  - **macOS (`AVFoundation`)**: Modular Objective-C bridge (`AVCaptureDeviceDiscoverySession`, `pthread_cond_timedwait`, discrete UVC FPS negotiation, Accelerate `vImage`).
  - **Windows (`Media Foundation`)**: Synchronous MSMF (`YUYV`/`NV12`/`BGRA32`/`MJPEG`) with negative-pitch 2D stride safety, USB disconnect wakeups, and race-free MTA COM shutdown.
  - **Android (`Camera2 NDK`, `API >= 24`)**: Zero-bindgen `libcamera2ndk` + `libmediandk` backend (`PlatformBackend` on `target_os = "android"`) with pure-Rust 0-`unsafe` `YUV_420_888 → NV12` packing.
  - **Pure-Rust Userspace UVC (`--features uvc`)**: Cross-platform USB Video Class 1.1/1.5 `UvcBackend` via `nusb` (descriptor parser, 26/34/48-byte Probe/Commit, bounded `UvcPayloadAssembler` for `YUY2`/`NV12`/`Y16`/`MJPEG`, and `CameraControls`).
  - **Experimental Linux `libcamera` (`--features libcamera`)**: Zero-extra-crate `LibcameraBackend` with pure-Rust DRM FourCC/colorimetry validation and page-aligned DMABUF C++17 bridge.
- **Cross-Architecture SIMD & Bounded Parallel Decoding**: Bit-exact (`0 LSB`) ARM64 NEON, x86_64 AVX2, and RISC-V 64 branchless scalar `YUYV`/`NV12` decoders (`rustcv_camera::simd_backend()`), plus optional `parallel` feature sharing a bounded worker pool with `rustcv`.
- **Zero-Alloc & Colorimetry-Aware Decoding + High-Bit-Depth/Compressed Transport**: Built-in `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and direct zero-allocation `YCbCr → BGR` `MJPEG` decoders respecting `BT.601`/`BT.709`/`BT.2020` + `Limited`/`Full` ranges, automatic Annex K Huffman table (`DHT`) injection, strict `FrameDecodeLimits`, plus raw `PixelFormat::Y16` and `fcc::{H264, HEVC, H265}` transport.
- **Device Discovery, Pre-Flight Permissions, Controls & Atomic Rollback**: `Camera::list_devices()` (with USB `bus_info`), `open_by_id()`, `permission_status()` / `request_permission()`, `timeout(Duration)` + `CancelHandle`, synchronous `CameraControls`, dual sensor/host timestamps + `StreamStats`, and atomic `set_resolution` rollback preserving stopped state.

## Quick Start

### Device Discovery + Zero-Copy Capture with Timeout & CancelHandle

```rust
use std::time::Duration;
use rustcv_camera::{Camera, CameraConfig};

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

### OpenCV-Compatible API (Reusable `Mat`)

```rust
use rustcv_camera::{CameraConfig, Mat, VideoCapture};

fn main() -> rustcv_camera::Result<()> {
    let mut cap = VideoCapture::open_with(0, CameraConfig::new().resolution(640, 480).max_fps())?;
    let mut mat = Mat::new();

    while cap.read(&mut mat)? {
        println!("{}x{} BGR ({:?})", mat.cols(), mat.rows(), mat.color_space());
    }
    Ok(())
}
```

## Optional Features

```toml
[dependencies]
# Pure-Rust MJPEG (direct YCbCr -> BGR) and SIMD YUV decoding, zero C library dependencies on Linux
rustcv-camera = "0.5"

# Optional userspace UVC (nusb), experimental Linux libcamera, parallel YUV decode, turbojpeg, or tracing
# rustcv-camera = { version = "0.5", features = ["uvc", "parallel", "turbojpeg", "tracing"] }
```

## Diagnostics, Examples & Tests

```bash
# Run hardware-free unit & UVC parser/assembler tests
cargo test -p rustcv-camera --features uvc

# One-command hardware diagnostics & 3-second jitter/drop profiler
cargo run -p rustcv-doctor --features uvc -- --backend native
cargo run -p rustcv-doctor --features uvc -- --backend uvc

# Run live camera demos
cargo run --release --example raw_camera_demo -p rustcv-camera
cargo run --release --example zero_copy_demo -p rustcv-camera
cargo run --release --example resolution_bench -p rustcv-camera
```
