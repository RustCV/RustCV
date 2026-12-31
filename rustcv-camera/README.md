# `rustcv-camera`

Cross-platform, synchronous, zero-copy camera capture engine and pluggable `CameraBackend` HAL powering [RustCV](https://github.com/RustCV/RustCV) ([rustcv.org](https://rustcv.org)).

## Features (`v0.5`)

- **Cross-Architecture SIMD & Bounded Parallel Decoding**: Bit-exact (`0 LSB`) ARM64 NEON, x86_64 AVX2, and RISC-V 64 branchless scalar `YUYV`/`NV12` decoders (`rustcv_camera::simd_backend()`), plus optional `parallel` feature sharing a bounded Rayon pool with `rustcv`.
- **Pluggable Zero-Cost Camera HAL (`hal::CameraBackend`)**: `Camera<B: CameraBackend = PlatformBackend>` delivers zero-overhead static dispatch for native OS drivers while `impl CameraBackend for Box<dyn CameraBackend>` enables heterogeneous multi-camera containers and external vendor SDK crates (RealSense, Orbbec, ZED, GigE/GenICam, custom RTOS BSPs).
- **Device Discovery, Platform IDs & Pre-Flight Permissions**: `Camera::list_devices()` enumerates capture devices with `id`, USB `bus_info` topology, and native `CameraMode` lists; `Camera::open_by_id()` opens by platform ID (macOS `uniqueID`, Windows symbolic link, or Linux `/dev/videoN` and persistent `/dev/v4l/by-id/*` symlinks); `Camera::permission_status()` / `request_permission()` provide non-blocking privacy checks with distinct `CameraError::PermissionDenied`.
- **Timeouts, Graceful Cancellation & Disconnect Safety**: `CameraConfig::timeout(Duration)` and cross-thread `CancelHandle` unblock `next_frame()` / `read_decoded()` cleanly via Linux `poll + eventfd`, macOS `pthread_cond_timedwait`, and Windows `FrameSlot` (`hrstatus` USB disconnect detection).
- **Dual Timestamps, Colorimetry & Stream Telemetry**: Every `Frame` carries `sensor_timestamp_us`, `host_arrival_timestamp_us`, `ClockDomain`, `ColorSpace`/`ColorRange`, and optional `FrameMetadata`; `Camera::stats()` reports delivered frames, sequence-gap drops, and decode errors.
- **Synchronous Hardware Controls (`CameraControls`)**: Exposure, gain, focus, and white balance across Linux V4L2 (`VIDIOC_G_CTRL`/`S_CTRL`/`QUERYCTRL`), Windows MSMF (`IAMCameraControl`/`IAMVideoProcAmp`), and macOS AVFoundation (`AVCaptureDevice`).
- **Hardened Zero-Alloc & Colorimetry-Aware Decoding**: Built-in `YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`, and direct zero-allocation `YCbCr → BGR` `MJPEG` decoders respecting `BT.601`/`BT.709` + `Limited`/`Full` ranges, enforcing cross-platform `FrameDecodeLimits` (capture buffers, progressive/multi-scan working sets, and pre-decode EOI checks), and automatically injecting ISO/IEC 10918-1 Annex K Huffman tables (`DHT`) for non-compliant UVC MJPEG cameras.
- **Atomic Resolution Hot-Reload**: `set_resolution(width, height)` automatically rolls back to the previous working configuration if re-opening fails.

## Quick Start

### Device Discovery + Zero-Copy Capture with Timeout & CancelHandle

```rust
use std::time::Duration;
use rustcv_camera::{Camera, CameraConfig};

fn main() -> rustcv_camera::Result<()> {
    println!("Permission: {:?}", Camera::permission_status());
    let devices = Camera::list_devices()?;
    for dev in &devices {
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
# Pure-Rust MJPEG and YUV decoding with NEON/AVX2 where available, zero C library dependencies on Linux
# zune-jpeg decodes YCbCr MJPEG directly to BGR on the caller without touching Rayon.
rustcv-camera = "0.5"

# Optional Rayon row-striped YUV decoding, libjpeg-turbo for MJPEG, and tracing
# rustcv-camera = { version = "0.5", features = ["parallel", "turbojpeg", "tracing"] }
```

## Diagnostics, Examples & Tests

```bash
# Run hardware-free unit tests
cargo test -p rustcv-camera --lib

# One-command hardware diagnostics & 3-second jitter/drop profiler
cargo run -p rustcv-doctor --release

# Run live camera demos
cargo run --release --example raw_camera_demo -p rustcv-camera
cargo run --release --example zero_copy_demo -p rustcv-camera
cargo run --release --example resolution_bench -p rustcv-camera
```
