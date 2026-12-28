---
title: Simulation & Testing
description: Test your entire RustCV pipeline in headless CI without physical camera hardware, and validate real V4L2 drivers with vivid and rustcv-doctor.
---

`rustcv-simulation` (`rustcv-simulation = "0.5"` on crates.io) provides `SimulatedCamera`, a pure-Rust synthetic `CameraBackend` supporting `BGR24`, `RGB24`, `BGRA32`, `RGBA32`, `Gray8`, `YUYV`, and `NV12`—including configurable trailing row padding (`row_padding`) to verify stride handling.

## Using `SimulatedCamera` with `VideoCapture`

In `v0.4.0+`, `SimulatedCamera` implements `rustcv_camera::CameraBackend` directly—pass it straight into `VideoCapture::from_backend(...)` (or `Camera::from_backend(...)`) with zero wrapper boilerplate:

```rust
use rustcv::{CameraConfig, Mat, PixelFormat, VideoCapture};
use rustcv_simulation::{Pattern, SimulatedCamera};

let sim = SimulatedCamera::new(64, 48)
    .with_pixel_format(PixelFormat::Yuyv)
    .with_row_padding(16)
    .with_pattern(Pattern::ColorBars)
    .with_max_frames(5);

let mut cap = VideoCapture::from_backend(sim, "sim0", CameraConfig::new())?;
let mut mat = Mat::empty();
while cap.read(&mut mat)? {
    assert_eq!((mat.cols, mat.rows), (64, 48));
}
```

## Hardware Diagnostics & Linux `vivid` CI

```bash
# Unit, integration, and zero-allocation CountingAllocator CI tests
cargo test --workspace

# Inspect OS backend, permissions, USB topology, native modes, controls & 3s capture soak
cargo run -p rustcv-doctor

# On Linux with the kernel `vivid` virtual V4L2 driver:
sudo modprobe vivid n_devs=1 node_types=0x1
RUSTCV_REQUIRE_VIVID=1 cargo test -p rustcv-camera --test vivid_v4l2 -- --nocapture

# Run Criterion imgproc benchmarks
cargo bench -p rustcv --bench imgproc
```
