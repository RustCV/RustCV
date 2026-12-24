---
title: Simulation & Testing
description: Test your entire RustCV pipeline in headless CI without physical camera hardware.
---

`rustcv-simulation` provides `SimulatedCamera`, a pure-Rust synthetic frame generator supporting `BGR24`, `RGB24`, `BGRA32`, `YUYV`, and `NV12`—including configurable trailing row padding (`row_padding`) to verify stride handling.

## Using `SimulatedCamera` with `VideoCapture`

Implement `rustcv::videoio::FrameSource` and pass it to `VideoCapture::from_source`:

```rust
use rustcv::{Mat, PixelFormat, videoio::{FrameSource, VideoCapture}};
use rustcv_camera::OwnedFrame;
use rustcv_simulation::{Pattern, SimulatedCamera};

struct SimSource(SimulatedCamera);

impl FrameSource for SimSource {
    fn next_frame(&mut self) -> rustcv::Result<Option<OwnedFrame>> {
        Ok(self.0.next_frame())
    }
    fn set_resolution(&mut self, w: u32, h: u32) -> rustcv::Result<()> {
        self.0.set_resolution(w, h);
        Ok(())
    }
    fn width(&self) -> u32 { self.0.width() }
    fn height(&self) -> u32 { self.0.height() }
}

let sim = SimulatedCamera::new(64, 48)
    .with_pixel_format(PixelFormat::Yuyv)
    .with_row_padding(16)
    .with_pattern(Pattern::ColorBars)
    .with_max_frames(5);

let mut cap = VideoCapture::from_source(Box::new(SimSource(sim)));
let mut mat = Mat::empty();
while cap.read(&mut mat)? {
    assert_eq!((mat.cols, mat.rows), (64, 48));
}
```

## Running Workspace Tests & Benchmarks

```bash
# Unit, integration, and zero-allocation CountingAllocator CI tests
cargo test --workspace

# Run Criterion imgproc benchmarks
cargo bench -p rustcv --bench imgproc
```
