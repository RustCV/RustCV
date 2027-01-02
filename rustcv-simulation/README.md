<div align="center">
  <img src="https://github.com/user-attachments/assets/10978942-9b9f-4453-bf1c-de31a27641ec" alt="RustCV Mark" width="72" height="72" />

  # `rustcv-simulation`

  Deterministic, hardware-free synthetic camera backend (`SimulatedCamera`) for [**RustCV**](https://github.com/RustCV/RustCV) unit tests, CI pipelines, and stride/color-format verification.
</div>

---

`SimulatedCamera` implements `rustcv_camera::hal::CameraBackend` directly, allowing full camera capture, resolution hot-reload, cancellation (`CancelHandle`), and zero-allocation `VideoCapture::read(&mut frame)` pipelines to be tested on headless servers without physical cameras or kernel loopback drivers.

## Installation

```toml
[dependencies]
rustcv = "0.5"
rustcv-simulation = "0.5"
```

## Quick Start

```rust
use rustcv::{prelude::*, CameraConfig, PixelFormat};
use rustcv_simulation::{Pattern, SimulatedCamera};

fn main() -> rustcv::Result<()> {
    let backend = SimulatedCamera::new(640, 480)
        .with_pattern(Pattern::Checkerboard { tile_size: 32 })
        .with_pixel_format(PixelFormat::Yuyv)
        .with_row_padding(16)
        .with_max_frames(10);

    let cfg = CameraConfig::new().resolution(640, 480);
    let mut cap = VideoCapture::from_backend(backend, "sim0", cfg)?;
    let mut frame = Mat::empty();

    while cap.read(&mut frame)? {
        assert_eq!((frame.cols, frame.rows, frame.channels), (640, 480, 3));
    }
    Ok(())
}
```

## Features

- **Deterministic Patterns**: `Pattern::ColorBars`, `Pattern::Checkerboard { tile_size }`, and `Pattern::SolidBgr(b, g, r)`.
- **Full Pixel-Format Coverage**: Synthesizes native `Bgr24`, `Bgra32`, `Rgb24`, `Yuyv` (YUV 4:2:2), and `Nv12` (YUV 4:2:0) buffers (with odd-width row-stride bounds safety on `next_frame()`) to exercise real `rustcv-camera` SIMD decoders in CI.
- **Stride & Padding Verification**: `.with_row_padding(bytes)` injects non-zero row padding to catch stride assumptions early.
- **Finite or Continuous Streams**: `.with_max_frames(n)` cleanly terminates capture loops in automated tests.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or [MIT License](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT) at your option.
