<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" />
    <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" alt="RustCV Mark" width="72" height="72" />
  </picture>

  # `rustcv-simulation`

  Synthetic camera backend (`SimulatedCamera`) for testing [**RustCV**](https://github.com/RustCV/RustCV) pipelines without physical camera hardware.
</div>

---

`SimulatedCamera` implements `rustcv_camera::hal::CameraBackend`, letting you run unit tests and CI checks for capture loops, resolution changes, cancellation, row padding, and pixel-format decoding on headless machines.

## Installation

```toml
[dependencies]
rustcv = "0.6"
rustcv-simulation = "0.6"
```

## Usage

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

- **Test patterns**: `Pattern::ColorBars`, `Pattern::Checkerboard { tile_size }`, and `Pattern::SolidBgr(b, g, r)`.
- **5 pixel formats**: Generates `Bgr24`, `Bgra32`, `Rgb24`, `Yuyv`, and `Nv12` frames so tests exercise real format decoders.
- **Custom row padding**: `.with_row_padding(bytes)` adds trailing bytes per row to test stride handling.
- **Bounded frame count**: `.with_max_frames(n)` stops the stream cleanly after `n` frames.

## License

Dual-licensed under either [Apache License, Version 2.0](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or [MIT License](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT), at your option.
