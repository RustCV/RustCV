---
title: Quick Start
description: Capture live camera frames, draw overlays, hot-reload resolution, and run RustCV's hardware-free examples.
---

This complete example opens camera index `0` at `640x480` using the highest supported hardware FPS (`max_fps()`), draws a tracking box and FPS HUD, and lets you press **Space** to hot-reload between `640x480` and `1280x720`.

```rust
use rustcv::Result;
use rustcv::{highgui, imgproc, prelude::*, CameraConfig};
use std::time::Instant;

fn main() -> Result<()> {
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    let mut frame = Mat::empty();
    let mut high_res = false;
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
            break; // ESC, 'q', or closing the window
        }
        if key == 32 {
            high_res = !high_res;
            let (w, h) = if high_res { (1280, 720) } else { (640, 480) };
            cap.set_resolution(w, h)?;
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

Run the live desktop camera example from the repository:

```bash
cargo run --release --example camera_demo -p rustcv
```

## Hardware-Free Examples

You can explore `rustcv`'s core `Mat`, `imgcodecs`, `imgproc`, `CameraBackend` HAL, and simulation pipelines without attaching a physical camera — 12+ hardware-free examples run directly in any terminal or headless CI environment:

| Example | Command | Highlights |
| :--- | :--- | :--- |
| `mat_roi_demo` | `cargo run --example mat_roi_demo -p rustcv --no-default-features` | Multi-type `Mat` (`U8`/`U16`/`F32`), zero-copy `MatView`/`MatViewMut` ROI, padded strides, overflow safety |
| `imgcodecs_demo` | `cargo run --example imgcodecs_demo -p rustcv` | `imencode`/`imdecode`/`imwrite`/`imread`, `ImreadMode`, EXIF orientation, `ImageDecodeLimits` bomb defense |
| `color_transform_demo` | `cargo run --example color_transform_demo -p rustcv` | All 7 `ColorConversionCode` variants, `flip_into`, `rotate_into` with zero-alloc buffer reuse |
| `drawing_demo` | `cargo run --example drawing_demo -p rustcv` | Filled & stroked `rectangle`, `line`, `circle`, `polylines`, and 5×7 `put_text` on 1ch & 3ch images |
| `resize_letterbox_demo` | `cargo run --example resize_letterbox_demo -p rustcv` | `resize_into` (`Nearest`/`Bilinear`), `letterbox_into`, and `LetterboxInfo` inverse bounding-box mapping |
| `warp_remap_demo` | `cargo run --example warp_remap_demo -p rustcv` | `get_rotation_matrix_2d`, `warp_affine_into`, `warp_perspective_into`, and `F32` LUT `remap_into` |
| `filter_edges_demo` | `cargo run --example filter_edges_demo -p rustcv` | `gaussian_blur_into`, `box_blur_into`, `sharpen_into`, `sobel_into`, `canny_into`, `threshold_into` (`Binary`/`Mean`/`Otsu`), `clahe_into`, `apply_color_map_into` (`Jet`/`Inferno`) |
| `simulation_demo` | `cargo run --example simulation_demo -p rustcv` | End-to-end `rustcv-simulation` strided YUYV capture, hot-reload, drawing, and PNG verification |

> **Low-level `rustcv-camera` preview:** The standalone `rustcv-camera` hardware preview example is named `raw_camera_demo` (`cargo run --release --example raw_camera_demo -p rustcv-camera`).
