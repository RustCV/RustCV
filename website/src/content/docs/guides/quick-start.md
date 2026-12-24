---
title: Quick Start
description: Capture live camera frames, draw overlays, hot-reload resolution, and display in a window.
---

This complete example opens camera index `0` at `640x480` using the highest supported hardware FPS (`max_fps()`), draws a tracking box and FPS HUD, and lets you press **Space** to hot-reload between `640x480` and `1280x720`.

```rust
use anyhow::Result;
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
            break; // ESC or 'q'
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

Run the bundled example from the repository:

```bash
cargo run --release --example camera_demo -p rustcv
```
