---
title: VideoCapture API
description: OpenCV-compatible synchronous capture with zero-copy Mat buffer reuse and hot-reloading.
---

`rustcv::videoio::VideoCapture` mirrors OpenCV's `cv::VideoCapture` while running directly on top of `rustcv-camera` with zero hidden async threads.

## Opening a Camera

```rust
use rustcv::{CameraConfig, PixelFormat, VideoCapture};

// Default safe 640x480 @ 30fps (low-light & multi-camera USB friendly)
let mut cap = VideoCapture::new(0)?;

// Highest hardware FPS supported at 1280x720 (e.g. 60fps on UVC cameras)
let max_cfg = CameraConfig::new().resolution(1280, 720).max_fps();
let mut cap_fast = VideoCapture::with_config(0, max_cfg)?;

// Explicit hardware configuration
let cfg = CameraConfig::new()
    .resolution(1280, 720)
    .fps(60)
    .pixel_format(PixelFormat::Yuyv)
    .buffer_count(8);
let mut cap_hd = VideoCapture::with_config(0, cfg)?;
```

## Zero-Allocation Hot Loop

Pass the same `Mat` into `cap.read(&mut mat)` across frames. Internally, `VideoCapture` moves `mat.data` into `rustcv-camera` for decoding and moves it back—no intermediate `Vec<u8>` is allocated after the first frame:

```rust
let mut mat = Mat::empty();
while cap.read(&mut mat)? {
    // mat.data is tightly packed BGR24 (cols * rows * 3 bytes)
}
```

## Dynamic Resolution Hot-Reload

```rust
cap.set_resolution(1280, 720)?;
```

`set_resolution` cleanly stops the stream, releases the OS device handle, re-opens at the requested resolution, and restarts streaming.
