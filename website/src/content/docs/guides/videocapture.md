---
title: VideoCapture API
description: OpenCV-compatible synchronous capture with zero-copy Mat buffer reuse and hot-reloading.
---

`rustcv::videoio::VideoCapture` mirrors OpenCV's `cv::VideoCapture` while running directly on top of `rustcv-camera` with zero hidden async threads.

## Opening a Camera

```rust
use rustcv::{prelude::*, CameraConfig, PixelFormat};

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

## Dynamic Resolution Hot-Reload (With Atomic Rollback)

```rust
cap.set_resolution(1280, 720)?;
```

`set_resolution` cleanly stops the stream, re-opens at the requested resolution, and restarts streaming. If re-opening fails, `v0.4.0` automatically rolls back to the previous working configuration so the camera handle stays usable.

## Device Discovery, Pluggable Backends & Controls (`v0.4.0`)

```rust
use std::time::Duration;
use rustcv::{prelude::*, CameraConfig};

let devices = VideoCapture::list_devices()?;
let cfg = CameraConfig::new()
    .resolution(1280, 720)
    .max_fps()
    .timeout(Duration::from_secs(2));
let mut cap = VideoCapture::open_by_id(&devices[0].id, cfg)?;

let cancel = cap.cancel_handle(); // unblock `cap.read()` from another thread
if let Some(ctrl) = cap.controls() {
    let _ = ctrl.set_auto_white_balance(true);
}
println!("Stream stats: {:?}", cap.stats());
```

Custom or simulated capture engines implementing `CameraBackend` attach directly via `VideoCapture::from_backend(backend, "id", config)`.
