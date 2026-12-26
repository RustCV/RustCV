---
title: Zero-Copy Camera API
description: Access raw hardware buffers with compile-time lifetime safety via rustcv::Camera.
---

When you need raw pixel bytes (`YUYV`, `NV12`, `MJPEG`, `BGRA32`) without paying for BGR decoding or buffer copies, use `Camera` (re-exported by `rustcv` from `rustcv-camera`).

## Compile-Time Lifetime Safety

`Camera::next_frame(&mut self)` returns `Result<Frame<'_>>`. Because `Frame<'_>` borrows `&mut self`, Rust's borrow checker prevents calling `next_frame()` again while a previous frame is still alive—guaranteeing kernel `mmap` buffers are never overwritten while in use:

```rust
use rustcv::{Camera, CameraConfig};

// Safe default (640x480 @ 30fps), or opt in to `.max_fps()`:
let mut cam = Camera::open_with(0, CameraConfig::new().resolution(640, 480).max_fps())?;

{
    let frame = cam.next_frame()?;
    let raw: &[u8] = frame.data();
    println!("seq={} stride={} len={}", frame.sequence(), frame.stride(), raw.len());
} // `frame` dropped here — buffer ready to be re-queued on next call

let frame2 = cam.next_frame()?;
```

## Detaching a Frame (`OwnedFrame`)

If you need to send a frame to another thread or store it in a queue, call `frame.to_owned()`:

```rust
let owned = cam.next_frame()?.to_owned();
// `owned` has no lifetime tie to `cam` and can be sent across channels.
let bgr_mat = owned.as_frame().decode_bgr()?;
```

## Device Discovery, Pre-Flight Permissions & `open_by_id` (`v0.4.0`)

Enumerate attached cameras and open by platform ID (reboot-stable `uniqueID` on macOS and symbolic link on Windows; on Linux `DeviceInfo::id` is `/dev/videoN`, so pass persistent `/dev/v4l/by-id/*` or `/dev/v4l/by-path/*` symlinks — or match `dev.bus_info` — for reboot stability):

```rust
use std::time::Duration;
use rustcv::{Camera, CameraConfig};

println!("Permission: {:?}", Camera::permission_status());
let devices = Camera::list_devices()?;
for dev in &devices {
    println!("[{}] {} (id={}, bus={:?})", dev.index, dev.name, dev.id, dev.bus_info);
}

let cfg = CameraConfig::new()
    .resolution(1280, 720)
    .max_fps()
    .timeout(Duration::from_secs(2));
let mut cam = Camera::open_by_id(&devices[0].id, cfg)?;
```

## Timeouts, `CancelHandle`, Hardware Controls & Telemetry

```rust
// Clone a thread-safe CancelHandle to unblock `next_frame()` from another thread on shutdown
let cancel = cam.cancel_handle();

// Adjust synchronous hardware controls when supported by the camera
if let Some(ctrl) = cam.controls() {
    let _ = ctrl.set_auto_exposure(false);
    let _ = ctrl.set_exposure_us(8_000);
}

let frame = cam.next_frame()?;
println!(
    "sensor={}us host={}us domain={:?} stats={:?}",
    frame.sensor_timestamp_us(),
    frame.host_arrival_timestamp_us(),
    frame.clock_domain(),
    cam.stats(),
);
```

## Pluggable `CameraBackend` HAL

`Camera<B: CameraBackend = PlatformBackend>` defaults to zero-cost static dispatch for native OS drivers while supporting custom backends (such as `rustcv-simulation::SimulatedCamera`, external vendor SDKs, or heterogeneous `Box<dyn CameraBackend>` containers) via `Camera::from_backend(...)`.
