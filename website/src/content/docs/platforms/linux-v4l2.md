---
title: Linux (V4L2)
description: Direct ioctl + mmap zero-copy camera capture on Linux.
---

The Linux backend in `rustcv-camera` talks directly to the Linux kernel V4L2 subsystem via `v4l2-sys-mit` and `libc`—with **zero `libv4l` C library dependency**.

## Highlights

- **True Zero-Copy `mmap` & Bounds Validation**: `Frame::data()` slices directly into the kernel's `mmap` buffer using `v4l2_buf.bytesused` with strict `index` and `bytesused <= buf.len` guards (no full-buffer copies for MJPEG).
- **`poll()` + `eventfd` Timeout & Cancellation**: `O_RDWR | O_CLOEXEC` descriptors, `EINTR`-safe `ioctl` retries, `EACCES` → `CameraError::PermissionDenied`, and interruptible `poll()` + `eventfd` wakeup for deterministic `.timeout(...)` and `CancelHandle::cancel()`.
- **Device Discovery, USB Topology & Controls**: Enumerates `/dev/video*` capture nodes with `bus_info` topology metadata (`list_devices()` / `open_by_id()`, accepting `/dev/videoN` or persistent `/dev/v4l/by-id/*` and `/dev/v4l/by-path/*` symlinks), reads back V4L2 colorimetry (`colorspace` / `quantization`), and exposes synchronous `CameraControls` (exposure, gain, focus, and white balance).
- **Automatic Low-Light FPS Fix & `max_fps()`**: Disables `V4L2_CID_EXPOSURE_AUTO_PRIORITY` (`exposure_dynamic_framerate`) on open so webcams don't silently drop to 10fps in dim lighting, and uses `VIDIOC_ENUM_FRAMEINTERVALS` to negotiate the highest hardware FPS when `CameraConfig::max_fps()` is enabled.
- **Verified in CI on Real Kernel `vivid`**: Linux CI loads the kernel `vivid` virtual V4L2 driver (`n_devs=1`, best-effort on runner kernels) and exercises real `ioctl`/`mmap` capture, cancellation, controls probing, and live resolution hot-reload.
