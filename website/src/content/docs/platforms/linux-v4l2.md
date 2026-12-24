---
title: Linux (V4L2)
description: Direct ioctl + mmap zero-copy camera capture on Linux.
---

The Linux backend in `rustcv-camera` talks directly to the Linux kernel V4L2 subsystem via `v4l2-sys-mit` and `libc`—with **zero `libv4l` C library dependency**.

## Highlights

- **True Zero-Copy `mmap`**: `Frame::data()` slices directly into the kernel's `mmap` buffer using `v4l2_buf.bytesused` (no full-buffer copies for MJPEG).
- **Single-Syscall Hot Path**: Blocking `VIDIOC_DQBUF` without redundant `poll()`/`select()` syscalls.
- **Automatic Low-Light FPS Fix & `max_fps()`**: Disables `V4L2_CID_EXPOSURE_AUTO_PRIORITY` (`exposure_dynamic_framerate`) on open so webcams don't silently drop to 10fps in dim lighting, and uses `VIDIOC_ENUM_FRAMEINTERVALS` to negotiate the highest hardware FPS when `CameraConfig::max_fps()` is enabled.
- **Stride Propagation**: Captures `fmt.pix.bytesperline` from `VIDIOC_S_FMT` and passes it through `Frame::stride()`.
- **Device Mapping**: Index `N` maps directly to `/dev/videoN`.
