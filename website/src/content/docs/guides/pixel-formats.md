---
title: Pixel Formats & Decoding
description: Supported pixel formats, stride/padding handling, and TurboJPEG vs pure-Rust fallback.
---

## Supported Pixel Formats

`rustcv_camera::decode::decode_frame` converts raw frames into packed **BGR24** (OpenCV's default channel order):

| Format | Description | Stride-Aware |
| :--- | :--- | :--- |
| `PixelFormat::Yuyv` | YUV 4:2:2 packed (BT.601 integer math) | Yes |
| `PixelFormat::Nv12` | YUV 4:2:0 semi-planar | Yes |
| `PixelFormat::Bgra32` | 32-bit BGRA (macOS native) | Yes |
| `PixelFormat::Rgb24` | 24-bit RGB (channel swap) | Yes |
| `PixelFormat::Bgr24` | 24-bit BGR (direct copy) | Yes |
| `PixelFormat::Mjpeg` | Motion JPEG | N/A (compressed) |

## Hardware Stride & Padding

Cameras and OS APIs frequently pad rows to 16-, 32-, or 64-byte alignment (`stride > width * bpp`). Every `Frame` carries its exact `frame.stride()`, and all decoders skip trailing row padding automatically.

## MJPEG Decoding & `turbojpeg`

- **With `features = ["turbojpeg"]`**: `Camera` caches and reuses a single `turbojpeg::Decompressor` across frames for SIMD-accelerated decoding (~2 ms at 640×480).
- **Without `turbojpeg` (default)**: Uses pure-Rust `jpeg-decoder` as a zero-C fallback. Format negotiation on Linux and Windows automatically prefers uncompressed `YUYV`/`NV12` when `turbojpeg` is disabled.
