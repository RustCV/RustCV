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

## Automatic Format Negotiation

Across Linux (V4L2), Windows (MSMF), and macOS (AVFoundation), automatic format selection uses a unified **lexicographic priority order**:

1. **Explicit `pixel_format`**: Strictly honored when specified (returns `FormatNotSupported` if unavailable; macOS AVFoundation delivers `Bgra32`).
2. **Closest resolution**: Always takes precedence over frame rate and format preference.
3. **Closest achievable FPS** (or highest FPS with `max_fps()`): Formats that can reach the requested frame rate (e.g., `MJPEG @ 30fps` at 720p/1080p over USB 2.0) always win over bandwidth-throttled uncompressed modes (`YUYV @ 10fps`).
4. **Format preference (tie-breaker only)**: When multiple formats equally satisfy resolution and FPS, decoding cost breaks the tie.

## MJPEG Decoding & `turbojpeg`

- **With `features = ["turbojpeg"]`**: `Camera` caches and reuses a single `turbojpeg::Decompressor` across frames for SIMD-accelerated decoding (~2 ms at 640×480). Below 60fps on tied modes, `MJPEG` is preferred to conserve USB bandwidth; at `>= 60fps`, uncompressed `YUYV`/`NV12` is preferred.
- **Without `turbojpeg` (default)**: Uses pure-Rust `jpeg-decoder` as a zero-C fallback. When uncompressed `YUYV`/`NV12` and `MJPEG` achieve the same frame rate (e.g., `640×480 @ 30fps`), uncompressed formats win the tie-breaker; when only `MJPEG` can meet the requested FPS (e.g., `1280×720 @ 30fps` over USB 2.0), `MJPEG` is selected automatically.
