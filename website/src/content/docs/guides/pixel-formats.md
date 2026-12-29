---
title: Pixel Formats & Decoding
description: Supported pixel formats, stride/padding handling, and TurboJPEG vs pure-Rust fallback.
---

## Supported Pixel Formats

`rustcv_camera::decode::decode_frame` converts raw frames into packed **BGR24** (OpenCV's default channel order):

| Format | Description | Stride-Aware |
| :--- | :--- | :--- |
| `PixelFormat::Yuyv` | YUV 4:2:2 packed (BT.601 / BT.709, Limited & Full range) | Yes |
| `PixelFormat::Nv12` | YUV 4:2:0 semi-planar (BT.601 / BT.709, Limited & Full range) | Yes |
| `PixelFormat::Bgra32` | 32-bit BGRA (macOS native) | Yes |
| `PixelFormat::Rgb24` | 24-bit RGB (channel swap) | Yes |
| `PixelFormat::Bgr24` | 24-bit BGR (direct copy) | Yes |
| `PixelFormat::Mjpeg` | Motion JPEG (with automatic ISO/IEC 10918-1 Annex K missing-DHT repair & `FrameDecodeLimits`) | N/A (compressed) |
| `PixelFormat::Y16` / `P010` | 16-bit depth / grayscale & 10-bit HDR semi-planar (raw capture ready; explicit selection) | Yes |

## Hardware Stride, Colorimetry & Decode Safety

- **Stride & Padding**: Cameras and OS APIs frequently pad rows to 16-, 32-, or 64-byte alignment (`stride > width * bpp`). Every `Frame` carries its exact `frame.stride()`, and all decoders skip trailing row padding automatically.
- **Colorimetry Metadata**: Each `Frame` reports `color_space()` (`ColorSpace::{Bt601, Bt709, Srgb, Unknown}`) and `color_range()` (`ColorRange::{Limited, Full, Unknown}`), read back from driver metadata (such as V4L2 `colorspace`/`quantization`) and honored during YUV → BGR24 conversion.
- **Corrupted Stream Protection**: `FrameDecodeLimits` enforces bounded resolution/pixel budgets on MJPEG decompression, and `ensure_mjpeg_huffman_tables` automatically injects standard Annex K Huffman tables into cheap UVC MJPEG frames that omit DHT markers.

## Automatic Format Negotiation

Across Linux (V4L2), Windows (MSMF), and macOS (AVFoundation), automatic format selection uses a unified **lexicographic priority order**:

1. **Explicit `pixel_format`**: Strictly honored when specified (returns `FormatNotSupported` if unavailable; macOS AVFoundation delivers `Bgra32`).
2. **Closest resolution**: Always takes precedence over frame rate and format preference.
3. **Closest achievable FPS** (or highest FPS with `max_fps()`): Formats that can reach the requested frame rate (e.g., `MJPEG @ 30fps` at 720p/1080p over USB 2.0) always win over bandwidth-throttled uncompressed modes (`YUYV @ 10fps`).
4. **Format preference (tie-breaker only)**: When multiple formats equally satisfy resolution and FPS, decoding cost breaks the tie.

## MJPEG Decoding & `turbojpeg`

- **With `features = ["turbojpeg"]`**: `Camera` caches and reuses a single `turbojpeg::Decompressor` across frames for SIMD-accelerated decoding (~2 ms at 640×480). Below 60fps on tied modes, `MJPEG` is preferred to conserve USB bandwidth; at `>= 60fps`, uncompressed `YUYV`/`NV12` is preferred.
- **Without `turbojpeg` (default)**: The pure-Rust `zune-jpeg` decoder runs on the calling thread and uses NEON on AArch64 or AVX2 on supported x86 CPUs. With `parallel` and an explicit budget of at least two workers, the final RGB-to-BGR conversion can use the bounded RustCV pool when the frame meets the size thresholds. A budget of 0 or 1 keeps the entire MJPEG path on the caller and leaves the global Rayon pool available to the application. When uncompressed `YUYV`/`NV12` and `MJPEG` achieve the same frame rate (e.g., `640×480 @ 30fps`), uncompressed formats win the tie-breaker; when only `MJPEG` can meet the requested FPS (e.g., `1280×720 @ 30fps` over USB 2.0), `MJPEG` is selected automatically.
