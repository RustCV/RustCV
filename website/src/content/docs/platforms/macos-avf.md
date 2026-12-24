---
title: macOS (AVFoundation)
description: Objective-C AVFoundation bridge with BGRA32 output and Accelerate vImage hardware scaling.
---

The macOS backend compiles a thin Objective-C ARC bridge (`bridge.m`) via `cc` in `rustcv-camera/build.rs` and links Apple's native frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`, `Accelerate`).

## Highlights

- **Native `activeFormat` & Discrete UVC FPS Negotiation**: Selects the closest native `AVCaptureDeviceFormat` from `device.formats` (preferring low-bandwidth `420v` NV12) and matches discrete UVC frame-rate ranges (such as `30.000030` or `60.000240`) directly via `minFrameDuration`, supporting both exact `.fps(n)` and `.max_fps()` while holding the device lock across `startRunning`.
- **BGRA32 Output with Zero Unnecessary Scaling**: Requests `kCVPixelFormatType_32BGRA` and copies directly when native dimensions match; falls back to SIMD-accelerated `vImageScale_ARGB8888` (`Accelerate.framework`) only when scaling is needed.
- **Stride-Safe Copy & Overflow Guards**: Handles padded `CVPixelBufferGetBytesPerRow` row-by-row with buffer-size overflow and `NULL` checks.
- **Camera Permissions**: Automatically requests macOS camera authorization synchronously on first open. Ensure your terminal or app bundle has camera access enabled under **System Settings → Privacy & Security → Camera**.
