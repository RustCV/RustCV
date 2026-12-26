---
title: macOS (AVFoundation)
description: Objective-C AVFoundation bridge with BGRA32 output and Accelerate vImage hardware scaling.
---

The macOS backend compiles a thin Objective-C ARC bridge (`bridge.m`) via `cc` in `rustcv-camera/build.rs` and links Apple's native frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`, `Accelerate`).

## Highlights

- **Modern Discovery & Stable Device IDs**: Uses `AVCaptureDeviceDiscoverySession` sorted deterministically by `uniqueID` (built-in wide-angle + external UVC/Continuity cameras) to power `list_devices()` and `open_by_id()`.
- **Native `activeFormat` & Discrete UVC FPS Negotiation**: Selects the closest native `AVCaptureDeviceFormat` from `device.formats` (preferring low-bandwidth `420v` NV12) and matches discrete UVC frame-rate ranges (such as `30.000030` or `60.000240`) directly via `minFrameDuration`, supporting both exact `.fps(n)` and `.max_fps()` while holding the device lock across `startRunning`.
- **BGRA32 Output, `pthread_cond_timedwait` & Controls**: Verifies `kCVPixelFormatType_32BGRA` (copying directly when dimensions match and falling back to SIMD `vImageScale_ARGB8888` only when scaling is required), supports `.timeout(...)` + `CancelHandle` via `pthread_cond_timedwait`, and exposes AVFoundation auto-exposure/focus/white-balance controls.
- **Pre-Flight Camera Permissions**: Query `Camera::permission_status()` or call `Camera::request_permission()` explicitly before opening; denied access returns `CameraError::PermissionDenied`. Ensure your terminal or app bundle has camera access enabled under **System Settings → Privacy & Security → Camera**.
