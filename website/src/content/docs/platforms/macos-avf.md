---
title: macOS (AVFoundation)
description: Objective-C AVFoundation bridge with BGRA32 output and Accelerate vImage hardware scaling.
---

The macOS backend compiles a thin Objective-C ARC bridge (`bridge.m`) via `cc` in `rustcv-camera/build.rs` and links Apple's native frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`, `Accelerate`).

## Highlights

- **BGRA32 Native Output**: Requests `kCVPixelFormatType_32BGRA` so conversion to BGR24 only drops the alpha byte.
- **Accelerate `vImage` Scaling**: If the hardware delivers a different native resolution (e.g. modern MacBook cameras defaulting to `1280x720`), `vImageScale_ARGB8888` performs SIMD-accelerated scaling to the exact requested dimensions.
- **Stride-Safe Copy**: Handles padded `CVPixelBufferGetBytesPerRow` safely row-by-row when `row_bytes > width * 4`.
- **Camera Permissions**: Automatically requests macOS camera authorization synchronously on first open. Ensure your terminal or app bundle has camera access enabled under **System Settings → Privacy & Security → Camera**.
