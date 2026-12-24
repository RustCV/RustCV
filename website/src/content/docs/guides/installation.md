---
title: Installation
description: Add RustCV or rustcv-camera to your Rust project and configure optional features.
---

## Adding `rustcv`

Add `rustcv` to your `Cargo.toml`:

```toml
[dependencies]
rustcv = "0.1"
```

Or with optional SIMD-accelerated TurboJPEG decoding:

```toml
[dependencies]
rustcv = { version = "0.1", features = ["turbojpeg"] }
```

## Using `rustcv-camera` Directly

If you only need low-level, zero-copy camera capture without GUI or image codecs:

```toml
[dependencies]
rustcv-camera = "0.1"
```

## Platform Requirements

- **Linux**: Zero C library dependencies by default (`rustcv-camera` talks directly to kernel V4L2 ioctls via `v4l2-sys-mit`).
- **macOS**: Xcode Command Line Tools (`clang`) to compile the thin Objective-C AVFoundation bridge; links system `AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`, and `Accelerate` frameworks automatically.
- **Windows**: Standard MSVC toolchain; uses `windows` 0.62 Media Foundation APIs out of the box.
- **WebAssembly (`wasm32-unknown-unknown`)**: Use `default-features = false` on `rustcv` for ultra-compact builds (~45 KB) without the embedded 8 MB TTF font:

```toml
[dependencies]
rustcv = { version = "0.1", default-features = false }
```
