---
title: Architecture Overview
description: How RustCV's 3-crate workspace is structured for zero-copy performance and cross-platform portability.
---

RustCV is organized as a focused 3-crate Cargo workspace:

```text
RustCV Workspace
├── rustcv             # OpenCV-style facade (VideoCapture, Mat, imgproc, imgcodecs, highgui)
├── rustcv-camera      # Synchronous, zero-copy cross-platform camera capture engine
└── rustcv-simulation  # Hardware-free synthetic frame generator for CI & unit tests
```

## Key Architectural Decisions

1. **Pure Synchronous Core (No Hidden Async Runtime)**:
   Camera drivers are inherently pull/blocking or callback-driven at the OS level. By avoiding an embedded async runtime and channel hops, `rustcv` eliminates per-frame `Vec<u8>` copies and background thread overhead.
2. **Compile-Time Backend Selection**:
   `rustcv-camera` uses `#[cfg(target_os)]` to compile the exact native backend (`V4l2Backend`, `AvfBackend`, or `MsmfBackend`) with zero manual feature flags.
3. **WebAssembly Compatibility**:
   On `wasm32-unknown-unknown`, `rustcv` compiles `Mat`, `imgproc`, and `imgcodecs` cleanly while gating out desktop-only `videoio` and `highgui`.
4. **Legacy Async Crates**:
   The earlier `rustcv-core` and `rustcv-backend-*` crates are archived at Git tag `archive/legacy-async-backends`.
