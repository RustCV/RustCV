---
title: Architecture Overview
description: How RustCV's 4-crate workspace is structured for pluggable HAL zero-copy capture, zero-allocation imgproc, hardware diagnostics, and cross-platform portability.
---

RustCV is organized as a focused 4-crate Cargo workspace (MSRV `1.88`):

```text
RustCV Workspace
├── rustcv             # OpenCV-style facade (Mat/MatView, RustCvError, imgproc, imgcodecs, highgui, videoio)
├── rustcv-camera      # Synchronous, zero-copy cross-platform camera engine & public CameraBackend HAL
├── rustcv-doctor      # Standalone hardware diagnostics & 3-second real-capture soak CLI
└── rustcv-simulation  # Hardware-free synthetic CameraBackend frame generator for CI & unit tests
```

## Key Architectural Decisions

1. **Pure Synchronous Core (No Hidden Async Runtime)**:
   Camera drivers are inherently pull/blocking or callback-driven at the OS level. By avoiding an embedded async runtime and channel hops, `rustcv` eliminates per-frame `Vec<u8>` copies and background thread overhead.
2. **Pluggable `CameraBackend` HAL (Zero-Cost Static + Dynamic Erasure)**:
   `rustcv-camera` defaults `Camera<B = PlatformBackend>` via `#[cfg(target_os)]` to the native OS backend (`V4l2Backend`, `AvfBackend`, or `MsmfBackend`) with zero manual feature flags and zero virtual dispatch—while implementing `CameraBackend` for `Box<dyn CameraBackend>` so `VideoCapture::from_backend(...)` and `Camera::from_backend(...)` support runtime-selected or custom sensor backends (`SimulatedCamera`, GigE Vision, GMSL2, CSI, RGB-D).
3. **Zero-Allocation Hot-Path Contract (`*_into` + `ScratchBuf`)**:
   Every core `imgproc` operator pairs a convenient allocating wrapper with an in-place destination reuse variant (`*_into`, borrowing `&mut ScratchBuf` when intermediate planes are needed), verified to perform **0 steady-state heap allocations** by a custom `#[global_allocator]` test in CI (`rustcv/tests/zero_alloc.rs`).
4. **Structured Errors & Fine-Grained Feature Decoupling**:
   All public fallible APIs return `rustcv::Result<T>` (`RustCvError`, `#[non_exhaustive]`). Default features (`camera`, `highgui`, `imgcodecs`) can be disabled cleanly—with `default-features = false`, `rustcv` pulls zero `image`, `minifb`, `ab_glyph`, or `rustcv-camera` dependencies (keeping the published crate `< 200 KiB` at `~192 KiB` and the live `+simd128` `wasm32` demo at `~45.1 KiB`).
5. **WebAssembly Compatibility**:
   On `wasm32-unknown-unknown`, `rustcv` compiles `Mat`, `MatView`, `ScratchBuf`, `imgproc`, and optional `imgcodecs` / `ttf-font` cleanly while gating out desktop-only `videoio` and `highgui`.
6. **Legacy Async Crates**:
   The earlier `rustcv-core` and `rustcv-backend-*` crates are archived at Git tag `archive/legacy-async-backends`.
