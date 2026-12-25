---
title: Architecture Overview
description: How RustCV's 3-crate workspace is structured for zero-copy capture, zero-allocation imgproc, and cross-platform portability.
---

RustCV is organized as a focused 3-crate Cargo workspace (MSRV `1.88`):

```text
RustCV Workspace
├── rustcv             # OpenCV-style facade (Mat/MatView, RustCvError, imgproc, imgcodecs, highgui, videoio)
├── rustcv-camera      # Synchronous, zero-copy cross-platform camera capture engine
└── rustcv-simulation  # Hardware-free synthetic frame generator for CI & unit tests
```

## Key Architectural Decisions

1. **Pure Synchronous Core (No Hidden Async Runtime)**:
   Camera drivers are inherently pull/blocking or callback-driven at the OS level. By avoiding an embedded async runtime and channel hops, `rustcv` eliminates per-frame `Vec<u8>` copies and background thread overhead.
2. **Compile-Time Backend Selection**:
   `rustcv-camera` uses `#[cfg(target_os)]` to compile the exact native backend (`V4l2Backend`, `AvfBackend`, or `MsmfBackend`) with zero manual feature flags.
3. **Zero-Allocation Hot-Path Contract (`*_into` + `ScratchBuf`)**:
   Every core `imgproc` operator pairs a convenient allocating wrapper with an in-place destination reuse variant (`*_into`, borrowing `&mut ScratchBuf` when intermediate planes are needed), verified to perform **0 steady-state heap allocations** by a custom `#[global_allocator]` test in CI (`rustcv/tests/zero_alloc.rs`).
4. **Structured Errors & Fine-Grained Feature Decoupling**:
   All public fallible APIs return `rustcv::Result<T>` (`RustCvError`, `#[non_exhaustive]`). Default features (`camera`, `highgui`, `imgcodecs`) can be disabled cleanly—with `default-features = false`, `rustcv` pulls zero `image`, `minifb`, `ab_glyph`, or `rustcv-camera` dependencies (keeping the published crate at `~152 KiB` and the live `wasm32` demo at `~42.5 KiB`).
5. **WebAssembly Compatibility**:
   On `wasm32-unknown-unknown`, `rustcv` compiles `Mat`, `MatView`, `ScratchBuf`, `imgproc`, and optional `imgcodecs` / `ttf-font` cleanly while gating out desktop-only `videoio` and `highgui`.
6. **Legacy Async Crates**:
   The earlier `rustcv-core` and `rustcv-backend-*` crates are archived at Git tag `archive/legacy-async-backends`.
