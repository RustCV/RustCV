---
title: Introduction
description: What RustCV is, why it exists, and how it differs from OpenCV C++ bindings.
---

**RustCV** is a native Rust computer vision framework designed to bring OpenCV's familiar ergonomics to the Rust ecosystem—without C++ shared-library dependency hell, CMake toolchains, or hidden async runtime overhead.

## Design Philosophy

- **OpenCV-Familiar Facade (`rustcv`)**: Drop-in idioms like `VideoCapture`, multi-type `Mat` + zero-copy `MatView` ROI, 15+ zero-allocation `imgproc::*_into` operators, hardened `imgcodecs` (`imread`/`imwrite`/`imdecode`/`imencode` with EXIF & bomb limits), `highgui::imshow`, and structured `RustCvError`.
- **Zero-Copy Capture Engine (`rustcv-camera`)**: Pure synchronous OS-native camera capture with compile-time lifetime safety (`Frame<'a>`), zero per-frame heap allocations after warmup, and stride-aware decoders.
- **Zero-Configuration Cross-Platform & Fine-Grained Features**: Automatically compiles the right native backend based on `target_os` (Linux V4L2 on `x86_64`/`aarch64`/`riscv64gc`, macOS AVFoundation, Windows Media Foundation), keeps the `rustcv` crate `< 200 KiB` (~192 KiB), and compiles `Mat` + `ScratchBuf` + `imgproc` cleanly to a ~45.1 KiB `+simd128` `wasm32` module with `default-features = false`.
- **Testable Without Hardware (`rustcv-simulation`)**: Built-in synthetic frame generator, 12+ hardware-free examples, and `CountingAllocator` zero-allocation tests for deterministic CI pipelines.

## How RustCV Differs from `opencv-rust`

| Aspect | `opencv-rust` (C++ FFI) | **RustCV** |
| :--- | :--- | :--- |
| System C++ / OpenCV install | Required (version-sensitive) | **Not required** (pure Rust + OS native APIs) |
| Build complexity | Clang + LLVM + OpenCV headers | Standard `cargo build` |
| Camera zero-copy safety | Runtime refcounting | **Compile-time borrow checker (`Frame<'a>`)** |
| WebAssembly (`wasm32`) | Not supported | **Supported** (`Mat`, `ScratchBuf`, `imgproc`, optional `imgcodecs`/`ndarray`; ~45.1 KiB `+simd128` demo) |
