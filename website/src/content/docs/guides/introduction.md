---
title: Introduction
description: What RustCV is, why it exists, and how it differs from OpenCV C++ bindings.
---

**RustCV** is a native Rust computer vision framework designed to bring OpenCV's familiar ergonomics to the Rust ecosystem—without C++ shared-library dependency hell, CMake toolchains, or hidden async runtime overhead.

## Design Philosophy

- **OpenCV-Familiar Facade (`rustcv`)**: Drop-in idioms like `VideoCapture`, `Mat`, `imgproc::rectangle`, `imgproc::put_text`, `imgcodecs::imread`/`imwrite`, and `highgui::imshow`.
- **Zero-Copy Capture Engine (`rustcv-camera`)**: Pure synchronous OS-native camera capture with compile-time lifetime safety (`Frame<'a>`), zero per-frame heap allocations after warmup, and stride-aware decoders.
- **Zero-Configuration Cross-Platform**: Automatically compiles the right native backend based on `target_os` (Linux V4L2, macOS AVFoundation, Windows Media Foundation) plus `wasm32` support for `Mat` and `imgproc`.
- **Testable Without Hardware (`rustcv-simulation`)**: Built-in synthetic frame generator for deterministic, hardware-free CI pipelines.

## How RustCV Differs from `opencv-rust`

| Aspect | `opencv-rust` (C++ FFI) | **RustCV** |
| :--- | :--- | :--- |
| System C++ / OpenCV install | Required (version-sensitive) | **Not required** (pure Rust + OS native APIs) |
| Build complexity | Clang + LLVM + OpenCV headers | Standard `cargo build` |
| Camera zero-copy safety | Runtime refcounting | **Compile-time borrow checker (`Frame<'a>`)** |
| WebAssembly (`wasm32`) | Not supported | **Supported** (`Mat`, `imgproc`, `imgcodecs`) |
