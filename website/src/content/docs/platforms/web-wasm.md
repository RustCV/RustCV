---
title: Web (WebAssembly)
description: Pure-Rust Mat, ScratchBuf, and zero-allocation imgproc compiled to wasm32-unknown-unknown for local in-browser vision.
---

With `default-features = false`, `rustcv` compiles `Mat`, zero-copy `MatView` ROIs, `ScratchBuf`, and all 15+ pure-Rust `imgproc` operators directly to `wasm32-unknown-unknown`—pulling zero desktop GUI, camera driver, or C dependencies.

## Highlights

- **Ultra-Compact Binary Footprint**: The live 7-mode browser demo on [rustcv.org](/) (`website/wasm/src/lib.rs`, calling `rustcv::imgproc::*_into` + `ScratchBuf` directly) builds to **46,182 bytes (~45.1 KiB raw; ~20.2 KiB gzip)** with `-C target-feature=+simd128`, `opt-level = "z"`, fat LTO, `panic = "abort"`, `lol_alloc`, and `wasm-opt -Oz --enable-simd` (CI-enforced `< 60 KiB` gate).
- **Zero Steady-State Heap Growth**: Pre-allocated destination `Mat` buffers and `&mut ScratchBuf` keep per-frame allocations at zero across resolution switches and all 7 live modes.
- **Browser Camera & Canvas Integration**: Browser capture uses standard `navigator.mediaDevices.getUserMedia()`, transferring RGBA pixel frames from `<canvas>` into RustCV WebAssembly for 100% local on-device processing (no video frames ever leave the browser).
- **Optional WASM Codecs & Fonts**: Enable `features = ["imgcodecs"]` (PNG/JPEG/BMP memory decode/encode with EXIF orientation and `ImageDecodeLimits`) or `features = ["ttf-font"]` (`Font::from_bytes`) cleanly on `wasm32-unknown-unknown`. Desktop-only `videoio` and `highgui` are gated out automatically.

## Cargo Configuration

```toml
[dependencies]
# Core Mat + MatView + ScratchBuf + 18+ pure-Rust imgproc operators
rustcv = { version = "0.5", default-features = false }

# Optional: add in-memory PNG/JPEG/BMP codecs, TrueType font bytes, or ndarray views
# rustcv = { version = "0.5", default-features = false, features = ["imgcodecs", "ttf-font", "ndarray"] }
```

## Building & Verifying Locally

```bash
# Install the wasm32 target once
rustup target add wasm32-unknown-unknown

# Verify compilation of your crate for wasm32
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features --features imgcodecs,ttf-font

# Rebuild this website's optimized ~45.1 KiB +simd128 WASM demo module
npm --prefix website run build:wasm
```
