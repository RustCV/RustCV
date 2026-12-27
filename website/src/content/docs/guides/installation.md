---
title: Installation
description: Add RustCV or rustcv-camera to your Rust project and configure Cargo feature flags and targets.
---

**Minimum Supported Rust Version (MSRV):** Rust **1.88** (enforced in CI).  
The packaged `rustcv` crate stays under **200 KiB** (~192 KiB CI-enforced) with zero bundled font assets.

## Adding `rustcv`

Add `rustcv` `0.4` to your `Cargo.toml` (enables `camera`, `highgui`, and `imgcodecs` by default):

```toml
[dependencies]
rustcv = "0.4"
```

### Cargo Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `camera` | Yes | Synchronous zero-copy hardware capture (`videoio`, re-exports from `rustcv-camera`). |
| `highgui` | Yes | Cross-platform desktop preview windows backed by `minifb` `0.28`. |
| `imgcodecs` | Yes | Hardened image file and memory codecs (`imread`, `imwrite`, `imdecode`, `imencode`) via `image` `0.25` with EXIF orientation and decode limits. |
| `ttf-font` | No | Optional TrueType/OpenType font loading (`Font::from_file` / `Font::from_bytes` + `put_text_with_font`) via `ab_glyph`. Default `put_text` uses a zero-payload 5×7 printable ASCII bitmap renderer. |
| `parallel` | No | Optional controllable multi-core Rayon parallelism (`ParallelConfig` / `ParallelPool`) shared across `imgproc` and `rustcv-camera` decoding. |
| `ndarray` | No | Optional zero-copy `ndarray` 3D/4D views (`as_array_view3`, `as_array_view4`, mutable & ROI views) respecting `step` and `TensorLayout`. |
| `turbojpeg` | No | Optional SIMD-accelerated MJPEG decoding via `libjpeg-turbo` (automatically enables `camera`). |
| `tracing` | No | Optional structured `tracing` diagnostics forwarded to `rustcv-camera` (automatically enables `camera`). |

### Common Build Profiles

**Desktop with SIMD-accelerated TurboJPEG MJPEG decoding:**

```toml
[dependencies]
rustcv = { version = "0.4", features = ["turbojpeg"] }
```

**Desktop with custom TrueType font rendering (`put_text_with_font`):**

```toml
[dependencies]
rustcv = { version = "0.4", features = ["ttf-font"] }
```

**Headless edge / robotics (capture + `Mat` + `imgproc`, no GUI or image codecs):**

```toml
[dependencies]
rustcv = { version = "0.4", default-features = false, features = ["camera"] }
```

**Compact WebAssembly (`wasm32-unknown-unknown`) (`core` + `imgproc` only):**

Pulls zero `image`, `minifb`, `ab_glyph`, or `rustcv-camera` dependencies (the live 7-mode demo on `rustcv.org` compiles to **46,182 bytes (~45.1 KiB; ~20.2 KiB gzip, `+simd128`)**):

```toml
[dependencies]
rustcv = { version = "0.4", default-features = false }
```

## Using `rustcv-camera` Directly & `rustcv-doctor` CLI

If you only need low-level, zero-copy camera capture and the pluggable `CameraBackend` HAL without `Mat` / `imgproc` / GUI / codecs:

```toml
[dependencies]
rustcv-camera = "0.4"
# Optional: rustcv-camera = { version = "0.4", features = ["turbojpeg", "tracing"] }
```

To inspect attached cameras, OS permissions, USB topology, and run a 3-second real capture jitter/drop check:

```bash
cargo install rustcv-doctor && rustcv-doctor
# or from a local workspace checkout:
cargo run -p rustcv-doctor --release
```

## Platform Requirements

- **Linux (`x86_64`, `aarch64`, `riscv64gc`)**: Zero C library dependencies by default (`rustcv-camera` talks directly to kernel V4L2 ioctls via `v4l2-sys-mit`). Cross-compile & RISC-V 64 QEMU runtime tests are verified in CI.
- **macOS**: Xcode Command Line Tools (`clang`) to compile the thin Objective-C AVFoundation bridge; links system `AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`, and `Accelerate` frameworks automatically.
- **Windows**: Standard MSVC toolchain; uses `windows` 0.62 Media Foundation APIs out of the box.
- **WebAssembly (`wasm32-unknown-unknown`)**: Install the target via `rustup target add wasm32-unknown-unknown`. `Mat`, `ScratchBuf`, `imgproc`, and optional `imgcodecs` / `ttf-font` compile cleanly to WASM.
