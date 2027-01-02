<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" />
    <img src="https://raw.githubusercontent.com/RustCV/RustCV/main/assets/images/rustcv-mark-light.svg" alt="RustCV Mark" width="72" height="72" />
  </picture>

  # `rustcv-doctor`

  Command-line camera diagnostic and capture verification tool for [**RustCV**](https://github.com/RustCV/RustCV).
</div>

---

## What It Checks

- **Compiled backends & CPU features**: Reports which capture backends and SIMD instruction sets are available in the build.
- **Detected cameras & modes**: Lists connected devices, IDs, and supported capture resolutions and frame rates.
- **Live capture health**: Runs a short test stream and reports actual FPS, frame jitter, and dropped frames.

## Installation & Usage

```bash
# Install from crates.io
cargo install rustcv-doctor
rustcv-doctor

# Or run from a workspace checkout with userspace USB/UVC enabled
cargo run -p rustcv-doctor --release --features uvc

# Choose a backend: native (OS default), uvc (pure-Rust USB), or libcamera (Linux)
rustcv-doctor --backend native
rustcv-doctor --backend uvc

# Print environment and device info without opening a video stream
rustcv-doctor --no-capture

# Probe a specific device, resolution, and duration
rustcv-doctor --device 0 --width 1280 --height 720 --max-fps --duration 5
```

Paste the output directly into a [RustCV Hardware Compatibility Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml).

## License

Dual-licensed under either [Apache License, Version 2.0](https://github.com/RustCV/RustCV/blob/main/LICENSE-APACHE) or [MIT License](https://github.com/RustCV/RustCV/blob/main/LICENSE-MIT), at your option.
