<div align="center">
  <img src="https://github.com/user-attachments/assets/10978942-9b9f-4453-bf1c-de31a27641ec" alt="RustCV Mark" width="72" height="72" />

  # `rustcv-doctor`

  One-command camera hardware diagnostic, backend capability inspector, and live capture jitter/drop profiler for [**RustCV**](https://github.com/RustCV/RustCV).
</div>

---

## Installation & Usage

```bash
# Install directly from crates.io (optionally with --features uvc)
cargo install rustcv-doctor
rustcv-doctor

# Or run from a local RustCV workspace checkout with userspace UVC enabled
cargo run -p rustcv-doctor --release --features uvc

# Select capture backend explicitly: native (OS default), uvc (pure-Rust nusb), or libcamera (Linux)
rustcv-doctor --backend native
rustcv-doctor --backend uvc

# Inspect compiled backends, SIMD capabilities, and devices without opening a capture stream
rustcv-doctor --no-capture

# Probe a specific device ID or resolution at max hardware FPS for 5 seconds
rustcv-doctor --device 0 --width 1280 --height 720 --max-fps --duration 5
```

Paste the output directly into a [RustCV Hardware Compatibility Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml).
