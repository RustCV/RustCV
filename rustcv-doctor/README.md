# `rustcv-doctor`

One-command camera hardware diagnostic and live capture jitter/drop profiler for [**RustCV**](https://github.com/RustCV/RustCV).

## Installation & Usage

```bash
# Install directly from crates.io (no need to clone the RustCV repository)
cargo install rustcv-doctor
rustcv-doctor

# Or run from a local RustCV workspace checkout
cargo run -p rustcv-doctor --release

# Inspect devices only without opening a capture stream (ideal for headless/CI checks)
rustcv-doctor --no-capture

# Probe a specific device ID or resolution at max hardware FPS for 5 seconds
rustcv-doctor --device 0 --width 1280 --height 720 --max-fps --duration 5
```

Paste the output directly into a [RustCV Hardware Compatibility Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml).
