# `rustcv-doctor`

One-command camera hardware diagnostic and live capture jitter/drop profiler for [**RustCV**](https://github.com/RustCV/RustCV).

## Usage

```bash
# Inspect OS backend, permissions, attached cameras, and run a 3-second capture health test
cargo run -p rustcv-doctor --release

# Inspect devices only without opening a capture stream (ideal for headless/CI checks)
cargo run -p rustcv-doctor -- --no-capture

# Probe a specific device ID or resolution at max hardware FPS for 5 seconds
cargo run -p rustcv-doctor --release -- --device 0 --width 1280 --height 720 --max-fps --duration 5
```

Paste the output directly into a [RustCV Hardware Compatibility Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml).
