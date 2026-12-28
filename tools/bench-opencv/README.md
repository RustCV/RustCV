# Dual-Track RustCV vs. OpenCV Benchmark Suite

This standalone directory benchmarks **RustCV (`v0.5.0` architecture)** directly against **OpenCV** without adding any OpenCV, C++, or Python dependencies to the main `RustCV` Cargo workspace (`Cargo.lock`).

## Dual-Track Methodology

1. **Track 1 — Native Engine-vs-Engine (`cpp/bench_opencv.cpp` vs. `rustcv-runner`)**
   - Pure native C++17 (`-O3`, linking system `opencv4`) vs. pure native Rust (`--release --features parallel`).
   - **Zero Python / FFI boundary overhead**, bit-for-bit identical synthetic deterministic BGR/Gray input frames, pre-allocated destination buffers, identical thread budgets (`1` vs. `N` logical CPUs), and median latency over timed iterations after warm-up.
2. **Track 2 — Production Python AI/CV Workflow (`python/bench_cv2.py` vs. `rustcv-runner`)**
   - Runs zero-pollution via `uv run --with opencv-python-headless --with numpy` across macOS, Linux, and Windows.
   - Measures both individual operators (explicitly reporting measured CPython→`cv2` call-boundary overhead in µs) and real-world **AI/VLA YOLOv8 preprocessing** (`Letterbox + BGR→RGB + F32/F16 normalize + HWC→CHW` and `cv2.dnn.blobFromImage`).

## Prerequisites for Track 1 (Native C++ OpenCV 4.x / 5.x)

- **macOS (Homebrew — ships OpenCV 5.x `opencv5.pc`)**:
  ```bash
  brew install opencv pkg-config
  pkg-config --modversion opencv5 || pkg-config --modversion opencv4
  ```
- **Ubuntu / Debian (ships OpenCV 4.x `opencv4.pc`)**:
  ```bash
  sudo apt-get update && sudo apt-get install -y libopencv-dev pkg-config g++
  pkg-config --modversion opencv4
  ```

Track 2 only requires [`uv`](https://docs.astral.sh/uv/) (or Python with `opencv-python-headless` + `numpy`).

## Running

```bash
# Run both tracks (automatically skips Track 1 if `pkg-config opencv4` is not installed)
python3 tools/bench-opencv/run_compare.py

# Run Track 1 (Native C++ OpenCV) only
python3 tools/bench-opencv/run_compare.py --tracks cpp --iters 150

# Run Track 2 (Python cv2 + NumPy) only
python3 tools/bench-opencv/run_compare.py --tracks python --iters 150
```

Reports are written to `tools/bench-opencv/results/<platform>.{md,json}`.
