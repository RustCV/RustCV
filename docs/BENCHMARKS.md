# RustCV `v0.3.0` Benchmarks (Pure-Rust Scalar Baseline)

This document records reproducible single-threaded, pure-Rust scalar performance baselines for **`rustcv 0.3.0`** before the upcoming `v0.5.0` SIMD (ARM64 NEON / x86 AVX2 / WASM SIMD128) and optional `rayon` parallelization sprint.

All measured operators execute in **steady-state zero-allocation mode** (`*_into` with pre-warmed destination `Mat` and `ScratchBuf`), independently verified to perform **0 heap allocations** by `rustcv/tests/zero_alloc.rs`.

---

## Test Environment

| Property | Value |
| :--- | :--- |
| **Crate Version** | `rustcv 0.3.0` (single-threaded, pure-Rust scalar) |
| **CPU** | Apple M4 (`arm64`) |
| **OS** | macOS 26.5.2 |
| **Compiler** | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| **Harness** | `criterion 0.8.2` (`--warm-up-time 0.5 --measurement-time 1.0 --sample-size 20`) |

---

## Steady-State `imgproc` Latency & Throughput

| Operator (`*_into`) | Input Resolution | Median Latency | Throughput | Equivalent Single-Thread FPS |
| :--- | :---: | :---: | :---: | :---: |
| `cvt_color_into` (`BgrToGray`) | `640×480` | **14.3 µs** | 21.4 Gelem/s | ~69,700 FPS |
| `cvt_color_into` (`BgrToGray`) | `1280×720` | **41.1 µs** | 22.4 Gelem/s | ~24,300 FPS |
| `cvt_color_into` (`BgrToHsv`) | `640×480` | **305.4 µs** | 1.01 Gelem/s | ~3,270 FPS |
| `cvt_color_into` (`BgrToHsv`) | `1280×720` | **916.2 µs** | 1.01 Gelem/s | ~1,090 FPS |
| `resize_into` (`Bilinear` → `640×640`) | `640×480` | **870.1 µs** | 470.8 Melem/s | ~1,150 FPS |
| `resize_into` (`Bilinear` → `640×640`) | `1280×720` | **883.6 µs** | 463.6 Melem/s | ~1,130 FPS |
| `resize_into` (`Bilinear` → half-res) | `640×480` | **168.0 µs** | 457.0 Melem/s | ~5,950 FPS |
| `resize_into` (`Bilinear` → half-res) | `1280×720` | **501.3 µs** | 459.6 Melem/s | ~1,995 FPS |
| `letterbox_into` (YOLO `640×640`) | `640×480` | **45.1 µs**\* | 9.09 Gelem/s | ~22,190 FPS |
| `letterbox_into` (YOLO `640×640`) | `1280×720` | **551.7 µs** | 742.5 Melem/s | ~1,810 FPS |
| `warp_affine_into` (25° `Bilinear`) | `640×480` | **1.31 ms** | 233.6 Melem/s | ~760 FPS |
| `warp_affine_into` (25° `Bilinear`) | `1280×720` | **3.88 ms** | 237.8 Melem/s | ~258 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `640×480` | **105.5 µs** | 2.91 Gelem/s | ~9,475 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `1280×720` | **313.4 µs** | 2.94 Gelem/s | ~3,190 FPS |
| `sobel_into` (`3×3` Gray) | `640×480` | **88.1 µs** | 3.49 Gelem/s | ~11,355 FPS |
| `sobel_into` (`3×3` Gray) | `1280×720` | **265.0 µs** | 3.48 Gelem/s | ~3,775 FPS |
| `canny_into` (`40 / 120` Gray) | `640×480` | **429.9 µs** | 714.6 Melem/s | ~2,325 FPS |
| `canny_into` (`40 / 120` Gray) | `1280×720` | **1.29 ms** | 716.6 Melem/s | ~778 FPS |
| `clahe_into` (`8×8` tiles Gray) | `640×480` | **1.13 ms** | 272.1 Melem/s | ~886 FPS |
| `clahe_into` (`8×8` tiles Gray) | `1280×720` | **3.15 ms** | 292.7 Melem/s | ~318 FPS |

\* For `640×480 → 640×640`, isotropic `scale == 1.0` activates `letterbox_into`'s exact row-copy fast path (zero resampling arithmetic).

---

## Artifact Footprint & Runtime Guarantees

| Metric | `v0.3.0` Measurement | Policy Gate |
| :--- | :---: | :---: |
| Packaged `rustcv` `.crate` tarball | **155,633 B (~152.0 KiB)** (down from 8.3 MB in `v0.2.1`) | `< 200 KiB` (204,800 B, CI enforced) |
| Website WASM bundle (`rustcv_wasm_demo_bg.wasm`) | **43,549 B (~42.5 KiB; ~19.0 KiB gzip)** | `< 60 KiB` (61,440 B, CI enforced) |
| Steady-state heap allocations across all `*_into` operators | **0 allocations** | `== 0` (`tests/zero_alloc.rs`) |

---

## Reproducing Locally

```bash
# Run the full Criterion benchmark suite (HTML reports generated under target/criterion/)
cargo bench -p rustcv --bench imgproc

# Quick run (~40 seconds)
cargo bench -p rustcv --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20

# Verify 0 steady-state heap allocations (default and core-only builds)
cargo test -p rustcv --test zero_alloc
cargo test -p rustcv --no-default-features --test zero_alloc
```
