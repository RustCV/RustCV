# RustCV Benchmarks (`v0.5.0` SIMD + Parallel vs. `v0.3.0` Scalar Baseline)

This document records reproducible Criterion benchmarks on **Apple M4 (`aarch64` NEON)** comparing:
- **`v0.3.0` Scalar Baseline**: Single-threaded pure-Rust scalar `imgproc`.
- **`v0.5.0` SIMD (1T `neon`)**: Single-threaded `v0.5.0` with ARM64 NEON intrinsics (`simd_backend() == "neon"`).
- **`v0.5.0` SIMD + Parallel (`--features parallel`)**: Multi-core row-striped execution via bounded `rayon` workers.

All measured operators execute in **steady-state zero-allocation mode** (`*_into` with pre-warmed destination `Mat` and `ScratchBuf`), independently verified to perform **0 heap allocations** (both sequentially and under `--features parallel`) by `rustcv/tests/zero_alloc.rs`.

---

## Test Environment

| Property | Value |
| :--- | :--- |
| **CPU / ISA** | Apple M4 (`aarch64-apple-darwin`, `simd_backend() == "neon"`) |
| **OS** | macOS 26.5.2 |
| **Compiler** | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| **Harness** | `criterion 0.8.2` (`--warm-up-time 0.5 --measurement-time 1.0 --sample-size 20 --noplot`) |

---

## 1. Steady-State `imgproc` Speedups (`v0.3.0` Scalar → `v0.5.0` NEON → `v0.5.0` NEON + Parallel)

| Operator (`*_into`) | Resolution | `v0.3.0` Scalar (1T) | `v0.5.0` NEON (1T) | `v0.5.0` NEON + `parallel` | Peak Speedup vs. `v0.3.0` | Peak FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color_into` (`BgrToGray`) | `640×480` | 14.3 µs | **13.7 µs** | 24.3 µs\* | 1.04× | ~73,070 FPS |
| `cvt_color_into` (`BgrToGray`) | `1280×720` | 41.1 µs | 41.9 µs | **34.4 µs** | 1.19× | ~29,035 FPS |
| `cvt_color_into` (`BgrToHsv`) | `640×480` | 305.4 µs | 311.7 µs | **179.2 µs** | **1.70×** | ~5,580 FPS |
| `cvt_color_into` (`BgrToHsv`) | `1280×720` | 916.2 µs | 923.2 µs | **334.9 µs** | **2.74×** | ~2,986 FPS |
| `resize_into` (`Bilinear` → `640×640`) | `640×480` | 870.1 µs | **410.3 µs** (2.12×) | **192.1 µs** | **4.53×** | ~5,205 FPS |
| `resize_into` (`Bilinear` → `640×640`) | `1280×720` | 883.6 µs | **568.4 µs** (1.55×) | **228.4 µs** | **3.87×** | ~4,378 FPS |
| `resize_into` (`Bilinear` → half-res) | `640×480` | 168.0 µs | 169.1 µs | 171.3 µs† | 0.99× | ~5,915 FPS |
| `resize_into` (`Bilinear` → half-res) | `1280×720` | 501.3 µs | 511.9 µs | 515.5 µs† | 0.98× | ~1,954 FPS |
| `letterbox_into` (YOLO `640×640`) | `640×480` | 45.1 µs‡ | **43.4 µs**‡ | 44.9 µs‡ | 1.04× | ~23,028 FPS |
| `letterbox_into` (YOLO `640×640`) | `1280×720` | 551.7 µs | 607.1 µs | 578.4 µs | 0.95× | ~1,729 FPS |
| `warp_affine_into` (25° `Bilinear`) | `640×480` | 1.31 ms | 1.30 ms | **429.1 µs** | **3.05×** | ~2,330 FPS |
| `warp_affine_into` (25° `Bilinear`) | `1280×720` | 3.88 ms | 3.73 ms | **1.07 ms** | **3.61×** | ~932 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `640×480` | 105.5 µs | 110.2 µs | **71.2 µs** | **1.48×** | ~14,038 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `1280×720` | 313.4 µs | 320.0 µs | **140.5 µs** | **2.23×** | ~7,115 FPS |
| `sobel_into` (`3×3` Gray) | `640×480` | 88.1 µs | **44.6 µs** (1.98×) | **33.7 µs** | **2.61×** | ~29,650 FPS |
| `sobel_into` (`3×3` Gray) | `1280×720` | 265.0 µs | **129.6 µs** (2.05×) | **63.1 µs** | **4.20×** | ~15,850 FPS |
| `canny_into` (`40 / 120` Gray) | `640×480` | 429.9 µs | **403.8 µs** | 464.0 µs\* | 1.06× | ~2,476 FPS |
| `canny_into` (`40 / 120` Gray) | `1280×720` | 1.29 ms | **1.21 ms** | 1.25 ms | 1.06× | ~824 FPS |
| `clahe_into` (`8×8` tiles Gray) | `640×480` | 1.13 ms | **1.10 ms** | 1.11 ms | 1.03× | ~913 FPS |
| `clahe_into` (`8×8` tiles Gray) | `1280×720` | 3.15 ms | **3.05 ms** | 3.19 ms | 1.03× | ~328 FPS |

\* For ultra-fast 1-pass `640×480` kernels taking `< 20 µs` (such as `BgrToGray` at 13.7 µs on Apple M4), thread wakeup overhead exceeds single-pass compute time; raise `ParallelConfig::with_min_pixels(...)` (e.g. `1280 * 720`) if your pipeline only runs light color conversions at 480p.
† Half-resolution output (`320×240` = 76,800 px; `640×360` = 230,400 px) intentionally stays below `DEFAULT_MIN_PARALLEL_PIXELS` (`640×480` = 307,200 px) to avoid unnecessary worker wakeup.
‡ For `640×480 → 640×640`, isotropic `scale == 1.0` activates `letterbox_into`'s exact row-copy fast path.

---

## 2. New `v0.5.0` Operators (Pyramids, Histograms & Single-Pass Fused AI/VLA Blob)

| Operator (`*_into`) | Input → Output | `v0.5.0` NEON (1T) | `v0.5.0` NEON + `parallel` | Peak Throughput | Peak FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pyr_down_into` (BGR `5×5`) | `640×480 → 320×240` | **224.1 µs** | 228.7 µs | 1.37 Gelem/s | ~4,462 FPS |
| `pyr_down_into` (BGR `5×5`) | `1280×720 → 640×360` | **693.9 µs** | 702.9 µs | 1.33 Gelem/s | ~1,441 FPS |
| `pyr_up_into` (BGR `5×5`) | `320×240 → 640×480` | **102.5 µs** | 105.3 µs | 3.00 Gelem/s | ~9,755 FPS |
| `pyr_up_into` (BGR `5×5`) | `640×360 → 1280×720` | **306.3 µs** | **306.3 µs** | 3.01 Gelem/s | ~3,265 FPS |
| `equalize_hist_into` (Gray) | `640×480` | **252.4 µs** | 262.7 µs | 1.22 Gelem/s | ~3,962 FPS |
| `equalize_hist_into` (Gray) | `1280×720` | **748.9 µs** | 782.6 µs | 1.23 Gelem/s | ~1,335 FPS |
| `blob_from_image_into` (**YOLOv8 CHW F32**) | `640×480 → [1,3,640,640]` | 219.6 µs | **128.9 µs** (1.70×) | **3.18 Gelem/s** | **~7,755 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F16**) | `640×480 → [1,3,640,640]` | 212.1 µs | **125.5 µs** (1.69×) | **3.26 Gelem/s** | **~7,967 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F32**) | `1280×720 → [1,3,640,640]` | 802.2 µs | **326.0 µs** (2.46×) | **1.26 Gelem/s** | **~3,067 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F16**) | `1280×720 → [1,3,640,640]` | 776.9 µs | **319.3 µs** (2.43×) | **1.28 Gelem/s** | **~3,132 FPS** |

> **Why is `F16` fused blob preprocessing slightly faster than `F32`?**
> `blob_from_image_into` precomputes a 256-entry stack LUT per channel (`NormLut`), executing IEEE-754 `F16::from_f32` only **768 times per frame** instead of `1.23M` times, while writing **half as many output bytes** (`2.46 MB` vs `4.92 MB` for `[1, 3, 640, 640]`).

---

## 3. Architectural Comparison vs. OpenCV (`opencv-rust`) & `nokhwa`

| Dimension | **RustCV (`v0.5.0`)** | **OpenCV (`opencv-rust` C++ FFI)** | **`nokhwa`** |
| :--- | :--- | :--- | :--- |
| **Build & Deployment** | Pure Rust (`cargo add rustcv`), zero CMake/Clang/C++ runtime required on Linux/Windows/WASM | Requires system `libopencv-dev` + Clang/libclang + matching ABI headers | Pure Rust camera capture (no `imgproc` / AI tensor pipeline) |
| **Zero-Alloc Steady State** | CI-enforced **0 heap allocations** (`tests/zero_alloc.rs`, sequential & parallel) | Manual `cv::Mat` reuse; hidden allocator/pool behavior varies by backend | Per-frame `Vec<u8>` buffer allocations in common decode paths |
| **Cross-Arch Footprint** | `x86_64` (AVX2) + `aarch64` (NEON) + `riscv64gc` (QEMU-tested) + `wasm32` (`+simd128` 45.1 KiB) | Large multi-MB shared libraries; WASM (`opencv.js`) is ~8–10 MB | Native desktop focus; no WASM `imgproc` engine |
| **AI / VLA Bridge** | Built-in single-pass fused `blob_from_image_into` (`F32`/`F16`), zero-dep CPU **DLPack v1.0**, opt-in `ndarray` | `cv::dnn::blobFromImage` (F32 only); no native Rust DLPack / `ndarray` bridge | N/A |
| **Thread Control** | Bounded `ParallelConfig` / scoped `ParallelPool` shared across `imgproc` & camera decode | Global `cv::setNumThreads` (no per-pipeline scoped pools) | N/A |

---

## 4. Artifact Footprint & Runtime Guarantees

| Metric | `v0.5.0` Measurement | Policy Gate |
| :--- | :---: | :---: |
| Packaged `rustcv` `.crate` tarball (incl. `Cargo.lock` & manifest metadata) | **196,953 B (~192.3 KiB)** (down from 8.3 MB in `v0.2.1`) | `< 200 KiB` (204,800 B, CI enforced) |
| Website WASM bundle (`rustcv_wasm_demo_bg.wasm`, `+simd128`) | **46,182 B (~45.1 KiB)** | `< 60 KiB` (61,440 B, CI enforced) |
| Steady-state heap allocations across all `*_into` operators | **0 allocations** (sequential & `--features parallel,ndarray`) | `== 0` (`tests/zero_alloc.rs`) |

---

## 5. Reproducing Locally

```bash
# Single-threaded SIMD benchmark (NEON on ARM64, AVX2 on x86_64, scalar on RISC-V)
cargo bench -p rustcv --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20

# Multi-core SIMD + Rayon benchmark
cargo bench -p rustcv --features parallel --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20

# Verify 0 steady-state heap allocations (default, core-only, and parallel+ndarray)
cargo test -p rustcv --test zero_alloc
cargo test -p rustcv --no-default-features --test zero_alloc
cargo test -p rustcv --features parallel,ndarray --test zero_alloc
```
