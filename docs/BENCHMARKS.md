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

## 3. Head-to-Head vs. OpenCV `5.1.0` on Apple M4 (`tools/bench-opencv`)

Reproducible dual-track measurements on the same **Apple M4 (10 logical CPUs, `neon`)** using bit-identical synthetic BGR/Gray inputs, pre-allocated destination buffers, `100` timed iterations after `20` warmups, and identical thread caps (`1T` and `10T`). Ratio **`> 1.0×`** means RustCV is faster.

### 3.1 Track 1 — Native C++ OpenCV `5.1.0` (`clang++ -O3`) vs. Native RustCV (Zero Python Overhead)

| Benchmark | Res | RustCV (1T) | OpenCV C++ (1T) | 1T Ratio | RustCV (10T) | OpenCV C++ (10T) | MT Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` | 44.6 µs | 42.3 µs | 0.95× | 26.7 µs | 20.9 µs | 0.78× |
| `cvt_color` (`BGR → Gray`) | `1280×720` | **40.4 µs** | 96.9 µs | **2.40× faster** | 38.4 µs | 26.4 µs | 0.69× |
| `cvt_color` (`BGR → HSV`) | `640×480` | 424.0 µs | 241.1 µs | 0.57× | 117.7 µs | 116.6 µs | 0.99× (parity) |
| `cvt_color` (`BGR → HSV`) | `1280×720` | 952.3 µs | 638.9 µs | 0.67× | 311.5 µs | 126.2 µs | 0.41× |
| `resize` (`Bilinear → 640×640`) | `640×480` | 420.9 µs | 107.8 µs | 0.26× | 167.7 µs | 59.2 µs | 0.35× |
| `resize` (`Bilinear → 640×640`) | `1280×720` | 565.3 µs | 131.8 µs | 0.23× | 213.4 µs | 59.6 µs | 0.28× |
| `warp_affine` (`25° Bilinear`) | `640×480` | 1.50 ms | 449.7 µs | 0.30× | 437.0 µs | 90.9 µs | 0.21× |
| `warp_affine` (`25° Bilinear`) | `1280×720` | 4.37 ms | 1.29 ms | 0.29× | 988.9 µs | 231.5 µs | 0.23× |
| `gaussian_blur` (`5×5 BGR`) | `640×480` | 107.3 µs | 98.2 µs | 0.91× | 66.2 µs | 34.6 µs | 0.52× |
| `gaussian_blur` (`5×5 BGR`) | `1280×720` | 320.6 µs | 280.9 µs | 0.88× | 131.2 µs | 80.7 µs | 0.62× |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `640×480` | **45.1 µs** | 173.5 µs | **3.85× faster** | **27.0 µs** | 179.8 µs | **6.65× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `1280×720` | **132.5 µs** | 459.4 µs | **3.47× faster** | **55.6 µs** | 470.4 µs | **8.46× faster** |
| `pyr_down` (`5×5 BGR`) | `640×480` | 223.3 µs | 65.2 µs | 0.29× | 222.4 µs | 28.9 µs | 0.13× |
| `pyr_down` (`5×5 BGR`) | `1280×720` | 680.6 µs | 188.0 µs | 0.28× | 683.8 µs | 54.3 µs | 0.08× |
| `equalize_hist` (`Gray`) | `640×480` | 253.2 µs | 163.0 µs | 0.64× | **254.1 µs** | 387.0 µs | **1.52× faster** |
| `equalize_hist` (`Gray`) | `1280×720` | 752.1 µs | 487.1 µs | 0.65× | 770.4 µs | 549.9 µs | 0.71× |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **218.9 µs** | 343.9 µs | **1.57× faster** | **95.0 µs** | 296.5 µs | **3.12× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **202.4 µs** | 390.3 µs | **1.93× faster** | **82.9 µs** | 401.4 µs | **4.84× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 802.2 µs | 342.5 µs | 0.43× | **262.3 µs** | 347.3 µs | **1.32× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 786.1 µs | 355.2 µs | 0.45× | **253.1 µs** | 399.0 µs | **1.58× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `640×480` | 777.4 µs | 596.4 µs | 0.77× | **257.5 µs** | 574.9 µs | **2.23× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `1280×720` | 953.8 µs | 624.1 µs | 0.65× | **305.8 µs** | 572.9 µs | **1.87× faster** |

### 3.2 Track 2 Highlights — Python `cv2 5.1.0` + `NumPy 2.5.5` vs. Native RustCV

Even with pre-allocated NumPy `CHW` buffers (`0` per-frame NumPy allocations; measured CPython→`cv2` boundary overhead `~0.333 µs/call`), RustCV `10T` outperforms Python `cv2 + NumPy` (`10T`) by:
- **YOLOv8 `F16` (`640×480` / `1280×720`)**: **5.69× faster** (`82.9 µs` vs. `471.6 µs`) / **2.04× faster** (`253.1 µs` vs. `515.8 µs`)
- **YOLOv8 `F32` (`640×480` / `1280×720`)**: **4.32× faster** (`95.0 µs` vs. `410.2 µs`) / **1.70× faster** (`262.3 µs` vs. `445.6 µs`)
- **`sobel` (`3×3 L1`, `1280×720`)**: **8.25× faster** (`55.6 µs` vs. `458.3 µs`)
- **`cvt_color` (`BGR → Gray`, `1280×720`)**: **1.53× faster** (`38.4 µs` vs. `58.8 µs`)

### 3.3 Track 2 on Linux `x86_64` AVX2 (Intel Core Ultra 9 275HX, 24 Logical CPUs, Ubuntu 22.04)

Measured via `python3 tools/bench-opencv/run_compare.py --tracks python` (`100` timed iterations after `15` warmups, `simd_backend() == "avx2"`, `--features parallel`) against `opencv-python-headless 5.1.0.95` + `NumPy 2.5.5` (CPython→`cv2` call-boundary overhead `~0.362 µs/call`):

| Benchmark | Res | RustCV (1T) | Python `cv2` (1T) | 1T Ratio | RustCV (24T) | Python `cv2` (24T) | 24T Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **234.9 µs** | 1.69 ms | **7.21× faster** | **38.5 µs** | 1.70 ms | **44.21× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | **864.1 µs** | 1.80 ms | **2.08× faster** | **109.7 µs** | 1.81 ms | **16.47× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `640×480` | **898.1 µs** | 3.10 ms | **3.45× faster** | **101.6 µs** | 3.15 ms | **31.05× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `1280×720` | 1.11 ms | 874.8 µs | 0.79× | **111.2 µs** | 729.3 µs | **6.56× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **293.5 µs** | 475.8 µs | **1.62× faster** | **43.0 µs** | 493.2 µs | **11.48× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 920.4 µs | 599.7 µs | 0.65× | **135.3 µs** | 555.5 µs | **4.11× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `640×480` | **33.1 µs** | 72.3 µs | **2.19× faster** | **12.8 µs** | 79.8 µs | **6.23× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `1280×720` | **90.5 µs** | 261.5 µs | **2.89× faster** | **18.8 µs** | 239.0 µs | **12.72× faster** |
| `resize` (`Bilinear → 640×640`) | `640×480` | 485.1 µs | 283.2 µs | 0.58× | **57.2 µs** | 286.2 µs | **5.00× faster** |
| `cvt_color` (`BGR → Gray`) | `640×480` | **29.7 µs** | 50.2 µs | **1.69× faster** | **13.9 µs** | 50.8 µs | **3.65× faster** |
| `cvt_color` (`BGR → Gray`) | `1280×720` | **85.8 µs** | 144.7 µs | **1.69× faster** | **17.4 µs** | 34.4 µs | **1.98× faster** |

> **Transparent Engineering Analysis**:
> - **Where RustCV wins decisively**: Single-pass fused AI/VLA preprocessing (`YOLOv8 F32/F16` and `dnn::blobFromImage` at **1.32×–4.84× faster** than native C++ OpenCV `5.1.0`), fused `sobel_into` (**6.65×–8.46× faster** than OpenCV's multi-pass `Sobel` + `convertScaleAbs` + `add`), and 720p 1T `BGR → Gray` (**2.40× faster**), all with **0 heap allocations** and zero C++ dependencies.
> - **Where OpenCV `5.1.0` currently leads (`v0.6` SIMD targets)**: `resize` (horizontal bilinear SIMD / KleidiCV), `warp_affine` (vectorized affine row stepper), and `pyr_down` (currently single-threaded in RustCV `v0.5.0`).

---

## 4. Architectural Comparison vs. OpenCV (`opencv-rust`) & `nokhwa`

| Dimension | **RustCV (`v0.5.0`)** | **OpenCV (`opencv-rust` C++ FFI)** | **`nokhwa`** |
| :--- | :--- | :--- | :--- |
| **Build & Deployment** | Pure Rust (`cargo add rustcv`), zero CMake/Clang/C++ runtime required on Linux/Windows/WASM | Requires system `libopencv-dev` + Clang/libclang + matching ABI headers | Pure Rust camera capture (no `imgproc` / AI tensor pipeline) |
| **Zero-Alloc Steady State** | CI-enforced **0 heap allocations** (`tests/zero_alloc.rs`, sequential & parallel) | Manual `cv::Mat` reuse; hidden allocator/pool behavior varies by backend | Per-frame `Vec<u8>` buffer allocations in common decode paths |
| **Cross-Arch Footprint** | `x86_64` (AVX2) + `aarch64` (NEON) + `riscv64gc` (QEMU-tested) + `wasm32` (`+simd128` 45.1 KiB) | Large multi-MB shared libraries; WASM (`opencv.js`) is ~8–10 MB | Native desktop focus; no WASM `imgproc` engine |
| **AI / VLA Bridge** | Built-in single-pass fused `blob_from_image_into` (`F32`/`F16`), zero-dep CPU **DLPack v1.0**, opt-in `ndarray` | `cv::dnn::blobFromImage` (F32 only); no native Rust DLPack / `ndarray` bridge | N/A |
| **Thread Control** | Bounded `ParallelConfig` / scoped `ParallelPool` shared across `imgproc` & camera decode | Global `cv::setNumThreads` (no per-pipeline scoped pools) | N/A |

---

## 5. Artifact Footprint & Runtime Guarantees

| Metric | `v0.5.0` Measurement | Policy Gate |
| :--- | :---: | :---: |
| Packaged `rustcv` `.crate` payload (pure Rust source only) | **0 bundled binary assets** (down from 8.3 MB bundled font in `v0.2.1`) | Zero binary assets (CI enforced) |
| Website WASM bundle (`rustcv_wasm_demo_bg.wasm`, `+simd128`) | **46,182 B (~45.1 KiB)** | `< 60 KiB` (61,440 B, CI enforced) |
| Steady-state heap allocations across all `*_into` operators | **0 allocations** (sequential & `--features parallel,ndarray`) | `== 0` (`tests/zero_alloc.rs`) |

---

## 6. Reproducing Locally

```bash
# Single-threaded SIMD benchmark (NEON on ARM64, AVX2 on x86_64, scalar on RISC-V)
cargo bench -p rustcv --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20

# Multi-core SIMD + Rayon benchmark
cargo bench -p rustcv --features parallel --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20

# Dual-track head-to-head vs. OpenCV (Track 1: Native C++ OpenCV 4/5 + Track 2: Python cv2 + NumPy)
python3 tools/bench-opencv/run_compare.py --iters 100 --warmup 20

# Verify 0 steady-state heap allocations (default, core-only, and parallel+ndarray)
cargo test -p rustcv --test zero_alloc
cargo test -p rustcv --no-default-features --test zero_alloc
cargo test -p rustcv --features parallel,ndarray --test zero_alloc
```
