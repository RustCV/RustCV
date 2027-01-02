# RustCV Benchmarks (`v0.6.0` Wave 1 SIMD + Parallel vs. `v0.5.0`, `v0.3.0`, and OpenCV `5.1.0`)

This document records reproducible Criterion and dual-track OpenCV `5.1.0` benchmarks on **Apple M4 (`aarch64` NEON, 10 logical CPUs)** comparing:
- **`v0.3.0` Scalar Baseline**: Single-threaded pure-Rust scalar `imgproc`.
- **`v0.5.0` SIMD + Parallel**: Initial NEON/AVX2/WASM128 + Rayon row-striped release.
- **`v0.6.0-dev` (Wave 1) SIMD (1T `neon`) & SIMD + Parallel (`--features parallel`)**: Lock-free seqlock parallel config + uniform coarse row stripes, Q17 LUT SIMD `bgr_to_hsv` + 2× unrolled `bgr_to_gray`, fused 16-bit SIMD ring-buffer `pyr_down`/`pyr_up` and `gaussian_blur` with 2-row fused vertical NEON `gaussian_5tap_2rows_neon` (`vmlal_u8`/`vmlaq_u16`), 16-bit Q15→Q7 horizontal/vertical SIMD + 1:1/2:1 fast paths for `resize`/`blob`, analytical scanline clipping + 256-px re-anchored Q16 SIMD `warp_affine`, 4-bank histogram unrolling + NEON `vqtbl4q_u8` LUT remap `equalize_hist`, parallel tile/gradient/NMS stages for `clahe` & `canny`, plus the pure-Rust cross-platform caller-participating adaptive spin-then-park `InlineWorkPool` (2 ms hot spin keep-alive, targeted `parked_mask` wakeups, pre-allocated 48 KiB per-worker scratch buffers, zero C FFI, Section 3 refreshed against OpenCV `5.1.0`).

All measured operators execute in **steady-state zero-allocation mode** (`*_into` with pre-warmed destination `Mat` and `ScratchBuf`), independently verified to perform **0 heap allocations** (both sequentially and under `--features parallel,ndarray`) by [`rustcv/tests/zero_alloc.rs`](../rustcv/tests/zero_alloc.rs).

---

## Test Environment

| Property | Value |
| :--- | :--- |
| **CPU / ISA** | Apple M4 (`aarch64-apple-darwin`, 10 logical CPUs, `simd_backend() == "neon"`) |
| **OS** | macOS 26.5.2 |
| **Compiler** | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| **Criterion Harness** | `criterion 0.8.2` (`--warm-up-time 0.5 --measurement-time 1.0 --sample-size 20 --noplot`) |
| **OpenCV Harness** | `tools/bench-opencv/run_compare.py --iters 100 --warmup 20` (Native C++ OpenCV `5.1.0` `clang++ -O3` + Python `cv2 5.1.0` + `NumPy 2.6.0`) |

---

## 1. Steady-State `imgproc` Speedups (`v0.3.0` Scalar → `v0.5.0` → `v0.6.0` Wave 1)

| Operator (`*_into`) | Resolution | `v0.3.0` Scalar (1T) | `v0.5.0` Peak | `v0.6.0` NEON (1T) | `v0.6.0` NEON + `parallel` | Peak Speedup vs. `v0.3.0` | Peak FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color_into` (`BgrToGray`) | `640×480` | 14.3 µs | 13.7 µs | **13.6 µs** | 26.0 µs\* | 1.05× | ~73,292 FPS |
| `cvt_color_into` (`BgrToGray`) | `1280×720` | 41.1 µs | 34.4 µs | 40.8 µs | **33.7 µs** | 1.22× | ~29,687 FPS |
| `cvt_color_into` (`BgrToHsv`) | `640×480` | 305.4 µs | 179.2 µs | 170.0 µs | **66.8 µs** | **4.57×** | ~14,961 FPS |
| `cvt_color_into` (`BgrToHsv`) | `1280×720` | 916.2 µs | 334.9 µs | 500.9 µs | **171.4 µs** | **5.35×** | ~5,835 FPS |
| `resize_into` (`Bilinear` → `640×640`) | `640×480` | 870.1 µs | 192.1 µs | 62.5 µs | **38.9 µs** | **22.39×** | ~25,737 FPS |
| `resize_into` (`Bilinear` → `640×640`) | `1280×720` | 883.6 µs | 228.4 µs | 90.1 µs | **47.3 µs** | **18.70×** | ~21,160 FPS |
| `resize_into` (`Bilinear` → half-res) | `640×480` | 168.0 µs | 169.1 µs | **24.7 µs** | 26.4 µs† | **6.79×** | ~40,417 FPS |
| `resize_into` (`Bilinear` → half-res) | `1280×720` | 501.3 µs | 511.9 µs | **69.9 µs** | 75.1 µs† | **7.17×** | ~14,309 FPS |
| `letterbox_into` (YOLO `640×640`) | `640×480` | 45.1 µs‡ | 43.4 µs‡ | **45.0 µs**‡ | 49.4 µs‡ | 1.00× | ~22,234 FPS |
| `letterbox_into` (YOLO `640×640`) | `1280×720` | 551.7 µs | 578.4 µs | 134.9 µs | **121.2 µs** | **4.55×** | ~8,252 FPS |
| `warp_affine_into` (25° `Bilinear`) | `640×480` | 1.31 ms | 429.1 µs | 276.7 µs | **136.8 µs** | **9.58×** | ~7,310 FPS |
| `warp_affine_into` (25° `Bilinear`) | `1280×720` | 3.88 ms | 1.07 ms | 779.7 µs | **304.5 µs** | **12.74×** | ~3,284 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `640×480` | 105.5 µs | 71.2 µs | 104.0 µs | **48.6 µs** | **2.17×** | ~20,566 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `1280×720` | 313.4 µs | 140.5 µs | 311.6 µs | **124.5 µs** | **2.52×** | ~8,030 FPS |
| `sobel_into` (`3×3` Gray) | `640×480` | 88.1 µs | 33.7 µs | 45.5 µs | **30.3 µs** | **2.90×** | ~32,950 FPS |
| `sobel_into` (`3×3` Gray) | `1280×720` | 265.0 µs | 63.1 µs | 132.6 µs | **53.4 µs** | **4.96×** | ~18,731 FPS |
| `canny_into` (`40 / 120` Gray) | `640×480` | 429.9 µs | 403.8 µs | 423.7 µs | **415.4 µs** | 1.03× | ~2,407 FPS |
| `canny_into` (`40 / 120` Gray) | `1280×720` | 1.29 ms | 1.21 ms | 1.29 ms | **649.2 µs** | **1.99×** | ~1,540 FPS |
| `clahe_into` (`8×8` tiles Gray) | `640×480` | 1.13 ms | 1.10 ms | 581.1 µs | **210.4 µs** | **5.37×** | ~4,753 FPS |
| `clahe_into` (`8×8` tiles Gray) | `1280×720` | 3.15 ms | 3.05 ms | 1.59 ms | **491.0 µs** | **6.42×** | ~2,037 FPS |

\* For ultra-fast 1-pass `640×480` kernels taking `< 20 µs` (such as `BgrToGray` at 13.6 µs on Apple M4), thread wakeup overhead exceeds single-pass compute time; raise `ParallelConfig::with_min_pixels(...)` (e.g. `1280 * 720`) if your pipeline only runs light color conversions at 480p.
† Half-resolution output (`320×240` = 76,800 px; `640×360` = 230,400 px) intentionally stays below `DEFAULT_MIN_PARALLEL_PIXELS` (`640×480` = 307,200 px) to avoid unnecessary worker wakeup.
‡ For `640×480 → 640×640`, isotropic `scale == 1.0` activates `letterbox_into`'s exact row-copy fast path.

---

## 2. Pyramids, Histograms & Single-Pass Fused AI/VLA Blob (`v0.5.0` → `v0.6.0` Wave 1)

| Operator (`*_into`) | Input → Output | `v0.5.0` Peak | `v0.6.0` NEON (1T) | `v0.6.0` NEON + `parallel` | Speedup vs. `v0.5.0` | Peak FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pyr_down_into` (BGR `5×5`) | `640×480 → 320×240` | 224.1 µs | 79.3 µs | **39.8 µs** | **5.64×** | ~25,153 FPS |
| `pyr_down_into` (BGR `5×5`) | `1280×720 → 640×360` | 693.9 µs | 238.5 µs | **93.7 µs** | **7.41×** | ~10,677 FPS |
| `pyr_up_into` (BGR `5×5`) | `320×240 → 640×480` | 102.5 µs | 53.6 µs | **52.1 µs** | **1.97×** | ~19,211 FPS |
| `pyr_up_into` (BGR `5×5`) | `640×360 → 1280×720` | 306.3 µs | 155.3 µs | **64.2 µs** | **4.77×** | ~15,579 FPS |
| `equalize_hist_into` (Gray) | `640×480` | 252.4 µs | 85.2 µs | **64.0 µs** | **3.95×** | ~15,632 FPS |
| `equalize_hist_into` (Gray) | `1280×720` | 748.9 µs | 248.6 µs | **129.2 µs** | **5.80×** | ~7,741 FPS |
| `blob_from_image_into` (**YOLOv8 CHW F32**) | `640×480 → [1,3,640,640]` | 128.9 µs | 221.6 µs | **125.2 µs** | 1.03× | **~7,985 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F16**) | `640×480 → [1,3,640,640]` | 125.5 µs | 199.5 µs | **125.7 µs** | 1.00× | **~7,957 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F32**) | `1280×720 → [1,3,640,640]` | 326.0 µs | 287.1 µs | **159.7 µs** | **2.04×** | **~6,263 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F16**) | `1280×720 → [1,3,640,640]` | 319.3 µs | 279.3 µs | **160.2 µs** | **1.99×** | **~6,243 FPS** |

> **Why did `1280×720 → [1,3,640,640]` fused blob jump by >2×?**
> `1280 → 640` activates the exact 2:1 horizontal SIMD decimation fast path (`resize_bilinear_horiz_2x_ch3`) feeding directly into the 16-bit Q15→Q7 vertical blend and 256-entry `NormLut` (`F32`/`F16`) planar store in a single pass with zero intermediate frame allocations.

---

## 3. Head-to-Head vs. OpenCV `5.1.0` on Apple M4 (`tools/bench-opencv`)

Reproducible dual-track measurements on the same **Apple M4 (10 logical CPUs, `neon`)** using bit-identical synthetic BGR/Gray inputs, pre-allocated destination buffers, `100` timed iterations after `20` warmups, and identical thread caps (`1T` and `10T`). Ratio **`> 1.0×`** means RustCV is faster.

### 3.1 Track 1 — Native C++ OpenCV `5.1.0` (`clang++ -O3`) vs. Native RustCV (Zero Python Overhead)

Refreshed with the pure-Rust cross-platform caller-participating adaptive spin-then-park `InlineWorkPool` (`--threads auto` → `num_threads = 0`, 2 ms spin keep-alive, targeted `parked_mask` wakeups, pre-allocated 48 KiB per-worker scratch buffers eliminating per-frame stack zero-fill and macOS 16 KiB stack probes), workload-scaled worker concurrency, dynamic row-tile stealing, rolling `vld*q_u8` `pyr_down`, and 2-row fused vertical `gaussian_5tap_2rows_neon` (`vmlal_u8`/`vmlaq_u16`). RustCV `10T` wins **22 / 22** benchmarks (**100%**) against Native C++ OpenCV `5.1.0` (`oneTBB + KleidiCV 26.09`, `10T`).

| Benchmark | Res | RustCV (1T) | OpenCV C++ (1T) | 1T Ratio | RustCV (10T) | OpenCV C++ (10T) | MT Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` | 36.2 µs | 29.7 µs | 0.82× | **5.8 µs** | 19.3 µs | **3.36× faster** |
| `cvt_color` (`BGR → Gray`) | `1280×720` | **40.6 µs** | 92.0 µs | **2.27× faster** | **12.8 µs** | 32.7 µs | **2.56× faster** |
| `cvt_color` (`BGR → HSV`) | `640×480` | 259.2 µs | 204.7 µs | 0.79× | **32.5 µs** | 108.1 µs | **3.33× faster** |
| `cvt_color` (`BGR → HSV`) | `1280×720` | **513.5 µs** | 627.6 µs | **1.22× faster** | **91.8 µs** | 154.0 µs | **1.68× faster** |
| `resize` (`Bilinear → 640×640`) | `640×480` | **76.9 µs** | 107.7 µs | **1.40× faster** | **27.0 µs** | 59.6 µs | **2.20× faster** |
| `resize` (`Bilinear → 640×640`) | `1280×720` | **91.8 µs** | 131.6 µs | **1.43× faster** | **34.3 µs** | 60.3 µs | **1.76× faster** |
| `warp_affine` (`25° Bilinear`) | `640×480` | **316.0 µs** | 437.7 µs | **1.39× faster** | **81.9 µs** | 86.6 µs | **1.06× faster** |
| `warp_affine` (`25° Bilinear`) | `1280×720` | **876.4 µs** | 1.28 ms | **1.46× faster** | **221.0 µs** | 244.9 µs | **1.11× faster** |
| `gaussian_blur` (`5×5 BGR`) | `640×480` | 101.3 µs | 95.0 µs | 0.94× | **26.5 µs** | 36.0 µs | **1.36× faster** |
| `gaussian_blur` (`5×5 BGR`) | `1280×720` | 314.5 µs | 280.5 µs | 0.89× | **66.8 µs** | 76.6 µs | **1.15× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `640×480` | **45.1 µs** | 169.5 µs | **3.76× faster** | **15.0 µs** | 179.2 µs | **11.98× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `1280×720` | **135.0 µs** | 460.2 µs | **3.41× faster** | **32.2 µs** | 472.1 µs | **14.68× faster** |
| `pyr_down` (`5×5 BGR`) | `640×480` | 66.0 µs | 58.5 µs | 0.89× | **18.2 µs** | 25.7 µs | **1.42× faster** |
| `pyr_down` (`5×5 BGR`) | `1280×720` | 199.9 µs | 188.0 µs | 0.94× | **49.2 µs** | 50.9 µs | **1.03× (parity)** |
| `equalize_hist` (`Gray`) | `640×480` | **84.4 µs** | 155.4 µs | **1.84× faster** | **34.9 µs** | 393.6 µs | **11.29× faster** |
| `equalize_hist` (`Gray`) | `1280×720` | **245.2 µs** | 497.3 µs | **2.03× faster** | **77.1 µs** | 556.8 µs | **7.22× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **221.1 µs** | 304.9 µs | **1.38× faster** | **45.1 µs** | 317.4 µs | **7.04× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **200.4 µs** | 359.5 µs | **1.79× faster** | **49.0 µs** | 350.1 µs | **7.14× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | **282.4 µs** | 342.4 µs | **1.21× faster** | **68.3 µs** | 321.2 µs | **4.70× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | **266.0 µs** | 405.8 µs | **1.53× faster** | **64.7 µs** | 329.1 µs | **5.09× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `640×480` | **330.2 µs** | 598.6 µs | **1.81× faster** | **69.7 µs** | 572.7 µs | **8.22× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `1280×720` | **407.7 µs** | 622.8 µs | **1.53× faster** | **85.6 µs** | 573.5 µs | **6.70× faster** |

### 3.2 Track 2 — Python `cv2 5.1.0` + `NumPy 2.6.0` vs. Native RustCV

Measured on the same Apple M4 (`10T`, pre-allocated NumPy `dst` buffers for all operators except `cv2.dnn.blobFromImage`, whose Python binding lacks a `dst` argument; CPython→`cv2` call-boundary overhead `~0.333 µs/call` at 1T / `~0.375 µs/call` at 10T), RustCV `10T` outperforms Python `cv2 + NumPy` (`10T`) on **22 / 22** benchmarks (**100%**), including:
- **`sobel` (`3×3 L1`, `1280×720` / `640×480`)**: **14.11× faster** (`32.2 µs` vs. `453.8 µs`) / **11.53× faster** (`15.0 µs` vs. `172.5 µs`)
- **YOLOv8 `F16` (`640×480` / `1280×720`)**: **9.54× faster** (`49.0 µs` vs. `467.7 µs`) / **7.76× faster** (`64.7 µs` vs. `502.1 µs`)
- **YOLOv8 `F32` (`640×480` / `1280×720`)**: **8.93× faster** (`45.1 µs` vs. `402.5 µs`) / **6.54× faster** (`68.3 µs` vs. `446.5 µs`)
- **`equalize_hist` (`1280×720` / `640×480`)**: **8.59× faster** (`77.1 µs` vs. `662.8 µs`) / **7.84× faster** (`34.9 µs` vs. `273.5 µs`)
- **`cvt_color` (`BGR → Gray`, `640×480` / `1280×720`)**: **4.78× faster** (`5.8 µs` vs. `27.5 µs`) / **4.45× faster** (`12.8 µs` vs. `56.9 µs`)
- **`pyr_down` (`5×5 BGR`, `640×480` / `1280×720`)**: **4.25× faster** (`18.2 µs` vs. `77.2 µs`) / **2.00× faster** (`49.2 µs` vs. `98.3 µs`)
- **`dnn::blobFromImage` `F32` (`640×480` / `1280×720`)**: **4.20× faster** (`69.7 µs` vs. `292.5 µs`) / **3.70× faster** (`85.6 µs` vs. `316.5 µs`)
- **`gaussian_blur` (`5×5 BGR`, `640×480` / `1280×720`)**: **3.90× faster** (`26.5 µs` vs. `103.5 µs`) / **1.70× faster** (`66.8 µs` vs. `113.7 µs`)
- **`resize` (`Bilinear → 640×640`, `640×480` / `1280×720`)**: **3.36× faster** (`27.0 µs` vs. `90.9 µs`) / **2.88× faster** (`34.3 µs` vs. `99.0 µs`)
- **`cvt_color` (`BGR → HSV`, `640×480` / `1280×720`)**: **2.94× faster** (`32.5 µs` vs. `95.4 µs`) / **1.96× faster** (`91.8 µs` vs. `179.9 µs`)
- **`warp_affine` (`25° Bilinear`, `640×480` / `1280×720`)**: **1.35× faster** (`81.9 µs` vs. `110.9 µs`) / **1.17× faster** (`221.0 µs` vs. `258.6 µs`)

### 3.3 Track 2 on Linux `x86_64` AVX2 (`v0.5.0` Reference Baseline — Intel Core Ultra 9 275HX, 24 Logical CPUs)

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

> **Transparent Engineering Analysis (`v0.6.0` Wave 1 + `InlineWorkPool` + `gaussian_5tap_2rows_neon`)**:
> - **Clean sweep vs. Native C++ OpenCV `5.1.0` (`oneTBB + KleidiCV 26.09`) & Python `cv2 5.1.0` (`22/22` Track 1 10T wins [`21/22` ≥ 1.05×, `pyr_down` `720p` `1.03×` parity], `22/22` Track 2 10T wins, `16/22` Track 1 1T wins on Apple M4)**:
>   - `InlineWorkPool` replaces both Rayon's external-caller `Condvar` park and macOS `dispatch_apply_f` kernel workqueue round-trips with a pure-Rust caller-participating adaptive spin-then-park pool (2 ms hot spin keep-alive, targeted `parked_mask` wakeups, pre-allocated 48 KiB per-worker scratch buffers). Across 10T benchmarks, latency dropped by **1.15×–3.04×** versus the prior macOS GCD run with zero C FFI.
>   - `gaussian_blur` (`5×5 BGR`): 2-row fused vertical NEON `gaussian_5tap_2rows_neon` + persistent 48 KiB worker ring buffers drop 10T latency from `51.3 / 129.0 µs` to **`26.5 / 66.8 µs`**, beating OpenCV `5.1.0` C++ (**1.36× / 1.15×**) and Python `cv2` (**3.90× / 1.70×**).
>   - `pyr_down` (`5×5 BGR`): persistent 48 KiB `u16` worker ring buffers + rolling `vld*q_u8` / `vmlal_u8` / `vmlaq_u16` drop 10T latency from `35.0 / 82.4 µs` to **`18.2 / 49.2 µs`**, beating OpenCV `5.1.0` C++ (**1.42× / 1.03× parity**) and Python `cv2` (**4.25× / 2.00×**).
>   - `warp_affine` (`25° Bilinear`): beats OpenCV `5.1.0` C++ at **both** 1T (**1.39× / 1.46×**) and 10T (**1.06× / 1.11×**).
>   - `cvt_color` (`BGR → Gray`): 10T jumps to **`5.8 µs`** (`640×480`, **3.36×** vs. OpenCV C++) and **`12.8 µs`** (`1280×720`, **2.56×** vs. OpenCV C++).
>   - `cvt_color` (`BGR → HSV`): 10T reaches **`32.5 / 91.8 µs`** (**3.33× / 1.68×** vs. OpenCV C++).
>   - `resize` (`Bilinear → 640×640`): beats OpenCV `5.1.0` C++ at 1T (**1.40× / 1.43×**) and 10T (**2.20× / 1.76×**).
>   - `equalize_hist` & `sobel`: beat OpenCV `5.1.0` C++ at 10T by **7.22×–11.29×** and **11.98×–14.68×**.
>   - `AI YOLOv8 F32/F16` & `dnn::blobFromImage`: faster than Native C++ OpenCV `5.1.0` on **every** resolution and thread count (**1.21×–1.81×** 1T; **4.70×–8.22×** 10T).
> - **Remaining 1T tuning notes**: Single-threaded Track 1 ratios on `cvt_color` (`BGR → Gray` `480p` `0.82×`, `BGR → HSV` `480p` `0.79×`), `gaussian_blur` (`0.89×–0.94×`), and `pyr_down` (`0.89×–0.94×`) are `6%–27%` slower in elapsed time (`0.79×–0.94×` throughput ratio vs. KleidiCV/carotene) while winning decisively at 10T.

---

## 4. Architectural Comparison vs. OpenCV (`opencv-rust`) & `nokhwa`

| Dimension | **RustCV (`v0.6.0-dev`)** | **OpenCV (`opencv-rust` C++ FFI)** | **`nokhwa`** |
| :--- | :--- | :--- | :--- |
| **Build & Deployment** | Pure Rust (`cargo add rustcv`), zero CMake/Clang/C++ runtime required on Linux/Windows/WASM | Requires system `libopencv-dev` + Clang/libclang + matching ABI headers | Pure Rust camera capture (no `imgproc` / AI tensor pipeline) |
| **Zero-Alloc Steady State** | CI-enforced **0 heap allocations** (`tests/zero_alloc.rs`, sequential & parallel) | Manual `cv::Mat` reuse; hidden allocator/pool behavior varies by backend | Per-frame `Vec<u8>` buffer allocations in common decode paths |
| **Cross-Arch Footprint** | `x86_64` (AVX2) + `aarch64` (NEON) + `riscv64gc` (QEMU-tested) + `wasm32` (`+simd128` 47.6 KiB) | Large multi-MB shared libraries; WASM (`opencv.js`) is ~8–10 MB | Native desktop focus; no WASM `imgproc` engine |
| **AI / VLA Bridge** | Built-in single-pass fused `blob_from_image_into` (`F32`/`F16`), zero-dep CPU **DLPack v1.0**, opt-in `ndarray` | `cv::dnn::blobFromImage` (F32 only); no native Rust DLPack / `ndarray` bridge | N/A |
| **Thread Control** | Lock-free seqlock `ParallelConfig` + scoped `ParallelPool` shared across `imgproc` & camera decode | Global `cv::setNumThreads` (no per-pipeline scoped pools) | N/A |

---

## 5. Artifact Footprint & Runtime Guarantees

| Metric | `v0.6.0` Wave 1 Measurement | Policy Gate |
| :--- | :---: | :---: |
| Packaged `rustcv` `.crate` payload (pure Rust source only) | **0 bundled binary assets** (down from 8.3 MB bundled font in `v0.2.1`) | Zero binary assets (CI enforced) |
| Website WASM bundle (`rustcv_wasm_demo_bg.wasm`, `+simd128`) | **48,747 B (~47.6 KiB)** | `< 60 KiB` (61,440 B, CI enforced) |
| Steady-state heap allocations across all `*_into` operators | **0 allocations** (sequential & `--features parallel,ndarray`) | `== 0` (`tests/zero_alloc.rs`) |
| `fuzz_imgproc_ops` libFuzzer smoke check | **197,641 runs / 16 s, 0 crashes** | 0 crashes / panics / UB |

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
