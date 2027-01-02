# RustCV Benchmarks (`v0.6.0` Wave 1 SIMD + Parallel vs. `v0.5.0`, `v0.3.0`, and OpenCV `5.1.0`)

This document records reproducible Criterion and dual-track OpenCV `5.1.0` benchmarks on **Apple M4 (`aarch64` NEON, 10 logical CPUs)** comparing:
- **`v0.3.0` Scalar Baseline**: Single-threaded pure-Rust scalar `imgproc`.
- **`v0.5.0` SIMD + Parallel**: Initial NEON/AVX2/WASM128 + Rayon row-striped release.
- **`v0.6.0-dev` (Wave 1) SIMD (1T `neon`) & SIMD + Parallel (`--features parallel`)**: Lock-free seqlock parallel config + uniform coarse row stripes, Q17 LUT SIMD `bgr_to_hsv` + 2× unrolled `bgr_to_gray`, fused 16-bit SIMD ring-buffer `pyr_down`/`pyr_up` and `gaussian_blur`, 16-bit Q15→Q7 horizontal/vertical SIMD + 1:1/2:1 fast paths for `resize`/`blob`, analytical scanline clipping + 256-px re-anchored Q16 SIMD `warp_affine`, 4-bank histogram unrolling + NEON `vqtbl4q_u8` LUT remap `equalize_hist`, and parallel tile/gradient/NMS stages for `clahe` & `canny`.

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

| Benchmark | Res | RustCV (1T) | OpenCV C++ (1T) | 1T Ratio | RustCV (10T) | OpenCV C++ (10T) | MT Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` | 52.2 µs | 29.7 µs | 0.57× | 25.9 µs | 20.9 µs | 0.81× |
| `cvt_color` (`BGR → Gray`) | `1280×720` | **40.5 µs** | 96.9 µs | **2.39× faster** | **28.0 µs** | 29.6 µs | **1.06× faster** |
| `cvt_color` (`BGR → HSV`) | `640×480` | **182.1 µs** | 214.2 µs | **1.18× faster** | **57.9 µs** | 111.6 µs | **1.93× faster** |
| `cvt_color` (`BGR → HSV`) | `1280×720` | **524.2 µs** | 644.2 µs | **1.23× faster** | 168.2 µs | 133.8 µs | 0.80× |
| `resize` (`Bilinear → 640×640`) | `640×480` | **63.8 µs** | 107.8 µs | **1.69× faster** | **32.5 µs** | 60.8 µs | **1.87× faster** |
| `resize` (`Bilinear → 640×640`) | `1280×720` | **92.7 µs** | 134.8 µs | **1.45× faster** | **41.4 µs** | 65.5 µs | **1.58× faster** |
| `warp_affine` (`25° Bilinear`) | `640×480` | **317.3 µs** | 438.8 µs | **1.38× faster** | 134.3 µs | 98.0 µs | 0.73× |
| `warp_affine` (`25° Bilinear`) | `1280×720` | **876.7 µs** | 1.31 ms | **1.50× faster** | 331.0 µs | 232.6 µs | 0.70× |
| `gaussian_blur` (`5×5 BGR`) | `640×480` | 109.8 µs | 95.4 µs | 0.87× | 44.4 µs | 33.4 µs | 0.75× |
| `gaussian_blur` (`5×5 BGR`) | `1280×720` | 312.1 µs | 288.1 µs | 0.92× | 111.3 µs | 93.1 µs | 0.84× |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `640×480` | **46.9 µs** | 169.6 µs | **3.62× faster** | **30.0 µs** | 177.0 µs | **5.91× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `1280×720` | **132.4 µs** | 459.7 µs | **3.47× faster** | **49.1 µs** | 469.7 µs | **9.57× faster** |
| `pyr_down` (`5×5 BGR`) | `640×480` | 84.8 µs | 62.8 µs | 0.74× | 36.2 µs | 25.3 µs | 0.70× |
| `pyr_down` (`5×5 BGR`) | `1280×720` | 242.4 µs | 188.2 µs | 0.78× | 89.2 µs | 51.6 µs | 0.58× |
| `equalize_hist` (`Gray`) | `640×480` | **87.3 µs** | 155.5 µs | **1.78× faster** | **61.5 µs** | 407.0 µs | **6.62× faster** |
| `equalize_hist` (`Gray`) | `1280×720` | **248.7 µs** | 488.8 µs | **1.97× faster** | **132.3 µs** | 571.6 µs | **4.32× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **222.2 µs** | 311.5 µs | **1.40× faster** | **81.9 µs** | 332.6 µs | **4.06× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **201.2 µs** | 378.1 µs | **1.88× faster** | **91.6 µs** | 316.6 µs | **3.46× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | **283.8 µs** | 344.8 µs | **1.22× faster** | **120.2 µs** | 357.9 µs | **2.98× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | **265.2 µs** | 380.3 µs | **1.43× faster** | **107.9 µs** | 420.7 µs | **3.90× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `640×480` | **329.7 µs** | 596.8 µs | **1.81× faster** | **123.8 µs** | 581.2 µs | **4.70× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `1280×720` | **406.4 µs** | 621.5 µs | **1.53× faster** | **152.7 µs** | 574.8 µs | **3.77× faster** |

### 3.2 Track 2 — Python `cv2 5.1.0` + `NumPy 2.6.0` vs. Native RustCV

Measured on the same Apple M4 (`10T`, pre-allocated NumPy `dst` buffers, CPython→`cv2` call-boundary overhead `~0.333 µs/call`), RustCV `10T` outperforms Python `cv2 + NumPy` (`10T`) on **20 / 22** benchmarks, including:
- **`sobel` (`3×3 L1`, `1280×720` / `640×480`)**: **9.21× faster** (`49.1 µs` vs. `452.0 µs`) / **5.54× faster** (`30.0 µs` vs. `166.0 µs`)
- **YOLOv8 `F16` (`640×480` / `1280×720`)**: **5.18× faster** (`91.6 µs` vs. `474.4 µs`) / **4.71× faster** (`107.9 µs` vs. `508.5 µs`)
- **`equalize_hist` (`1280×720` / `640×480`)**: **5.06× faster** (`132.3 µs` vs. `669.0 µs`) / **4.44× faster** (`61.5 µs` vs. `272.8 µs`)
- **YOLOv8 `F32` (`640×480` / `1280×720`)**: **4.98× faster** (`81.9 µs` vs. `408.0 µs`) / **3.70× faster** (`120.2 µs` vs. `445.0 µs`)
- **`resize` (`Bilinear → 640×640`, `640×480` / `1280×720`)**: **2.47× faster** (`32.5 µs` vs. `80.2 µs`) / **2.36× faster** (`41.4 µs` vs. `97.8 µs`)
- **`dnn::blobFromImage` `F32` (`640×480` / `1280×720`)**: **2.45× faster** (`123.8 µs` vs. `303.6 µs`) / **2.02× faster** (`152.7 µs` vs. `308.0 µs`)
- **`gaussian_blur` (`5×5 BGR`, `640×480` / `1280×720`)**: **2.27× faster** (`44.4 µs` vs. `100.5 µs`) / **1.09× faster** (`111.3 µs` vs. `121.3 µs`)
- **`pyr_down` (`5×5 BGR`, `640×480` / `1280×720`)**: **1.96× faster** (`36.2 µs` vs. `70.9 µs`) / **1.12× faster** (`89.2 µs` vs. `100.0 µs`)
- **`cvt_color` (`BGR → Gray`, `1280×720` / `640×480`)**: **1.84× faster** (`28.0 µs` vs. `51.6 µs`) / **1.25× faster** (`25.9 µs` vs. `32.3 µs`)
- **`cvt_color` (`BGR → HSV`, `640×480` / `1280×720`)**: **1.62× faster** (`57.9 µs` vs. `93.7 µs`) / **1.07× faster** (`168.2 µs` vs. `180.6 µs`)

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

> **Transparent Engineering Analysis (`v0.6.0` Wave 1)**:
> - **Major overtakes vs. Native C++ OpenCV `5.1.0` (`17/22` 1T wins & `14/22` strict 10T wins on Apple M4; `20/22` Track 2 Python `cv2` 10T wins)**:
>   - `resize` (`Bilinear → 640×640`): **4.83×–4.94× faster** than `v0.5.0` Peak (**18.70×–22.39×** vs. `v0.3.0` scalar; **6.10×–6.60×** Track 1 1T gain), now beating OpenCV `5.1.0` C++ on **both** 1T (**1.45×–1.69×**) and 10T (**1.58×–1.87×**).
>   - `warp_affine` (`25° Bilinear`): **3.14×–3.51× faster** than `v0.5.0` Peak (**9.58×–12.74×** vs. `v0.3.0` scalar; **4.73×–4.98×** Track 1 1T gain), now beating OpenCV `5.1.0` C++ at 1T (**1.38×–1.50×**).
>   - `equalize_hist`: **3.95×–5.80× faster** than `v0.5.0` Peak, beating OpenCV `5.1.0` C++ at 1T (**1.78×–1.97×**) and 10T (**4.32×–6.62×**).
>   - `cvt_color` (`BGR → HSV`): **1.95×–2.68× faster** than `v0.5.0` Peak (**4.57×–5.35×** vs. `v0.3.0` scalar), beating OpenCV `5.1.0` C++ at 1T on both 480p and 720p (**1.18×–1.23×**) and 480p 10T (**1.93×**).
>   - `pyr_down` (`5×5 BGR`) & `gaussian_blur` (`5×5 BGR`): tiered sliding-window ring buffers, NEON `umlal` 5-tap SIMD, and source-pixel parallel gating cut 10T `pyr_down` to `36.2 µs` / `89.2 µs` (**6.14×–7.67×** faster than `v0.5.0` 10T, beating Python `cv2` at **1.12×–1.96×**) and 10T `gaussian_blur` to `44.4 µs` / `111.3 µs` (beating `v0.5.0` 10T and Python `cv2` at **1.09×–2.27×**).
>   - `AI YOLOv8 F32/F16` & `dnn::blobFromImage`: faster than Native C++ OpenCV `5.1.0` on **every** resolution and thread count (**1.22×–1.88×** 1T; **2.98×–4.70×** 10T).
>   - `clahe` (`8×8` tiles) & `canny` (`40/120` 720p): **5.23×–6.21×** (**5.37×–6.42×** vs. `v0.3.0`) and **1.86×** (**1.99×** vs. `v0.3.0`) faster than `v0.5.0` Peak under `--features parallel`.
> - **Remaining tuning opportunities**: Short `< 100 µs` 10T tasks (`gaussian_blur`, `pyr_down`, `warp_affine` 10T) still show a small delta (`0.58×–0.84×`) against OpenCV's Apple GCD thread pool on macOS due to Rayon cross-thread wakeup overhead.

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
