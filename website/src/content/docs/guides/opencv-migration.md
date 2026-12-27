---
title: OpenCV Migration & AI Bridge
description: Cheat sheet mapping OpenCV C++/Python workflows to pure-Rust RustCV APIs, fused AI/VLA preprocessing, CPU DLPack v1.0, and ndarray interop.
---

This guide maps common OpenCV (`cv::` / `cv2`) idioms to zero-copy, zero-allocation **RustCV** equivalents across core `Mat`, camera capture, `imgproc`, fused AI preprocessing, CPU **DLPack v1.0**, and `ndarray`.

## 1. Core `Mat`, Alignment & Pooling

| OpenCV (`cv::` / `cv2`) | RustCV Equivalent | Notes |
| :--- | :--- | :--- |
| `cv::Mat(h, w, CV_8UC3)` | `Mat::try_new(h, w, 3)?` | Fallible, overflow-checked `U8` HWC. |
| `CV_16UC1` / `CV_16SC1` / `CV_16FC1` / `CV_32FC3` | `Mat::try_new_with_type(h, w, c, ElementType::{U16, I16, F16, F32})?` | Zero-dependency IEEE-754 `F16` included. |
| Planar `CHW` tensor | `Mat::try_new_chw(h, w, c, ElementType::F32)?` | Explicit `TensorLayout::{Hwc, Chw}` metadata. |
| 64-byte SIMD / DMA aligned rows | `Mat::try_new_aligned(h, w, c, ty, layout, SIMD_ALIGN)?` | Rounds `step` up to power-of-two alignment (`SIMD_ALIGN = 64`). |
| `mat(cv::Rect(x, y, w, h))` | `mat.roi(Rect::new(x, y, w, h))?` / `mat.roi_mut(...)?` | Bounds- and lifetime-checked zero-copy `MatView` / `MatViewMut`. |
| Reusable buffer pool | `MatPool::new(cap)` → `pool.acquire(...)` | Best-fit RAII `PooledMat` auto-recycles on drop (0 steady-state allocs). |

## 2. Image Processing (`cv::` → `rustcv::imgproc::`)

Every allocating operator pairs with a zero-allocation `*_into` counterpart (plus `&mut ScratchBuf` when separable/multi-stage workspace is needed):

| OpenCV | RustCV (Zero-Alloc `*_into`) |
| :--- | :--- |
| `cv::cvtColor` | `cvt_color_into(&src, &mut dst, ColorConversionCode::BgrToGray)?` |
| `cv::flip` / `cv::rotate` | `flip_into(&src, &mut dst, FlipCode::Horizontal)?` / `rotate_into(...)` |
| `cv::resize` | `resize_into(&src, &mut dst, w, h, Interpolation::Bilinear)?` |
| YOLOv8 letterbox | `letterbox_into(&src, &mut dst, 640, 640, Scalar::all(114), Interpolation::Bilinear)?` |
| `cv::warpAffine` / `cv::warpPerspective` / `cv::remap` | `warp_affine_into` / `warp_perspective_into` / `remap_into` |
| `cv::GaussianBlur` / `cv::blur` / `cv::Sobel` / `cv::Canny` | `gaussian_blur_into` / `box_blur_into` / `sobel_into` / `canny_into` |
| `cv::threshold` / `cv::createCLAHE` / `cv::applyColorMap` | `threshold_into` / `clahe_into` / `apply_color_map_into` |
| `cv::pyrDown` / `cv::pyrUp` | `pyr_down_into(&src, &mut dst, &mut scratch)?` / `pyr_up_into(...)` |
| `cv::calcHist` / `cv::equalizeHist` | `calc_hist_into(&gray, &mut hist)?` / `equalize_hist_into(&gray, &mut dst)?` |

## 3. Fused AI / VLA Preprocessing, DLPack v1.0 & `ndarray`

Instead of chaining four separate passes (`letterbox` → `cvtColor` → normalize → `HWC→CHW` transpose), `blob_from_image_into` fuses all four stages into a single cache-resident pass using stack-allocated 256-entry normalization LUTs:

```rust
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::prelude::*;

fn preprocess_yolov8(frame: &Mat, tensor: &mut Mat) -> Result<Rect> {
    // 1. Single-pass Letterbox(640x640, pad=114) + BGR->RGB + /255.0 + CHW F32 (0 allocs)
    //    Also built-in: BlobConfig::imagenet(224, 224), BlobConfig::vla_clip(224, 224),
    //    and `.with_elem_type(ElementType::F16)` for FP16 inference.
    let lb_info = blob_from_image_into(frame, tensor, &BlobConfig::yolov8(640, 640))?
        .expect("YOLOv8 preset uses Letterbox");

    // 2. Zero-allocation stack-borrowed CPU DLPack v1.0 view (`[1, 3, 640, 640]`)
    let dl_view = tensor.as_dlpack_view(true)?;
    let _dl_tensor = dl_view.as_dl_tensor();

    // 3. Optional zero-copy `ndarray` 4D view (`features = ["ndarray"]`) for `ort` / Burn / Candle
    #[cfg(feature = "ndarray")]
    let _arr4 = tensor.as_array_view4::<f32>()?;

    // 4. Project a model-space detection box back to original camera frame coordinates
    Ok(lb_info.map_rect_to_src(Rect::new(160, 200, 320, 240)))
}
```

## 4. Thread Control & SIMD Introspection

```rust
use rustcv::prelude::*;

// Inspect active ISA backend: "neon", "avx2", "wasm-simd128", or "scalar"
println!("SIMD backend: {}", simd_backend());

// Cap vision workers (shared across `imgproc` and `rustcv-camera` decode)
set_parallel_config(ParallelConfig::new().with_num_threads(2))?;

// Or isolate a single pipeline in a scoped bounded `ParallelPool`
let pool = ParallelPool::new(ParallelConfig::new().with_num_threads(4))?;
pool.install(|| {
    // Operators invoked here use only these 4 workers with 0 steady-state allocations
});
```

See the full reference table in [`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md) and measured SIMD/parallel speedups in [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md).
