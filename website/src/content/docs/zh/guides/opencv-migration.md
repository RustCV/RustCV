---
title: OpenCV 迁移指南与 AI 推理桥接
description: 从 OpenCV C++/Python 迁移至纯 Rust RustCV 的对照速查表，涵盖融合 AI/VLA 预处理、CPU DLPack v1.0 与 ndarray 零拷贝互操作。
---

本指南提供从 OpenCV（`cv::` / `cv2`）迁移到零拷贝、稳态零分配 **RustCV** 的完整对照表，覆盖核心 `Mat`、相机采集、`imgproc`、融合 AI 预处理、零依赖 CPU **DLPack v1.0** 以及 `ndarray` 互操作。

## 1. 核心 `Mat`、内存对齐与帧缓冲池

| OpenCV（`cv::` / `cv2`） | RustCV 等价接口 | 说明 |
| :--- | :--- | :--- |
| `cv::Mat(h, w, CV_8UC3)` | `Mat::try_new(h, w, 3)?` | 可失败、防溢出的 `U8` HWC 矩阵。 |
| `CV_16UC1` / `CV_16SC1` / `CV_16FC1` / `CV_32FC3` | `Mat::try_new_with_type(h, w, c, ElementType::{U16, I16, F16, F32})?` | 内置零依赖 IEEE-754 `F16`。 |
| 平面 `CHW` 张量 | `Mat::try_new_chw(h, w, c, ElementType::F32)?` | 显式 `TensorLayout::{Hwc, Chw}` 布局元数据。 |
| 64 字节 SIMD / DMA 对齐行步长 | `Mat::try_new_aligned(h, w, c, ty, layout, SIMD_ALIGN)?` | 自动按 2 的幂对齐 `step`（`SIMD_ALIGN = 64`）。 |
| `mat(cv::Rect(x, y, w, h))` | `mat.roi(Rect::new(x, y, w, h))?` / `mat.roi_mut(...)?` | 编译期借用安全、边界受检的零拷贝 `MatView` / `MatViewMut`。 |
| 帧缓冲池复用 | `MatPool::new(cap)` → `pool.acquire(...)` | 最优适配 RAII `PooledMat`，离开作用域自动归还（稳态 0 分配）。 |

## 2. 图像处理算子（`cv::` → `rustcv::imgproc::`）

每个便捷分配算子均配套稳态零分配的 `*_into` 版本（需中间缓冲时借用 `&mut ScratchBuf`）：

| OpenCV | RustCV（零分配 `*_into`） |
| :--- | :--- |
| `cv::cvtColor` | `cvt_color_into(&src, &mut dst, ColorConversionCode::BgrToGray)?` |
| `cv::flip` / `cv::rotate` | `flip_into(&src, &mut dst, FlipCode::Horizontal)?` / `rotate_into(...)` |
| `cv::resize` | `resize_into(&src, &mut dst, w, h, Interpolation::Bilinear)?` |
| YOLOv8 等比补边 | `letterbox_into(&src, &mut dst, 640, 640, Scalar::all(114), Interpolation::Bilinear)?` |
| `cv::warpAffine` / `cv::warpPerspective` / `cv::remap` | `warp_affine_into` / `warp_perspective_into` / `remap_into` |
| `cv::GaussianBlur` / `cv::blur` / `cv::Sobel` / `cv::Canny` | `gaussian_blur_into` / `box_blur_into` / `sobel_into` / `canny_into` |
| `cv::threshold` / `cv::createCLAHE` / `cv::applyColorMap` | `threshold_into` / `clahe_into` / `apply_color_map_into` |
| `cv::pyrDown` / `cv::pyrUp` | `pyr_down_into(&src, &mut dst, &mut scratch)?` / `pyr_up_into(...)` |
| `cv::calcHist` / `cv::equalizeHist` | `calc_hist_into(&gray, &mut hist)?` / `equalize_hist_into(&gray, &mut dst)?` |

## 3. 单遍融合 AI / VLA 预处理、DLPack v1.0 与 `ndarray`

无需传统 4 遍内存读写（`letterbox` → `cvtColor` → 归一化 → `HWC→CHW` 转置），`blob_from_image_into` 借助栈上 256 项归一化查表（LUT）在**单次缓存友好遍历**中直接完成全部预处理：

```rust
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::prelude::*;

fn preprocess_yolov8(frame: &Mat, tensor: &mut Mat) -> Result<Rect> {
    // 1. 单遍融合 Letterbox(640x640, pad=114) + BGR->RGB + /255.0 + CHW F32（稳态 0 分配）
    //    同时内置 BlobConfig::imagenet(224, 224)、BlobConfig::vla_clip(224, 224)，
    //    并支持 `.with_elem_type(ElementType::F16)` 输出 FP16 张量。
    let lb_info = blob_from_image_into(frame, tensor, &BlobConfig::yolov8(640, 640))?
        .expect("YOLOv8 preset uses Letterbox");

    // 2. 栈上零分配借用 CPU DLPack v1.0 视图（形状 [1, 3, 640, 640]）
    let dl_view = tensor.as_dlpack_view(true)?;
    let _dl_tensor = dl_view.as_dl_tensor();

    // 3. 可选零拷贝 `ndarray` 4D 视图（开启 features = ["ndarray"]），直连 `ort` / Burn / Candle
    #[cfg(feature = "ndarray")]
    let _arr4 = tensor.as_array_view4::<f32>()?;

    // 4. 将模型空间检测框精准反映射回原始摄像头坐标系
    Ok(lb_info.map_rect_to_src(Rect::new(160, 200, 320, 240)))
}
```

## 4. 受控多核并行与 SIMD 后端查询

```rust
use rustcv::prelude::*;

// 查询当前激活的指令集后端："neon"、"avx2"、"wasm-simd128" 或 "scalar"
println!("SIMD backend: {}", simd_backend());

// 限制视觉工作线程数（与 `rustcv-camera` 解码共享同一受限线程池，避免饿死机器人控制循环）
set_parallel_config(ParallelConfig::new().with_num_threads(2))?;

// 或为单条视觉管线创建独立作用域的 `ParallelPool`
let pool = ParallelPool::new(ParallelConfig::new().with_num_threads(4))?;
pool.install(|| {
    // 闭包内所有并行算子均在此 4 线程池中以稳态 0 分配运行
});
```

完整对照表请参阅仓库 [`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)，Apple M4 实测 NEON / 并行基准请参阅 [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)。
