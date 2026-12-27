---
title: Mat、Imgproc、编解码与 HighGUI
description: 多类型 Mat、零拷贝 MatView ROI、18+ 零分配 imgproc 算子、加固版 imgcodecs 与 minifb HighGUI 窗口。
---

## 多类型 `Mat`、零拷贝 ROI 与 `ScratchBuf`

`rustcv::Mat` 是拥有自身内存并支持行步长（`step`）的图像与张量矩阵，原生支持 `1` / `3` / `4` 通道及 `ElementType::{U8, U16, I16, F16, F32}`、显式 `TensorLayout::{Hwc, Chw}` 布局、64 字节 SIMD 对齐（`AlignedBuf`、`Mat::try_new_aligned`）、最优适配帧缓冲池（`MatPool`），并携带 `ColorSpace`（`Srgb`、`Bt601`、`Bt709`、`Bt2020`）与 `ColorRange`（`Full`、`Limited`）色彩元数据。

所有可失败构造器（`try_new`、`try_new_with_type`、`from_raw_parts`、`ensure_size`）均采用防溢出算术、显式校验 `isize::MAX` 上界并通过 `try_reserve_exact` 分配内存，面对非法或恶意尺寸时返回结构化 `RustCvError` 而绝不 panic 或 OOM 中止。

```rust
use rustcv::core::mat::{ColorRange, ColorSpace, ElementType, Mat, ScratchBuf};
use rustcv::{Rect, Result};

fn inspect_mat() -> Result<()> {
    // 防溢出与防 OOM 构造器：支持 U8、U16（如 Z16 深度图）与 F32 张量
    let mut bgr = Mat::try_new(480, 640, 3)?;
    let _depth = Mat::try_new_with_type(480, 640, 1, ElementType::U16)?;
    let _tensor = Mat::try_new_with_type(480, 640, 3, ElementType::F32)?;

    bgr.color_space = ColorSpace::Bt709;
    bgr.color_range = ColorRange::Full;

    // 零拷贝、带边界校验的 ROI 视图（直接继承父矩阵行步长 step）
    let view = bgr.roi(Rect::new(100, 80, 200, 150))?;
    assert_eq!((view.cols(), view.rows(), view.step()), (200, 150, bgr.step));

    let mut roi_mut = bgr.roi_mut(Rect::new(100, 80, 200, 150))?;
    roi_mut.row_bytes_mut(0).fill(255);

    // 稳态缓冲区复用（容量足够时零堆分配）
    let mut dst = Mat::empty();
    dst.ensure_size(480, 640, 1, ElementType::U8)?;
    let _scratch = ScratchBuf::new();
    Ok(())
}
```

## 纯 Rust `imgproc` 算子套件（`*_into` 零分配契约）

`rustcv::imgproc` 内置 15+ 纯 Rust、全面感知行步长的核心视觉算子。每个算子均同时提供便捷返回版本与零分配 `*_into` 版本（需要中间平面时借用 `&mut ScratchBuf`），并由 CI 中的 `CountingAllocator` 测试严格验证**稳态 0 次堆分配**：

| 分类 | 算子（均含 `*_into` 零分配变体） | 核心特性 |
| :--- | :--- | :--- |
| **色彩与正交变换** | `cvt_color`、`flip`、`rotate` | 7 种 `ColorConversionCode`（`BgrToRgb`、`RgbToBgr`、`BgrToGray`、`GrayToBgr`、`BgrToHsv`、`BgraToBgr`、`BgrToBgra`）；`flip`/`rotate` 类型无关（支持 `U8`/`U16`/`F32`） |
| **几何缩放与映射** | `resize`、`letterbox`、`get_rotation_matrix_2d`、`warp_affine`、`warp_perspective`、`remap` | `Interpolation::{Nearest, Bilinear}`、`LetterboxInfo`（`map_point_to_src` / `map_rect_to_src` 逆坐标映射）、`BorderMode::{Constant, Replicate}`、`F32` 查找表 `remap` |
| **滤波、边缘与增强** | `gaussian_blur`、`box_blur`、`sharpen`、`sobel`、`canny`、`threshold`、`clahe`、`apply_color_map` | `BlurKernel::{Size3, Size5}`、`ThresholdType::{Binary, Mean, Otsu}`、`ColorMap::{Jet, Inferno}`、分块 CLAHE 局部直方图均衡 |
| **原地 2D 绘图** | `rectangle`、`line`、`circle`、`polylines`、`put_text`（及可选 `put_text_with_font`） | 同步支持 1 通道灰度与 3 通道 BGR `U8` 图像的填充（`thickness < 0`）与描边（`thickness > 0`） |

### 零分配管线示例

```rust
use rustcv::core::mat::{Mat, ScratchBuf};
use rustcv::imgproc::{
    self, BlurKernel, ColorConversionCode, Interpolation, Rect, Scalar,
};
use rustcv::Result;

fn run_pipeline(frame: &Mat) -> Result<()> {
    let mut gray = Mat::empty();
    let mut edges = Mat::empty();
    let mut blurred = Mat::empty();
    let mut letterboxed = Mat::empty();
    let mut scratch = ScratchBuf::new();

    // 稳态循环复用 Mat 与 ScratchBuf，全程 0 次堆分配
    imgproc::cvt_color_into(frame, &mut gray, ColorConversionCode::BgrToGray)?;
    imgproc::gaussian_blur_into(frame, &mut blurred, BlurKernel::Size5, &mut scratch)?;
    imgproc::canny_into(&gray, &mut edges, 50, 150, &mut scratch)?;

    // 等比 Letterbox 预处理（YOLO / VLA）与检测框逆投影回原图坐标
    let info = imgproc::letterbox_into(
        frame,
        &mut letterboxed,
        640,
        640,
        Scalar::all(114),
        Interpolation::Bilinear,
    )?;
    let _src_box = info.map_rect_to_src(Rect::new(120, 100, 160, 160));
    Ok(())
}
```

### 原地绘图与文字渲染（默认 5×7 位图 vs 可选 `ttf-font`）

所有绘图函数均**原地修改 `Mat`**，无额外帧拷贝：

```rust
use rustcv::imgproc::{self, Point, Rect, Scalar};

imgproc::rectangle(&mut mat, Rect::new(50, 50, 200, 120), Scalar::new(0, 255, 0), 2);
imgproc::circle(&mut mat, Point::new(150, 110), 32, Scalar::new(22, 115, 249), -1);
imgproc::line(&mut mat, Point::new(10, 10), Point::new(200, 10), Scalar::new(255, 255, 0), 2);
imgproc::polylines(
    &mut mat,
    &[Point::new(20, 200), Point::new(80, 160), Point::new(140, 200)],
    true,
    Scalar::new(0, 200, 255),
    2,
);
imgproc::put_text(&mut mat, "RustCV 0.4", Point::new(50, 40), 1.0, Scalar::new(0, 0, 255));
```

- **默认 `put_text`**：使用内置 95 字符可打印 ASCII 5×7 位图渲染器，**零内置字体体积**（使 `rustcv` 打包体积保持在 `< 200 KiB`，`+simd128` WASM 仅 `~45.1 KiB`）。
- **可选 TrueType（`features = ["ttf-font"]`）**：通过 `imgproc::Font::from_file` 或 `imgproc::Font::from_bytes` 加载自有 `.ttf`/`.otf` 字体，并使用 `imgproc::put_text_with_font` 进行抗锯齿渲染：

```rust
#[cfg(feature = "ttf-font")]
{
    let font = imgproc::Font::from_file("path/to/font.ttf")?;
    imgproc::put_text_with_font(
        &mut mat,
        "Anti-aliased RustCV",
        Point::new(20, 40),
        1.2,
        Scalar::new(255, 255, 255),
        &font,
    );
}
```

## 加固版图像编解码（`imgcodecs`）

基于纯 Rust `image` `0.25`（PNG / JPEG / BMP），内置四阶段解压缩炸弹防御（`ImageDecodeLimits`）、EXIF 方向（`1..=8`）自动校正以及支持 1/3/4 通道带 padding 步长的编码能力：

```rust
use rustcv::imgcodecs::{self, ImageDecodeLimits, ImageFormat, ImreadMode};
use rustcv::Result;

fn codec_roundtrip() -> Result<()> {
    // 默认上限：16,384 x 16,384 像素、512 MiB 缓冲区
    let limits = ImageDecodeLimits::default()
        .with_max_dimensions(4096, 4096)
        .with_max_alloc_bytes(64 * 1024 * 1024);

    // 基于魔数自动识别格式并自动应用 EXIF Orientation (1..=8)
    let img = imgcodecs::imread_with_limits("photo.jpg", ImreadMode::Color, &limits)?;

    // 内存编解码（完整支持 1ch 灰度、3ch BGR、4ch BGRA 及带行尾 padding 的 Mat）
    let png_bytes = imgcodecs::imencode(ImageFormat::Png, &img)?;
    let gray = imgcodecs::imdecode(&png_bytes, ImreadMode::Grayscale)?;
    imgcodecs::imwrite("output.png", &gray)?;
    Ok(())
}
```

## 加固版窗口显示（`highgui`，仅桌面端）

基于 `minifb` `0.28`，支持 1/3/4 通道带 padding 步长渲染、跨帧与跨分辨率复用 `u32` 帧缓冲、关闭软件 60Hz 节流（`set_target_fps(0)`）、兼容 OpenCV 的阻塞式 `wait_key(0)`（实时轮询循环请使用 `wait_key(1)`）以及边沿触发按键检测：

```rust
use rustcv::highgui::{self, KEY_ESCAPE, KEY_SPACE};
use rustcv::Result;

fn show_preview(mat: &rustcv::Mat) -> Result<()> {
    highgui::imshow("Preview", mat)?;

    if highgui::is_window_open("Preview")? {
        let key = highgui::wait_key(1)?;
        // 用户关闭最后一个窗口时 wait_key 也会返回 KEY_ESCAPE (27)，便于标准循环优雅退出。
        // 已映射按键：KEY_ESCAPE (27)、KEY_SPACE (32)、KEY_ENTER (13)、KEY_TAB (9)、
        // KEY_BACKSPACE (8)、方向键 KEY_LEFT/UP/RIGHT/DOWN (81..=84)、'0'..'9'、'a'..'z'、'+'/'-'。
        if key == KEY_ESCAPE || key == i32::from(b'q') {
            highgui::destroy_all_windows()?;
        } else if key == KEY_SPACE {
            // 边沿触发空格键处理
        }
    }
    Ok(())
}
```

> **主线程安全约定**：所有 `highgui` 函数（`imshow`、`wait_key`、`is_window_open`、`destroy_window`、`destroy_all_windows`）均必须在进程主线程调用（macOS AppKit / Cocoa 强制要求）。
