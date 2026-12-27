---
title: 快速开始
description: 5 分钟跑通摄像头采集、实时绘图、动态分辨率热重载，以及 12+ 免硬件视觉与 HAL 示例。
---

以下完整示例演示了以 `640x480` 最高硬件帧率（`max_fps()`）打开默认摄像头（索引 `0`）、绘制绿色追踪框与实时 FPS HUD，以及按 **空格键** 在 `640x480` 与 `1280x720` 之间动态热重载分辨率：

```rust
use rustcv::Result;
use rustcv::{highgui, imgproc, prelude::*, CameraConfig};
use std::time::Instant;

fn main() -> Result<()> {
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    let mut frame = Mat::empty();
    let mut high_res = false;
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        imgproc::rectangle(
            &mut frame,
            imgproc::Rect::new(200, 150, 240, 240),
            imgproc::Scalar::new(0, 255, 0),
            2,
        );

        frame_count += 1;
        if frame_count % 10 == 0 {
            fps = 10.0 / last_time.elapsed().as_secs_f64();
            last_time = Instant::now();
            frame_count = 0;
        }

        let hud = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &hud,
            imgproc::Point::new(10, 30),
            1.0,
            imgproc::Scalar::new(0, 0, 255),
        );

        highgui::imshow("RustCV Camera", &frame)?;

        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            break; // ESC、'q' 或关闭窗口时退出
        }
        if key == 32 {
            high_res = !high_res;
            let (w, h) = if high_res { (1280, 720) } else { (640, 480) };
            cap.set_resolution(w, h)?;
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
```

在仓库根目录直接运行桌面摄像头示例：

```bash
cargo run --release --example camera_demo -p rustcv
```

## 无硬件示例集（12+ 开箱运行）

无需连接物理摄像头，即可在任意终端或无头 CI 环境中直接体验 `rustcv` 的多类型 `Mat`、加固版 `imgcodecs`、15+ 零分配 `imgproc` 算子与仿真管线：

| 示例 | 运行命令 | 核心内容 |
| :--- | :--- | :--- |
| `mat_roi_demo` | `cargo run --example mat_roi_demo -p rustcv --no-default-features` | 多类型 `Mat`（`U8`/`U16`/`F32`）、零拷贝 `MatView`/`MatViewMut` ROI、带 padding 步长与溢出防护 |
| `imgcodecs_demo` | `cargo run --example imgcodecs_demo -p rustcv` | `imencode`/`imdecode`/`imwrite`/`imread`、`ImreadMode`、EXIF 方向校正与 `ImageDecodeLimits` 防护 |
| `color_transform_demo` | `cargo run --example color_transform_demo -p rustcv` | 全部 7 种 `ColorConversionCode`、`flip_into`、`rotate_into` 与缓冲区零分配复用 |
| `drawing_demo` | `cargo run --example drawing_demo -p rustcv` | 单通道与三通道图像的填充/描边 `rectangle`、`line`、`circle`、`polylines` 及 5×7 `put_text` |
| `resize_letterbox_demo` | `cargo run --example resize_letterbox_demo -p rustcv` | `resize_into`（`Nearest`/`Bilinear`）、`letterbox_into` 与 `LetterboxInfo` 逆坐标映射 |
| `warp_remap_demo` | `cargo run --example warp_remap_demo -p rustcv` | `get_rotation_matrix_2d`、`warp_affine_into`、`warp_perspective_into` 与 `F32` 查找表 `remap_into` |
| `filter_edges_demo` | `cargo run --example filter_edges_demo -p rustcv` | `gaussian_blur_into`、`box_blur_into`、`sharpen_into`、`sobel_into`、`canny_into`、`threshold_into`（`Binary`/`Mean`/`Otsu`）、`clahe_into`、`apply_color_map_into`（`Jet`/`Inferno`） |
| `simulation_demo` | `cargo run --example simulation_demo -p rustcv` | `rustcv-simulation` 带 padding YUYV 仿真采集、热重载、原地绘图与 PNG 端到端校验 |

> **底层 `rustcv-camera` 预览示例**：独立 `rustcv-camera` crate 的硬件预览示例已更名为 `raw_camera_demo`（`cargo run --release --example raw_camera_demo -p rustcv-camera`）。
