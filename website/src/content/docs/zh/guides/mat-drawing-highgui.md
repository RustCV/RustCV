---
title: Mat、绘图与 HighGUI
description: Mat 内存布局、imgproc 原地绘图、图像编解码与 minifb 跨平台窗口。
---

## `Mat`

`rustcv::Mat` 是拥有自身内存并支持 `step`（行步长）的图像矩阵（默认 3 通道 BGR24）：

```rust
use rustcv::Mat;

let mat = Mat::new(480, 640, 3);
assert!(!mat.is_empty());
let first_row: &[u8] = mat.row_bytes(0);
```

## 原地绘图（`imgproc`）

所有绘图函数均**原地修改 `Mat`**，无额外帧拷贝：

```rust
use rustcv::imgproc::{self, Point, Rect, Scalar};

imgproc::rectangle(&mut mat, Rect::new(50, 50, 200, 120), Scalar::new(0, 255, 0), 2);
imgproc::put_text(&mut mat, "RustCV", Point::new(50, 40), 1.0, Scalar::new(0, 0, 255));
```

- 默认开启 `embedded-font` 特性时，`put_text` 使用 `rusttype` 进行抗锯齿渲染；
- 关闭默认特性（如 `wasm32` 场景）时，自动切换为内置 5×7 位图渲染器，无需打包大体积 TTF 字体。

## 图像读写（`imgcodecs`）

```rust
use rustcv::imgcodecs;

let img = imgcodecs::imread("input.png")?;
imgcodecs::imwrite("output.jpg", &img)?;
```

## 窗口显示（`highgui`，仅桌面端）

基于 `minifb`，完整支持带 padding 的 `mat.step` 打包渲染：

```rust
use rustcv::highgui;

highgui::imshow("Preview", &mat)?;
let key = highgui::wait_key(1)?; // 27 = ESC, 32 = Space, 13 = Enter, 113 = 'q'
highgui::destroy_all_windows()?;
```
