---
title: 像素格式与解码
description: 支持的像素格式、硬件 Stride 行填充处理，以及 TurboJPEG 与纯 Rust 回退策略。
---

## 支持的像素格式

`rustcv_camera::decode::decode_frame` 将硬件原始帧转换为紧密排列的 **BGR24**（OpenCV 默认通道顺序）：

| 格式 | 说明 | 支持 Stride Padding |
| :--- | :--- | :--- |
| `PixelFormat::Yuyv` | YUV 4:2:2 打包格式（BT.601 整数运算） | 是 |
| `PixelFormat::Nv12` | YUV 4:2:0 半平面格式 | 是 |
| `PixelFormat::Bgra32` | 32 位 BGRA（macOS 原生格式） | 是 |
| `PixelFormat::Rgb24` | 24 位 RGB（交换 R/B 通道） | 是 |
| `PixelFormat::Bgr24` | 24 位 BGR（按行直拷） | 是 |
| `PixelFormat::Mjpeg` | Motion JPEG 压缩流 | N/A |

## 硬件 Stride（行步长）处理

操作系统和硬件 DMA 经常按 16 / 32 / 64 字节对齐每行像素（`stride > width * bpp`）。每个 `Frame` 都会携带准确的 `frame.stride()`，所有解码器都会自动跳过行尾 padding，彻底避免画面斜切或越界。

## MJPEG 解码与 `turbojpeg`

- **开启 `features = ["turbojpeg"]`**：`Camera` 会跨帧缓存并复用单个 `turbojpeg::Decompressor`，通过 SIMD 极速解码（640×480 约 2 ms）。
- **默认未开启 `turbojpeg`**：自动使用纯 Rust 的 `jpeg-decoder` 回退解码；Linux 与 Windows 格式协商也会在此时自动优先选择无压缩的 `YUYV`/`NV12`。
