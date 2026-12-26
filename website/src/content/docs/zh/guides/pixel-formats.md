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

## 自动格式协商策略

在 Linux（V4L2）、Windows（MSMF）与 macOS（AVFoundation）三端，自动格式协商遵循统一的**严格字典序优先级**：

1. **显式指定 `pixel_format`**：严格尊重用户指定的格式（设备不支持则返回 `FormatNotSupported`；macOS AVFoundation 固定交付 `Bgra32`）。
2. **最接近目标分辨率**：分辨率匹配始终优先于帧率与格式偏好。
3. **最接近目标帧率**（或在 `max_fps()` 下取最高可达帧率）：能达到目标帧率的格式（如 USB 2.0 在 720p/1080p 下的 `MJPEG @ 30fps`）始终优先于受带宽限制降帧的未压缩格式（如 `YUYV @ 10fps`）。
4. **格式偏好（仅在同分辨率且同帧率打平时决胜）**：绝不覆盖分辨率或帧率需求。

## MJPEG 解码与 `turbojpeg`

- **开启 `features = ["turbojpeg"]`**：`Camera` 会跨帧缓存并复用单个 `turbojpeg::Decompressor`，通过 SIMD 极速解码（640×480 约 2 ms）。在同分辨率同帧率打平时，`< 60fps` 优先 `MJPEG` 以节省 USB 带宽，`>= 60fps` 优先未压缩 `YUYV`/`NV12`。
- **默认未开启 `turbojpeg`**：自动使用纯 Rust 的 `jpeg-decoder` 回退解码。在未压缩与 `MJPEG` 同等达标时（如 `640×480 @ 30fps`）优先选择无压缩的 `YUYV`/`NV12`；而当只有 `MJPEG` 能达到请求帧率时（如 USB 2.0 下 `1280×720 @ 30fps`），会自动选用 `MJPEG`。
