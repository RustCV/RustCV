---
title: macOS (AVFoundation)
description: 基于薄 Objective-C 桥接、32BGRA 输出与 Accelerate vImage 硬件缩放的 macOS 后端。
---

macOS 后端在 `rustcv-camera/build.rs` 中通过 `cc` 编译薄 Objective-C ARC 桥接层（`bridge.m`），自动链接系统 `AVFoundation`、`CoreMedia`、`CoreVideo`、`Foundation` 与 `Accelerate` 框架。

## 核心亮点

- **原生 `activeFormat` 与 UVC 离散帧率协商**：直接遍历 `device.formats` 精选匹配分辨率与低带宽 `420v`（NV12）的原生格式，并按驱动声明的 `minFrameDuration` 精确匹配 UVC 离散帧率档位（如 `30.000030` / `60.000240`），同时支持固定 `.fps(n)` 与 `.max_fps()`，持锁跨过 `startRunning` 防止系统重置。
- **零多余缩放的 BGRA32 输出**：请求 `kCVPixelFormatType_32BGRA`，原生分辨率命中时直接高速拷贝，仅在尺寸不一致时回退至 Accelerate `vImageScale_ARGB8888` 硬件 SIMD 缩放。
- **Stride 安全拷贝与溢出防护**：兼容 `CVPixelBufferGetBytesPerRow` 行对齐填充，内置缓冲区尺寸溢出与空指针检查。
- **相机权限**：首次打开自动同步请求系统相机授权；请确保终端或应用已在 **系统设置 → 隐私与安全性 → 摄像头** 中开启权限。
