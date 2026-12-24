---
title: macOS (AVFoundation)
description: 基于薄 Objective-C 桥接、32BGRA 输出与 Accelerate vImage 硬件缩放的 macOS 后端。
---

macOS 后端在 `rustcv-camera/build.rs` 中通过 `cc` 编译薄 Objective-C ARC 桥接层（`bridge.m`），自动链接系统 `AVFoundation`、`CoreMedia`、`CoreVideo`、`Foundation` 与 `Accelerate` 框架。

## 核心亮点

- **BGRA32 原生输出**：直接请求 `kCVPixelFormatType_32BGRA`，转 BGR24 只需丢弃 Alpha 字节。
- **Accelerate `vImage` 硬件缩放**：当摄像头原生输出分辨率与请求不一致（如新款 MacBook 默认最低 1280×720）时，使用 `vImageScale_ARGB8888` 进行 SIMD 加速缩放，保证交付精确分辨率。
- **Stride 安全拷贝**：当 `CVPixelBufferGetBytesPerRow` 存在行对齐填充（`row_bytes > width * 4`）时，自动逐行拷贝，防止堆缓冲溢出。
- **相机权限**：首次打开自动同步请求系统相机授权；请确保终端或应用已在 **系统设置 → 隐私与安全性 → 摄像头** 中开启权限。
