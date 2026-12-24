---
title: 安装指南
description: 在 Cargo 项目中引入 rustcv 或 rustcv-camera，以及可选特性与平台要求。
---

## 引入 `rustcv`

在 `Cargo.toml` 中添加依赖：

```toml
[dependencies]
rustcv = "0.2"
```

如需启用 SIMD 加速的 TurboJPEG 解码：

```toml
[dependencies]
rustcv = { version = "0.2", features = ["turbojpeg"] }
```

## 单独使用 `rustcv-camera`

如果只需要底层零拷贝摄像头采集（无需窗口显示或图像编解码）：

```toml
[dependencies]
rustcv-camera = "0.2"
```

## 平台环境说明

- **Linux**：默认零 C 库依赖（`rustcv-camera` 通过 `v4l2-sys-mit` 直接调用内核 V4L2 `ioctl`，无需 `libv4l-dev`）。
- **macOS**：安装 Xcode Command Line Tools 即可自动编译薄 Objective-C 桥接层并链接系统 `AVFoundation` / `CoreMedia` / `CoreVideo` / `Accelerate` 框架。
- **Windows**：标准 MSVC 工具链即可，开箱支持 Media Foundation。
- **WebAssembly（`wasm32-unknown-unknown`）**：建议关闭默认的 `embedded-font` 特性以获得极小体积（~45 KB）：

```toml
[dependencies]
rustcv = { version = "0.2", default-features = false }
```
