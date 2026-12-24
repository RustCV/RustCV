---
title: 更新日志
description: RustCV 版本演进与架构里程碑记录。
---

## 0.2.0 (2026-12-24)

### 架构收敛与破坏性变更
- **底层引擎统一（`rustcv` → `rustcv-camera`）**：移除原 Tokio 异步管线，切换至纯同步零拷贝引擎 `rustcv-camera`（#8）。
- **清理旧异步后端**：将 `rustcv-core`、`rustcv-backend-v4l2`、`rustcv-backend-avf`、`rustcv-backend-msmf` 归档至标签 `archive/legacy-async-backends` 并从工作空间移除（#9）。
- **新增 WebAssembly（`wasm32`）支持**：`rustcv`（`Mat` / `imgproc` / `imgcodecs`）现已支持 `wasm32-unknown-unknown` 编译，并新增 `embedded-font` 默认特性与轻量 5×7 位图字体回退（WASM 体积仅 ~45 KB）。

### 新增功能
- **`rustcv-camera` Windows Media Foundation 后端**：纯同步实现，支持 2D Stride 拷贝（#8）。
- **动态分辨率热重载**：新增 `Camera::set_resolution` 与 `VideoCapture::set_resolution`（#8）。
- **纯 Rust MJPEG 回退**：未开启 `turbojpeg` 时使用 `jpeg-decoder` 解码，格式协商自动优先无压缩格式（#8）。
- **`rustcv-simulation` 模拟帧源**：打通无硬件端到端 CI 测试（#8）。

### 问题修复
- 修复 macOS `bridge.m` 在行对齐 padding 下的堆缓冲溢出问题（#8）。
- 全链路补齐 `stride` 传递与 `highgui::mat_to_u32_buffer` 步长处理（#8）。
- 跨帧复用 `turbojpeg::Decompressor`，消除每帧重建开销（#8）。
- `rustcv::VideoCapture::read` 实现 `Mat` 内存零拷贝复用（#8）。
