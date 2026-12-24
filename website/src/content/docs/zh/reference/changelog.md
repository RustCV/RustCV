---
title: 更新日志
description: RustCV 版本演进与架构里程碑记录。
---

## 0.2.1 (2026-12-24)

### 新增功能
- **跨平台 `CameraConfig::max_fps()`**：新增显式最高硬件帧率模式，覆盖 Linux V4L2（`VIDIOC_ENUM_FRAMEINTERVALS`）、macOS AVFoundation 与 Windows MSMF，同时 `Camera::open(0)` 保持稳健的 `640x480 @ 30fps` 默认档。
- **演进路线图与 38 项产品级标准**：新增 `docs/ROADMAP.md`、`docs/PRODUCTION_STANDARDS.md` 与 `docs/IMPLEMENTATION_PLAN.md`，明确 `v0.3.0` → `v1.0.0` LTS 演进蓝图。

### 问题修复
- **macOS AVFoundation 原生 `activeFormat` 与 UVC 离散帧率修复**：修复对 UVC 离散帧率档位（如 `30.000030` / `60.000240`）浮点精确匹配失败的问题，解决 Orbbec Gemini 335 等 60fps 摄像头被锁在 15fps 的问题，并在原生分辨率命中时消除多余 `vImage` 缩放。
- **消除 Linux / Windows `cc` 未使用构建依赖警告**：将 `cc = "1"` 限定至 `target_os = "macos"`。
- **示例更新**：全部硬件摄像头示例切换至 `.max_fps()` 并关闭 `minifb` 渲染节流（`set_target_fps(0)`）。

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
