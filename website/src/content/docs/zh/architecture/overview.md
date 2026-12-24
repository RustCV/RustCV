---
title: 架构总览
description: RustCV 极简三 Crate 工作空间设计与零拷贝跨平台演进架构。
---

RustCV 采用职责清晰的 3-crate Cargo 工作空间：

```text
RustCV Workspace
├── rustcv             # OpenCV 风格门面（VideoCapture / Mat / imgproc / imgcodecs / highgui）
├── rustcv-camera      # 跨平台零拷贝同步采集引擎
└── rustcv-simulation  # 无硬件模拟帧源（用于 CI 与单元测试）
```

## 核心设计决策

1. **纯同步核心（去除隐藏异步运行时）**：
   操作系统摄像头驱动本身即为阻塞拉取或回调推送模型。去掉内置 Tokio 运行时与跨线程 channel 后，彻底消除了每帧 `Vec<u8>` 拷贝与 worker 线程饿死风险。
2. **编译期自动选后端**：
   `rustcv-camera` 通过 `#[cfg(target_os)]` 在编译期自动选择 `V4l2Backend`、`AvfBackend` 或 `MsmfBackend`，无需任何手动 feature 开关。
3. **WebAssembly 兼容**：
   在 `wasm32-unknown-unknown` 目标下，`rustcv` 可直接编译 `Mat`、`imgproc`、`imgcodecs`，同时自动隔离桌面专属的 `videoio` 与 `highgui`。
4. **旧异步架构归档**：
   早期 `rustcv-core` 与 `rustcv-backend-*` 已完整归档至 Git 标签 `archive/legacy-async-backends`。
