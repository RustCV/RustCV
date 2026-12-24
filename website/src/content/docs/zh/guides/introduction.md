---
title: 项目简介
description: RustCV 的定位、设计理念以及与 OpenCV C++ 绑定的核心差异。
---

**RustCV** 是用现代 Rust 从零构建的计算机视觉框架，旨在为 Rust 生态带来 OpenCV 般直观的开发体验——同时彻底告别 C++ 动态库依赖地狱、复杂的 CMake 配置以及隐藏异步运行时开销。

## 设计理念

- **OpenCV 风格门面（`rustcv`）**：提供熟悉的 `VideoCapture`、`Mat`、`imgproc::rectangle`、`imgproc::put_text`、`imgcodecs::imread`/`imwrite` 与 `highgui::imshow`。
- **零拷贝同步采集引擎（`rustcv-camera`）**：纯同步操作系统原生采集，利用 Rust 借用检查器提供编译期零拷贝安全（`Frame<'a>`），首帧之后零堆分配，解码器全面感知 `stride`。
- **零配置跨平台**：编译期按 `target_os` 自动构建对应原生后端（Linux V4L2 / macOS AVFoundation / Windows MSMF），且核心 `Mat` 与 `imgproc` 原生支持 `wasm32`。
- **无硬件仿真测试（`rustcv-simulation`）**：内置程序化模拟帧源，让完整视觉管线可在无摄像头 CI 环境中可靠验证。

## 与 `opencv-rust` 的差异

| 维度 | `opencv-rust`（C++ FFI 绑定） | **RustCV** |
| :--- | :--- | :--- |
| 系统安装 OpenCV / C++ | 必须（版本敏感） | **无需安装**（纯 Rust + 原生系统 API） |
| 构建复杂度 | Clang + LLVM + OpenCV 头文件 | 标准 `cargo build` |
| 零拷贝帧安全 | 运行时引用计数 | **编译期借用检查器（`Frame<'a>`）** |
| WebAssembly（`wasm32`） | 不支持 | **已支持**（`Mat` / `imgproc` / `imgcodecs`） |
