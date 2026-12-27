---
title: 项目简介
description: RustCV 的定位、设计理念以及与 OpenCV C++ 绑定的核心差异。
---

**RustCV** 是用现代 Rust 从零构建的计算机视觉框架，旨在为 Rust 生态带来 OpenCV 般直观的开发体验——同时彻底告别 C++ 动态库依赖地狱、复杂的 CMake 配置以及隐藏异步运行时开销。

## 设计理念

- **OpenCV 风格门面（`rustcv`）**：提供熟悉的 `VideoCapture`、多类型 `Mat` 与零拷贝 `MatView` ROI、15+ 零分配 `imgproc::*_into` 算子、加固版 `imgcodecs`（`imread`/`imwrite`/`imdecode`/`imencode`，含 EXIF 与炸弹防护）、`highgui::imshow` 及结构化 `RustCvError`。
- **零拷贝同步采集引擎（`rustcv-camera`）**：纯同步操作系统原生采集，利用 Rust 借用检查器提供编译期零拷贝安全（`Frame<'a>`），首帧之后零堆分配，解码器全面感知 `stride`。
- **零配置跨平台与精细 Feature 裁剪**：编译期按 `target_os` 自动构建对应原生后端（Linux V4L2 覆盖 `x86_64`/`aarch64`/`riscv64gc`、macOS AVFoundation、Windows MSMF），`rustcv` 打包保持 `< 200 KiB`（约 192 KiB）；关闭默认特性后可将 `Mat` + `ScratchBuf` + `imgproc` 编译为约 45.1 KiB 的 `+simd128` `wasm32` 模块。
- **无硬件仿真测试（`rustcv-simulation`）**：内置程序化模拟帧源、12+ 无硬件示例与 `CountingAllocator` 零分配门禁测试，在无摄像头 CI 环境中可靠验证完整视觉管线。

## 与 `opencv-rust` 的差异

| 维度 | `opencv-rust`（C++ FFI 绑定） | **RustCV** |
| :--- | :--- | :--- |
| 系统安装 OpenCV / C++ | 必须（版本敏感） | **无需安装**（纯 Rust + 原生系统 API） |
| 构建复杂度 | Clang + LLVM + OpenCV 头文件 | 标准 `cargo build` |
| 零拷贝帧安全 | 运行时引用计数 | **编译期借用检查器（`Frame<'a>`）** |
| WebAssembly（`wasm32`） | 不支持 | **已支持**（`Mat` / `ScratchBuf` / `imgproc` / 可选 `imgcodecs`/`ndarray`，官网 `+simd128` 实测 ~45.1 KiB） |
