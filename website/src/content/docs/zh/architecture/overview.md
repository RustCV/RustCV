---
title: 架构总览
description: RustCV 极简四 Crate 工作空间设计、可插拔 CameraBackend HAL、稳态零分配算子契约与跨平台演进架构。
---

RustCV 采用职责清晰的 4-crate Cargo 工作空间（MSRV `1.88`）：

```text
RustCV Workspace
├── rustcv             # OpenCV 风格门面（Mat/MatView / RustCvError / imgproc / imgcodecs / highgui / videoio）
├── rustcv-camera      # 跨平台零拷贝同步采集引擎与公开 CameraBackend HAL
├── rustcv-doctor      # 独立硬件诊断与 3 秒真实采帧压测 CLI
└── rustcv-simulation  # 实现 CameraBackend 的无硬件模拟帧源（用于 CI 与单元测试）
```

## 核心设计决策

1. **纯同步核心（去除隐藏异步运行时）**：
   操作系统摄像头驱动本身即为阻塞拉取或回调推送模型。避免内置异步运行时与跨线程 channel 后，消除了每帧 `Vec<u8>` 拷贝与后台线程调度开销。
2. **可插拔 `CameraBackend` HAL（编译期零成本单态化 + 运行时动态擦除）**：
   `rustcv-camera` 通过 `#[cfg(target_os)]` 为 `Camera<B = PlatformBackend>` 默认绑定原生平台后端（`V4l2Backend`、`AvfBackend` 或 `MsmfBackend`），无需任何手动 feature 且零虚表开销；同时为 `Box<dyn CameraBackend>` 实现透传，使 `VideoCapture::from_backend(...)` 与 `Camera::from_backend(...)` 无缝支持仿真后端与工业/具身智能传感器插件（GigE Vision、GMSL2、CSI、RGB-D）。
3. **稳态零堆分配契约（`*_into` + `ScratchBuf`）**：
   所有核心 `imgproc` 算子均成对提供易用封装与零分配复用版本（`*_into`，需要中间缓冲时借用 `&mut ScratchBuf`），并由自定义 `#[global_allocator]` 计数分配器测试（`rustcv/tests/zero_alloc.rs`）在 CI 中强制保障稳态 **0 次堆分配**。
4. **强类型错误与精细化 Feature 裁剪**：
   所有公开可失败 API 统一返回 `rustcv::Result<T>`（`#[non_exhaustive]` `RustCvError`）。默认特性（`camera`、`highgui`、`imgcodecs`）均可按需关闭——`default-features = false` 时不引入任何 `image`、`minifb`、`ab_glyph` 或 `rustcv-camera` 依赖（发布包保持 `< 200 KiB` 约 `192 KiB`，官网 `+simd128` `wasm32` 演示仅约 `45.1 KiB`）。
5. **WebAssembly 兼容**：
   在 `wasm32-unknown-unknown` 目标下，`rustcv` 可直接编译 `Mat`、`MatView`、`ScratchBuf`、`imgproc` 以及可选的 `imgcodecs` / `ttf-font`，同时自动隔离桌面专属的 `videoio` 与 `highgui`。
6. **旧异步架构归档**：
   早期 `rustcv-core` 与 `rustcv-backend-*` 已完整归档至 Git 标签 `archive/legacy-async-backends`。
