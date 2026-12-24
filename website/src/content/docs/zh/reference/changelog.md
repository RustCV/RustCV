---
title: 更新日志
description: RustCV 版本演进、架构里程碑与升级迁移指南。
---

## 0.3.0 (2026-12-25)

`rustcv`（`0.3.0`）与 `rustcv-camera`（`0.3.0`）同步发布，**MSRV 提升至 `1.88`**，`rustcv` 打包体积缩减至 **约 141 KB（`< 200 KB`）**。

### 破坏性变更（Breaking Changes）
- **结构化 `rustcv::Result<T>` / `RustCvError` 替代 `anyhow::Result`**：`rustcv` 全部公开可失败 API（`Mat`、`VideoCapture`、`FrameSource`、`imgproc`、`imgcodecs`、`highgui`）均改为返回基于 `thiserror` 的 `rustcv::Result<T>`，支持调用方精确模式匹配错误类别。
- **移除 8.2 MB 内置 `font.ttf` 与 `embedded-font` 特性**：轻量 95 字符可打印 ASCII 5×7 位图 `put_text` 成为零资源体积默认实现；TrueType 渲染改为可选 `ttf-font` 特性，由用户通过 `Font::from_file` / `Font::from_bytes` 加载自有字体并调用 `put_text_with_font`。
- **精细 Cargo Feature 裁剪**：默认特性调整为 `default = ["camera", "highgui", "imgcodecs"]`，可选 `ttf-font` 与 `turbojpeg`。无头边缘端可使用 `default-features = false, features = ["camera"]`，极简 `wasm32` 构建使用 `default-features = false`（零引入 `image`/`minifb`/`rusttype`/`rustcv-camera`）。
- **`rustcv-camera` 示例更名**：`rustcv-camera` 底层硬件预览示例由 `camera_demo` 更名为 `raw_camera_demo`。

### 新增功能与加固
- **多类型 `Mat` 与零拷贝 `MatView` ROI**：支持 `ElementType::{U8, U16, F32}`、`1`/`3`/`4` 通道、`ColorSpace`（`Srgb`/`Bt601`/`Bt709`）、`ColorRange`（`Full`/`Limited`）、防溢出防 OOM 构造器（`try_new`、`try_new_with_type`、`from_raw_parts`、`ensure_size`）、复用工作区 `ScratchBuf`，以及零拷贝 `mat.roi(rect)`（`MatView`）/ `mat.roi_mut(rect)`（`MatViewMut`）。
- **15+ 纯 Rust `imgproc` 算子（全量 `*_into` 零分配契约）**：所有算子均提供便捷分配版与 `*_into` 零分配复用版，并由 CI `CountingAllocator` 测试验证稳态 0 次堆分配：
  - *色彩与正交变换*：`cvt_color`（7 种转换码：`BgrToRgb`、`RgbToBgr`、`BgrToGray`、`GrayToBgr`、`BgrToHsv`、`BgraToBgr`、`BgrToBgra`）、`flip`、`rotate`
  - *几何缩放与映射*：`resize`（`Nearest`/`Bilinear`）、`letterbox`（含 `LetterboxInfo` 逆坐标映射）、`get_rotation_matrix_2d`、`warp_affine`、`warp_perspective`、`remap`（`F32` 查找表）
  - *滤波、边缘与增强*：`gaussian_blur`（3×3 / 5×5）、`box_blur`、`sharpen`、`sobel`、`canny`、`threshold`（`Binary`/`Mean`/`Otsu`）、`clahe`、`apply_color_map`（`Jet`/`Inferno`）
  - *原地绘图*：`rectangle`、`line`、`circle`、`polylines`、`put_text`（支持填充与描边、1 通道与 3 通道）
- **加固版 `imgcodecs`（`image 0.25`）**：新增 `imdecode`/`imencode`、`imread_with_mode`/`imread_with_limits`/`imdecode_with_limits`、`ImreadMode`（`Color`/`Grayscale`/`Unchanged`）、1/3/4 通道带 stride 编码、EXIF 方向（`1..=8`）自动校正与四阶段 `ImageDecodeLimits` 解压缩炸弹防护。
- **加固版 `highgui`（`minifb 0.28`）**：新增窗口关闭检测（最后窗口关闭时 `wait_key` 返回 `KEY_ESCAPE`）、`is_window_open`、跨分辨率帧缓冲复用、单帧事件泵去重以及扩展边沿触发按键映射。
- **官网 WASM Demo 统一为真实 `rustcv::imgproc`（~45 KB）**：`website/wasm/src/lib.rs` 彻底移除手写 CV 循环，直接调用 `rustcv::imgproc::*_into` + `ScratchBuf`，成品仅 **46,438 字节（约 45 KB）**，稳态运行零内存增长。
- **示例、基准测试与供应链安全**：新增 8 个无硬件示例（`rustcv` 共 9 个示例含 `camera_demo`）、Criterion 性能基准（`rustcv/benches/imgproc.rs`）、`SECURITY.md`、`deny.toml` 供应链审计及 MSRV `1.88` CI 门禁。

### `v0.2 → v0.3` 迁移指南

1. **将 `anyhow::Result` 替换为 `rustcv::Result`**：
   ```rust
   // 升级前 (v0.2)
   use anyhow::Result;

   // 升级后 (v0.3) — 或直接通过 `rustcv::prelude::*` 引入 `Result` 与 `RustCvError`
   use rustcv::Result;
   ```
   自定义 `FrameSource` 实现（`next_frame`、`set_resolution`）需同步将返回值改为 `rustcv::Result<...>`。

2. **从 `embedded-font` 迁移至默认 5×7 位图或按需启用 `ttf-font`**：
   - 若内置 95 字符可打印 ASCII 5×7 位图已满足 HUD 需求，移除 `Cargo.toml` 中的 `embedded-font` 并继续直接调用 `imgproc::put_text(...)` 即可。
   - 若需 TrueType 抗锯齿字体，开启 `features = ["ttf-font"]`，通过 `imgproc::Font::from_file` 或 `Font::from_bytes` 加载自有字体后调用 `imgproc::put_text_with_font(...)`。

3. **按部署目标配置精细 Cargo 特性**：
   ```toml
   # 标准桌面端（camera + highgui + imgcodecs）
   rustcv = "0.3"

   # 无头边缘端 / 机器人（仅采集 + Mat + imgproc）
   rustcv = { version = "0.3", default-features = false, features = ["camera"] }

   # 极简 WebAssembly（仅 Mat + ScratchBuf + imgproc）
   rustcv = { version = "0.3", default-features = false }
   ```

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
