---
title: 安装指南
description: 在 Cargo 项目中引入 rustcv 或 rustcv-camera，配置精细 Feature 裁剪与各平台编译环境。
---

**最低支持 Rust 版本（MSRV）：** Rust **1.88**（由 CI 门禁持续验证）。  
`rustcv` 发布包由 CI 强制保障**零内置二进制字体或资源文件**（纯 Rust 源码打包）。

## 引入 `rustcv`

在 `Cargo.toml` 中添加 `rustcv` `0.5`（默认开启 `camera`、`highgui`、`imgcodecs`）：

```toml
[dependencies]
rustcv = "0.5"
```

### Cargo 特性开关（Feature Flags）

| 特性 | 默认开启 | 说明 |
| :--- | :---: | :--- |
| `camera` | 是 | 跨平台同步零拷贝硬件采集（`videoio`，重导出 `rustcv-camera`）。 |
| `highgui` | 是 | 基于 `minifb` `0.28` 的跨平台桌面预览窗口。 |
| `imgcodecs` | 是 | 基于 `image` `0.25` 的加固版图像编解码（`imread`、`imwrite`、`imdecode`、`imencode`），含 EXIF 自动校正与解压缩炸弹限制。 |
| `ttf-font` | 否 | 可选 TrueType/OpenType 字体渲染（通过 `ab_glyph` 提供 `Font::from_file` / `Font::from_bytes` + `put_text_with_font`）。默认 `put_text` 使用零资源体积的 5×7 可打印 ASCII 位图字体。 |
| `parallel` | 否 | 可选受控多核 Rayon 并行（`ParallelConfig` / `ParallelPool`），`imgproc` 与 `rustcv-camera` 解码共享受限线程池。 |
| `ndarray` | 否 | 可选零拷贝 `ndarray` 3D/4D 视图（`as_array_view3`、`as_array_view4`、可变及 ROI 视图），完整感知 `step` 与 `TensorLayout`。 |
| `turbojpeg` | 否 | 可选 `libjpeg-turbo` SIMD 加速 MJPEG 解码（自动启用 `camera`）。 |
| `tracing` | 否 | 可选结构化 `tracing` 诊断日志转发至 `rustcv-camera`（自动启用 `camera`）。 |

### 常见裁剪配置

**桌面端开启多核并行、`ndarray` 互通与 SIMD TurboJPEG 解码：**

```toml
[dependencies]
rustcv = { version = "0.5", features = ["parallel", "ndarray", "turbojpeg"] }
```

**桌面端开启自定义 TrueType 字体渲染（`put_text_with_font`）：**

```toml
[dependencies]
rustcv = { version = "0.5", features = ["ttf-font"] }
```

**无头边缘设备 / 机器人部署（仅采集 + `Mat` + `imgproc`，不引入 GUI 与图像编解码）：**

```toml
[dependencies]
rustcv = { version = "0.5", default-features = false, features = ["camera"] }
```

**极简 WebAssembly（`wasm32-unknown-unknown`）（仅 `core` + `imgproc`）：**

零引入 `image`、`minifb`、`ab_glyph`、`rustcv-camera`（官网 7 模式实测 `+simd128` WASM 体积仅 **46,182 字节，约 45.1 KiB，Gzip 约 20.2 KiB**）：

```toml
[dependencies]
rustcv = { version = "0.5", default-features = false }
```

## 单独使用 `rustcv-camera`、`rustcv-simulation` 与 `rustcv-doctor` 诊断工具

如果只需要底层零拷贝摄像头采集与可插拔 `CameraBackend` HAL（无需 `Mat`、`imgproc`、窗口显示或图像编解码）：

```toml
[dependencies]
rustcv-camera = "0.5"
# 可选：rustcv-camera = { version = "0.5", features = ["parallel", "turbojpeg", "tracing"] }

[dev-dependencies]
# 无物理摄像头环境下用于单元测试与无头 CI 的确定性虚拟相机后端
rustcv-simulation = "0.5"
```

## 官方 Python 绑定（`rustcv-python`）

如需在 Python 中使用 RustCV（提供零拷贝 PEP 3118 NumPy 与 CPU DLPack v1.0 互通，以及一行替换 `import rustcv.cv2 as cv2` 的 OpenCV 兼容迁移层），详见 [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)：

```bash
pip install rustcv
```

运行一键硬件体检工具（查看权限、USB 拓扑、原生支持模式并进行 3 秒实采抖动与丢帧检测）：

```bash
cargo install rustcv-doctor && rustcv-doctor
# 或在本地仓库中直接运行：
cargo run -p rustcv-doctor --release
```

## 平台环境说明

- **Linux（`x86_64`、`aarch64`、`riscv64gc`）**：默认零 C 库依赖（`rustcv-camera` 通过 `v4l2-sys-mit` 直接调用内核 V4L2 `ioctl`，无需 `libv4l-dev`），CI 持续验证 ARM64 与 RISC-V 64 交叉编译及 QEMU 运行时测试。
- **macOS**：安装 Xcode Command Line Tools 即可自动编译薄 Objective-C 桥接层并链接系统 `AVFoundation` / `CoreMedia` / `CoreVideo` / `Accelerate` 框架。
- **Windows**：标准 MSVC 工具链即可，开箱支持 Media Foundation。
- **WebAssembly（`wasm32-unknown-unknown`）**：通过 `rustup target add wasm32-unknown-unknown` 安装目标平台；`Mat`、`ScratchBuf`、`imgproc` 以及可选的 `imgcodecs` / `ttf-font` 均原生支持 WASM 编译。
