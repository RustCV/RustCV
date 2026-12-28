---
title: Web (WebAssembly)
description: 纯 Rust Mat、ScratchBuf 与零分配 imgproc 算子编译至 wasm32-unknown-unknown，实现浏览器本地实时视觉处理。
---

通过 `default-features = false`，`rustcv` 可将 `Mat`、零拷贝 `MatView` ROI、`ScratchBuf` 与全部 15+ 纯 Rust `imgproc` 算子直接编译到 `wasm32-unknown-unknown`，不引入任何桌面 GUI、硬件驱动或 C 库依赖。

## 核心亮点

- **极简产物体积**：[官网首页](/zh/) 的 7 模式浏览器实时演示（`website/wasm/src/lib.rs`，直接调用 `rustcv::imgproc::*_into` + `ScratchBuf`）配合 `-C target-feature=+simd128`、`opt-level = "z"`、Fat LTO、`panic = "abort"`、`lol_alloc` 与 `wasm-opt -Oz --enable-simd`，成品仅 **46,182 字节（约 45.1 KiB，Gzip 约 20.2 KiB）**（CI 强制 `< 60 KiB` 门禁）。
- **稳态零内存增长**：通过复用目标 `Mat` 与 `&mut ScratchBuf`，在分辨率切换及全部 7 种实时算子模式间保持线性内存稳态零增长。
- **浏览器摄像头与 Canvas 协同**：视频采集使用浏览器原生 `navigator.mediaDevices.getUserMedia()`，逐帧将 `<canvas>` RGBA 像素交给本地 RustCV WebAssembly 处理，画面 100% 留在本机浏览器中、不上传任何服务器。
- **可选 WASM 编解码与字体**：在 `wasm32-unknown-unknown` 上可按需开启 `features = ["imgcodecs"]`（内存 PNG/JPEG/BMP 编解码、EXIF 校正与防炸弹限制）或 `features = ["ttf-font"]`（`Font::from_bytes`）；桌面专属的 `videoio` 与 `highgui` 自动隔离。

## Cargo 配置

```toml
[dependencies]
# 仅核心 Mat + MatView + ScratchBuf + 18+ 纯 Rust imgproc 算子
rustcv = { version = "0.5", default-features = false }

# 可选：按需追加内存 PNG/JPEG/BMP 编解码、自定义 TrueType 字体或 ndarray 视图
# rustcv = { version = "0.5", default-features = false, features = ["imgcodecs", "ttf-font", "ndarray"] }
```

## 本地编译与验证

```bash
# 首次安装 wasm32 编译目标
rustup target add wasm32-unknown-unknown

# 验证 rustcv 在 wasm32 下的编译兼容性
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features --features imgcodecs,ttf-font

# 重新构建官网约 45.1 KiB 的 +simd128 优化版 WASM 演示模块
npm --prefix website run build:wasm
```
