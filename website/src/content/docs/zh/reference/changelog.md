---
title: 更新日志
description: RustCV 版本演进、架构里程碑与升级迁移指南。
---

## 0.6.0 (2027-01-02)

`rustcv`（`0.6.0`）、`rustcv-camera`（`0.6.0`）、`rustcv-doctor`（`0.6.0`）与 `rustcv-simulation`（`0.6.0`）同步发布，带来纯 Rust 跨平台 `InlineWorkPool` 多核并行、核心 `imgproc` 扩展、纯 Rust `video-io` 视频容器、用户态 UVC / Android / `libcamera` 后端，以及 VI v2.0 自适应 SVG 品牌体系。

### 新增功能
- **核心 `imgproc` 扩展与 16 位 PNG**：新增形态学（`erode`、`dilate`、`morphology_ex`）、连通域分析、距离变换、轮廓与几何工具、模板匹配、RANSAC 单应性估计、镜头畸变校正与原生 `U16` PNG 读写。
- **纯 Rust `video-io` 与 `Y16` 直解**：新增 `video-io` 特性，支持 AVI/MP4/图像序列读写、`EncodedPacket`（`Mjpeg`/`H264`/`H265`）零解码直通，以及 `Y16 → U16 Mat` 直解。
- **非 V4L2 采集后端与 `rustcv-doctor --backend`**：新增纯 Rust 用户态 UVC 1.1/1.5（`--features uvc`，已在 Ubuntu 实测 Orbbec Gemini 335）、Android Camera2 NDK 与实验性 Linux `libcamera` 后端。

### 性能与修复
- **`InlineWorkPool` 与深度 SIMD 优化**：引入零 C FFI 的纯 Rust 自适应多核调度池，配合 HSV Q17 查表、2 行融合 NEON 高斯模糊、16 位 Q15→Q7 缩放与 AI blob、解析裁剪仿射变换、4 路直方图与并行 CLAHE/Canny（Apple M4 10 线程对比 OpenCV `5.1.0` C++ 与 Python `cv2` 实现 `22 / 22` 全胜）。
- **复合多流 Bulk UVC 真机修复**：按 `VC_HEADER.baInterfaceNr` 隔离多组 VC/VS 接口、实现多包无头续传/ZLP/粘包状态机，并在热切换与故障恢复时执行排空、`clear_halt()` 与 `VS_COMMIT` 重发。
- **`camera_demo` 增强**：支持 `--backend`/`--device`/`--width`/`--height` 参数、`3s` 超时防卡死与 `500ms` 空格键防抖。
- **工程整理与 VI v2.0 品牌升级**：将 `cargo-fuzz` 迁移至 `tools/fuzz/`，全站与文档切换至深/浅色自适应 SVG 标志及官网悬停视场光束推进动效。

## 0.5.1 (2026-12-31)

`rustcv`（`0.5.1`）、`rustcv-camera`（`0.5.1`）、`rustcv-doctor`（`0.5.1`）与 `rustcv-simulation`（`0.5.1`）同步发布的稳定性与安全加固修订版，与 `v0.5.0` 完全 SemVer 兼容。

### 性能与相机解码
- **零分配直接 YCbCr → BGR MJPEG 解码**（`#15`、`#16`）：默认 `zune-jpeg` 后端支持直接解码到复用 `Mat` 缓冲区并启用 `strict_mode(true)`，消除中间 RGB 缓冲与稳态堆分配。
- **MJPEG 解码内存上限与预校验加固**（`#78`、`#79`、`#87`、`#145`）：新增解前 EOI 校验、Huffman 修复前 `SOF`/尺寸上限预校验，以及 `zune-jpeg` 与 `turbojpeg` 双后端的 progressive/multi-scan 工作集精确核算。
- **相机元信息与丢帧统计原子性**（`#88`）：`Camera::read_decoded()` 拦截畸形帧头，防止污染分辨率/像素格式与丢帧统计。

### 跨平台相机后端安全性与稳定性
- **Windows MSMF**（`#66`、`#72`、`#73`、`#74`、`#75`、`#82`、`#83`、`#109`、`#112`）：非回调 MTA 线程延迟 `MFShutdown`、回调排空超时后延迟销毁 `IMFMediaSource`、单调 `generation` 回调隔离、`CoTaskMemGuard`、`BufferLockGuard`（`Unlock2D`/`Unlock` RAII 守卫）以及溢出安全的 `FrameDecodeLimits` 可失败分配。
- **macOS AVFoundation**（`#58`、`#85`、`#103`、`#104`、`#105`、`#107`、PR `#142`）：全链路 `FrameDecodeLimits` 缓冲区/stride/vImage 暂存上限、同线程配置锁配对、`CVPixelBufferIsPlanar` + `CVPixelBufferGetDataSize` 边界校验、无 UB 浮点转整数与 FPS 范围过滤、以及 `pthread`/`clock_gettime` 错误校验。
- **Linux V4L2**（`#80`、`#81`、`#102`）：`O_NONBLOCK` + `fstat(S_IFCHR)` 字符设备校验、拦截非绝对设备路径遍历、有界 `VIDIOC_ENUM_*` 枚举循环，以及 `VIDIOC_DQBUF` 共享超时 `EAGAIN` 重试。

### 核心库与发布工作流加固
- **原子 `imwrite()` 与编解码上限**（`#76`、`#148`、`#149`）：`imwrite()` 改用同目录唯一临时文件原子替换（编码失败不再截断已有文件），并补齐 `imread_with_limits` 防 TOCTOU 与 PNG `eXIf` 3x 内存绕过防护。
- **VideoIO、DLPack、绘图与滤波**（`#48`、`#57`、`#77`、`#95`、`#96`、`#97`）：`videoio` 新增 panic 安全的 `MatDecodeGuard` 与完整布局校验；`core::dlpack` 新增 `512 MiB` 默认广播物化上限与 `*_with_max_bytes` API；`clahe_into` 增加 `65_536` tile 上限；`drawing` 增加字体与字形栅格边界校验；`canny_into` 为 `< 3×3` 图像提前返回。
- **发布工作流安全**（`#59`、`#60`、`#144`）：加固 `.github/workflows/release.yml` 环境变量隔离、严格 SemVer 校验与 detached tag 检出。

## 0.5.0 (2026-12-28)

`rustcv`（`0.5.0`）、`rustcv-camera`（`0.5.0`）、`rustcv-doctor`（`0.5.0`）与 `rustcv-simulation`（`0.5.0`，现已开启 crates.io 发布）同步发布，并推出官方 Python 绑定独立仓库 [`RustCV/rustcv-python`](https://github.com/RustCV/rustcv-python)。

### 新增功能
- **核心数据模型扩展、64 字节对齐与 `MatPool`（`rustcv::core`）**：
  - 新增零依赖 IEEE-754 半精度浮点 `F16`、`ElementType::{I16, F16}` 以及 `Mat` 上的显式通道优先布局 `TensorLayout::{Hwc, Chw}`。
  - 新增 `AlignedBuf`（`SIMD_ALIGN = 64`、`PAGE_ALIGN = 4096`）、`Mat::try_new_aligned` / `ensure_size_aligned` 与最佳匹配回收池 `MatPool` / `PooledMat`（验证稳态 **0 堆分配**）。
- **图像金字塔与直方图（`rustcv::imgproc::{pyramid, hist}`）**：
  - 新增可分离 5×5 高斯金字塔（`pyr_down`/`pyr_down_into`、`pyr_up`/`pyr_up_into`）及栈驻留零分配直方图与直方图均衡化（`calc_hist*`、`calc_hist_view*`、`equalize_hist*`）。
- **跨架构 SIMD 引擎与 RISC-V 64 官方支持（`simd_backend`）**：
  - 新增比特级一致（`0 LSB`）的 ARM64 NEON、x86_64 AVX2、WASM SIMD128 与面向 RISC-V 友好的无分支标量内核，覆盖 YUYV/NV12 解码、色彩转换、双线性纵向混合、高斯模糊、Q24 精确均值模糊与 Sobel 梯度。
  - 官网浏览器实时演示启用 `+simd128` 重构，成品仅 **46,182 字节（约 45.1 KiB，Gzip 约 20.2 KiB）**（`< 60 KiB` 门禁）；CI 新增 **RISC-V 64（`riscv64gc-unknown-linux-gnu`）** 交叉编译与 `qemu-riscv64` 实测。
- **可控多核并行（`parallel` 特性）**：
  - 新增可选 `parallel` 特性，提供 `ParallelConfig`、`set_parallel_config` 与作用域隔离 `ParallelPool::install`（`rustcv` 与 `rustcv-camera` 共享同一受限线程池且保持稳态 **0 堆分配**）。
- **AI / VLA 零拷贝推理桥接**：
  - 新增单遍融合预处理 `blob_from_image` / `blob_from_image_into`（内置 `BlobConfig::{yolov8, imagenet, vla_clip}`），单次扫描完成 `Letterbox/Resize + BGR→RGB + 归一化 + HWC→CHW`（`F32`/`F16`）（Apple M4 上约 `326 µs / 3,067 FPS`；24 线程 AVX2 Linux 上 `F16` 达 `38.5 µs`，比 Python `cv2 5.1.0` + NumPy 快 **44.2 倍**）。
  - 新增纯 Rust 零依赖 CPU **DLPack v1.0** C ABI（`DlPackView`、`DlPackTensor`、`DlPackTensorVersioned`）及可选 `ndarray` 3D/4D 零拷贝视图。
- **新示例、OpenCV 双轨基准与四平台真机 QA 报告**：
  - 新增 `pyramid_hist_demo`、`simd_parallel_demo`、`dlpack_blob_demo` 示例、双轨 OpenCV `5.1.0` 对比基准套件（`tools/bench-opencv` 与 [`docs/BENCHMARKS.md`](https://github.com/RustCV/RustCV/blob/main/docs/BENCHMARKS.md)）、OpenCV 迁移速查表（[`docs/OPENCV_MIGRATION.md`](https://github.com/RustCV/RustCV/blob/main/docs/OPENCV_MIGRATION.md)），以及四平台 0 失败真机 QA 报告（`linux-x86_64`、`macos-aarch64`、`macos-x86_64`、`windows-x86_64`）：[`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md)。

### `v0.4 → v0.5` 迁移说明
- `Mat` 新增 `pub layout: TensorLayout` 字段（默认 `TensorLayout::Hwc`）。所有常规构造函数默认初始化为 `TensorLayout::Hwc`，**无需修改业务代码**；仅在下游对 `Mat` 做不含 `..` 的穷举结构体模式匹配时补充 `layout` 或 `..`。

## 0.4.0 (2026-12-27)

`rustcv`（`0.4.0`）、`rustcv-camera`（`0.4.0`）与全新硬件诊断工具 `rustcv-doctor`（`0.4.0`）同步发布。

### 新增功能
- **可插拔相机采集 HAL（`rustcv_camera::hal`）**：
  - 公开零开销 `CameraBackend` trait（`open` / `start` / `stop` / `dequeue` / `cancel_handle` / `controls`）与 `impl CameraBackend for Box<dyn CameraBackend>`，支持泛型 `Camera<B = PlatformBackend>` 与 `VideoCapture::from_backend(...)`。
  - `RawFrame`/`Frame`/`OwnedFrame` 新增双时间戳（`sensor_timestamp_us` + `host_arrival_timestamp_us`）、`ClockDomain`、`ColorSpace`/`ColorRange` 与可选 `FrameMetadata`。
  - 新增 `DeviceInfo`（含 `id`、USB `bus_info` 拓扑与原生 `supported_modes`）、`CameraMode`、`PermissionStatus`、`StreamStats`、跨线程 `CancelHandle`、Always-Latest `FrameSlot`、`FrameDecodeLimits`，预留 `PixelFormat::{Y16, P010}`，补齐 `CameraError::{Timeout, Disconnected, PermissionDenied, Cancelled, ControlNotSupported}`。
  - 为 `rustcv-simulation::SimulatedCamera` 实现 `CameraBackend`，旧 `videoio::FrameSource` 标注 `#[deprecated]` 并保留兼容适配层。
- **设备发现、权限预检与同步硬件控制（`CameraControls`）**：
  - 新增 `Camera::list_devices()`、`Camera::open_by_id()`、`Camera::permission_status()` 与 `Camera::request_permission()`（`VideoCapture` 同步提供）。
  - 跨平台实现 `CameraControls`（曝光、增益、对焦、白平衡）：Linux V4L2、Windows MSMF（`IAMCameraControl`/`IAMVideoProcAmp`）与 macOS AVFoundation。
  - `rustcv-camera` 新增可选 `tracing` 日志埋点特性。
- **诊断工具、示例、双协议与 CI 门禁升级**：
  - 新增独立工作区 CLI 工具 `rustcv-doctor`（支持 `cargo install rustcv-doctor`）、5 个 `v0.4.0` 示例（`list_cameras`、`custom_backend_demo`、`cancel_timeout_rollback_demo`、`camera_controls_demo`、`colorimetry_and_limits_demo`）与硬件兼容表（[`docs/HCL.md`](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md)）；CI 新增 `aarch64` 交叉编译检查、Linux `vivid` 真实 V4L2 内核驱动测试与 `cargo-semver-checks`。
  - 升级为 Rust 生态标准的 **`MIT OR Apache-2.0`** 双协议并附 `NOTICE` 署名文件。
  - 新增跨平台全引导 QA 测试工具（`tools/qa`），并公开发布 Linux（V4L2）、macOS（AVFoundation）与 Windows（MSMF）三端全绿真机测试报告（含 0 丢帧压测与 USB 热插拔自动恢复）：[`docs/test-reports/v0.4.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md)。

### 加固与修复
- **`set_resolution` 原子回滚**：热切换分辨率失败时自动恢复到旧可用配置，避免相机句柄报废。
- **色彩空间感知解码与 MJPEG 缺 DHT 自动修复**：支持 `BT.601`/`BT.709`/`BT.2020` + `Limited`/`Full` 解码并全链路透传到 `rustcv::Mat`，强制 `FrameDecodeLimits` 上限，并为缺失标准霍夫曼表的廉价 UVC MJPEG 流自动注入 Annex K DHT。
- **三端原生后端生产加固**：Linux `EINTR`/`O_CLOEXEC`/`poll + eventfd` 取消唤醒与严格边界检查；macOS `pthread_cond_timedwait`、`AVCaptureDeviceDiscoverySession` 按 `uniqueID` 排序及 `32BGRA` 校验；Windows 修复负步长（`pitch < 0`）倒置拷贝 bug、序列化 `MFStartup`/`MFShutdown` 与每线程 COM 生命周期、`FrameSlot` USB 拔线断连唤醒与单调时钟归一化。

## 0.3.1 (2026-12-26)

`rustcv`（`0.3.1`）与 `rustcv-camera`（`0.3.1`）零破坏性补丁版本。

### 修复与改进
- **统一跨平台字典序摄像头格式协商（[#11](https://github.com/RustCV/RustCV/issues/11)、[#12](https://github.com/RustCV/RustCV/pull/12)）**：
  - 修复 Linux（V4L2）与 Windows（MSMF）在未开启 `turbojpeg` 且显式请求 `.fps(30)` 时，于 720p / 1080p 下错选被带宽限帧的 `YUYV`（`10 fps` / `5 fps`）而非 `MJPEG @ 30 fps` 的问题。
  - 新增平台无关公共协商引擎（`rustcv-camera/src/negotiate.rs`），严格按字典序（`显式格式 → 分辨率 → 可达/最高帧率 → 格式决胜`）选择模式，支持 `±0.5 fps` NTSC 分数帧率容差，并配套 13 组无硬件单元测试。
  - 完善 Linux 全量帧间隔枚举（`DISCRETE`/`CONTINUOUS`/`STEPWISE` 及虚拟驱动 `Unknown` 回退）、自动模式跳过不可解码的 `PixelFormat::Other(_)`、精确分数 `VIDIOC_S_PARM` + `VIDIOC_G_PARM` 读回、Windows `GetCurrentMediaType` 读回，以及 macOS `AvfModeKey` 严格字典序与显式 `pixel_format` 校验。

## 0.3.0 (2026-12-25)

`rustcv`（`0.3.0`）与 `rustcv-camera`（`0.3.0`）同步发布，**MSRV 提升至 `1.88`**，`rustcv` 打包体积缩减至 **约 152 KiB（`< 200 KiB`）**。

### 破坏性变更（Breaking Changes）
- **结构化 `rustcv::Result<T>` / `RustCvError` 替代 `anyhow::Result`**：`rustcv` 全部公开可失败 API（`Mat`、`VideoCapture`、`FrameSource`、`imgproc`、`imgcodecs`、`highgui`）均改为返回基于 `thiserror` 的 `rustcv::Result<T>`，支持调用方精确模式匹配错误类别。`RustCvError`、`ElementType`、`ColorSpace`、`ImreadMode` 与 `ImageFormat` 均标记为 `#[non_exhaustive]`，以保证后续版本的向后兼容扩展。
- **`Mat` 新增公开字段（`elem_type`、`color_space`、`color_range`）**：`Mat` 现携带显式的元素类型与色彩空间元数据。原 `v0.2` 中通过结构体字面量 `Mat { data, rows, cols, step, channels }` 构造的代码需切换为 `Mat::from_raw_parts` 或 `Mat::try_new`。
- **兼容 OpenCV 的阻塞式 `highgui::wait_key(0)`**：`highgui::wait_key(0)` 现会一直阻塞直到有按键按下或最后一个窗口关闭（与 OpenCV `cv::waitKey(0)` 行为一致）；实时轮询循环请继续使用 `wait_key(1)`。
- **移除 8.2 MB 内置 `font.ttf` 与 `embedded-font` 特性**：轻量 95 字符可打印 ASCII 5×7 位图 `put_text` 成为零资源体积默认实现；TrueType 渲染改为可选 `ttf-font` 特性，由用户通过 `Font::from_file` / `Font::from_bytes` 加载自有字体并调用 `put_text_with_font`。
- **精细 Cargo Feature 裁剪**：默认特性调整为 `default = ["camera", "highgui", "imgcodecs"]`，可选 `ttf-font` 与 `turbojpeg`。无头边缘端可使用 `default-features = false, features = ["camera"]`，极简 `wasm32` 构建使用 `default-features = false`（零引入 `image`/`minifb`/`ab_glyph`/`rustcv-camera`）。
- **`rustcv-camera` 示例更名**：`rustcv-camera` 底层硬件预览示例由 `camera_demo` 更名为 `raw_camera_demo`。

### 新增功能与加固
- **多类型 `Mat` 与零拷贝 `MatView` ROI**：支持 `ElementType::{U8, U16, F32}`、`1`/`3`/`4` 通道、`ColorSpace`（`Srgb`/`Bt601`/`Bt709`）、`ColorRange`（`Full`/`Limited`）、防溢出防 OOM 构造器（`try_new`、`try_new_with_type`、`from_raw_parts`、`ensure_size`）、复用工作区 `ScratchBuf`，以及零拷贝 `mat.roi(rect)`（`MatView`）/ `mat.roi_mut(rect)`（`MatViewMut`）。
- **15+ 纯 Rust `imgproc` 算子（全量 `*_into` 零分配契约）**：所有算子均提供便捷分配版与 `*_into` 零分配复用版，并由 CI `CountingAllocator` 测试验证稳态 0 次堆分配：
  - *色彩与正交变换*：`cvt_color`（7 种转换码：`BgrToRgb`、`RgbToBgr`、`BgrToGray`、`GrayToBgr`、`BgrToHsv`、`BgraToBgr`、`BgrToBgra`）、`flip`、`rotate`
  - *几何缩放与映射*：`resize`（`Nearest`/`Bilinear`）、`letterbox`（含 `LetterboxInfo` 逆坐标映射）、`get_rotation_matrix_2d`、`warp_affine`、`warp_perspective`、`remap`（`F32` 查找表）
  - *滤波、边缘与增强*：`gaussian_blur`（3×3 / 5×5）、`box_blur`、`sharpen`、`sobel`、`canny`、`threshold`（`Binary`/`Mean`/`Otsu`）、`clahe`、`apply_color_map`（`Jet`/`Inferno`）
  - *原地绘图*：`rectangle`、`line`、`circle`、`polylines`、`put_text`（支持填充与描边、1 通道与 3 通道）
- **加固版 `imgcodecs`（`image 0.25`）**：新增 `imdecode`/`imencode`、`imread_with_mode`/`imread_with_limits`/`imdecode_with_limits`、`ImreadMode`（`Color`/`Grayscale`/`Unchanged`）、1/3/4 通道带 stride 编码、EXIF 方向（`1..=8`）自动校正与四阶段 `ImageDecodeLimits` 解压缩炸弹防护。
- **加固版 `highgui`（`minifb 0.28`）与 `VideoCapture` 根导出**：新增兼容 OpenCV 的阻塞式 `wait_key(0)`、窗口关闭检测（最后窗口关闭时 `wait_key` 返回 `KEY_ESCAPE`）、`is_window_open`、跨分辨率帧缓冲复用、单帧事件泵去重以及扩展边沿触发按键映射；同时在 crate 根路径直接重导出 `rustcv::VideoCapture`。
- **官网 WASM Demo 统一为真实 `rustcv::imgproc`（~42.5 KiB）**：`website/wasm/src/lib.rs` 彻底移除手写 CV 循环，直接调用 `rustcv::imgproc::*_into` + `ScratchBuf`，并配合 `lol_alloc`、`panic = "abort"` 与 `wasm-opt -Oz` 将成品压至 **43,549 字节（约 42.5 KiB，Gzip 约 19.0 KiB）**，稳态运行零内存增长。
- **示例、基准测试与供应链安全**：新增 7 个无硬件示例（共 8 个无硬件示例 / 总计 9 个，含 `camera_demo`）、Criterion 性能基准（`rustcv/benches/imgproc.rs`）、`SECURITY.md`、`deny.toml` 供应链审计及 MSRV `1.88` CI 门禁。

### `v0.2 → v0.3` 迁移指南

1. **将 `anyhow::Result` 替换为 `rustcv::Result` 并处理 `#[non_exhaustive]` 枚举**：
   ```rust
   // 升级前 (v0.2)
   use anyhow::Result;

   // 升级后 (v0.3) — 或直接通过 `rustcv::prelude::*` 引入 `Result` 与 `RustCvError`
   use rustcv::Result;
   ```
   自定义 `FrameSource` 实现（`next_frame`、`set_resolution`）需同步将返回值改为 `rustcv::Result<...>`。由于 `RustCvError`、`ElementType`、`ColorSpace`、`ImreadMode` 与 `ImageFormat` 均为 `#[non_exhaustive]`，外部 crate 进行 `match` 时需包含 `_ => ...` 兜底分支。

2. **将 `v0.2` 的 `Mat` 结构体字面量迁移至安全构造器**：
   - `Mat` 新增了公开字段 `elem_type`、`color_space` 与 `color_range`。请将原有的 `Mat { data, rows, cols, step, channels }` 构造写法替换为 `Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8)` 或 `Mat::try_new(rows, cols, channels)`。

3. **注意 `highgui::wait_key(0)` 阻塞语义与 `rustcv::VideoCapture` 根导出**：
   - `highgui::wait_key(0)` 现会阻塞等待按键或窗口关闭（与 OpenCV `waitKey(0)` 保持一致）；实时视频预览循环请继续使用 `wait_key(1)`。
   - `VideoCapture` 现也可直接通过 `rustcv::VideoCapture` 导入（除 `rustcv::prelude::*` 与 `rustcv::videoio::VideoCapture` 之外）。

4. **从 `embedded-font` 迁移至默认 5×7 位图或按需启用 `ttf-font`**：
   - 若内置 95 字符可打印 ASCII 5×7 位图已满足 HUD 需求，移除 `Cargo.toml` 中的 `embedded-font` 并继续直接调用 `imgproc::put_text(...)` 即可。
   - 若需 TrueType 抗锯齿字体，开启 `features = ["ttf-font"]`，通过 `imgproc::Font::from_file` 或 `Font::from_bytes` 加载自有字体后调用 `imgproc::put_text_with_font(...)`（注意 `font_scale` 按 20 px 倍率缩放，例如 `1.4` 约等于 28 px 字高）。

5. **按部署目标配置精细 Cargo 特性**：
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
