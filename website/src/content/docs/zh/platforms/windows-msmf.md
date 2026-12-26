---
title: Windows (MSMF)
description: 纯同步 Windows Media Foundation 摄像头后端。
---

Windows 后端基于 `windows = "0.62"` 的 Media Foundation（`IMFSourceReader` + `IMFSourceReaderCallback`），通过标准库 `std::sync::{Mutex, Condvar}` 桥接至阻塞式 `dequeue()`，**无需任何异步运行时依赖**。

## 核心亮点

- **确定性设备枚举与控制接口**：通过 `MFEnumDeviceSources` 枚举全部视频采集设备并按符号链接稳定排序（`list_devices()` / `open_by_id()`），并通过 DirectShow `IAMCameraControl` 与 `IAMVideoProcAmp` 提供同步 `CameraControls`。
- **Always-Latest `FrameSlot`、断连检测与超时**：通过 `FrameSlot` 桥接 `IMFSourceReaderCallback`，支持精确 `.timeout(...)`、`CancelHandle::cancel()`、回调 `hrstatus` USB 热拔出即时检测（`CameraError::Disconnected`）以及 `E_ACCESSDENIED` → `CameraError::PermissionDenied`。
- **2D 缓冲区 Stride 与负 Pitch 修复**：优先锁定 `IMF2DBuffer2`，在正 pitch 与负 pitch（自底向上 DIB 图像）下均按正确的自顶向下行序拷贝，覆盖 `YUYV`、`BGR24`、`BGRA32` 与 `NV12`。
- **线程安全 COM 与互斥序列化 MF 生命周期**：通过互斥锁序列化 `MFStartup`/`MFShutdown` 并跟踪每线程 COM 所有权，彻底杜绝跨线程误调 `CoUninitialize`。
- **统一字典序格式与帧率协商**：采用全平台一致的优先级策略（显式格式 → 分辨率 → 可达/最高帧率 → 格式决胜），并在应用后通过 `GetCurrentMediaType` 读回驱动实际生效的媒体类型。
