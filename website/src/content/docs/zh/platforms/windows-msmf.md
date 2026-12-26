---
title: Windows (MSMF)
description: 纯同步 Windows Media Foundation 摄像头后端。
---

Windows 后端基于 `windows = "0.62"` 的 Media Foundation（`IMFSourceReader` + `IMFSourceReaderCallback`），通过标准库 `std::sync::{Mutex, Condvar}` 桥接至阻塞式 `dequeue()`，**无需任何异步运行时依赖**。

## 核心亮点

- **确定性设备索引**：通过 `MFEnumDeviceSources` 枚举所有视频采集设备并按符号链接排序，确保索引 `0` 每次打开同一设备。
- **2D 缓冲区 Stride 处理**：优先锁定 `IMF2DBuffer2`，同时兼容正/负 pitch（自底向上图像）及打包格式（`YUYV`、`BGR24`、`BGRA32`）与半平面格式（`NV12`）。
- **引用计数生命周期管理**：使用原子引用计数安全管理 `CoInitializeEx` 与 `MFStartup`/`MFShutdown`。
- **统一字典序格式与帧率协商**：采用全平台一致的优先级策略（显式格式 → 分辨率 → 可达/最高帧率 → 格式决胜），并在应用后通过 `GetCurrentMediaType` 读回驱动实际生效的媒体类型。
