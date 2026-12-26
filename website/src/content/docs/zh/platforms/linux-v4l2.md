---
title: Linux (V4L2)
description: Linux 平台基于直接 ioctl 与 mmap 的零拷贝摄像头采集。
---

`rustcv-camera` 的 Linux 后端通过 `v4l2-sys-mit` 和 `libc` 直接与内核 V4L2 通信，**不依赖 `libv4l` C 动态库**。

## 核心亮点

- **真零拷贝 `mmap` 与边界防护**：`Frame::data()` 按 `v4l2_buf.bytesused` 直接切片内核 `mmap` 缓冲区，并严格校验 `index` 与 `bytesused <= buf.len`（MJPEG 无需拷贝完整缓冲区）。
- **`poll()` + `eventfd` 超时与即时取消**：使用 `O_RDWR | O_CLOEXEC`、`EINTR` 安全 `ioctl` 重试、`EACCES` 映射为 `CameraError::PermissionDenied`，并借助 `poll()` + `eventfd` 实现精确的 `.timeout(...)` 与跨线程 `CancelHandle::cancel()`。
- **设备枚举、USB 拓扑与控制接口**：扫描 `/dev/video*` 采集节点并附带 `bus_info` 拓扑信息（`list_devices()` / `open_by_id()` 支持 `/dev/videoN` 及重启稳定的 `/dev/v4l/by-id/*`、`/dev/v4l/by-path/*` 符号链接），读回 V4L2 色彩元数据（`colorspace` / `quantization`），并提供同步 `CameraControls`（曝光、增益、对焦与白平衡）。
- **自动修复低光照掉帧与 `max_fps()`**：打开设备后自动关闭 `V4L2_CID_EXPOSURE_AUTO_PRIORITY` 防止暗光降帧；开启 `CameraConfig::max_fps()` 时通过 `VIDIOC_ENUM_FRAMEINTERVALS` 自动协商目标分辨率下的最高硬件帧率。
- **真实内核 `vivid` 驱动 CI 门禁**：Linux CI 每次 PR 都会加载内核 `vivid` 虚拟 V4L2 驱动并跑通真实 `ioctl`/`mmap` 采集、取消、控制与热重载端到端测试。
