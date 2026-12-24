---
title: Linux (V4L2)
description: Linux 平台基于直接 ioctl 与 mmap 的零拷贝摄像头采集。
---

`rustcv-camera` 的 Linux 后端通过 `v4l2-sys-mit` 和 `libc` 直接与内核 V4L2 通信，**不依赖 `libv4l` C 动态库**。

## 核心亮点

- **真零拷贝 `mmap`**：`Frame::data()` 直接切片内核 `mmap` 缓冲区，并按 `v4l2_buf.bytesused` 精确裁剪（MJPEG 无需拷贝完整缓冲区）。
- **单次系统调用热路径**：直接阻塞调用 `VIDIOC_DQBUF`，省去多余的 `poll()`/`select()` 系统调用。
- **自动修复低光照掉帧与 `max_fps()`**：打开设备后自动关闭 `V4L2_CID_EXPOSURE_AUTO_PRIORITY` 防止暗光降帧；开启 `CameraConfig::max_fps()` 时通过 `VIDIOC_ENUM_FRAMEINTERVALS` 自动协商目标分辨率下的最高硬件帧率。
- **Stride 透传**：从 `VIDIOC_S_FMT` 读取真实 `fmt.pix.bytesperline` 并传入 `Frame::stride()`。
- **设备映射**：索引 `N` 直接对应 `/dev/videoN`。
