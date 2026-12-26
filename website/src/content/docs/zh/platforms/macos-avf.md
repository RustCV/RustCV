---
title: macOS (AVFoundation)
description: 基于薄 Objective-C 桥接、32BGRA 输出与 Accelerate vImage 硬件缩放的 macOS 后端。
---

macOS 后端在 `rustcv-camera/build.rs` 中通过 `cc` 编译薄 Objective-C ARC 桥接层（`bridge.m`），自动链接系统 `AVFoundation`、`CoreMedia`、`CoreVideo`、`Foundation` 与 `Accelerate` 框架。

## 核心亮点

- **现代设备枚举与稳定 ID**：基于 `AVCaptureDeviceDiscoverySession` 按 `uniqueID` 确定性排序（覆盖内置广角与外接 UVC/连续互通相机），驱动 `list_devices()` 与 `open_by_id()`。
- **原生 `activeFormat` 与 UVC 离散帧率协商**：直接遍历 `device.formats` 精选匹配分辨率与低带宽 `420v`（NV12）的原生格式，并按驱动声明的 `minFrameDuration` 精确匹配 UVC 离散帧率档位（如 `30.000030` / `60.000240`），同时支持固定 `.fps(n)` 与 `.max_fps()`，持锁跨过 `startRunning` 防止系统重置。
- **BGRA32 零多余缩放、`pthread_cond_timedwait` 与控制接口**：严格校验 `kCVPixelFormatType_32BGRA`（尺寸匹配直拷，否则回退至 Accelerate `vImageScale_ARGB8888` SIMD 缩放），通过 `pthread_cond_timedwait` 支持精确 `.timeout(...)` 与 `CancelHandle`，并支持自动曝光/对焦/白平衡控制。
- **权限预检与明确错误**：支持开流前调用 `Camera::permission_status()` 与 `Camera::request_permission()`，未授权时返回强类型 `CameraError::PermissionDenied`；请确保终端或应用已在 **系统设置 → 隐私与安全性 → 摄像头** 中开启权限。
