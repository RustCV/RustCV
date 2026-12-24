---
title: VideoCapture API
description: 兼容 OpenCV 习惯的同步视频采集、Mat 内存零拷贝复用与分辨率热重载。
---

`rustcv::videoio::VideoCapture` 复刻了 OpenCV 的 `cv::VideoCapture` 手感，底层直接运行在 `rustcv-camera` 之上，没有隐藏异步线程和跨通道拷贝开销。

## 打开摄像头

```rust
use rustcv::{CameraConfig, PixelFormat, VideoCapture};

// 默认稳健 640x480 @ 30fps（兼顾弱光曝光与多摄 USB 带宽）
let mut cap = VideoCapture::new(0)?;

// 在 1280x720 下启用硬件支持的最高帧率（如 60fps）
let max_cfg = CameraConfig::new().resolution(1280, 720).max_fps();
let mut cap_fast = VideoCapture::with_config(0, max_cfg)?;

// 自定义硬件参数
let cfg = CameraConfig::new()
    .resolution(1280, 720)
    .fps(60)
    .pixel_format(PixelFormat::Yuyv)
    .buffer_count(8);
let mut cap_hd = VideoCapture::with_config(0, cfg)?;
```

## 零分配热循环

在循环中复用同一个 `Mat` 调用 `cap.read(&mut mat)`。内部会直接把 `mat.data` 移交给 `rustcv-camera` 写入解码结果后再归还，首帧之后热循环完全零堆分配：

```rust
let mut mat = Mat::empty();
while cap.read(&mut mat)? {
    // mat.data 为紧密排列的 BGR24（cols * rows * 3 字节）
}
```

## 动态分辨率热重载

```rust
cap.set_resolution(1280, 720)?;
```

`set_resolution` 会优雅停止当前流、释放底层硬件句柄，按新分辨率重新打开并恢复采集。
