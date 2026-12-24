---
title: 零拷贝 Camera API
description: 通过 rustcv::Camera 直接以编译期生命周期安全的方式访问硬件原始帧缓冲区。
---

当你需要直接处理原始像素流（`YUYV`、`NV12`、`MJPEG`、`BGRA32`）而不想支付 BGR 解码或额外拷贝成本时，可直接使用 `Camera`（由 `rustcv` 从 `rustcv-camera` 重导出）。

## 编译期生命周期安全

`Camera::next_frame(&mut self)` 返回 `Result<Frame<'_>>`。由于 `Frame<'_>` 可变借用了 `cam`，Rust 借用检查器会在编译期禁止在旧帧未释放前再次拉取新帧，从根本上避免内核 `mmap` 缓冲区被覆盖：

```rust
use rustcv::{Camera, CameraConfig};

// 默认稳健 640x480 @ 30fps，或显式开启 `.max_fps()`：
let mut cam = Camera::open_with(0, CameraConfig::new().resolution(640, 480).max_fps())?;

{
    let frame = cam.next_frame()?;
    let raw: &[u8] = frame.data();
    println!("seq={} stride={} len={}", frame.sequence(), frame.stride(), raw.len());
} // `frame` 在此释放，下次调用 next_frame 时缓冲区自动重新入队

let frame2 = cam.next_frame()?;
```

## 脱离借用（`OwnedFrame`）

如需跨线程发送帧数据或缓存历史帧，调用 `frame.to_owned()` 即可：

```rust
let owned = cam.next_frame()?.to_owned();
let bgr_mat = owned.as_frame().decode_bgr()?;
```
