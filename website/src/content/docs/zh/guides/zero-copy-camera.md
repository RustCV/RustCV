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

## 设备发现、权限预检与 `open_by_id`（`v0.4.0`）

通过枚举设备并按平台 ID 打开相机（macOS 为跨重启稳定的 `uniqueID`，Windows 为设备符号链接；Linux 下 `DeviceInfo::id` 为 `/dev/videoN`，如需跨重启稳定绑定可传入持久化的 `/dev/v4l/by-id/*`、`/dev/v4l/by-path/*` 符号链接或按 `dev.bus_info` 匹配）：

```rust
use std::time::Duration;
use rustcv::{Camera, CameraConfig};

println!("权限状态: {:?}", Camera::permission_status());
let devices = Camera::list_devices()?;
for dev in &devices {
    println!("[{}] {} (id={}, bus={:?})", dev.index, dev.name, dev.id, dev.bus_info);
}

let cfg = CameraConfig::new()
    .resolution(1280, 720)
    .max_fps()
    .timeout(Duration::from_secs(2));
let mut cam = Camera::open_by_id(&devices[0].id, cfg)?;
```

## 超时控制、`CancelHandle`、硬件控制与双时间戳统计

```rust
// 克隆线程安全 CancelHandle，在退出或切换时从其他线程毫秒级唤醒阻塞的 next_frame()
let cancel = cam.cancel_handle();

// 支持同步硬件控制（不支持的设备干净返回 CameraError::ControlNotSupported）
if let Some(ctrl) = cam.controls() {
    let _ = ctrl.set_auto_exposure(false);
    let _ = ctrl.set_exposure_us(8_000);
}

let frame = cam.next_frame()?;
println!(
    "sensor={}us host={}us domain={:?} stats={:?}",
    frame.sensor_timestamp_us(),
    frame.host_arrival_timestamp_us(),
    frame.clock_domain(),
    cam.stats(),
);
```

## 可插拔 `CameraBackend` HAL

`Camera<B: CameraBackend = PlatformBackend>` 默认对原生 OS 驱动保持零开销静态分发，同时通过 `Camera::from_backend(...)` 无缝支持自定义后端（如 `rustcv-simulation::SimulatedCamera`、外部厂商 SDK 或异构多摄 `Box<dyn CameraBackend>` 容器）。
