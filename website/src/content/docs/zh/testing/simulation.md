---
title: 仿真与无硬件测试
description: 使用 rustcv-simulation、Linux vivid 内核虚拟驱动与 rustcv-doctor 在无物理摄像头环境中跑通完整端到端测试。
---

`rustcv-simulation`（crates.io `rustcv-simulation = "0.5"`）提供纯 Rust 编写的虚拟 `CameraBackend` 帧源 `SimulatedCamera`，支持生成 `BGR24`、`RGB24`、`BGRA32`、`RGBA32`、`Gray8`、`YUYV`、`NV12` 七种像素格式，并可注入任意行尾填充字节（`row_padding`）以测试 `stride` 处理正确性。

## 结合 `VideoCapture` 做端到端测试

在 `v0.4.0+` 中，`SimulatedCamera` 已直接实现 `rustcv_camera::CameraBackend`，无需任何样板包装即可直接传入 `VideoCapture::from_backend(...)`（或 `Camera::from_backend(...)`）：

```rust
use rustcv::{CameraConfig, Mat, PixelFormat, VideoCapture};
use rustcv_simulation::{Pattern, SimulatedCamera};

let sim = SimulatedCamera::new(64, 48)
    .with_pixel_format(PixelFormat::Yuyv)
    .with_row_padding(16)
    .with_pattern(Pattern::ColorBars)
    .with_max_frames(5);

let mut cap = VideoCapture::from_backend(sim, "sim0", CameraConfig::new())?;
let mut mat = Mat::empty();
while cap.read(&mut mat)? {
    assert_eq!((mat.cols, mat.rows), (64, 48));
}
```

## 硬件诊断、Linux `vivid` CI 与性能基准

```bash
# 单元测试、集成测试与 CountingAllocator 零分配门禁测试
cargo test --workspace

# 一键体检：输出 OS 后端、权限、USB 拓扑、原生模式、控制能力与 3 秒真实采帧压测
cargo run -p rustcv-doctor

# Linux 加载内核虚拟 V4L2 驱动后执行真实 ioctl 端到端测试：
sudo modprobe vivid n_devs=1 node_types=0x1
RUSTCV_REQUIRE_VIVID=1 cargo test -p rustcv-camera --test vivid_v4l2 -- --nocapture

# 运行 Criterion imgproc 性能基准
cargo bench -p rustcv --bench imgproc
```
