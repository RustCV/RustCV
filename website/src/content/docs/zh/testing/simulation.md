---
title: 仿真与无硬件测试
description: 使用 rustcv-simulation 在无物理摄像头的 CI 环境中跑通完整端到端测试。
---

`rustcv-simulation` 提供纯 Rust 编写的虚拟帧源 `SimulatedCamera`，支持生成 `BGR24`、`RGB24`、`BGRA32`、`YUYV`、`NV12` 五种像素格式，并可注入任意行尾填充字节（`row_padding`）以测试 `stride` 处理正确性。

## 结合 `VideoCapture` 做端到端测试

实现 `rustcv::videoio::FrameSource` 后传入 `VideoCapture::from_source`：

```rust
use rustcv::{Mat, PixelFormat, videoio::{FrameSource, VideoCapture}};
use rustcv_camera::OwnedFrame;
use rustcv_simulation::{Pattern, SimulatedCamera};

struct SimSource(SimulatedCamera);

impl FrameSource for SimSource {
    fn next_frame(&mut self) -> rustcv::Result<Option<OwnedFrame>> {
        Ok(self.0.next_frame())
    }
    fn set_resolution(&mut self, w: u32, h: u32) -> rustcv::Result<()> {
        self.0.set_resolution(w, h);
        Ok(())
    }
    fn width(&self) -> u32 { self.0.width() }
    fn height(&self) -> u32 { self.0.height() }
}

let sim = SimulatedCamera::new(64, 48)
    .with_pixel_format(PixelFormat::Yuyv)
    .with_row_padding(16)
    .with_pattern(Pattern::ColorBars)
    .with_max_frames(5);

let mut cap = VideoCapture::from_source(Box::new(SimSource(sim)));
let mut mat = Mat::empty();
while cap.read(&mut mat)? {
    assert_eq!((mat.cols, mat.rows), (64, 48));
}
```

## 运行全量测试与性能基准

```bash
# 单元测试、集成测试与 CountingAllocator 零分配门禁测试
cargo test --workspace

# 运行 Criterion imgproc 性能基准
cargo bench -p rustcv --bench imgproc
```
