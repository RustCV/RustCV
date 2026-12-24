//! Hardware-free end-to-end demo using `rustcv-simulation`.
//! 无摄像头硬件的端到端演示：模拟帧源 → VideoCapture 解码 → imgproc 绘图 → imgcodecs 保存与读取。
//!
//! Run with:
//!   cargo run --example simulation_demo -p rustcv

use anyhow::Result;
use rustcv::{imgcodecs, imgproc, prelude::*, videoio::FrameSource, OwnedFrame, PixelFormat};
use rustcv_simulation::{Pattern, SimulatedCamera};

struct SimSource(SimulatedCamera);

impl FrameSource for SimSource {
    fn next_frame(&mut self) -> Result<Option<OwnedFrame>> {
        Ok(self.0.next_frame())
    }

    fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        self.0.set_resolution(width, height);
        Ok(())
    }

    fn width(&self) -> u32 {
        self.0.width()
    }

    fn height(&self) -> u32 {
        self.0.height()
    }
}

fn main() -> Result<()> {
    println!("=== RustCV: Hardware-Free Simulation Demo ===");

    // 1. 创建模拟摄像头：YUYV 格式 + 16 字节行对齐填充 + 彩条图案
    let sim = SimulatedCamera::new(320, 240)
        .with_pixel_format(PixelFormat::Yuyv)
        .with_row_padding(16)
        .with_pattern(Pattern::ColorBars)
        .with_max_frames(5);

    let mut cap = VideoCapture::from_source(Box::new(SimSource(sim)));
    let mut frame = Mat::empty();

    // 2. 读取前 2 帧并验证 Mat 缓冲区复用（无额外堆分配）
    assert!(cap.read(&mut frame)?);
    let buf_ptr = frame.data.as_ptr();
    println!(
        "Frame 1: {}x{} (step={}, bytes={})",
        frame.cols,
        frame.rows,
        frame.step,
        frame.data.len()
    );

    assert!(cap.read(&mut frame)?);
    assert_eq!(frame.data.as_ptr(), buf_ptr, "Mat buffer should be reused");
    println!("Frame 2: buffer reused cleanly (zero reallocation)");

    // 3. 动态热重载分辨率至 640x480
    cap.set_resolution(640, 480)?;
    assert!(cap.read(&mut frame)?);
    println!("Frame 3 (after hot-reload): {}x{}", frame.cols, frame.rows);

    // 4. 在帧上绘制绿色追踪框与 HUD 文字
    imgproc::rectangle(
        &mut frame,
        imgproc::Rect::new(160, 100, 320, 280),
        imgproc::Scalar::new(0, 255, 0),
        3,
    );
    imgproc::put_text(
        &mut frame,
        "RustCV Simulation 640x480",
        imgproc::Point::new(20, 40),
        1.2,
        imgproc::Scalar::new(0, 0, 255),
    );

    // 5. 保存为 PNG 并回读验证
    let out_path = std::env::temp_dir().join("rustcv_simulation_demo.png");
    imgcodecs::imwrite(&out_path, &frame)?;
    let reloaded = imgcodecs::imread(&out_path)?;
    assert_eq!((reloaded.cols, reloaded.rows), (640, 480));
    assert_eq!(reloaded.data, frame.data);

    println!("Saved and verified output image: {}", out_path.display());
    println!("All simulation pipeline checks passed!");
    Ok(())
}
