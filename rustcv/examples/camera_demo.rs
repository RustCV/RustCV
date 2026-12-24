use anyhow::Result;
use rustcv::{
    highgui,    // 窗口显示
    imgproc,    // 绘图工具
    prelude::*, // 自动引入 VideoCapture, Mat 等
    CameraConfig,
};
use std::time::Instant;

fn main() -> Result<()> {
    // 1. 直接按 640x480 最高硬件帧率打开摄像头 (索引 0)，避免打开后再重启一次
    println!("Opening camera (640x480 @ max FPS)...");
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;

    if !cap.is_opened() {
        eprintln!("Error: Could not open camera");
        return Ok(());
    }
    println!("Camera opened: {}x{}", cap.get_width(), cap.get_height());

    // 2. 预分配空 Mat（首帧后自动复用内部缓冲，热循环零分配）
    let mut frame = Mat::empty();
    let mut high_res_mode = false;

    // FPS 计算器
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle 480p/720p, ESC or Q to exit.");

    // 3. 主循环 (经典的 OpenCV 风格)
    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        // --- 图像处理 (In-place 原地修改) ---
        let rect = imgproc::Rect::new(200, 150, 240, 240);
        imgproc::rectangle(
            &mut frame,
            rect,
            imgproc::Scalar::new(0, 255, 0), // Green (BGR)
            2,
        );

        // 计算 FPS
        frame_count += 1;
        if frame_count % 10 == 0 {
            let now = Instant::now();
            let duration = now.duration_since(last_time).as_secs_f64();
            fps = 10.0 / duration;
            last_time = now;
            frame_count = 0;
        }

        // 绘制 FPS 文字 (红色)
        let fps_text = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &fps_text,
            imgproc::Point::new(10, 30),
            1.0,                             // Font scale
            imgproc::Scalar::new(0, 0, 255), // Red
        );

        // --- 显示 (跨平台 GUI) ---
        highgui::imshow("RustCV Camera", &frame)?;

        // --- 按键控制 ---
        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            // ESC or 'q'
            println!("Exiting...");
            break;
        }

        // 热重载演示 (按下空格键，在 640x480 与 1280x720 之间动态切换)
        if key == 32 {
            high_res_mode = !high_res_mode;
            let (w, h) = if high_res_mode {
                (1280, 720)
            } else {
                (640, 480)
            };

            println!("Hot reloading resolution to {}x{}...", w, h);
            if let Err(e) = cap.set_resolution(w, h) {
                println!("Failed to reload: {}", e);
            } else {
                println!("Reloaded to {}x{}!", cap.get_width(), cap.get_height());
            }
        }
    }

    // 4. 清理窗口
    highgui::destroy_all_windows()?;

    Ok(())
}
