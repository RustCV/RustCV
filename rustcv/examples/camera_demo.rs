//! Interactive live webcam preview with FPS overlay and dynamic resolution hot-reload.
//!
//! Run with:
//! ```bash
//! cargo run --release -p rustcv --example camera_demo
//! ```

use rustcv::{
    highgui,    // Cross-platform GUI window display
    imgproc,    // 2D drawing and text overlay primitives
    prelude::*, // Imports VideoCapture, Mat, Result, etc.
    CameraConfig,
};
use std::time::Instant;

fn main() -> Result<()> {
    // 1. Open camera index 0 directly at 640x480 with maximum hardware FPS to avoid restarting.
    println!("Opening camera (640x480 @ max FPS)...");
    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::with_config(0, config)?;
    println!("Camera opened: {}x{}", cap.get_width(), cap.get_height());

    // 2. Pre-allocate an empty Mat (internal buffer is reused after the first frame).
    let mut frame = Mat::empty();
    let mut high_res_mode = false;

    // Rolling FPS tracker.
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle 480p/720p, ESC or Q to exit.");

    // 3. Main capture loop (classic OpenCV style).
    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        // --- Image processing (in-place) ---
        let rect = imgproc::Rect::new(200, 150, 240, 240);
        imgproc::rectangle(
            &mut frame,
            rect,
            imgproc::Scalar::new(0, 255, 0), // Green (BGR)
            2,
        );

        // Update FPS every 10 frames.
        frame_count += 1;
        if frame_count % 10 == 0 {
            let now = Instant::now();
            let duration = now.duration_since(last_time).as_secs_f64();
            if duration > 0.0 {
                fps = 10.0 / duration;
            }
            last_time = now;
            frame_count = 0;
        }

        // Draw FPS HUD text (red).
        let fps_text = format!("FPS: {:.1}  Res: {}x{}", fps, frame.cols, frame.rows);
        imgproc::put_text(
            &mut frame,
            &fps_text,
            imgproc::Point::new(10, 30),
            1.0,                             // Font scale
            imgproc::Scalar::new(0, 0, 255), // Red
        );

        // --- Display (cross-platform GUI) ---
        highgui::imshow("RustCV Camera", &frame)?;

        // --- Keyboard controls ---
        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            // ESC or 'q'
            println!("Exiting...");
            break;
        }

        // Hot-reload demo (press SPACE to toggle between 640x480 and 1280x720).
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

    // 4. Clean up GUI windows.
    highgui::destroy_all_windows()?;

    Ok(())
}
