//! Camera preview with live FPS overlay using a `minifb` window and the low-level
//! `rustcv-camera` crate directly.
//!
//! Run with:
//!   cargo run --release --example raw_camera_demo -p rustcv-camera
//! Optional SIMD JPEG acceleration:
//!   cargo run --release --example raw_camera_demo -p rustcv-camera --features turbojpeg

use std::fmt::Write as _;
use std::time::Instant;

use minifb::{Key, Window, WindowOptions};
use rustcv_camera::{CameraConfig, Mat, VideoCapture};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    println!("=== rustcv-camera: Raw Camera Preview ===");

    let config = CameraConfig::new().resolution(640, 480).max_fps();
    let mut cap = VideoCapture::open_with(0, config)?;
    let width = cap.width() as usize;
    let height = cap.height() as usize;
    println!(
        "Camera opened: {}x{} ({}fps)",
        width,
        height,
        cap.camera().config().fps
    );

    // Create display window without artificial frame-rate throttling.
    let mut window = Window::new("rustcv-camera", width, height, WindowOptions::default())?;
    window.set_target_fps(0);

    // Pre-allocate reusable buffers for zero allocations in the capture hot loop.
    let mut frame = Mat::new();
    let mut display_buf: Vec<u32> = vec![0; width * height];

    // Rolling 1-second FPS tracker with a cached HUD string (zero per-frame heap allocations).
    let mut fps_timer = Instant::now();
    let mut fps_count: u32 = 0;
    let mut fps_text = String::with_capacity(16);
    fps_text.push_str("FPS: 0.0");

    println!("Press ESC to exit.");

    while window.is_open() && !window.is_key_down(Key::Escape) {
        if !cap.read(&mut frame)? {
            break;
        }

        // Convert BGR24 Mat -> 0x00RRGGBB u32 display buffer for minifb.
        bgr_to_u32(frame.data(), &mut display_buf);

        // Draw minimal 5x7 bitmap FPS overlay in the top-left corner.
        draw_fps_overlay(&mut display_buf, width, &fps_text);

        window.update_with_buffer(&display_buf, width, height)?;

        fps_count += 1;
        let elapsed = fps_timer.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            let fps_display = fps_count as f64 / elapsed;
            fps_text.clear();
            let _ = write!(&mut fps_text, "FPS: {:.1}", fps_display);
            fps_count = 0;
            fps_timer = Instant::now();
        }
    }

    println!("Done.");
    Ok(())
}

/// Convert packed BGR24 bytes to `0x00RRGGBB` u32 pixels.
fn bgr_to_u32(bgr: &[u8], buf: &mut [u32]) {
    for (pixel, chunk) in buf.iter_mut().zip(bgr.as_chunks::<3>().0.iter()) {
        let b = chunk[0] as u32;
        let g = chunk[1] as u32;
        let r = chunk[2] as u32;
        *pixel = (r << 16) | (g << 8) | b;
    }
}

/// Draw FPS telemetry in white pixels over a dark backdrop in the top-left corner.
fn draw_fps_overlay(buf: &mut [u32], stride: usize, text: &str) {
    if stride == 0 {
        return;
    }
    let height = buf.len() / stride;
    let scale = 2;
    let x0 = 8;
    let y0 = 8;

    let text_w = text.chars().count() * 6 * scale;
    let text_h = 7 * scale;
    for dy in 0..text_h + 4 {
        for dx in 0..text_w + 4 {
            let px = x0 + dx - 2;
            let py = y0 + dy - 2;
            if py < height && px < stride {
                buf[py * stride + px] = 0x00000000;
            }
        }
    }

    for (ci, ch) in text.chars().enumerate() {
        let glyph = char_glyph(ch);
        for (row, &glyph_row) in glyph.iter().enumerate() {
            for col in 0..5 {
                if glyph_row & (1 << (4 - col)) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = x0 + ci * 6 * scale + col * scale + sx;
                            let py = y0 + row * scale + sy;
                            if py < height && px < stride {
                                buf[py * stride + px] = 0x00FFFFFF;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Minimal 5x7 bitmap font glyph bitmask (5 bits per row, MSB = leftmost pixel).
fn char_glyph(ch: char) -> [u8; 7] {
    match ch {
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'S' => [
            0b01110, 0b10001, 0b10000, 0b01110, 0b00001, 0b10001, 0b01110,
        ],
        ':' => [
            0b00000, 0b00100, 0b00000, 0b00000, 0b00100, 0b00000, 0b00000,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100,
        ],
        ' ' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        _ => [
            0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
        ],
    }
}
