//! 2D raster drawing primitives and text overlay demonstration.
//!
//! Constructs a clean `480x320` dark-slate computer vision dashboard canvas (plus a `320x200`
//! 1-channel grayscale canvas) purely in memory and exercises every drawing operator in
//! [`rustcv::imgproc`]:
//! - [`imgproc::rectangle`]: filled panels (`thickness = -1`) and stroked bounding boxes.
//! - [`imgproc::line()`]: thin (`1 px`), thick (`3 px`), and safely clipped out-of-bounds segments.
//! - [`imgproc::circle`]: stroked target rings and filled status/center markers.
//! - [`imgproc::polylines`]: an open telemetry waveform and a closed polygonal ROI contour.
//! - [`imgproc::put_text`]: built-in 5×7 printable ASCII bitmap HUD text at multiple scales.
//! - 1-channel grayscale drawing using monochrome [`Scalar::all`] intensities.
//! - Optional anti-aliased TrueType rendering when compiled with `--features ttf-font` and given a
//!   `.ttf`/`.otf` path as the first CLI argument.
//!
//! Output PNG images are saved under `target/example_outputs/drawing_demo/`.
//!
//! Run with default features:
//! ```bash
//! cargo run -p rustcv --example drawing_demo
//! ```
//!
//! Run with optional TrueType font rendering:
//! ```bash
//! cargo run -p rustcv --features ttf-font --example drawing_demo -- /path/to/font.ttf
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustcv::imgcodecs::imwrite;
use rustcv::imgproc::{circle, line, polylines, put_text, rectangle};
use rustcv::prelude::*;

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

/// Render a 480x320 dark-slate CV telemetry dashboard in BGR24.
fn build_bgr_dashboard() -> Result<Mat> {
    let mut canvas = Mat::try_new(320, 480, 3)?;

    // Palette (OpenCV BGR order)
    let bg_slate = Scalar::new(36, 28, 22);
    let grid_line = Scalar::new(50, 42, 34);
    let panel_dark = Scalar::new(52, 40, 30);
    let border_muted = Scalar::new(115, 95, 78);
    let emerald = Scalar::new(110, 225, 60);
    let cyan = Scalar::new(245, 210, 50);
    let amber = Scalar::new(40, 190, 250);
    let crimson = Scalar::new(75, 70, 240);
    let text_white = Scalar::new(242, 240, 236);
    let text_dim = Scalar::new(185, 175, 160);

    // 1. Dark-slate background + subtle 32px technical grid (thin lines).
    rectangle(&mut canvas, Rect::new(0, 0, 480, 320), bg_slate, -1);
    for x in (32..480).step_by(32) {
        line(
            &mut canvas,
            Point::new(x, 38),
            Point::new(x, 319),
            grid_line,
            1,
        );
    }
    for y in (64..320).step_by(32) {
        line(
            &mut canvas,
            Point::new(0, y),
            Point::new(479, y),
            grid_line,
            1,
        );
    }

    // 2. Top HUD header bar (filled rectangle + status LED filled circles + bitmap title).
    rectangle(&mut canvas, Rect::new(0, 0, 480, 38), panel_dark, -1);
    line(&mut canvas, Point::new(0, 38), Point::new(479, 38), cyan, 2);
    circle(&mut canvas, Point::new(18, 19), 5, emerald, -1);
    circle(&mut canvas, Point::new(34, 19), 5, amber, -1);
    circle(&mut canvas, Point::new(50, 19), 5, crimson, -1);
    put_text(
        &mut canvas,
        "RUSTCV HUD",
        Point::new(68, 27),
        1.0,
        text_white,
    );
    put_text(
        &mut canvas,
        "480x320 BGR24",
        Point::new(376, 24),
        0.5,
        text_dim,
    );

    // 3. Left viewport: detection bounding box (stroked rectangle + filled badge) + target reticle.
    let bbox = Rect::new(28, 62, 210, 150);
    rectangle(&mut canvas, bbox, emerald, 2);
    rectangle(&mut canvas, Rect::new(28, 48, 114, 14), emerald, -1);
    put_text(
        &mut canvas,
        "TARGET 98.4%",
        Point::new(32, 59),
        0.5,
        Scalar::new(20, 20, 20),
    );

    // Concentric target reticle (stroked thin + thick circles, filled center dot, crosshair lines).
    let center = Point::new(133, 137);
    circle(&mut canvas, center, 44, cyan, 1);
    circle(&mut canvas, center, 24, amber, 3);
    circle(&mut canvas, center, 5, crimson, -1);
    line(
        &mut canvas,
        Point::new(center.x - 56, center.y),
        Point::new(center.x - 10, center.y),
        cyan,
        1,
    );
    line(
        &mut canvas,
        Point::new(center.x + 10, center.y),
        Point::new(center.x + 56, center.y),
        cyan,
        1,
    );
    line(
        &mut canvas,
        Point::new(center.x, center.y - 56),
        Point::new(center.x, center.y - 10),
        cyan,
        1,
    );
    line(
        &mut canvas,
        Point::new(center.x, center.y + 10),
        Point::new(center.x, center.y + 56),
        cyan,
        1,
    );

    // Closed hexagonal ROI polygon around the target reticle.
    let hex_zone = [
        Point::new(133, 74),
        Point::new(192, 105),
        Point::new(192, 169),
        Point::new(133, 200),
        Point::new(74, 169),
        Point::new(74, 105),
    ];
    polylines(&mut canvas, &hex_zone, true, emerald, 2);

    // 4. Right telemetry panel: KPI readout + open waveform polyline.
    rectangle(&mut canvas, Rect::new(258, 56, 204, 156), panel_dark, -1);
    rectangle(&mut canvas, Rect::new(258, 56, 204, 156), border_muted, 1);
    put_text(&mut canvas, "TELEMETRY", Point::new(270, 72), 0.5, cyan);
    put_text(&mut canvas, "60 FPS", Point::new(270, 106), 1.5, emerald);
    put_text(
        &mut canvas,
        "LATENCY 1.4ms",
        Point::new(270, 124),
        0.5,
        text_dim,
    );

    // Chart sub-box with an open sensor waveform polyline.
    rectangle(&mut canvas, Rect::new(268, 134, 184, 66), bg_slate, -1);
    rectangle(&mut canvas, Rect::new(268, 134, 184, 66), border_muted, 1);
    let mut wave = Vec::with_capacity(28);
    for i in 0..28 {
        let x = 274 + i * 6;
        let phase = (i as f32) * 0.48;
        let amp = (1.0 - (i as f32) / 36.0) * 22.0;
        let y = (167.0 - phase.sin() * amp).round() as i32;
        wave.push(Point::new(x, y));
    }
    polylines(&mut canvas, &wave, false, amber, 2);

    // 5. Lower footer bar + thick vector line + deliberately out-of-bounds clipped line.
    rectangle(&mut canvas, Rect::new(20, 232, 440, 62), panel_dark, -1);
    rectangle(&mut canvas, Rect::new(20, 232, 440, 62), border_muted, 1);
    put_text(
        &mut canvas,
        "CLIPPING & STROKE CHECK",
        Point::new(32, 250),
        0.5,
        text_white,
    );
    line(
        &mut canvas,
        Point::new(32, 272),
        Point::new(220, 272),
        cyan,
        4,
    );
    put_text(
        &mut canvas,
        "THICK 4PX",
        Point::new(232, 276),
        0.5,
        text_dim,
    );

    // Out-of-bounds endpoints exercise Liang-Barsky clipping safely without panicking.
    line(
        &mut canvas,
        Point::new(-60, 340),
        Point::new(540, 286),
        crimson,
        2,
    );

    // Verify key pixels across primitives.
    assert_eq!(
        canvas.at_bgr(19, 18),
        Some([emerald.v0, emerald.v1, emerald.v2])
    );
    assert_eq!(
        canvas.at_bgr(center.y, center.x),
        Some([crimson.v0, crimson.v1, crimson.v2])
    );
    assert_eq!(
        canvas.at_bgr(bbox.y, bbox.x),
        Some([emerald.v0, emerald.v1, emerald.v2])
    );
    assert_eq!(canvas.at_bgr(272, 100), Some([cyan.v0, cyan.v1, cyan.v2]));

    Ok(canvas)
}

/// Render a 320x200 1-channel grayscale canvas demonstrating monochrome primitive drawing.
fn build_grayscale_canvas() -> Result<Mat> {
    let mut gray = Mat::try_new(200, 320, 1)?;
    rectangle(&mut gray, Rect::new(0, 0, 320, 200), Scalar::all(22), -1);
    rectangle(&mut gray, Rect::new(14, 14, 292, 172), Scalar::all(120), 2);
    rectangle(&mut gray, Rect::new(28, 36, 84, 52), Scalar::all(75), -1);
    rectangle(&mut gray, Rect::new(28, 36, 84, 52), Scalar::all(230), 2);

    circle(&mut gray, Point::new(220, 88), 38, Scalar::all(210), 2);
    circle(&mut gray, Point::new(220, 88), 14, Scalar::all(255), -1);

    let triangle = [
        Point::new(40, 166),
        Point::new(112, 114),
        Point::new(150, 166),
    ];
    polylines(&mut gray, &triangle, true, Scalar::all(200), 2);
    line(
        &mut gray,
        Point::new(-20, 195),
        Point::new(340, 145),
        Scalar::all(160),
        2,
    );
    put_text(
        &mut gray,
        "1CH GRAYSCALE",
        Point::new(28, 28),
        0.5,
        Scalar::all(250),
    );

    assert_eq!(gray.row_bytes(88)[220], 255);
    assert_eq!(gray.row_bytes(14)[14], 120);
    Ok(gray)
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let out_dir = example_output_dir("drawing_demo");
    fs::create_dir_all(&out_dir)?;

    println!("=== RustCV: 2D Raster Drawing & HUD Demo ===");
    println!("Output directory: {}\n", out_dir.display());

    let t_bgr = Instant::now();
    let dashboard = build_bgr_dashboard()?;
    let bgr_us = t_bgr.elapsed().as_secs_f64() * 1_000_000.0;
    let bgr_path = out_dir.join("dashboard_bgr.png");
    imwrite(&bgr_path, &dashboard)?;
    println!(
        "[1/3] BGR dashboard ({}x{}x3) rendered in {:.1} us -> {}",
        dashboard.cols,
        dashboard.rows,
        bgr_us,
        bgr_path.display()
    );

    let t_gray = Instant::now();
    let gray_canvas = build_grayscale_canvas()?;
    let gray_us = t_gray.elapsed().as_secs_f64() * 1_000_000.0;
    let gray_path = out_dir.join("primitives_gray.png");
    imwrite(&gray_path, &gray_canvas)?;
    println!(
        "[2/3] Grayscale canvas ({}x{}x1) rendered in {:.1} us -> {}",
        gray_canvas.cols,
        gray_canvas.rows,
        gray_us,
        gray_path.display()
    );

    #[cfg(feature = "ttf-font")]
    {
        if let Some(font_path) = std::env::args().nth(1) {
            let font = rustcv::imgproc::Font::from_file(&font_path)?;
            let mut ttf_dashboard = dashboard.clone();
            rustcv::imgproc::put_text_with_font(
                &mut ttf_dashboard,
                "TrueType Anti-Aliased Overlay",
                Point::new(24, 313),
                0.85,
                Scalar::new(255, 225, 130),
                &font,
            );
            let ttf_path = out_dir.join("dashboard_ttf.png");
            imwrite(&ttf_path, &ttf_dashboard)?;
            println!(
                "[3/3] TTF overlay rendered with '{}' -> {}",
                font_path,
                ttf_path.display()
            );
        } else {
            println!(
                "[3/3] Feature `ttf-font` is enabled. Pass a .ttf/.otf file path as arg 1 to test `Font::from_file` + `put_text_with_font`."
            );
        }
    }

    #[cfg(not(feature = "ttf-font"))]
    {
        println!(
            "[3/3] Built-in 5x7 bitmap font active (enable `--features ttf-font` and pass a .ttf path to demo anti-aliased TrueType rendering)."
        );
    }

    println!(
        "\nAll drawing_demo checks passed in {:.2} ms.",
        total_start.elapsed().as_secs_f64() * 1_000.0
    );
    Ok(())
}
