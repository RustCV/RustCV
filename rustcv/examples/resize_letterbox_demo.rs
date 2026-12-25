//! Hardware-free image resizing, aspect-ratio-preserving letterboxing, and inverse
//! bounding-box projection demonstration.
//!
//! This example showcases:
//! - Generating a synthetic 16:9 (`640x360`) test frame with a known target rectangle.
//! - Zero-allocation steady-state buffer reuse across [`rustcv::imgproc::resize_into`]
//!   (`Interpolation::Nearest` and `Interpolation::Bilinear` at `320x180` and `960x540`)
//!   and [`rustcv::imgproc::letterbox_into`] (`640x640` YOLO-standard gray `114` canvas).
//! - Inspecting [`rustcv::imgproc::LetterboxInfo`] and projecting simulated model
//!   detections from letterboxed `640x640` coordinates back into `640x360` source space
//!   using [`LetterboxInfo::map_rect_to_src`] and [`LetterboxInfo::map_point_to_src`].
//! - Persisting visual verification PNGs into `target/example_outputs/resize_letterbox_demo/`.
//!
//! Run with:
//! ```bash
//! cargo run -p rustcv --example resize_letterbox_demo
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustcv::imgcodecs;
use rustcv::imgproc::{self, Interpolation, LetterboxInfo};
use rustcv::prelude::*;

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

/// Synthesize a crisp 16:9 BGR scene with a subtle grid background and a high-contrast
/// target rectangle at `target_rect`.
fn build_synthetic_scene(width: i32, height: i32, target_rect: Rect) -> Result<Mat> {
    let mut img = Mat::try_new(height, width, 3)?;

    for r in 0..height {
        let row = img.try_row_bytes_mut(r)?;
        let (pixels, _) = row.as_chunks_mut::<3>();
        for (c, px) in pixels.iter_mut().enumerate() {
            let x = c as i32;
            let on_grid = (x % 40 == 0) || (r % 40 == 0);
            if on_grid {
                *px = [72, 62, 54];
            } else {
                let b = (42 + (x * 48) / width.max(1)) as u8;
                let g = (30 + (r * 36) / height.max(1)) as u8;
                let r_ch = (22 + ((x + r) * 24) / (width + height).max(1)) as u8;
                *px = [b, g, r_ch];
            }
        }
    }

    // Outer frame and corner calibration ticks.
    imgproc::rectangle(
        &mut img,
        Rect::new(0, 0, width, height),
        Scalar::new(180, 180, 180),
        2,
    );
    imgproc::line(
        &mut img,
        Point::new(12, 12),
        Point::new(44, 12),
        Scalar::new(0, 220, 255),
        2,
    );
    imgproc::line(
        &mut img,
        Point::new(12, 12),
        Point::new(12, 44),
        Scalar::new(0, 220, 255),
        2,
    );

    // Bright target rectangle with inner crosshair and label.
    imgproc::rectangle(&mut img, target_rect, Scalar::new(35, 200, 255), -1);
    imgproc::rectangle(&mut img, target_rect, Scalar::new(255, 255, 255), 2);

    let cx = target_rect.x + target_rect.width / 2;
    let cy = target_rect.y + target_rect.height / 2;
    imgproc::circle(
        &mut img,
        Point::new(cx, cy),
        28,
        Scalar::new(40, 40, 220),
        2,
    );
    imgproc::line(
        &mut img,
        Point::new(cx - 40, cy),
        Point::new(cx + 40, cy),
        Scalar::new(30, 30, 40),
        2,
    );
    imgproc::line(
        &mut img,
        Point::new(cx, cy - 40),
        Point::new(cx, cy + 40),
        Scalar::new(30, 30, 40),
        2,
    );

    imgproc::put_text(
        &mut img,
        "SRC 640x360 (16:9)",
        Point::new(20, 34),
        1.0,
        Scalar::new(240, 240, 240),
    );
    imgproc::put_text(
        &mut img,
        "TARGET",
        Point::new(target_rect.x + 14, target_rect.y + 28),
        1.0,
        Scalar::new(20, 20, 30),
    );

    Ok(img)
}

/// Draw a detection box, center marker, and text label onto an image.
fn draw_detection_overlay(
    img: &mut Mat,
    rect: Rect,
    center: (f64, f64),
    color: Scalar,
    label: &str,
) {
    imgproc::rectangle(img, rect, color, 3);
    let c_pt = Point::new(center.0.round() as i32, center.1.round() as i32);
    imgproc::circle(img, c_pt, 6, color, -1);
    imgproc::put_text(
        img,
        label,
        Point::new(rect.x, (rect.y - 8).max(18)),
        1.0,
        color,
    );
}

fn main() -> Result<()> {
    println!("=== RustCV: Resize & Letterbox Demo ===");

    let out_dir = example_output_dir("resize_letterbox_demo");
    fs::create_dir_all(&out_dir)?;

    // 1. Generate synthetic 640x360 (16:9) test image with a known target bounding box.
    let src_w = 640;
    let src_h = 360;
    let target_rect = Rect::new(180, 90, 200, 140);
    let src = build_synthetic_scene(src_w, src_h, target_rect)?;
    imgcodecs::imwrite(out_dir.join("source_640x360.png"), &src)?;
    println!(
        "Source image: {}x{} ({} ch), target_rect=({}, {}, {}x{})",
        src.cols,
        src.rows,
        src.channels,
        target_rect.x,
        target_rect.y,
        target_rect.width,
        target_rect.height
    );

    // 2. Run resize_into across 960x540 and 320x180 with Nearest and Bilinear interpolation,
    //    reusing a single destination Mat with zero heap reallocations after peak sizing.
    let mut dst = Mat::empty();

    let resize_cases = [
        (
            960,
            540,
            Interpolation::Nearest,
            "resize_960x540_nearest.png",
        ),
        (
            960,
            540,
            Interpolation::Bilinear,
            "resize_960x540_bilinear.png",
        ),
        (
            320,
            180,
            Interpolation::Nearest,
            "resize_320x180_nearest.png",
        ),
        (
            320,
            180,
            Interpolation::Bilinear,
            "resize_320x180_bilinear.png",
        ),
    ];

    let mut peak_ptr: Option<*const u8> = None;
    let mut peak_cap: usize = 0;
    let mut upscaled_960 = Mat::empty();

    for (dst_w, dst_h, interp, filename) in resize_cases {
        let t0 = Instant::now();
        imgproc::resize_into(&src, &mut dst, dst_w, dst_h, interp)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        assert_eq!((dst.cols, dst.rows, dst.channels), (dst_w, dst_h, 3));
        let alloc_state = match peak_ptr {
            None => {
                peak_ptr = Some(dst.data.as_ptr());
                peak_cap = dst.data.capacity();
                "allocated"
            }
            Some(ptr) => {
                assert_eq!(
                    dst.data.as_ptr(),
                    ptr,
                    "dst buffer should be reused without reallocation"
                );
                assert_eq!(dst.data.capacity(), peak_cap);
                "reused"
            }
        };

        if dst_w == 960 && interp == Interpolation::Bilinear {
            upscaled_960 = dst.clone();
        }

        imgcodecs::imwrite(out_dir.join(filename), &dst)?;
        println!(
            "  resize_into -> {:>3}x{:<3} ({:<8?}): {:>6.3} ms | cap={} B ({}) | saved {}",
            dst.cols,
            dst.rows,
            interp,
            elapsed_ms,
            dst.data.capacity(),
            alloc_state,
            filename
        );
    }

    // 3. Run letterbox_into to 640x640 with YOLO-standard gray padding (114, 114, 114),
    //    continuing to reuse the same `dst` buffer without reallocation.
    let pad_color = Scalar::all(114);
    let t0 = Instant::now();
    let info: LetterboxInfo =
        imgproc::letterbox_into(&src, &mut dst, 640, 640, pad_color, Interpolation::Bilinear)?;
    let lb_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert_eq!(Some(dst.data.as_ptr()), peak_ptr);
    assert_eq!((dst.cols, dst.rows, dst.channels), (640, 640, 3));
    assert!((info.scale - 1.0).abs() < 1e-12);
    assert_eq!(info.pad_x, 0);
    assert_eq!(info.pad_y, 140);
    assert_eq!((info.resized_width, info.resized_height), (640, 360));
    assert_eq!(dst.at_bgr(0, 0), Some([114, 114, 114]));
    assert_eq!(dst.at_bgr(639, 639), Some([114, 114, 114]));

    println!(
        "\nletterbox_into -> 640x640 (pad=114): {:.3} ms\n  LetterboxInfo {{ scale: {:.4}, pad_x: {}, pad_y: {}, resized: {}x{}, src: {}x{} }}",
        lb_ms,
        info.scale,
        info.pad_x,
        info.pad_y,
        info.resized_width,
        info.resized_height,
        info.src_width,
        info.src_height
    );
    imgcodecs::imwrite(out_dir.join("letterbox_640x640.png"), &dst)?;

    // 4. Simulate a YOLO detection Rect in 640x640 letterbox space and invert it back
    //    into 640x360 source coordinates.
    let det_rect = Rect::new(
        (f64::from(target_rect.x) * info.scale).round() as i32 + info.pad_x,
        (f64::from(target_rect.y) * info.scale).round() as i32 + info.pad_y,
        (f64::from(target_rect.width) * info.scale).round() as i32,
        (f64::from(target_rect.height) * info.scale).round() as i32,
    );
    let det_center = (
        f64::from(det_rect.x) + f64::from(det_rect.width) * 0.5,
        f64::from(det_rect.y) + f64::from(det_rect.height) * 0.5,
    );

    let mapped_rect = info.map_rect_to_src(det_rect);
    let mapped_center = info.map_point_to_src(det_center.0, det_center.1);
    let expected_center = (
        f64::from(target_rect.x) + f64::from(target_rect.width) * 0.5,
        f64::from(target_rect.y) + f64::from(target_rect.height) * 0.5,
    );

    assert_eq!(
        mapped_rect, target_rect,
        "inverted letterbox Rect must match source ground-truth Rect"
    );
    assert!((mapped_center.0 - expected_center.0).abs() < 1e-9);
    assert!((mapped_center.1 - expected_center.1).abs() < 1e-9);

    // Verify padding-band coordinates clamp cleanly to the source image boundary.
    let clamped_top = info.map_point_to_src(320.0, 20.0);
    assert!((clamped_top.0 - 320.0).abs() < 1e-9);
    assert!(clamped_top.1.abs() < 1e-9);

    println!(
        "\nInverse projection checks (640x640 -> 640x360):\n  letterbox det_rect = ({}, {}, {}x{}), center = ({:.1}, {:.1})\n  mapped src_rect    = ({}, {}, {}x{}), center = ({:.1}, {:.1}) [EXACT MATCH]\n  padding clamp test = (320.0, 20.0) -> ({:.1}, {:.1})",
        det_rect.x,
        det_rect.y,
        det_rect.width,
        det_rect.height,
        det_center.0,
        det_center.1,
        mapped_rect.x,
        mapped_rect.y,
        mapped_rect.width,
        mapped_rect.height,
        mapped_center.0,
        mapped_center.1,
        clamped_top.0,
        clamped_top.1
    );

    // 5. Verify non-unity scale inverse mapping as well (960x540 -> 640x640, scale = 2/3).
    let mut lb_960 = Mat::empty();
    let info_960 = imgproc::letterbox_into(
        &upscaled_960,
        &mut lb_960,
        640,
        640,
        pad_color,
        Interpolation::Bilinear,
    )?;
    let target_960 = Rect::new(270, 135, 300, 210);
    let det_960 = Rect::new(
        (f64::from(target_960.x) * info_960.scale).round() as i32 + info_960.pad_x,
        (f64::from(target_960.y) * info_960.scale).round() as i32 + info_960.pad_y,
        (f64::from(target_960.width) * info_960.scale).round() as i32,
        (f64::from(target_960.height) * info_960.scale).round() as i32,
    );
    let recovered_960 = info_960.map_rect_to_src(det_960);
    assert!((recovered_960.x - target_960.x).abs() <= 1);
    assert!((recovered_960.y - target_960.y).abs() <= 1);
    assert!((recovered_960.width - target_960.width).abs() <= 1);
    assert!((recovered_960.height - target_960.height).abs() <= 1);
    println!(
        "  non-unity check (960x540 -> 640x640, scale={:.4}): recovered=({}, {}, {}x{}) vs truth=({}, {}, {}x{})",
        info_960.scale,
        recovered_960.x,
        recovered_960.y,
        recovered_960.width,
        recovered_960.height,
        target_960.x,
        target_960.y,
        target_960.width,
        target_960.height
    );

    // 6. Render detection overlay on both letterboxed and original source frames and save.
    draw_detection_overlay(
        &mut dst,
        det_rect,
        det_center,
        Scalar::new(0, 255, 0),
        "MODEL DET 640x640",
    );
    imgcodecs::imwrite(out_dir.join("letterbox_640x640_detection.png"), &dst)?;

    let mut src_projected = src.clone();
    draw_detection_overlay(
        &mut src_projected,
        mapped_rect,
        mapped_center,
        Scalar::new(255, 0, 255),
        "MAPPED TO SRC 640x360",
    );
    imgcodecs::imwrite(out_dir.join("source_640x360_projected.png"), &src_projected)?;

    println!(
        "\nAll resize & letterbox outputs saved to: {}/",
        out_dir.display()
    );
    Ok(())
}
