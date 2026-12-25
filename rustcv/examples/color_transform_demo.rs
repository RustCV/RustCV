//! Color space conversions (`cvt_color_into`), flips (`flip_into`), and 90-degree rotations
//! (`rotate_into`) with zero-allocation steady-state buffer reuse.
//!
//! Generates a crisp `320x240` synthetic BGR test pattern combining calibrated color bars in the
//! upper half with a smooth 2D color gradient in the lower half, then exercises:
//! - All 7 [`ColorConversionCode`] variants (`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`,
//!   `BgrToHsv`, `BgraToBgr`, `BgrToBgra`) via [`imgproc::cvt_color_into`].
//! - All 3 [`FlipCode`] variants (`Horizontal`, `Vertical`, `Both`) via [`imgproc::flip_into`].
//! - All 3 [`RotateCode`] variants (`Rotate90Cw`, `Rotate180`, `Rotate90Ccw`) via
//!   [`imgproc::rotate_into`].
//! - Steady-state allocation reuse verification (pointer/capacity stability + latency/throughput
//!   benchmark via [`TickMeter`]).
//!
//! Output PNG visualizations are saved under `target/example_outputs/color_transform_demo/`.
//!
//! Run with:
//! ```bash
//! cargo run -p rustcv --example color_transform_demo
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustcv::imgcodecs::imwrite;
use rustcv::imgproc::{
    cvt_color_into, flip_into, rotate_into, ColorConversionCode, FlipCode, RotateCode,
};
use rustcv::prelude::*;

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

/// Build a 320x240 BGR24 test pattern:
/// - Upper half (y < 120): 8 calibrated color bars (White, Yellow, Cyan, Green, Magenta, Red, Blue, Black)
///   plus a small asymmetric top-left registration square so flips/rotations are immediately obvious.
/// - Lower half (y >= 120): smooth 2D BGR gradient.
fn build_test_pattern(width: i32, height: i32) -> Result<Mat> {
    let mut bgr = Mat::try_new(height, width, 3)?;
    let bars: [[u8; 3]; 8] = [
        [240, 240, 240], // White
        [0, 255, 255],   // Yellow
        [255, 255, 0],   // Cyan
        [0, 255, 0],     // Green
        [255, 0, 255],   // Magenta
        [0, 0, 255],     // Red
        [255, 0, 0],     // Blue
        [20, 20, 20],    // Near-black
    ];

    let mid_y = height / 2;
    let bar_w = (width / 8).max(1);

    for y in 0..height {
        for x in 0..width {
            let px = if y < mid_y {
                // Small asymmetric top-left orange marker inside the white bar for orientation checks.
                if (6..26).contains(&x) && (6..26).contains(&y) {
                    [20, 140, 255]
                } else {
                    let idx = ((x / bar_w) as usize).min(bars.len() - 1);
                    bars[idx]
                }
            } else {
                let u = x as f32 / (width - 1).max(1) as f32;
                let v = (y - mid_y) as f32 / (height - mid_y - 1).max(1) as f32;
                let r = ((1.0 - u) * 255.0) as u8;
                let g = (v * 255.0) as u8;
                let b = (u * 255.0) as u8;
                [b, g, r]
            };
            if let Some(dst) = bgr.at_bgr_mut(y, x) {
                dst.copy_from_slice(&px);
            }
        }
    }
    Ok(bgr)
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let out_dir = example_output_dir("color_transform_demo");
    fs::create_dir_all(&out_dir)?;

    println!("=== RustCV: Color Conversions, Flips & Rotations Demo ===");
    println!("Output directory: {}\n", out_dir.display());

    let src = build_test_pattern(320, 240)?;
    imwrite(out_dir.join("01_original_bgr.png"), &src)?;
    println!(
        "Source pattern: {}x{}x{} ({} bytes)\n",
        src.cols,
        src.rows,
        src.channels,
        src.data.len()
    );

    // -------------------------------------------------------------------------
    // 1. All 7 ColorConversionCode variants using cvt_color_into
    // -------------------------------------------------------------------------
    println!("[1/4] All 7 ColorConversionCode variants (via cvt_color_into)");

    let mut rgb = Mat::empty();
    let mut bgr_roundtrip = Mat::empty();
    let mut gray = Mat::empty();
    let mut gray_bgr = Mat::empty();
    let mut hsv = Mat::empty();
    let mut bgra = Mat::empty();
    let mut bgr_from_bgra = Mat::empty();

    cvt_color_into(&src, &mut rgb, ColorConversionCode::BgrToRgb)?;
    cvt_color_into(&rgb, &mut bgr_roundtrip, ColorConversionCode::RgbToBgr)?;
    assert_eq!(bgr_roundtrip.data, src.data);

    cvt_color_into(&src, &mut gray, ColorConversionCode::BgrToGray)?;
    cvt_color_into(&gray, &mut gray_bgr, ColorConversionCode::GrayToBgr)?;
    assert_eq!(gray.channels, 1);
    assert_eq!(gray_bgr.channels, 3);
    // Spot-check BT.601 luma on pure Green bar (x=140, y=60) and pure Red bar (x=220, y=60).
    let green_y = gray.row_bytes(60)[140];
    let red_y = gray.row_bytes(60)[220];
    assert_eq!(green_y, 149);
    assert_eq!(red_y, 77);
    assert_eq!(gray_bgr.at_bgr(60, 140), Some([green_y, green_y, green_y]));

    cvt_color_into(&src, &mut hsv, ColorConversionCode::BgrToHsv)?;
    // Verify OpenCV 8-bit HSV ranges: Green bar -> H=60, Red bar -> H=0, Blue bar (x=260) -> H=120.
    let hsv_green = hsv.at_bgr(60, 140).unwrap_or([255, 0, 0]);
    let hsv_red = hsv.at_bgr(60, 220).unwrap_or([255, 0, 0]);
    let hsv_blue = hsv.at_bgr(60, 260).unwrap_or([255, 0, 0]);
    assert_eq!(hsv_green, [60, 255, 255]);
    assert_eq!(hsv_red, [0, 255, 255]);
    assert_eq!(hsv_blue, [120, 255, 255]);

    cvt_color_into(&src, &mut bgra, ColorConversionCode::BgrToBgra)?;
    assert_eq!(bgra.channels, 4);
    assert_eq!(bgra.row_bytes(0)[3], 255);
    cvt_color_into(&bgra, &mut bgr_from_bgra, ColorConversionCode::BgraToBgr)?;
    assert_eq!(bgr_from_bgra.data, src.data);

    imwrite(out_dir.join("02_gray.png"), &gray)?;
    imwrite(out_dir.join("03_hsv.png"), &hsv)?;

    println!(
        "  1. BgrToRgb  -> {}x{}x{} (sample marker BGR {:?} -> RGB {:?})",
        rgb.cols,
        rgb.rows,
        rgb.channels,
        src.at_bgr(10, 10).unwrap_or([0; 3]),
        rgb.at_bgr(10, 10).unwrap_or([0; 3])
    );
    println!(
        "  2. RgbToBgr  -> {}x{}x{} (lossless round-trip verified)",
        bgr_roundtrip.cols, bgr_roundtrip.rows, bgr_roundtrip.channels
    );
    println!(
        "  3. BgrToGray -> {}x{}x{} (BT.601 luma: Green={}, Red={})",
        gray.cols, gray.rows, gray.channels, green_y, red_y
    );
    println!(
        "  4. GrayToBgr -> {}x{}x{} (replicated [Y,Y,Y] verified)",
        gray_bgr.cols, gray_bgr.rows, gray_bgr.channels
    );
    println!(
        "  5. BgrToHsv  -> {}x{}x{} (OpenCV H: Red={}, Green={}, Blue={})",
        hsv.cols, hsv.rows, hsv.channels, hsv_red[0], hsv_green[0], hsv_blue[0]
    );
    println!(
        "  6. BgrToBgra -> {}x{}x{} (opaque alpha=255 appended)",
        bgra.cols, bgra.rows, bgra.channels
    );
    println!(
        "  7. BgraToBgr -> {}x{}x{} (exact round-trip verified)\n",
        bgr_from_bgra.cols, bgr_from_bgra.rows, bgr_from_bgra.channels
    );

    // -------------------------------------------------------------------------
    // 2. All 3 FlipCode variants using flip_into
    // -------------------------------------------------------------------------
    println!("[2/4] All 3 FlipCode variants (via flip_into)");
    let mut flipped_h = Mat::empty();
    let mut flipped_v = Mat::empty();
    let mut flipped_both = Mat::empty();
    let mut check_buf = Mat::empty();

    flip_into(&src, &mut flipped_h, FlipCode::Horizontal)?;
    flip_into(&src, &mut flipped_v, FlipCode::Vertical)?;
    flip_into(&src, &mut flipped_both, FlipCode::Both)?;

    // Double horizontal flip returns the exact original.
    flip_into(&flipped_h, &mut check_buf, FlipCode::Horizontal)?;
    assert_eq!(check_buf.data, src.data);
    assert_eq!(flipped_h.at_bgr(10, src.cols - 1 - 10), src.at_bgr(10, 10));
    assert_eq!(flipped_v.at_bgr(src.rows - 1 - 10, 10), src.at_bgr(10, 10));

    imwrite(out_dir.join("04_flipped_horizontal.png"), &flipped_h)?;
    imwrite(out_dir.join("05_flipped_vertical.png"), &flipped_v)?;

    println!(
        "  Horizontal -> {}x{}x{} (double-flip identity verified)",
        flipped_h.cols, flipped_h.rows, flipped_h.channels
    );
    println!(
        "  Vertical   -> {}x{}x{} (top/bottom mirror verified)",
        flipped_v.cols, flipped_v.rows, flipped_v.channels
    );
    println!(
        "  Both       -> {}x{}x{} (dual-axis mirror verified)\n",
        flipped_both.cols, flipped_both.rows, flipped_both.channels
    );

    // -------------------------------------------------------------------------
    // 3. All 3 RotateCode variants using rotate_into
    // -------------------------------------------------------------------------
    println!("[3/4] All 3 RotateCode variants (via rotate_into)");
    let mut rot_cw = Mat::empty();
    let mut rot_180 = Mat::empty();
    let mut rot_ccw = Mat::empty();

    rotate_into(&src, &mut rot_cw, RotateCode::Rotate90Cw)?;
    rotate_into(&src, &mut rot_180, RotateCode::Rotate180)?;
    rotate_into(&src, &mut rot_ccw, RotateCode::Rotate90Ccw)?;

    assert_eq!((rot_cw.cols, rot_cw.rows), (240, 320));
    assert_eq!((rot_180.cols, rot_180.rows), (320, 240));
    assert_eq!((rot_ccw.cols, rot_ccw.rows), (240, 320));
    assert_eq!(rot_180.data, flipped_both.data);

    // 90 CW followed by 90 CCW returns the exact original.
    rotate_into(&rot_cw, &mut check_buf, RotateCode::Rotate90Ccw)?;
    assert_eq!((check_buf.cols, check_buf.rows), (src.cols, src.rows));
    assert_eq!(check_buf.data, src.data);

    imwrite(out_dir.join("06_rotated_90cw.png"), &rot_cw)?;
    imwrite(out_dir.join("07_rotated_90ccw.png"), &rot_ccw)?;

    println!(
        "  Rotate90Cw  -> {}x{}x{} (dimensions transposed)",
        rot_cw.cols, rot_cw.rows, rot_cw.channels
    );
    println!(
        "  Rotate180   -> {}x{}x{} (matches FlipCode::Both)",
        rot_180.cols, rot_180.rows, rot_180.channels
    );
    println!(
        "  Rotate90Ccw -> {}x{}x{} (CW + CCW == identity verified)\n",
        rot_ccw.cols, rot_ccw.rows, rot_ccw.channels
    );

    // -------------------------------------------------------------------------
    // 4. Steady-state zero-allocation reuse benchmark (TickMeter)
    // -------------------------------------------------------------------------
    println!("[4/4] Steady-state zero-allocation buffer reuse latency (320x240 BGR)");

    let mut reusable = Mat::empty();
    // Pre-warm with the largest target layout (4-channel BGRA = 320*240*4 bytes) so all
    // subsequent 1ch/3ch/4ch conversions, flips, and 90° rotations share one allocation.
    cvt_color_into(&src, &mut reusable, ColorConversionCode::BgrToBgra)?;
    let stable_ptr = reusable.data.as_ptr();
    let stable_cap = reusable.data.capacity();

    let iters = 60u64;
    bench_reuse(
        "cvt_color(BgrToGray)",
        &mut reusable,
        stable_ptr,
        stable_cap,
        iters,
        |dst| cvt_color_into(&src, dst, ColorConversionCode::BgrToGray),
    )?;
    bench_reuse(
        "cvt_color(BgrToHsv)",
        &mut reusable,
        stable_ptr,
        stable_cap,
        iters,
        |dst| cvt_color_into(&src, dst, ColorConversionCode::BgrToHsv),
    )?;
    bench_reuse(
        "flip(Horizontal)",
        &mut reusable,
        stable_ptr,
        stable_cap,
        iters,
        |dst| flip_into(&src, dst, FlipCode::Horizontal),
    )?;
    bench_reuse(
        "rotate(Rotate90Cw)",
        &mut reusable,
        stable_ptr,
        stable_cap,
        iters,
        |dst| rotate_into(&src, dst, RotateCode::Rotate90Cw),
    )?;

    println!(
        "\nSaved 7 visualizations to {}/ and passed all checks in {:.2} ms.",
        out_dir.display(),
        total_start.elapsed().as_secs_f64() * 1_000.0
    );
    Ok(())
}

fn bench_reuse<F>(
    name: &str,
    dst: &mut Mat,
    expected_ptr: *const u8,
    expected_cap: usize,
    iters: u64,
    mut op: F,
) -> Result<()>
where
    F: FnMut(&mut Mat) -> Result<()>,
{
    let mut tm = TickMeter::new();
    let t0 = Instant::now();
    for _ in 0..iters {
        tm.start();
        op(dst)?;
        tm.stop();
        assert_eq!(dst.data.as_ptr(), expected_ptr);
        assert_eq!(dst.data.capacity(), expected_cap);
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
    println!(
        "  {name:<20} avg={avg_us:7.1} us | {:7.0} fps | ptr={expected_ptr:p} (0 reallocs)",
        tm.get_fps()
    );
    Ok(())
}
