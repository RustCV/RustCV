//! Hardware-free geometric warping and lookup-table remapping demonstration.
//!
//! This example showcases:
//! - Generating a `320x240` checkerboard calibration target with colored coordinate axes
//!   and corner fiducial markers so geometric distortions are visually unmistakable.
//! - [`rustcv::imgproc::warp_affine_into`] with a `25°` rotation at `0.85` scale constructed
//!   via [`rustcv::imgproc::get_rotation_matrix_2d`], comparing [`BorderMode::Constant`] and
//!   [`BorderMode::Replicate`].
//! - [`rustcv::imgproc::warp_perspective_into`] applying an analytical projective keystone /
//!   bird's-eye homography with corner-projection accuracy verification.
//! - [`rustcv::imgproc::remap_into`] driven by synthesized single-channel `F32` lookup tables
//!   (`map_x`, `map_y`) modeling radial barrel lens distortion (`r' = r * (1 + k1 * r^2)`).
//! - Zero-allocation destination [`Mat`] reuse across all four geometric passes and PNG export
//!   to `target/example_outputs/warp_remap_demo/`.
//!
//! Run with:
//! ```bash
//! cargo run -p rustcv --example warp_remap_demo
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustcv::imgcodecs;
use rustcv::imgproc::{self, BorderMode, Interpolation};
use rustcv::prelude::*;

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

/// Generate a crisp `320x240` BGR checkerboard with a colored frame border, central
/// coordinate axes (`+X` red, `+Y` green), and distinct corner markers.
fn build_calibration_pattern(width: i32, height: i32) -> Result<Mat> {
    let mut img = Mat::try_new(height, width, 3)?;
    let tile = 20;

    for r in 0..height {
        let row = img.try_row_bytes_mut(r)?;
        let (pixels, _) = row.as_chunks_mut::<3>();
        let ty = r / tile;
        for (c, px) in pixels.iter_mut().enumerate() {
            let tx = (c as i32) / tile;
            if (tx + ty) % 2 == 0 {
                *px = [228, 228, 232];
            } else {
                *px = [42, 46, 56];
            }
        }
    }

    // Perimeter frame makes `BorderMode::Replicate` edge stretching visually unmistakable.
    imgproc::rectangle(
        &mut img,
        Rect::new(0, 0, width, height),
        Scalar::new(220, 180, 40),
        4,
    );

    // Distinct corner fiducials (BGR): top-left red, top-right green, bottom-left blue, bottom-right yellow.
    imgproc::circle(
        &mut img,
        Point::new(22, 22),
        10,
        Scalar::new(30, 30, 235),
        -1,
    );
    imgproc::circle(
        &mut img,
        Point::new(width - 23, 22),
        10,
        Scalar::new(40, 220, 40),
        -1,
    );
    imgproc::circle(
        &mut img,
        Point::new(22, height - 23),
        10,
        Scalar::new(235, 90, 30),
        -1,
    );
    imgproc::circle(
        &mut img,
        Point::new(width - 23, height - 23),
        10,
        Scalar::new(20, 225, 240),
        -1,
    );

    // Coordinate axes centered at (width / 2, height / 2).
    let cx = width / 2;
    let cy = height / 2;
    imgproc::line(
        &mut img,
        Point::new(cx, cy),
        Point::new(width - 28, cy),
        Scalar::new(20, 40, 245),
        3,
    );
    imgproc::line(
        &mut img,
        Point::new(cx, cy),
        Point::new(cx, height - 22),
        Scalar::new(40, 220, 50),
        3,
    );
    imgproc::circle(
        &mut img,
        Point::new(cx, cy),
        8,
        Scalar::new(240, 200, 30),
        -1,
    );
    imgproc::circle(&mut img, Point::new(cx, cy), 8, Scalar::new(20, 20, 20), 2);

    imgproc::put_text(
        &mut img,
        "+X",
        Point::new(width - 52, cy - 10),
        1.0,
        Scalar::new(20, 40, 245),
    );
    imgproc::put_text(
        &mut img,
        "+Y",
        Point::new(cx + 10, height - 18),
        1.0,
        Scalar::new(40, 220, 50),
    );
    imgproc::put_text(
        &mut img,
        "CALIB 320x240",
        Point::new(42, 30),
        1.0,
        Scalar::new(245, 245, 245),
    );

    Ok(img)
}

/// Construct an exact 3x3 forward projective homography mapping the full `[0, w] x [0, h]`
/// source canvas onto a symmetric keystone / bird's-eye trapezoid whose top edge spans
/// `w/2 +/- top_half_w` at `y = y_top` and bottom edge spans `w/2 +/- bot_half_w` at `y = y_bot`.
fn build_keystone_homography(
    w: f64,
    h: f64,
    top_half_w: f64,
    bot_half_w: f64,
    y_top: f64,
    y_bot: f64,
) -> [f64; 9] {
    let ratio = top_half_w / bot_half_w;
    let p = 1.0 - ratio;
    let half_w = 0.5 * w;
    let ky = (y_bot * ratio - y_top) / h;

    [
        2.0 * top_half_w / w,
        -half_w * p / h,
        half_w - top_half_w,
        0.0,
        ky,
        y_top,
        0.0,
        -p / h,
        1.0,
    ]
}

/// Apply a forward 3x3 homography to a 2D point `(x, y)`.
fn project_homography(h: &[f64; 9], x: f64, y: f64) -> (f64, f64) {
    let w = h[6] * x + h[7] * y + h[8];
    let px = (h[0] * x + h[1] * y + h[2]) / w;
    let py = (h[3] * x + h[4] * y + h[5]) / w;
    (px, py)
}

/// Synthesize single-channel `F32` backward-sampling lookup maps `(map_x, map_y)` for a smooth
/// radial barrel lens distortion model `r' = r * (1 + k1 * r^2)` around `(width/2, height/2)`.
fn build_barrel_distortion_maps(width: i32, height: i32, k1: f64) -> Result<(Mat, Mat)> {
    let mut map_x = Mat::try_new_with_type(height, width, 1, ElementType::F32)?;
    let mut map_y = Mat::try_new_with_type(height, width, 1, ElementType::F32)?;

    let cx = f64::from(width) * 0.5;
    let cy = f64::from(height) * 0.5;
    let max_r = cx.hypot(cy);

    for r in 0..height {
        let ny = (f64::from(r) - cy) / max_r;
        let mx_row = map_x.try_row_bytes_mut(r)?;
        let my_row = map_y.try_row_bytes_mut(r)?;
        let (mx_slots, _) = mx_row.as_chunks_mut::<4>();
        let (my_slots, _) = my_row.as_chunks_mut::<4>();

        for (c, (xs, ys)) in mx_slots.iter_mut().zip(my_slots.iter_mut()).enumerate() {
            let nx = (c as f64 - cx) / max_r;
            let r2 = nx * nx + ny * ny;
            // Backward mapping: r_src = r_dst * (1 + k1 * r_dst^2) with k1 > 0 yields barrel warp.
            let radial_scale = 1.0 + k1 * r2;
            let sx = (cx + nx * radial_scale * max_r) as f32;
            let sy = (cy + ny * radial_scale * max_r) as f32;
            *xs = sx.to_ne_bytes();
            *ys = sy.to_ne_bytes();
        }
    }

    Ok((map_x, map_y))
}

fn main() -> Result<()> {
    println!("=== RustCV: Geometric Warp & Remap Demo ===");

    let out_dir = example_output_dir("warp_remap_demo");
    fs::create_dir_all(&out_dir)?;

    // 1. Build 320x240 checkerboard + colored axis calibration target.
    let width = 320;
    let height = 240;
    let src = build_calibration_pattern(width, height)?;
    imgcodecs::imwrite(out_dir.join("source_checkerboard_320x240.png"), &src)?;
    println!(
        "Source pattern: {}x{} BGR checkerboard + axis markers",
        src.cols, src.rows
    );

    let mut dst = Mat::empty();

    // 2. Affine rotation (25 deg CCW at 0.85 scale) with BorderMode::Constant vs Replicate.
    let cx = f64::from(width) * 0.5;
    let cy = f64::from(height) * 0.5;
    let rot_mat = imgproc::get_rotation_matrix_2d(cx, cy, 25.0, 0.85);

    // Mathematical check: rotation center must be an exact fixed point of `rot_mat`.
    let mapped_cx = rot_mat[0] * cx + rot_mat[1] * cy + rot_mat[2];
    let mapped_cy = rot_mat[3] * cx + rot_mat[4] * cy + rot_mat[5];
    assert!((mapped_cx - cx).abs() < 1e-9);
    assert!((mapped_cy - cy).abs() < 1e-9);

    let border_fill = Scalar::new(45, 25, 18);
    let t0 = Instant::now();
    imgproc::warp_affine_into(
        &src,
        &mut dst,
        &rot_mat,
        width,
        height,
        Interpolation::Bilinear,
        BorderMode::Constant(border_fill),
    )?;
    let affine_const_ms = t0.elapsed().as_secs_f64() * 1e3;
    let dst_ptr = dst.data.as_ptr();
    assert_eq!(
        dst.at_bgr(0, 0),
        Some([border_fill.v0, border_fill.v1, border_fill.v2]),
        "corner outside rotated canvas should receive constant border color"
    );
    imgcodecs::imwrite(out_dir.join("warp_affine_rot25_constant.png"), &dst)?;
    println!(
        "  warp_affine_into (25 deg, 0.85x, Constant):  {:>6.3} ms | corner(0,0)={:?}",
        affine_const_ms,
        dst.at_bgr(0, 0)
    );

    let t0 = Instant::now();
    imgproc::warp_affine_into(
        &src,
        &mut dst,
        &rot_mat,
        width,
        height,
        Interpolation::Bilinear,
        BorderMode::Replicate,
    )?;
    let affine_rep_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        dst.data.as_ptr(),
        dst_ptr,
        "dst buffer reused without reallocation"
    );
    assert_ne!(
        dst.at_bgr(0, 0),
        Some([border_fill.v0, border_fill.v1, border_fill.v2]),
        "BorderMode::Replicate should clamp to edge pixels instead of constant fill"
    );
    imgcodecs::imwrite(out_dir.join("warp_affine_rot25_replicate.png"), &dst)?;
    println!(
        "  warp_affine_into (25 deg, 0.85x, Replicate): {:>6.3} ms | corner(0,0)={:?} (reused buf)",
        affine_rep_ms,
        dst.at_bgr(0, 0)
    );

    // 3. Projective perspective warp (bird's-eye / keystone tilt).
    let homography = build_keystone_homography(
        f64::from(width),
        f64::from(height),
        95.0,
        148.0,
        22.0,
        226.0,
    );
    let expected_corners = [
        ((0.0, 0.0), (65.0, 22.0)),
        ((320.0, 0.0), (255.0, 22.0)),
        ((320.0, 240.0), (308.0, 226.0)),
        ((0.0, 240.0), (12.0, 226.0)),
    ];
    for ((sx, sy), (ex, ey)) in expected_corners {
        let (px, py) = project_homography(&homography, sx, sy);
        assert!((px - ex).abs() < 1e-9 && (py - ey).abs() < 1e-9);
    }

    let t0 = Instant::now();
    imgproc::warp_perspective_into(
        &src,
        &mut dst,
        &homography,
        width,
        height,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::new(28, 22, 18)),
    )?;
    let persp_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(dst.data.as_ptr(), dst_ptr);
    imgcodecs::imwrite(out_dir.join("warp_perspective_keystone.png"), &dst)?;
    println!(
        "  warp_perspective_into (keystone tilt):       {:>6.3} ms | corners verified (<1e-9 px)",
        persp_ms
    );

    // 4. General lookup-table remapping: smooth radial barrel lens distortion model.
    let k1 = 0.35;
    let (map_x, map_y) = build_barrel_distortion_maps(width, height, k1)?;

    // Optical center (160, 120) has r = 0 and must map identically onto itself.
    let center_mx = map_x.at_f32(height / 2, width / 2).unwrap_or(f32::NAN);
    let center_my = map_y.at_f32(height / 2, width / 2).unwrap_or(f32::NAN);
    assert!((f64::from(center_mx) - cx).abs() < 1e-5);
    assert!((f64::from(center_my) - cy).abs() < 1e-5);

    let barrel_border = Scalar::new(20, 20, 26);
    let t0 = Instant::now();
    imgproc::remap_into(
        &src,
        &mut dst,
        &map_x,
        &map_y,
        Interpolation::Bilinear,
        BorderMode::Constant(barrel_border),
    )?;
    let remap_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(dst.data.as_ptr(), dst_ptr);
    assert_eq!(
        dst.at_bgr(height / 2, width / 2),
        src.at_bgr(height / 2, width / 2),
        "optical center pixel must remain invariant under radial distortion"
    );
    assert_eq!(
        dst.at_bgr(0, 0),
        Some([barrel_border.v0, barrel_border.v1, barrel_border.v2]),
        "barrel distortion pulls corners inward past source bounds"
    );
    imgcodecs::imwrite(out_dir.join("remap_barrel_distortion.png"), &dst)?;
    println!(
        "  remap_into (barrel distortion k1={:.2}):      {:>6.3} ms | optical center ({:.1}, {:.1}) invariant",
        k1, remap_ms, center_mx, center_my
    );

    println!(
        "\nZero-allocation dst reuse verified across all 4 transforms (capacity={} B).",
        dst.data.capacity()
    );
    println!("All warp & remap outputs saved to: {}/", out_dir.display());
    Ok(())
}
