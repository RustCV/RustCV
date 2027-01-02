//! RANSAC planar homography estimation (`find_homography` -> `warp_perspective_into`),
//! Brown-Conrady lens undistortion (`init_undistort_rectify_map_into` + `undistort_into`),
//! and template matching (`match_template_into` + `min_max_loc`) demonstration (hardware-free).
//!
//! Run with default or minimal core features:
//! ```bash
//! cargo run -p rustcv --example homography_undistort_demo
//! cargo run -p rustcv --no-default-features --example homography_undistort_demo
//! ```

use rustcv::imgproc::{
    find_homography, init_undistort_rectify_map_into, match_template_into, min_max_loc,
    undistort_into, warp_perspective_into, BorderMode, CameraIntrinsics, DistortionCoeffs,
    HomographyConfig, Interpolation, TemplateMatchMethod,
};
use rustcv::prelude::*;

fn main() -> Result<()> {
    println!("=== RustCV: RANSAC Homography, Lens Undistortion & Template Matching Demo ===");

    // 1. Estimate a 3x3 projective homography under 30% gross outliers via SplitMix64 RANSAC.
    let h_gt = [1.12, -0.14, 10.0, 0.09, 0.94, -4.5, 0.0003, -0.0002, 1.0];
    let project = |(x, y): (f64, f64)| -> (f64, f64) {
        let w = h_gt[6] * x + h_gt[7] * y + h_gt[8];
        (
            (h_gt[0] * x + h_gt[1] * y + h_gt[2]) / w,
            (h_gt[3] * x + h_gt[4] * y + h_gt[5]) / w,
        )
    };

    let mut src_pts = Vec::with_capacity(20);
    let mut dst_pts = Vec::with_capacity(20);
    for i in 0..20usize {
        let p = (
            6.0 + ((i % 5) as f64) * 20.0 + ((i / 5) as f64) * 2.5,
            8.0 + ((i / 5) as f64) * 18.0 + ((i % 3) as f64) * 2.0,
        );
        src_pts.push(p);
        let q = project(p);
        if matches!(i, 2 | 5 | 9 | 12 | 16 | 19) {
            // 6 gross outliers (30%)
            dst_pts.push((q.0 + 42.0, q.1 - 38.0));
        } else {
            dst_pts.push(q);
        }
    }

    let est = find_homography(&src_pts, &dst_pts, Some(HomographyConfig::default()))?;
    assert_eq!(est.inliers, 14);
    let max_err = est
        .matrix
        .iter()
        .zip(&h_gt)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-5);
    println!(
        "[1/3 Homography]   RANSAC found {}/{} inliers (max |H - H_gt| = {max_err:.2e})",
        est.inliers,
        src_pts.len()
    );

    // Plug estimated homography directly into `warp_perspective_into`.
    let mut img = Mat::try_new(64, 96, 3)?;
    for r in 0..64usize {
        let row = img.row_bytes_mut(r as i32);
        for c in 0..96usize {
            row[c * 3] = ((r * 3 + c * 5) % 256) as u8;
            row[c * 3 + 1] = ((r * 7 + c * 2) % 256) as u8;
            row[c * 3 + 2] = ((r * 2 + c * 9) % 256) as u8;
        }
    }
    let mut warped = Mat::empty();
    warp_perspective_into(
        &img,
        &mut warped,
        &est.matrix,
        96,
        64,
        Interpolation::Bilinear,
        BorderMode::Constant(Scalar::all(0)),
    )?;
    assert_eq!((warped.cols, warped.rows), (96, 64));

    // 2. Brown-Conrady radial + tangential lens undistortion with reusable maps.
    let k = CameraIntrinsics {
        fx: 110.0,
        fy: 110.0,
        cx: 48.0,
        cy: 32.0,
    };
    let dist = DistortionCoeffs {
        k1: -0.22,
        k2: 0.05,
        p1: 0.004,
        p2: -0.003,
        k3: 0.0,
    };
    let mut map_x = Mat::empty();
    let mut map_y = Mat::empty();
    let mut undistorted = Mat::empty();
    init_undistort_rectify_map_into(k, dist, None, 96, 64, &mut map_x, &mut map_y)?;
    undistort_into(
        &img,
        &mut undistorted,
        k,
        dist,
        None,
        Interpolation::Bilinear,
        BorderMode::Replicate,
        &mut map_x,
        &mut map_y,
    )?;
    println!(
        "[2/3 Undistort]    computed {}x{} Brown-Conrady remap (principal point -> ({:.1}, {:.1}))",
        undistorted.cols,
        undistorted.rows,
        map_x.at_f32(32, 48).unwrap(),
        map_y.at_f32(32, 48).unwrap()
    );

    // 3. Normalized cross-correlation template matching + `min_max_loc` peak localization.
    let mut tmpl = Mat::try_new(12, 16, 3)?;
    let (target_x, target_y) = (37usize, 21usize);
    for ty in 0..12usize {
        let src_row = img.row_bytes((target_y + ty) as i32);
        let dst_row = tmpl.row_bytes_mut(ty as i32);
        dst_row.copy_from_slice(&src_row[target_x * 3..(target_x + 16) * 3]);
    }
    let mut score_map = Mat::empty();
    let mut scratch = ScratchBuf::new();
    match_template_into(
        &img,
        &tmpl,
        &mut score_map,
        TemplateMatchMethod::CCoeffNormed,
        &mut scratch,
    )?;
    let mm = min_max_loc(&score_map)?;
    assert_eq!(mm.max_loc, Point::new(target_x as i32, target_y as i32));
    assert!((mm.max_val - 1.0).abs() < 1e-5);
    println!(
        "[3/3 Template]     CCoeffNormed peak = {:.6} at ({}, {}) (expected ({target_x}, {target_y}))",
        mm.max_val, mm.max_loc.x, mm.max_loc.y
    );

    println!("All homography, undistortion, and template matching checks passed!");
    Ok(())
}
