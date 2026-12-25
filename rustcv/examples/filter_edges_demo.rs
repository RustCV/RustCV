//! Hardware-free spatial filtering, edge detection, thresholding, CLAHE local contrast
//! enhancement, and false-color colormap demonstration.
//!
//! This example exercises the complete Sprint 3.2 `imgproc::filter` operator suite in
//! zero-allocation `*_into` mode sharing a single [`ScratchBuf`] workspace:
//! - [`rustcv::imgproc::gaussian_blur_into`] (`BlurKernel::Size3` and `BlurKernel::Size5`)
//! - [`rustcv::imgproc::box_blur_into`] (`ksize = 7`)
//! - [`rustcv::imgproc::sharpen_into`]
//! - [`rustcv::imgproc::cvt_color_into`] (`ColorConversionCode::BgrToGray`) -> [`rustcv::imgproc::sobel_into`]
//! - [`rustcv::imgproc::canny_into`] (`low = 40, high = 120`)
//! - [`rustcv::imgproc::threshold_into`] (`Binary(128)`, `Mean`, and `Otsu`)
//! - [`rustcv::imgproc::clahe_into`] (`clip_limit = 4.0, tile_grid_size = (8, 8)`) on a
//!   compressed low-contrast grayscale copy with before/after dynamic range verification
//! - [`rustcv::imgproc::apply_color_map_into`] (`ColorMap::Jet` and `ColorMap::Inferno`)
//!
//! All generated PNGs are saved to `target/example_outputs/filter_edges_demo/`.
//!
//! Run with:
//! ```bash
//! cargo run -p rustcv --example filter_edges_demo
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustcv::imgcodecs;
use rustcv::imgproc::{self, BlurKernel, ColorConversionCode, ColorMap, ThresholdType};
use rustcv::prelude::*;

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

/// Synthesize a `320x240` BGR scene combining:
/// - Upper-left: high-frequency micro-checkerboard and diagonal stripe texture.
/// - Upper-right: crisp high-contrast geometric shapes on a dark background.
/// - Bottom half: smooth low-contrast gradient with subtle embossed shapes.
fn build_filter_scene(width: i32, height: i32) -> Result<Mat> {
    let mut img = Mat::try_new(height, width, 3)?;
    let mid_x = width / 2;
    let mid_y = height / 2;

    for r in 0..height {
        let row = img.try_row_bytes_mut(r)?;
        let (pixels, _) = row.as_chunks_mut::<3>();
        for (c, px) in pixels.iter_mut().enumerate() {
            let x = c as i32;
            if r < mid_y && x < mid_x {
                // Quadrant 1: high-frequency alternating micro-texture.
                let fine_check = ((x / 3 + r / 3) % 2) == 0;
                let diag_stripe = ((x + r) % 7) == 0;
                let v = if diag_stripe {
                    240u8
                } else if fine_check {
                    185u8
                } else {
                    45u8
                };
                *px = [v, v.saturating_sub(15), v.saturating_sub(5)];
            } else if r < mid_y {
                // Quadrant 2: dark backdrop for crisp high-contrast shapes.
                *px = [24, 24, 30];
            } else {
                // Bottom half: low-contrast smooth gradient region.
                let gx = (x * 42) / width.max(1);
                let gy = ((r - mid_y) * 28) / (height - mid_y).max(1);
                let base = (92 + gx + gy) as u8;
                *px = [base, base.saturating_add(4), base.saturating_sub(4)];
            }
        }
    }

    // Crisp geometric shapes in upper-right quadrant (ideal for Sobel, Canny, Otsu).
    imgproc::rectangle(
        &mut img,
        Rect::new(mid_x + 18, 16, 62, 46),
        Scalar::new(240, 240, 240),
        -1,
    );
    imgproc::circle(
        &mut img,
        Point::new(width - 42, 46),
        24,
        Scalar::new(40, 220, 255),
        -1,
    );
    let triangle = [
        Point::new(mid_x + 26, mid_y - 12),
        Point::new(mid_x + 76, mid_y - 46),
        Point::new(mid_x + 126, mid_y - 12),
    ];
    imgproc::polylines(&mut img, &triangle, true, Scalar::new(80, 255, 120), 2);
    imgproc::line(
        &mut img,
        Point::new(mid_x + 92, 22),
        Point::new(width - 18, mid_y - 16),
        Scalar::new(255, 190, 60),
        2,
    );

    // Subtle low-contrast landmarks in the bottom gradient region.
    imgproc::rectangle(
        &mut img,
        Rect::new(28, mid_y + 24, 88, 66),
        Scalar::new(146, 150, 142),
        -1,
    );
    imgproc::circle(
        &mut img,
        Point::new(210, mid_y + 58),
        34,
        Scalar::new(102, 106, 98),
        -1,
    );
    imgproc::circle(
        &mut img,
        Point::new(210, mid_y + 58),
        16,
        Scalar::new(152, 156, 148),
        -1,
    );

    Ok(img)
}

/// Compress a 1-channel `U8` grayscale image into a narrow low-contrast band `[min_out..=max_out]`.
fn make_low_contrast_copy(gray: &Mat, min_out: u8, span_out: u8) -> Result<Mat> {
    let mut dst = Mat::try_new(gray.rows, gray.cols, 1)?;
    for r in 0..gray.rows {
        let src_row = gray.try_row_bytes(r)?;
        let dst_row = dst.try_row_bytes_mut(r)?;
        for (&s, d) in src_row.iter().zip(dst_row.iter_mut()) {
            let scaled = (u16::from(s) * u16::from(span_out) + 127) / 255;
            *d = min_out.saturating_add(scaled as u8);
        }
    }
    Ok(dst)
}

/// Compute `(min, max)` intensity values of a 1-channel `U8` image.
fn gray_min_max(mat: &Mat) -> Result<(u8, u8)> {
    let mut lo = u8::MAX;
    let mut hi = u8::MIN;
    for r in 0..mat.rows {
        for &px in mat.try_row_bytes(r)? {
            lo = lo.min(px);
            hi = hi.max(px);
        }
    }
    Ok((lo, hi))
}

/// Count nonzero (`255`) pixels in a binary 1-channel `U8` mask and verify strict `{0, 255}` values.
fn count_binary_foreground(mask: &Mat) -> Result<usize> {
    let mut fg = 0usize;
    for r in 0..mask.rows {
        for &px in mask.try_row_bytes(r)? {
            assert!(
                px == 0 || px == 255,
                "binary mask should contain only 0 or 255, found {px}"
            );
            if px == 255 {
                fg += 1;
            }
        }
    }
    Ok(fg)
}

fn main() -> Result<()> {
    println!("=== RustCV: Spatial Filters, Edges, Thresholds, CLAHE & Colormaps Demo ===");

    let out_dir = example_output_dir("filter_edges_demo");
    fs::create_dir_all(&out_dir)?;

    let width = 320;
    let height = 240;
    let total_pixels = (width as usize) * (height as usize);
    let src = build_filter_scene(width, height)?;
    imgcodecs::imwrite(out_dir.join("00_source_scene.png"), &src)?;
    println!(
        "Source scene: {}x{} BGR ({} pixels)",
        src.cols, src.rows, total_pixels
    );

    // Single shared ScratchBuf + reusable destination Mats across the entire pipeline.
    let mut scratch = ScratchBuf::new();
    let mut bgr_dst = Mat::empty();
    let mut gray = Mat::empty();
    let mut sobel_map = Mat::empty();
    let mut gray_dst = Mat::empty();
    let mut clahe_map = Mat::empty();
    let mut colormap_dst = Mat::empty();

    // 1. Separable Gaussian Blur (3x3 and 5x5).
    let t0 = Instant::now();
    imgproc::gaussian_blur_into(&src, &mut bgr_dst, BlurKernel::Size3, &mut scratch)?;
    let g3_ms = t0.elapsed().as_secs_f64() * 1e3;
    imgcodecs::imwrite(out_dir.join("01_gaussian_3x3.png"), &bgr_dst)?;
    println!(
        "  gaussian_blur_into (Size3): {:>6.3} ms | scratch cap={} B",
        g3_ms,
        scratch.capacity()
    );

    let t0 = Instant::now();
    imgproc::gaussian_blur_into(&src, &mut bgr_dst, BlurKernel::Size5, &mut scratch)?;
    let g5_ms = t0.elapsed().as_secs_f64() * 1e3;
    imgcodecs::imwrite(out_dir.join("02_gaussian_5x5.png"), &bgr_dst)?;
    println!(
        "  gaussian_blur_into (Size5): {:>6.3} ms | scratch cap={} B",
        g5_ms,
        scratch.capacity()
    );

    // 2. O(1) Sliding-Window Box Blur (ksize = 7).
    let t0 = Instant::now();
    imgproc::box_blur_into(&src, &mut bgr_dst, 7, &mut scratch)?;
    let box_ms = t0.elapsed().as_secs_f64() * 1e3;
    imgcodecs::imwrite(out_dir.join("03_box_blur_7x7.png"), &bgr_dst)?;
    println!(
        "  box_blur_into (ksize=7):    {:>6.3} ms | scratch cap={} B",
        box_ms,
        scratch.capacity()
    );

    // 3. 3x3 Laplacian Sharpening.
    let t0 = Instant::now();
    imgproc::sharpen_into(&src, &mut bgr_dst)?;
    let sharp_ms = t0.elapsed().as_secs_f64() * 1e3;
    imgcodecs::imwrite(out_dir.join("04_sharpen_3x3.png"), &bgr_dst)?;
    println!("  sharpen_into (3x3):         {:>6.3} ms", sharp_ms);

    // 4. BGR -> Grayscale -> 3x3 Sobel Edge Gradient Magnitude.
    let t0 = Instant::now();
    imgproc::cvt_color_into(&src, &mut gray, ColorConversionCode::BgrToGray)?;
    let gray_ms = t0.elapsed().as_secs_f64() * 1e3;
    imgcodecs::imwrite(out_dir.join("05_gray.png"), &gray)?;

    let t0 = Instant::now();
    imgproc::sobel_into(&gray, &mut sobel_map)?;
    let sobel_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (sobel_min, sobel_max) = gray_min_max(&sobel_map)?;
    assert!(
        sobel_max > 100,
        "Sobel should detect strong geometric edges"
    );
    imgcodecs::imwrite(out_dir.join("06_sobel_edges.png"), &sobel_map)?;
    println!(
        "  cvt_color (BgrToGray):      {:>6.3} ms | sobel_into: {:>6.3} ms (range {}..={})",
        gray_ms, sobel_ms, sobel_min, sobel_max
    );

    // 5. Four-Stage Canny Edge Detector (low = 40, high = 120).
    let t0 = Instant::now();
    imgproc::canny_into(&gray, &mut gray_dst, 40, 120, &mut scratch)?;
    let canny_ms = t0.elapsed().as_secs_f64() * 1e3;
    let edge_px = count_binary_foreground(&gray_dst)?;
    assert!(edge_px > 500, "Canny should extract crisp edges from scene");
    imgcodecs::imwrite(out_dir.join("07_canny_edges.png"), &gray_dst)?;
    println!(
        "  canny_into (40, 120):       {:>6.3} ms | edges={} px ({:.2}%) | scratch cap={} B",
        canny_ms,
        edge_px,
        (edge_px as f64) * 100.0 / (total_pixels as f64),
        scratch.capacity()
    );

    // 6. Thresholding: Binary(128), Mean, and Otsu (printing all 3 thresholds).
    let t0 = Instant::now();
    let t_bin = imgproc::threshold_into(&gray, &mut gray_dst, ThresholdType::Binary(128))?;
    let bin_ms = t0.elapsed().as_secs_f64() * 1e3;
    let fg_bin = count_binary_foreground(&gray_dst)?;
    imgcodecs::imwrite(out_dir.join("08_thresh_binary.png"), &gray_dst)?;

    let t0 = Instant::now();
    let t_mean = imgproc::threshold_into(&gray, &mut gray_dst, ThresholdType::Mean)?;
    let mean_ms = t0.elapsed().as_secs_f64() * 1e3;
    let fg_mean = count_binary_foreground(&gray_dst)?;
    imgcodecs::imwrite(out_dir.join("09_thresh_mean.png"), &gray_dst)?;

    let t0 = Instant::now();
    let t_otsu = imgproc::threshold_into(&gray, &mut gray_dst, ThresholdType::Otsu)?;
    let otsu_ms = t0.elapsed().as_secs_f64() * 1e3;
    let fg_otsu = count_binary_foreground(&gray_dst)?;
    imgcodecs::imwrite(out_dir.join("10_thresh_otsu.png"), &gray_dst)?;

    assert_eq!(t_bin, 128);
    println!(
        "  threshold_into:\n    Binary(128) -> thresh={:>3} ({:>5.2}% fg, {:.3} ms)\n    Mean        -> thresh={:>3} ({:>5.2}% fg, {:.3} ms)\n    Otsu        -> thresh={:>3} ({:>5.2}% fg, {:.3} ms)",
        t_bin,
        (fg_bin as f64) * 100.0 / (total_pixels as f64),
        bin_ms,
        t_mean,
        (fg_mean as f64) * 100.0 / (total_pixels as f64),
        mean_ms,
        t_otsu,
        (fg_otsu as f64) * 100.0 / (total_pixels as f64),
        otsu_ms
    );

    // 7. CLAHE local contrast enhancement on a low-contrast grayscale copy.
    let low_contrast = make_low_contrast_copy(&gray, 96, 36)?;
    let (lc_min, lc_max) = gray_min_max(&low_contrast)?;
    imgcodecs::imwrite(out_dir.join("11_low_contrast_input.png"), &low_contrast)?;

    let t0 = Instant::now();
    imgproc::clahe_into(&low_contrast, &mut clahe_map, 4.0, (8, 8), &mut scratch)?;
    let clahe_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (cl_min, cl_max) = gray_min_max(&clahe_map)?;
    let span_before = lc_max - lc_min;
    let span_after = cl_max - cl_min;
    assert!(
        span_after >= span_before.saturating_add(15),
        "CLAHE should expand low-contrast dynamic range ({span_before} -> {span_after})"
    );
    imgcodecs::imwrite(out_dir.join("12_clahe_enhanced.png"), &clahe_map)?;
    println!(
        "  clahe_into (clip=4.0, 8x8): {:>6.3} ms | dynamic range {}..={} (span {}) -> {}..={} (span {})",
        clahe_ms, lc_min, lc_max, span_before, cl_min, cl_max, span_after
    );

    // 8. False-color colormaps (Jet on Sobel edges, Inferno on CLAHE map).
    let t0 = Instant::now();
    imgproc::apply_color_map_into(&sobel_map, &mut colormap_dst, ColorMap::Jet)?;
    let jet_ms = t0.elapsed().as_secs_f64() * 1e3;
    imgcodecs::imwrite(out_dir.join("13_sobel_colormap_jet.png"), &colormap_dst)?;

    let cmap_ptr = colormap_dst.data.as_ptr();
    let t0 = Instant::now();
    imgproc::apply_color_map_into(&clahe_map, &mut colormap_dst, ColorMap::Inferno)?;
    let inferno_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(colormap_dst.data.as_ptr(), cmap_ptr);
    imgcodecs::imwrite(out_dir.join("14_clahe_colormap_inferno.png"), &colormap_dst)?;
    println!(
        "  apply_color_map_into:       Jet={:.3} ms (Sobel), Inferno={:.3} ms (CLAHE)",
        jet_ms, inferno_ms
    );

    // 9. Steady-state zero-allocation verification across the shared ScratchBuf.
    let peak_scratch_cap = scratch.capacity();
    let bgr_ptr = bgr_dst.data.as_ptr();
    let gray_ptr = gray_dst.data.as_ptr();
    let clahe_ptr = clahe_map.data.as_ptr();
    imgproc::gaussian_blur_into(&src, &mut bgr_dst, BlurKernel::Size5, &mut scratch)?;
    imgproc::box_blur_into(&src, &mut bgr_dst, 7, &mut scratch)?;
    imgproc::canny_into(&gray, &mut gray_dst, 40, 120, &mut scratch)?;
    imgproc::clahe_into(&low_contrast, &mut clahe_map, 4.0, (8, 8), &mut scratch)?;
    assert_eq!(scratch.capacity(), peak_scratch_cap);
    assert_eq!(bgr_dst.data.as_ptr(), bgr_ptr);
    assert_eq!(gray_dst.data.as_ptr(), gray_ptr);
    assert_eq!(clahe_map.data.as_ptr(), clahe_ptr);

    println!(
        "\nZero-allocation steady-state pass verified (shared ScratchBuf peak capacity = {} KiB).",
        peak_scratch_cap / 1024
    );
    println!("All filter & edge outputs saved to: {}/", out_dir.display());
    Ok(())
}
