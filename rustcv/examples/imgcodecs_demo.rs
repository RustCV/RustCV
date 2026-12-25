//! Hardened image codecs (`imencode`, `imdecode`, `imwrite`, `imread`, EXIF orientation, and
//! decompression-bomb limits) demonstration.
//!
//! Generates synthetic 1-channel grayscale, stride-padded 3-channel BGR, and 4-channel BGRA
//! images purely in memory—requiring no external asset files or camera hardware—and demonstrates:
//! - In-memory [`imgcodecs::imencode`] / [`imgcodecs::imdecode`] across [`ImageFormat::Png`],
//!   [`ImageFormat::Jpeg`], and [`ImageFormat::Bmp`], asserting byte-exact lossless parity for
//!   PNG and BMP even from padded-stride source matrices.
//! - Disk round-trips via [`imgcodecs::imwrite`], [`imgcodecs::imread`], and
//!   [`imgcodecs::imread_with_mode`] across [`ImreadMode::Grayscale`], [`ImreadMode::Color`], and
//!   [`ImreadMode::Unchanged`].
//! - Automatic EXIF orientation handling by injecting a minimal TIFF Orientation=6 (Rotate 90° CW)
//!   APP1 segment into a JPEG buffer and verifying auto-rotated portrait dimensions and corners.
//! - Decompression-bomb defense via [`ImageDecodeLimits`] with
//!   [`imgcodecs::imdecode_with_limits`] and [`imgcodecs::imread_with_limits`] rejecting oversized
//!   dimensions, excessive allocation budgets, and post-EXIF dimension violations with
//!   [`RustCvError::MemoryLimitExceeded`].
//!
//! Generated output files are written under `target/example_outputs/imgcodecs_demo/`.
//!
//! Run with:
//! ```bash
//! cargo run -p rustcv --example imgcodecs_demo
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustcv::imgcodecs::{
    self, imdecode, imdecode_with_limits, imencode, imread, imread_with_limits, imread_with_mode,
    imwrite, ImageDecodeLimits, ImageFormat, ImreadMode,
};
use rustcv::prelude::*;

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

fn make_synthetic_gray(rows: i32, cols: i32) -> Result<Mat> {
    let mut gray = Mat::try_new(rows, cols, 1)?;
    for y in 0..rows {
        let row = gray.try_row_bytes_mut(y)?;
        for x in 0..cols {
            let checker = if ((x / 16) + (y / 16)) % 2 == 0 {
                40
            } else {
                0
            };
            let grad = ((x * 200) / (cols - 1).max(1)) as u8;
            row[x as usize] = grad.saturating_add(checker);
        }
    }
    Ok(gray)
}

/// Build a 3-channel BGR24 image backed by a DMA-padded row stride (`step > cols * 3`).
fn make_strided_bgr(rows: i32, cols: i32, pad_bytes: usize) -> Result<Mat> {
    let step = (cols as usize) * 3 + pad_bytes;
    let mut raw = vec![0xAAu8; (rows as usize) * step];
    for y in 0..rows {
        let row_start = (y as usize) * step;
        for x in 0..cols {
            let off = row_start + (x as usize) * 3;
            let b = ((x * 255) / (cols - 1).max(1)) as u8;
            let g = ((y * 255) / (rows - 1).max(1)) as u8;
            let band = (((x + y) / 24) % 2) as u8 * 90;
            let r = 255u8.saturating_sub(b / 2).saturating_sub(band);
            raw[off] = b;
            raw[off + 1] = g;
            raw[off + 2] = r;
        }
    }
    Mat::from_raw_parts(raw, rows, cols, step, 3, ElementType::U8)
}

/// Build a 4-channel BGRA32 image with vivid color bars and a vertical alpha ramp.
fn make_synthetic_bgra(rows: i32, cols: i32) -> Result<Mat> {
    let mut bgra = Mat::try_new(rows, cols, 4)?;
    let palette: [[u8; 3]; 4] = [
        [230, 80, 40],  // Azure
        [60, 210, 70],  // Green
        [40, 170, 245], // Orange
        [210, 70, 200], // Magenta
    ];
    for y in 0..rows {
        let row = bgra.try_row_bytes_mut(y)?;
        let alpha = ((y * 255) / (rows - 1).max(1)) as u8;
        for x in 0..cols {
            let bar = ((x as usize) * palette.len() / (cols as usize)).min(palette.len() - 1);
            let [b, g, r] = palette[bar];
            let off = (x as usize) * 4;
            row[off..off + 4].copy_from_slice(&[b, g, r, alpha]);
        }
    }
    Ok(bgra)
}

/// Build a 160x80 landscape four-quadrant image (TL=Red, TR=Green, BL=Blue, BR=Yellow).
fn make_quadrant_landscape() -> Result<Mat> {
    let mut mat = Mat::try_new(80, 160, 3)?;
    for y in 0..mat.rows {
        for x in 0..mat.cols {
            let bgr = match (y < 40, x < 80) {
                (true, true) => [20, 20, 235],    // TL: Red
                (true, false) => [20, 225, 30],   // TR: Green
                (false, true) => [235, 30, 20],   // BL: Blue
                (false, false) => [20, 230, 235], // BR: Yellow
            };
            if let Some(px) = mat.at_bgr_mut(y, x) {
                px.copy_from_slice(&bgr);
            }
        }
    }
    Ok(mat)
}

/// Inject a minimal valid APP1 EXIF segment carrying TIFF Orientation (`1..=8`) right after SOI.
fn inject_exif_orientation(jpeg: &[u8], orientation: u8) -> Vec<u8> {
    assert!(jpeg.starts_with(&[0xFF, 0xD8]), "expected JPEG SOI header");
    let app1_exif: [u8; 36] = [
        0xFF,
        0xE1, // APP1 marker
        0x00,
        0x22, // Length = 34 bytes (includes these 2 bytes)
        b'E',
        b'x',
        b'i',
        b'f',
        0x00,
        0x00, // EXIF header
        b'I',
        b'I',
        0x2A,
        0x00,
        0x08,
        0x00,
        0x00,
        0x00, // Little-endian TIFF header
        0x01,
        0x00, // 1 IFD0 entry
        0x12,
        0x01, // Tag 0x0112 (Orientation)
        0x03,
        0x00, // Type SHORT
        0x01,
        0x00,
        0x00,
        0x00, // Count = 1
        orientation,
        0x00,
        0x00,
        0x00, // Value = orientation
        0x00,
        0x00,
        0x00,
        0x00, // Next IFD offset = 0
    ];
    let mut out = Vec::with_capacity(jpeg.len() + app1_exif.len());
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&app1_exif);
    out.extend_from_slice(&jpeg[2..]);
    out
}

fn assert_mats_pixel_equal(expected: &Mat, actual: &Mat) {
    assert_eq!(
        (
            expected.rows,
            expected.cols,
            expected.channels,
            expected.elem_type
        ),
        (actual.rows, actual.cols, actual.channels, actual.elem_type)
    );
    for y in 0..expected.rows {
        assert_eq!(
            expected.row_bytes(y),
            actual.row_bytes(y),
            "pixel mismatch on row {y}"
        );
    }
}

fn mean_abs_diff(a: &Mat, b: &Mat) -> f64 {
    assert_eq!((a.rows, a.cols, a.channels), (b.rows, b.cols, b.channels));
    let mut sum = 0u64;
    let mut count = 0u64;
    for y in 0..a.rows {
        for (&pa, &pb) in a.row_bytes(y).iter().zip(b.row_bytes(y).iter()) {
            sum += u64::from(pa.abs_diff(pb));
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let out_dir = example_output_dir("imgcodecs_demo");
    fs::create_dir_all(&out_dir)?;

    println!("=== RustCV: Image Codecs, EXIF & Safety Limits Demo ===");
    println!("Output directory: {}\n", out_dir.display());

    // -------------------------------------------------------------------------
    // 1. Synthesize 1ch Grayscale, strided 3ch BGR, and 4ch BGRA test images
    // -------------------------------------------------------------------------
    println!("[1/5] Generating synthetic 1ch gray, padded-stride 3ch BGR, and 4ch BGRA images");
    let gray = make_synthetic_gray(128, 160)?;
    let bgr_strided = make_strided_bgr(128, 192, 32)?;
    let bgra = make_synthetic_bgra(128, 160)?;
    assert!(!bgr_strided.is_continuous());

    println!(
        "  Grayscale    : {}x{}x1 (step={} B, continuous={})",
        gray.cols,
        gray.rows,
        gray.step,
        gray.is_continuous()
    );
    println!(
        "  Strided BGR  : {}x{}x3 (row_width={} B, step={} B, continuous={})",
        bgr_strided.cols,
        bgr_strided.rows,
        bgr_strided.row_byte_width(),
        bgr_strided.step,
        bgr_strided.is_continuous()
    );
    println!(
        "  Alpha BGRA   : {}x{}x4 (step={} B, continuous={})\n",
        bgra.cols,
        bgra.rows,
        bgra.step,
        bgra.is_continuous()
    );

    // -------------------------------------------------------------------------
    // 2. In-memory imencode / imdecode (PNG, JPEG, BMP)
    // -------------------------------------------------------------------------
    println!("[2/5] In-memory imencode / imdecode round-trips (PNG, JPEG, BMP)");
    let raw_bgr_bytes = (bgr_strided.rows as usize) * bgr_strided.row_byte_width();

    let t_png = Instant::now();
    let png_bytes = imencode(ImageFormat::Png, &bgr_strided)?;
    let png_decoded = imdecode(&png_bytes, ImreadMode::Color)?;
    let png_ms = t_png.elapsed().as_secs_f64() * 1_000.0;
    assert_mats_pixel_equal(&bgr_strided, &png_decoded);
    assert!(png_decoded.is_continuous());
    println!(
        "  PNG  (BGR strided) : {} B ({:.1}% of raw), lossless=exact, round-trip={:.2} ms",
        png_bytes.len(),
        100.0 * png_bytes.len() as f64 / raw_bgr_bytes as f64,
        png_ms
    );

    let t_bmp = Instant::now();
    let bmp_bytes = imencode(ImageFormat::Bmp, &bgr_strided)?;
    let bmp_decoded = imdecode(&bmp_bytes, ImreadMode::Color)?;
    let bmp_ms = t_bmp.elapsed().as_secs_f64() * 1_000.0;
    assert_mats_pixel_equal(&bgr_strided, &bmp_decoded);
    println!(
        "  BMP  (BGR strided) : {} B ({:.1}% of raw), lossless=exact, round-trip={:.2} ms",
        bmp_bytes.len(),
        100.0 * bmp_bytes.len() as f64 / raw_bgr_bytes as f64,
        bmp_ms
    );

    let t_jpg = Instant::now();
    let jpg_bytes = imencode(ImageFormat::Jpeg, &bgr_strided)?;
    let jpg_decoded = imdecode(&jpg_bytes, ImreadMode::Color)?;
    let jpg_ms = t_jpg.elapsed().as_secs_f64() * 1_000.0;
    let jpg_mae = mean_abs_diff(&bgr_strided, &jpg_decoded);
    assert!(jpg_mae < 6.0, "unexpectedly high JPEG MAE: {jpg_mae:.2}");
    println!(
        "  JPEG (BGR strided) : {} B ({:.1}% of raw), lossy MAE={:.2}, round-trip={:.2} ms",
        jpg_bytes.len(),
        100.0 * jpg_bytes.len() as f64 / raw_bgr_bytes as f64,
        jpg_mae,
        jpg_ms
    );

    // Also verify lossless PNG/BMP for 1ch grayscale and 4ch BGRA in memory.
    let gray_png = imencode(ImageFormat::Png, &gray)?;
    let gray_dec = imdecode(&gray_png, ImreadMode::Unchanged)?;
    assert_mats_pixel_equal(&gray, &gray_dec);

    let bgra_png = imencode(ImageFormat::Png, &bgra)?;
    let bgra_dec = imdecode(&bgra_png, ImreadMode::Unchanged)?;
    assert_mats_pixel_equal(&bgra, &bgra_dec);

    let bgra_bmp = imencode(ImageFormat::Bmp, &bgra)?;
    let bgra_bmp_dec = imdecode(&bgra_bmp, ImreadMode::Unchanged)?;
    assert_mats_pixel_equal(&bgra, &bgra_bmp_dec);
    println!("  PNG/BMP 1ch & 4ch  : lossless parity verified (including alpha channel)\n");

    // -------------------------------------------------------------------------
    // 3. Disk imwrite / imread / imread_with_mode
    // -------------------------------------------------------------------------
    println!("[3/5] Disk imwrite, imread, and imread_with_mode");
    let path_gray = out_dir.join("synthetic_gray.png");
    let path_bgr_png = out_dir.join("synthetic_bgr_strided.png");
    let path_bgr_jpg = out_dir.join("synthetic_bgr_strided.jpg");
    let path_bgr_bmp = out_dir.join("synthetic_bgr_strided.bmp");
    let path_bgra_png = out_dir.join("synthetic_bgra_alpha.png");

    imwrite(&path_gray, &gray)?;
    imwrite(&path_bgr_png, &bgr_strided)?;
    imwrite(&path_bgr_jpg, &bgr_strided)?;
    imwrite(&path_bgr_bmp, &bgr_strided)?;
    imwrite(&path_bgra_png, &bgra)?;

    let disk_bgr = imread(&path_bgr_png)?;
    assert_mats_pixel_equal(&bgr_strided, &disk_bgr);

    let disk_bgr_as_gray = imread_with_mode(&path_bgr_png, ImreadMode::Grayscale)?;
    assert_eq!(
        (
            disk_bgr_as_gray.cols,
            disk_bgr_as_gray.rows,
            disk_bgr_as_gray.channels
        ),
        (192, 128, 1)
    );

    let disk_gray_as_color = imread_with_mode(&path_gray, ImreadMode::Color)?;
    assert_eq!(
        (
            disk_gray_as_color.cols,
            disk_gray_as_color.rows,
            disk_gray_as_color.channels
        ),
        (160, 128, 3)
    );

    let disk_bgra_unchanged = imread_with_mode(&path_bgra_png, ImreadMode::Unchanged)?;
    assert_mats_pixel_equal(&bgra, &disk_bgra_unchanged);

    println!(
        "  imread(BGR PNG)                     -> {}x{}x{} (exact match)",
        disk_bgr.cols, disk_bgr.rows, disk_bgr.channels
    );
    println!(
        "  imread_with_mode(BGR, Grayscale)    -> {}x{}x{}",
        disk_bgr_as_gray.cols, disk_bgr_as_gray.rows, disk_bgr_as_gray.channels
    );
    println!(
        "  imread_with_mode(Gray, Color)       -> {}x{}x{}",
        disk_gray_as_color.cols, disk_gray_as_color.rows, disk_gray_as_color.channels
    );
    println!(
        "  imread_with_mode(BGRA, Unchanged)   -> {}x{}x{} (alpha preserved)\n",
        disk_bgra_unchanged.cols, disk_bgra_unchanged.rows, disk_bgra_unchanged.channels
    );

    // -------------------------------------------------------------------------
    // 4. EXIF Orientation auto-handling (Tag 0x0112 = 6 -> Rotate 90° CW)
    // -------------------------------------------------------------------------
    println!("[4/5] EXIF Orientation auto-handling (Orientation=6: Rotate 90 deg CW)");
    let landscape = make_quadrant_landscape()?;
    let raw_jpeg = imencode(ImageFormat::Jpeg, &landscape)?;
    let exif_jpeg = inject_exif_orientation(&raw_jpeg, 6);

    let path_exif_raw = out_dir.join("exif_orientation6_raw.jpg");
    let path_exif_decoded = out_dir.join("exif_orientation6_oriented.png");
    fs::write(&path_exif_raw, &exif_jpeg)?;

    let oriented = imdecode(&exif_jpeg, ImreadMode::Color)?;
    let oriented_from_disk = imread(&path_exif_raw)?;
    assert_mats_pixel_equal(&oriented, &oriented_from_disk);
    imwrite(&path_exif_decoded, &oriented)?;

    // Original landscape 160x80 rotates 90° CW into portrait 80x160:
    // TL(Red)->TR, TR(Green)->BR, BL(Blue)->TL, BR(Yellow)->BL.
    assert_eq!((landscape.cols, landscape.rows), (160, 80));
    assert_eq!((oriented.cols, oriented.rows), (80, 160));
    let tl = oriented.at_bgr(10, 10).unwrap_or([0, 0, 0]);
    let tr = oriented.at_bgr(10, 70).unwrap_or([0, 0, 0]);
    assert!(
        tl[0] > 180 && tl[2] < 60,
        "expected blue TL after 90 CW, got {tl:?}"
    );
    assert!(
        tr[2] > 180 && tr[0] < 60,
        "expected red TR after 90 CW, got {tr:?}"
    );

    println!(
        "  Raw JPEG header  : {}x{} (landscape) + EXIF Orientation=6",
        landscape.cols, landscape.rows
    );
    println!(
        "  Auto-oriented    : {}x{} (portrait), TL={:?} (Blue), TR={:?} (Red)\n",
        oriented.cols, oriented.rows, tl, tr
    );

    // -------------------------------------------------------------------------
    // 5. Decompression-bomb defense via ImageDecodeLimits
    // -------------------------------------------------------------------------
    println!("[5/5] Decompression-bomb defense (ImageDecodeLimits)");

    let tight_dim_limit = ImageDecodeLimits::default().with_max_dimensions(64, 64);
    let dim_err = imdecode_with_limits(&png_bytes, ImreadMode::Color, &tight_dim_limit);
    assert!(matches!(dim_err, Err(RustCvError::MemoryLimitExceeded(_))));
    println!(
        "  imdecode_with_limits(192x128, max 64x64)       -> {:?}",
        dim_err.err().unwrap()
    );

    let tight_alloc_limit = ImageDecodeLimits::default().with_max_alloc_bytes(4 * 1024);
    let alloc_err = imread_with_limits(&path_bgr_png, ImreadMode::Color, &tight_alloc_limit);
    assert!(matches!(
        alloc_err,
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
    println!(
        "  imread_with_limits(192x128, max 4 KiB)         -> {:?}",
        alloc_err.err().unwrap()
    );

    // Post-EXIF check: raw 160x80 fits 160x80 limit, but Orientation=6 rotates to 80x160 (exceeds max_height=80).
    let asym_limit = ImageDecodeLimits::default().with_max_dimensions(160, 80);
    let post_exif_err = imdecode_with_limits(&exif_jpeg, ImreadMode::Color, &asym_limit);
    assert!(matches!(
        post_exif_err,
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
    println!(
        "  imdecode_with_limits(EXIF rot90, max 160x80)   -> {:?}",
        post_exif_err.err().unwrap()
    );

    let ok_limit = ImageDecodeLimits::default()
        .with_max_dimensions(256, 256)
        .with_max_alloc_bytes(1024 * 1024);
    let checked_ok = imgcodecs::imdecode_with_limits(&png_bytes, ImreadMode::Color, &ok_limit)?;
    assert_eq!((checked_ok.cols, checked_ok.rows), (192, 128));
    println!(
        "  imdecode_with_limits(192x128, max 256x256)     -> OK ({}x{}x{})",
        checked_ok.cols, checked_ok.rows, checked_ok.channels
    );

    println!(
        "\nAll imgcodecs_demo checks passed in {:.2} ms.",
        total_start.elapsed().as_secs_f64() * 1_000.0
    );
    Ok(())
}
