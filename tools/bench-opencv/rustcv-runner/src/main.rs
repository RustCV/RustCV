//! Standalone RustCV steady-state benchmark runner for dual-track OpenCV comparisons.
//!
//! Generates the exact deterministic BGR/Gray test images shared bit-for-bit with
//! `cpp/bench_opencv.cpp` and `python/bench_cv2.py`, pre-allocates all destination buffers and
//! `ScratchBuf` workspaces, pins the thread pool (`1` or `N`), warms up, and outputs median/mean
//! latencies in microseconds as structured JSON.

use std::hint::black_box;
use std::time::Instant;

use rustcv::imgproc::{
    self, BlobConfig, BlobResizeMode, BlurKernel, BorderMode, ColorConversionCode, Interpolation,
};
use rustcv::prelude::*;

const RESOLUTIONS: [(&str, i32, i32); 2] = [("640x480", 640, 480), ("1280x720", 1280, 720)];

struct CliArgs {
    threads: usize,
    auto_threads: bool,
    warmup: usize,
    iters: usize,
}

impl Default for CliArgs {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        Self {
            threads: cpus,
            auto_threads: true,
            warmup: 15,
            iters: 100,
        }
    }
}

fn parse_args() -> Result<CliArgs> {
    let mut cfg = CliArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--threads" => {
                let raw = it.next().ok_or_else(|| {
                    RustCvError::InvalidDimensions("--threads requires an integer or 'auto'".into())
                })?;
                if raw == "auto" {
                    cfg.threads = std::thread::available_parallelism()
                        .map(usize::from)
                        .unwrap_or(1);
                    cfg.auto_threads = true;
                } else {
                    cfg.threads = raw.parse::<usize>().map_err(|_| {
                        RustCvError::InvalidDimensions(format!("invalid --threads value: {raw}"))
                    })?;
                    if cfg.threads == 0 {
                        return Err(RustCvError::InvalidDimensions(
                            "--threads must be >= 1".into(),
                        ));
                    }
                    cfg.auto_threads = false;
                }
            }
            "--warmup" => {
                let raw = it.next().ok_or_else(|| {
                    RustCvError::InvalidDimensions("--warmup requires an integer".into())
                })?;
                cfg.warmup = raw.parse::<usize>().map_err(|_| {
                    RustCvError::InvalidDimensions(format!("invalid --warmup value: {raw}"))
                })?;
            }
            "--iters" => {
                let raw = it.next().ok_or_else(|| {
                    RustCvError::InvalidDimensions("--iters requires an integer".into())
                })?;
                cfg.iters = raw.parse::<usize>().map_err(|_| {
                    RustCvError::InvalidDimensions(format!("invalid --iters value: {raw}"))
                })?;
                if cfg.iters == 0 {
                    return Err(RustCvError::InvalidDimensions(
                        "--iters must be >= 1".into(),
                    ));
                }
            }
            other => {
                return Err(RustCvError::InvalidDimensions(format!(
                    "unknown argument: {other}"
                )));
            }
        }
    }
    Ok(cfg)
}

/// Deterministic BGR test image identical bit-for-bit across Rust, C++ OpenCV, and Python cv2.
fn make_pattern_bgr(width: i32, height: i32) -> Result<Mat> {
    let mut mat = Mat::try_new(height, width, 3)?;
    for r in 0..height {
        let row = mat.row_bytes_mut(r);
        let (pixels, _) = row.as_chunks_mut::<3>();
        for (c, px) in pixels.iter_mut().enumerate() {
            let x = c as i32;
            let checker = if ((x / 16) + (r / 16)) % 2 == 0 {
                24
            } else {
                0
            };
            let b = ((x * 255 / width + checker) & 0xFF) as u8;
            let g = ((r * 255 / height + (checker / 2)) & 0xFF) as u8;
            let r_ch = ((((x ^ r) & 0x7F) + 64) & 0xFF) as u8;
            *px = [b, g, r_ch];
        }
    }
    Ok(mat)
}

struct BenchEntry {
    id: String,
    resolution: String,
    median_us: f64,
    mean_us: f64,
    min_us: f64,
    fps: f64,
}

fn measure<F: FnMut()>(
    id: &str,
    resolution: &str,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> BenchEntry {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median_us = if samples.len() % 2 == 1 {
        samples[samples.len() / 2]
    } else {
        0.5 * (samples[samples.len() / 2 - 1] + samples[samples.len() / 2])
    };
    let mean_us = samples.iter().sum::<f64>() / (samples.len() as f64);
    let min_us = samples[0];
    let fps = if median_us > 0.0 {
        1_000_000.0 / median_us
    } else {
        0.0
    };
    BenchEntry {
        id: id.to_string(),
        resolution: resolution.to_string(),
        median_us,
        mean_us,
        min_us,
        fps,
    }
}

/// Brief deterministic CPU clock ramp-up (~15 ms) so OS schedulers (e.g., macOS XNU) promote
/// the freshly spawned benchmark process onto performance cores before timing benchmark #1.
fn warmup_cpu_clock() {
    let deadline = Instant::now() + std::time::Duration::from_millis(15);
    let mut acc: u64 = 0x9E37_79B9_7F4A_7C15;
    while Instant::now() < deadline {
        for _ in 0..4096 {
            acc = acc
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
        }
        black_box(acc);
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;
    // Map `--threads auto` to production `num_threads = 0` (native GCD on macOS / auto pool).
    let configured_threads = if args.auto_threads { 0 } else { args.threads };
    set_parallel_config(ParallelConfig::new().with_num_threads(configured_threads))?;

    warmup_cpu_clock();

    let mut results = Vec::new();

    for &(res_label, w, h) in &RESOLUTIONS {
        let src_bgr = make_pattern_bgr(w, h)?;
        let src_gray = imgproc::cvt_color(&src_bgr, ColorConversionCode::BgrToGray)?;

        // 1. cvt_color: BGR -> Gray
        {
            let mut dst = Mat::empty();
            results.push(measure(
                "cvt_bgr_to_gray",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::cvt_color_into(
                        black_box(&src_bgr),
                        &mut dst,
                        ColorConversionCode::BgrToGray,
                    )
                    .unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 2. cvt_color: BGR -> HSV
        {
            let mut dst = Mat::empty();
            results.push(measure(
                "cvt_bgr_to_hsv",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::cvt_color_into(
                        black_box(&src_bgr),
                        &mut dst,
                        ColorConversionCode::BgrToHsv,
                    )
                    .unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 3. resize: Bilinear -> 640x640
        {
            let mut dst = Mat::empty();
            results.push(measure(
                "resize_bilinear_640",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::resize_into(
                        black_box(&src_bgr),
                        &mut dst,
                        640,
                        640,
                        Interpolation::Bilinear,
                    )
                    .unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 4. warp_affine: 25 deg rotation, Bilinear, Constant(0)
        {
            let m =
                imgproc::get_rotation_matrix_2d(f64::from(w) * 0.5, f64::from(h) * 0.5, 25.0, 1.0);
            let mut dst = Mat::empty();
            results.push(measure(
                "warp_affine_25deg",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::warp_affine_into(
                        black_box(&src_bgr),
                        &mut dst,
                        &m,
                        w,
                        h,
                        Interpolation::Bilinear,
                        BorderMode::Constant(Scalar::all(0)),
                    )
                    .unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 5. gaussian_blur: 5x5 BGR
        {
            let mut dst = Mat::empty();
            let mut scratch = ScratchBuf::new();
            results.push(measure(
                "gaussian_blur_5x5",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::gaussian_blur_into(
                        black_box(&src_bgr),
                        &mut dst,
                        BlurKernel::Size5,
                        &mut scratch,
                    )
                    .unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 6. sobel: 3x3 L1 gradient magnitude (|Gx| + |Gy|) on grayscale
        {
            let mut dst = Mat::empty();
            results.push(measure(
                "sobel_3x3_mag",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::sobel_into(black_box(&src_gray), &mut dst).unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 7. pyr_down: 5x5 Gaussian pyramid downsample (BGR)
        {
            let mut dst = Mat::empty();
            let mut scratch = ScratchBuf::new();
            results.push(measure(
                "pyr_down_bgr",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::pyr_down_into(black_box(&src_bgr), &mut dst, &mut scratch).unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 8. equalize_hist: global grayscale histogram equalization
        {
            let mut dst = Mat::empty();
            results.push(measure(
                "equalize_hist_gray",
                res_label,
                args.warmup,
                args.iters,
                || {
                    imgproc::equalize_hist_into(black_box(&src_gray), &mut dst).unwrap();
                    black_box(dst.data.as_slice());
                },
            ));
        }

        // 9. AI YOLOv8 preprocessing F32: Letterbox(640x640, 114) + BGR->RGB + /255 + CHW + DLPack view
        {
            let cfg = BlobConfig::yolov8(640, 640);
            let mut dst = Mat::empty();
            results.push(measure(
                "yolov8_preprocess_f32",
                res_label,
                args.warmup,
                args.iters,
                || {
                    let info =
                        imgproc::blob_from_image_into(black_box(&src_bgr), &mut dst, &cfg).unwrap();
                    let dl = dst.as_dlpack_view(true).unwrap();
                    black_box((info, dl.as_dl_tensor().data));
                },
            ));
        }

        // 10. AI YOLOv8 preprocessing F16: Letterbox(640x640, 114) + BGR->RGB + /255 + F16 CHW + DLPack view
        {
            let cfg = BlobConfig::yolov8(640, 640).with_elem_type(ElementType::F16);
            let mut dst = Mat::empty();
            results.push(measure(
                "yolov8_preprocess_f16",
                res_label,
                args.warmup,
                args.iters,
                || {
                    let info =
                        imgproc::blob_from_image_into(black_box(&src_bgr), &mut dst, &cfg).unwrap();
                    let dl = dst.as_dlpack_view(true).unwrap();
                    black_box((info, dl.as_dl_tensor().data));
                },
            ));
        }

        // 11. Direct cv::dnn::blobFromImage counterpart: Stretch Resize(640x640) + BGR->RGB + /255 + CHW F32
        {
            let cfg = BlobConfig::yolov8(640, 640).with_resize_mode(BlobResizeMode::Resize);
            let mut dst = Mat::empty();
            results.push(measure(
                "dnn_blob_resize_f32",
                res_label,
                args.warmup,
                args.iters,
                || {
                    let _ =
                        imgproc::blob_from_image_into(black_box(&src_bgr), &mut dst, &cfg).unwrap();
                    let dl = dst.as_dlpack_view(true).unwrap();
                    black_box(dl.as_dl_tensor().data);
                },
            ));
        }
    }

    // Emit clean self-contained JSON (zero serde dependency).
    println!("{{");
    println!("  \"engine\": \"rustcv\",");
    println!("  \"track\": \"native-rust\",");
    println!("  \"simd_backend\": \"{}\",", simd_backend());
    println!("  \"threads\": {},", args.threads);
    println!("  \"warmup\": {},", args.warmup);
    println!("  \"iters\": {},", args.iters);
    println!("  \"benchmarks\": [");
    for (i, r) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        println!(
            "    {{\"id\": \"{}\", \"resolution\": \"{}\", \"median_us\": {:.3}, \"mean_us\": {:.3}, \"min_us\": {:.3}, \"fps\": {:.2}}}{comma}",
            r.id, r.resolution, r.median_us, r.mean_us, r.min_us, r.fps
        );
    }
    println!("  ]");
    println!("}}");

    Ok(())
}
