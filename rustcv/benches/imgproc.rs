//! Criterion steady-state throughput benchmark suite for `rustcv::imgproc`.
//!
//! All benchmarks pre-allocate destination [`Mat`] buffers and [`ScratchBuf`] workspaces
//! before measurement so Criterion measures pure operator compute throughput without
//! per-frame heap allocation noise, across both VGA (`640x480`) and HD (`1280x720`) frames.
//!
//! Run the full suite:
//! ```bash
//! cargo bench -p rustcv --bench imgproc
//! ```
//!
//! Run a fast smoke profile or CI verification pass:
//! ```bash
//! cargo bench -p rustcv --bench imgproc -- --quick
//! cargo bench -p rustcv --bench imgproc -- --test
//! ```

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rustcv::imgproc::{
    self, BlobConfig, BlurKernel, BorderMode, ColorConversionCode, Interpolation,
};
use rustcv::prelude::*;

/// Benchmark input resolutions: VGA (`640x480`) and HD (`1280x720`).
const RESOLUTIONS: [(&str, i32, i32); 2] = [("640x480", 640, 480), ("1280x720", 1280, 720)];

/// Build a deterministic BGR test frame containing gradients, geometric edges, and texture
/// so branch predictors, Canny hysteresis DFS, and CLAHE histograms exercise realistic paths.
fn make_bench_bgr(width: i32, height: i32) -> Mat {
    let mut mat = Mat::try_new(height, width, 3).expect("allocate benchmark BGR Mat");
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
            let b = ((x * 255 / width.max(1) + checker) & 0xFF) as u8;
            let g = ((r * 255 / height.max(1) + (checker / 2)) & 0xFF) as u8;
            let r_ch = ((((x ^ r) & 0x7F) + 64) & 0xFF) as u8;
            *px = [b, g, r_ch];
        }
    }

    imgproc::rectangle(
        &mut mat,
        Rect::new(width / 5, height / 5, width / 3, height / 3),
        Scalar::new(220, 235, 250),
        3,
    );
    imgproc::circle(
        &mut mat,
        Point::new(width * 2 / 3, height / 2),
        height / 5,
        Scalar::new(40, 200, 240),
        2,
    );
    mat
}

/// Convert a benchmark BGR frame to 1-channel grayscale once during setup.
fn make_bench_gray(bgr: &Mat) -> Mat {
    imgproc::cvt_color(bgr, ColorConversionCode::BgrToGray).expect("convert benchmark Mat to gray")
}

fn bench_cvt_color(c: &mut Criterion) {
    let mut group = c.benchmark_group("cvt_color");
    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));

        let mut gray_dst = Mat::empty();
        imgproc::cvt_color_into(&src, &mut gray_dst, ColorConversionCode::BgrToGray)
            .expect("warmup BgrToGray");
        group.bench_with_input(BenchmarkId::new("bgr_to_gray", label), &src, |b, input| {
            b.iter(|| {
                imgproc::cvt_color_into(
                    black_box(input),
                    &mut gray_dst,
                    ColorConversionCode::BgrToGray,
                )
                .expect("BgrToGray");
                black_box(gray_dst.data.as_slice());
            });
        });

        let mut hsv_dst = Mat::empty();
        imgproc::cvt_color_into(&src, &mut hsv_dst, ColorConversionCode::BgrToHsv)
            .expect("warmup BgrToHsv");
        group.bench_with_input(BenchmarkId::new("bgr_to_hsv", label), &src, |b, input| {
            b.iter(|| {
                imgproc::cvt_color_into(
                    black_box(input),
                    &mut hsv_dst,
                    ColorConversionCode::BgrToHsv,
                )
                .expect("BgrToHsv");
                black_box(hsv_dst.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_resize(c: &mut Criterion) {
    let mut group = c.benchmark_group("resize_bilinear");
    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);

        // Resize to 640x640 (YOLO/classifier input canvas).
        group.throughput(Throughput::Elements(640 * 640));
        let mut dst_640 = Mat::empty();
        imgproc::resize_into(&src, &mut dst_640, 640, 640, Interpolation::Bilinear)
            .expect("warmup resize 640x640");
        group.bench_with_input(BenchmarkId::new("to_640x640", label), &src, |b, input| {
            b.iter(|| {
                imgproc::resize_into(
                    black_box(input),
                    &mut dst_640,
                    640,
                    640,
                    Interpolation::Bilinear,
                )
                .expect("resize 640x640");
                black_box(dst_640.data.as_slice());
            });
        });

        // Resize to half resolution (pyramid downscale).
        let half_w = w / 2;
        let half_h = h / 2;
        group.throughput(Throughput::Elements((half_w as u64) * (half_h as u64)));
        let mut dst_half = Mat::empty();
        imgproc::resize_into(&src, &mut dst_half, half_w, half_h, Interpolation::Bilinear)
            .expect("warmup resize half-res");
        group.bench_with_input(BenchmarkId::new("to_half_res", label), &src, |b, input| {
            b.iter(|| {
                imgproc::resize_into(
                    black_box(input),
                    &mut dst_half,
                    half_w,
                    half_h,
                    Interpolation::Bilinear,
                )
                .expect("resize half-res");
                black_box(dst_half.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_letterbox(c: &mut Criterion) {
    let mut group = c.benchmark_group("letterbox");
    group.throughput(Throughput::Elements(640 * 640));
    let pad_color = Scalar::all(114);

    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);
        let mut dst = Mat::empty();
        imgproc::letterbox_into(&src, &mut dst, 640, 640, pad_color, Interpolation::Bilinear)
            .expect("warmup letterbox");

        group.bench_with_input(BenchmarkId::new("yolo_640x640", label), &src, |b, input| {
            b.iter(|| {
                let info = imgproc::letterbox_into(
                    black_box(input),
                    &mut dst,
                    640,
                    640,
                    pad_color,
                    Interpolation::Bilinear,
                )
                .expect("letterbox");
                black_box((info, dst.data.as_slice()));
            });
        });
    }
    group.finish();
}

fn bench_warp_affine(c: &mut Criterion) {
    let mut group = c.benchmark_group("warp_affine");
    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);
        let rot =
            imgproc::get_rotation_matrix_2d(f64::from(w) * 0.5, f64::from(h) * 0.5, 25.0, 0.85);
        let mut dst = Mat::empty();
        imgproc::warp_affine_into(
            &src,
            &mut dst,
            &rot,
            w,
            h,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .expect("warmup warp_affine");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(
            BenchmarkId::new("rot25_bilinear", label),
            &src,
            |b, input| {
                b.iter(|| {
                    imgproc::warp_affine_into(
                        black_box(input),
                        &mut dst,
                        black_box(&rot),
                        w,
                        h,
                        Interpolation::Bilinear,
                        BorderMode::Constant(Scalar::all(0)),
                    )
                    .expect("warp_affine");
                    black_box(dst.data.as_slice());
                });
            },
        );
    }
    group.finish();
}

fn bench_gaussian_blur(c: &mut Criterion) {
    let mut group = c.benchmark_group("gaussian_blur");
    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();
        imgproc::gaussian_blur_into(&src, &mut dst, BlurKernel::Size5, &mut scratch)
            .expect("warmup gaussian_blur");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(BenchmarkId::new("size5_bgr", label), &src, |b, input| {
            b.iter(|| {
                imgproc::gaussian_blur_into(
                    black_box(input),
                    &mut dst,
                    BlurKernel::Size5,
                    &mut scratch,
                )
                .expect("gaussian_blur");
                black_box(dst.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_sobel(c: &mut Criterion) {
    let mut group = c.benchmark_group("sobel");
    for &(label, w, h) in &RESOLUTIONS {
        let gray = make_bench_gray(&make_bench_bgr(w, h));
        let mut dst = Mat::empty();
        imgproc::sobel_into(&gray, &mut dst).expect("warmup sobel");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(BenchmarkId::new("gray_3x3", label), &gray, |b, input| {
            b.iter(|| {
                imgproc::sobel_into(black_box(input), &mut dst).expect("sobel");
                black_box(dst.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_canny(c: &mut Criterion) {
    let mut group = c.benchmark_group("canny");
    for &(label, w, h) in &RESOLUTIONS {
        let gray = make_bench_gray(&make_bench_bgr(w, h));
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();
        imgproc::canny_into(&gray, &mut dst, 40, 120, &mut scratch).expect("warmup canny");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(BenchmarkId::new("gray_40_120", label), &gray, |b, input| {
            b.iter(|| {
                imgproc::canny_into(black_box(input), &mut dst, 40, 120, &mut scratch)
                    .expect("canny");
                black_box(dst.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_clahe(c: &mut Criterion) {
    let mut group = c.benchmark_group("clahe");
    for &(label, w, h) in &RESOLUTIONS {
        let gray = make_bench_gray(&make_bench_bgr(w, h));
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();
        imgproc::clahe_into(&gray, &mut dst, 3.0, (8, 8), &mut scratch).expect("warmup clahe");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(BenchmarkId::new("tiles_8x8", label), &gray, |b, input| {
            b.iter(|| {
                imgproc::clahe_into(black_box(input), &mut dst, 3.0, (8, 8), &mut scratch)
                    .expect("clahe");
                black_box(dst.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_pyramid(c: &mut Criterion) {
    let mut group = c.benchmark_group("pyramid");
    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);
        let mut down = Mat::empty();
        let mut up = Mat::empty();
        let mut scratch = ScratchBuf::new();
        imgproc::pyr_down_into(&src, &mut down, &mut scratch).expect("warmup pyr_down");
        imgproc::pyr_up_into(&down, &mut up, &mut scratch).expect("warmup pyr_up");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(BenchmarkId::new("pyr_down_bgr", label), &src, |b, input| {
            b.iter(|| {
                imgproc::pyr_down_into(black_box(input), &mut down, &mut scratch)
                    .expect("pyr_down");
                black_box(down.data.as_slice());
            });
        });
        group.bench_with_input(BenchmarkId::new("pyr_up_bgr", label), &down, |b, input| {
            b.iter(|| {
                imgproc::pyr_up_into(black_box(input), &mut up, &mut scratch).expect("pyr_up");
                black_box(up.data.as_slice());
            });
        });
    }
    group.finish();
}

fn bench_histogram(c: &mut Criterion) {
    let mut group = c.benchmark_group("histogram");
    for &(label, w, h) in &RESOLUTIONS {
        let gray = make_bench_gray(&make_bench_bgr(w, h));
        let mut eq_dst = Mat::empty();
        imgproc::equalize_hist_into(&gray, &mut eq_dst).expect("warmup equalize_hist");

        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_with_input(
            BenchmarkId::new("equalize_hist_gray", label),
            &gray,
            |b, input| {
                b.iter(|| {
                    imgproc::equalize_hist_into(black_box(input), &mut eq_dst)
                        .expect("equalize_hist");
                    black_box(eq_dst.data.as_slice());
                });
            },
        );
    }
    group.finish();
}

fn bench_blob_fused(c: &mut Criterion) {
    let mut group = c.benchmark_group("blob_fused");
    let yolov8_f32 = BlobConfig::yolov8(640, 640);
    let yolov8_f16 = BlobConfig::yolov8(640, 640).with_elem_type(ElementType::F16);
    for &(label, w, h) in &RESOLUTIONS {
        let src = make_bench_bgr(w, h);
        let mut dst_f32 = Mat::empty();
        let mut dst_f16 = Mat::empty();
        imgproc::blob_from_image_into(&src, &mut dst_f32, &yolov8_f32).expect("warmup yolov8 f32");
        imgproc::blob_from_image_into(&src, &mut dst_f16, &yolov8_f16).expect("warmup yolov8 f16");

        group.throughput(Throughput::Elements(640 * 640));
        group.bench_with_input(
            BenchmarkId::new("yolov8_640_chw_f32", label),
            &src,
            |b, input| {
                b.iter(|| {
                    imgproc::blob_from_image_into(black_box(input), &mut dst_f32, &yolov8_f32)
                        .expect("blob yolov8 f32");
                    black_box(dst_f32.data.as_slice());
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("yolov8_640_chw_f16", label),
            &src,
            |b, input| {
                b.iter(|| {
                    imgproc::blob_from_image_into(black_box(input), &mut dst_f16, &yolov8_f16)
                        .expect("blob yolov8 f16");
                    black_box(dst_f16.data.as_slice());
                });
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_cvt_color,
    bench_resize,
    bench_letterbox,
    bench_warp_affine,
    bench_gaussian_blur,
    bench_sobel,
    bench_canny,
    bench_clahe,
    bench_pyramid,
    bench_histogram,
    bench_blob_fused
);
criterion_main!(benches);
