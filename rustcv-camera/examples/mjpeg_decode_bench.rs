//! Camera-free in-memory MJPEG decode benchmark (millisecond precision).
//!
//! Usage:
//!   cargo run --release -p rustcv-camera --example mjpeg_decode_bench -- [jpeg_path] [warmup] [iters]
//!
//! Defaults:
//!   jpeg_path = assets/images/1280x720.jpg
//!   warmup    = 30
//!   iters     = 300

use rustcv_camera::{Frame, Mat, PixelFormat};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

struct Stats {
    first_ms: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    fps: f64,
}

fn percentile_ms(sorted_ns: &[u128], p: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() - 1) as f64 * p).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1_000_000.0
}

fn bench_mode<F>(warmup: usize, iters: usize, mut f: F) -> Stats
where
    F: FnMut(),
{
    let t_first = Instant::now();
    f();
    let first_ms = t_first.elapsed().as_nanos() as f64 / 1_000_000.0;

    for _ in 0..warmup {
        f();
    }

    let mut samples = Vec::with_capacity(iters);
    let t_batch = Instant::now();
    for _ in 0..iters {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_nanos());
    }
    let batch_ns = t_batch.elapsed().as_nanos();

    samples.sort_unstable();
    let mean_ms = (batch_ns as f64 / iters.max(1) as f64) / 1_000_000.0;
    let fps = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };

    Stats {
        first_ms,
        mean_ms,
        p50_ms: percentile_ms(&samples, 0.50),
        p95_ms: percentile_ms(&samples, 0.95),
        p99_ms: percentile_ms(&samples, 0.99),
        fps,
    }
}

fn print_row(name: &str, s: &Stats) {
    println!(
        "{name:<12} | {:>10.3} | {:>9.3} | {:>9.3} | {:>9.3} | {:>9.3} | {:>7.1}",
        s.first_ms, s.mean_ms, s.p50_ms, s.p95_ms, s.p99_ms, s.fps
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets/images/1280x720.jpg"));
    let warmup: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(300);

    let jpeg = std::fs::read(&path)?;
    // Dimensions are read from the JPEG SOF header during decoding.
    let frame = Frame::from_slice(&jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0);
    let probe = frame.decode_bgr()?;
    let (w, h) = (probe.cols(), probe.rows());

    let backend = if cfg!(feature = "turbojpeg") {
        "turbojpeg"
    } else {
        "zune-jpeg (pure Rust)"
    };
    println!(
        "Input: {} ({}x{}, {} bytes) | backend: {} | parallel: {} | warmup={} iters={}",
        path.display(),
        w,
        h,
        jpeg.len(),
        backend,
        cfg!(feature = "parallel"),
        warmup,
        iters
    );
    println!(
        "{:<12} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7}",
        "Mode", "First (ms)", "Mean (ms)", "P50 (ms)", "P95 (ms)", "P99 (ms)", "FPS"
    );
    println!(
        "{:-<12}-+-{:-<10}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<7}",
        "", "", "", "", "", "", ""
    );

    let mut reusable = Mat::new();
    let into_stats = bench_mode(warmup, iters, || {
        black_box(&frame)
            .decode_into(&mut reusable)
            .expect("decode_into");
        black_box(reusable.data());
    });
    print_row("decode_into", &into_stats);

    let bgr_stats = bench_mode(warmup, iters, || {
        let mat = black_box(&frame).decode_bgr().expect("decode_bgr");
        black_box(mat.data());
    });
    print_row("decode_bgr", &bgr_stats);

    Ok(())
}
