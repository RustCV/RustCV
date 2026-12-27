//! Cross-architecture SIMD backend inspection and controllable multi-core parallelism demo
//! (hardware-free).
//!
//! Demonstrates:
//! - Detecting the active SIMD kernel backend via [`simd_backend()`] (`neon`, `avx2`,
//!   `wasm-simd128`, or `scalar`).
//! - Configuring process-wide and scoped per-pipeline thread budgets via [`ParallelConfig`],
//!   [`set_parallel_config`], and [`ParallelPool::install`].
//! - Verifying bit-exact parity between single-threaded (`num_threads = 1`) and bounded
//!   multi-core (`num_threads = 4`) execution across `cvt_color_into`, `resize_into`,
//!   `gaussian_blur_into`, and `sobel_into`.
//!
//! Run sequentially (default) or with multi-core Rayon enabled:
//! ```bash
//! cargo run -p rustcv --example simd_parallel_demo
//! cargo run -p rustcv --no-default-features --features parallel --example simd_parallel_demo
//! ```

use rustcv::imgproc::{
    cvt_color_into, gaussian_blur_into, resize_into, sobel_into, BlurKernel, ColorConversionCode,
    Interpolation,
};
use rustcv::prelude::*;

fn main() -> Result<()> {
    println!("=== RustCV: Cross-Arch SIMD & Controllable ParallelPool Demo ===");
    println!(
        "[1/3 Backend]  simd_backend='{}', parallel_enabled={}",
        simd_backend(),
        parallel_enabled()
    );

    // Build a deterministic 640x480 BGR frame.
    let mut bgr = Mat::try_new(480, 640, 3)?;
    let (rows, cols) = (bgr.rows, bgr.cols as usize);
    for r in 0..rows {
        let row = bgr.row_bytes_mut(r);
        for c in 0..cols {
            row[c * 3] = ((r as usize * 7 + c * 3) & 0xFF) as u8;
            row[c * 3 + 1] = ((r as usize * 5 + c * 11) & 0xFF) as u8;
            row[c * 3 + 2] = (((r as usize ^ c) * 13) & 0xFF) as u8;
        }
    }

    // Configure process-wide bounded budget (never starving robotics control threads).
    let prev = parallel_config();
    set_parallel_config(
        ParallelConfig::new()
            .with_num_threads(2)
            .with_min_pixels(640 * 480)
            .with_min_rows_per_chunk(16),
    )?;
    println!("[2/3 Global]   active config: {:?}", parallel_config());

    // Compare strictly single-threaded vs scoped 4-thread ParallelPool (bit-exact parity).
    let seq_pool = ParallelPool::new(ParallelConfig::new().with_num_threads(1))?;
    let par_pool = ParallelPool::new(
        ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(16),
    )?;

    let (mut gray_seq, mut gray_par) = (Mat::empty(), Mat::empty());
    let (mut res_seq, mut res_par) = (Mat::empty(), Mat::empty());
    let (mut blur_seq, mut blur_par) = (Mat::empty(), Mat::empty());
    let (mut sob_seq, mut sob_par) = (Mat::empty(), Mat::empty());
    let (mut s_seq, mut s_par) = (ScratchBuf::new(), ScratchBuf::new());

    seq_pool.install(|| -> Result<()> {
        cvt_color_into(&bgr, &mut gray_seq, ColorConversionCode::BgrToGray)?;
        resize_into(&bgr, &mut res_seq, 320, 240, Interpolation::Bilinear)?;
        gaussian_blur_into(&bgr, &mut blur_seq, BlurKernel::Size5, &mut s_seq)?;
        sobel_into(&gray_seq, &mut sob_seq)?;
        Ok(())
    })?;

    par_pool.install(|| -> Result<()> {
        cvt_color_into(&bgr, &mut gray_par, ColorConversionCode::BgrToGray)?;
        resize_into(&bgr, &mut res_par, 320, 240, Interpolation::Bilinear)?;
        gaussian_blur_into(&bgr, &mut blur_par, BlurKernel::Size5, &mut s_par)?;
        sobel_into(&gray_par, &mut sob_par)?;
        Ok(())
    })?;

    assert_eq!(gray_seq.data, gray_par.data);
    assert_eq!(res_seq.data, res_par.data);
    assert_eq!(blur_seq.data, blur_par.data);
    assert_eq!(sob_seq.data, sob_par.data);
    set_parallel_config(prev)?;

    println!("[3/3 Parity]   1-thread vs 4-thread outputs matched bit-exact across 4 operators");
    println!("All SIMD and controllable ParallelPool checks passed!");
    Ok(())
}
