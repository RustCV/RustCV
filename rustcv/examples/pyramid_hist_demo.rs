//! Gaussian image pyramids, zero-allocation histograms / equalization, 64-byte aligned
//! buffers, and [`MatPool`] steady-state recycling demonstration (hardware-free).
//!
//! Run with default or minimal core features:
//! ```bash
//! cargo run -p rustcv --example pyramid_hist_demo
//! cargo run -p rustcv --no-default-features --example pyramid_hist_demo
//! ```

use rustcv::imgproc::{
    calc_hist_channel_into, calc_hist_into, calc_hist_view_into, equalize_hist_into, pyr_down_into,
    pyr_up_into,
};
use rustcv::prelude::*;

fn main() -> Result<()> {
    println!("=== RustCV: Pyramids, Histograms, AlignedBuf & MatPool Demo ===");

    // 1. Allocate a 64-byte SIMD-aligned scratch buffer and verify zero-reallocation reuse.
    let mut aligned = AlignedBuf::simd_zeroed(4096)?;
    assert_eq!(aligned.alignment(), SIMD_ALIGN);
    assert_eq!(aligned.as_ptr().addr() % SIMD_ALIGN, 0);
    assert!(aligned.iter().all(|&b| b == 0));
    let aligned_ptr = aligned.as_ptr();
    aligned.try_resize(2048)?;
    aligned.try_resize(4096)?;
    assert_eq!(aligned.as_ptr(), aligned_ptr);
    println!(
        "[1/4 AlignedBuf] ptr={:?} align={}B len={}B (try_resize reused capacity)",
        aligned.as_ptr(),
        aligned.alignment(),
        aligned.len()
    );

    // 2. Pre-warm a bounded `MatPool` for steady-state zero-allocation frame recycling.
    let pool = MatPool::new(4);
    pool.prewarm(1, 128, 160, 3, ElementType::U8)?;

    let mut bgr =
        pool.acquire_aligned(120, 160, 3, ElementType::U8, TensorLayout::Hwc, SIMD_ALIGN)?;
    assert_eq!(bgr.step % SIMD_ALIGN, 0);
    let (rows, cols) = (bgr.rows, bgr.cols as usize);
    for r in 0..rows {
        let row = bgr.row_bytes_mut(r);
        for c in 0..cols {
            row[c * 3] = ((r as usize * 2 + c) & 0xFF) as u8;
            row[c * 3 + 1] = ((r as usize + c * 2) & 0xFF) as u8;
            row[c * 3 + 2] = ((r as usize ^ c) & 0xFF) as u8;
        }
    }

    // 3. Build a 3-level Gaussian pyramid (`160x120 -> 80x60 -> 40x30`) and upsample back.
    let mut scratch = ScratchBuf::new();
    let mut level1 = Mat::empty();
    let mut level2 = Mat::empty();
    let mut upsampled = Mat::empty();

    pyr_down_into(&bgr, &mut level1, &mut scratch)?;
    pyr_down_into(&level1, &mut level2, &mut scratch)?;
    pyr_up_into(&level2, &mut upsampled, &mut scratch)?;
    assert_eq!((level1.cols, level1.rows), (80, 60));
    assert_eq!((level2.cols, level2.rows), (40, 30));
    assert_eq!((upsampled.cols, upsampled.rows), (80, 60));
    println!(
        "[2/4 Pyramid]    {}x{} -> {}x{} -> {}x{} -> pyr_up {}x{} (step={}B aligned)",
        bgr.cols,
        bgr.rows,
        level1.cols,
        level1.rows,
        level2.cols,
        level2.rows,
        upsampled.cols,
        upsampled.rows,
        bgr.step
    );

    // 4. Low-contrast grayscale histogram, zero-copy ROI histogram, and histogram equalization.
    let mut low_contrast = Mat::try_new(64, 96, 1)?;
    for r in 0..low_contrast.rows {
        let row = low_contrast.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            // Narrow dynamic range `[96, 143]`
            *px = 96 + (((r as usize * 3 + c) % 48) as u8);
        }
    }

    let mut hist_before = [0u32; 256];
    let mut hist_after = [0u32; 256];
    let mut hist_roi = [0u32; 256];
    let mut hist_r = [0u32; 256];
    let mut equalized = Mat::empty();

    calc_hist_into(&low_contrast, &mut hist_before)?;
    equalize_hist_into(&low_contrast, &mut equalized)?;
    calc_hist_into(&equalized, &mut hist_after)?;

    let roi = equalized.roi(Rect::new(16, 16, 32, 24))?;
    calc_hist_view_into(&roi, &mut hist_roi)?;
    calc_hist_channel_into(&bgr, 2, &mut hist_r)?;

    let span = |h: &[u32; 256]| -> (usize, usize) {
        let lo = h.iter().position(|&c| c > 0).unwrap_or(0);
        let hi = h.iter().rposition(|&c| c > 0).unwrap_or(0);
        (lo, hi)
    };
    let (lo0, hi0) = span(&hist_before);
    let (lo1, hi1) = span(&hist_after);
    assert!(
        hi1 - lo1 > hi0 - lo0,
        "equalization must expand dynamic range"
    );
    assert_eq!(hist_roi.iter().sum::<u32>(), 32 * 24);
    assert_eq!(hist_r.iter().sum::<u32>(), (bgr.rows * bgr.cols) as u32);
    println!(
        "[3/4 Hist]       dynamic range [{lo0}, {hi0}] -> equalized [{lo1}, {hi1}]; ROI count={}",
        hist_roi.iter().sum::<u32>()
    );

    // 5. Return `bgr` to `MatPool` and confirm buffer reuse.
    let ptr_before = bgr.data.as_ptr();
    drop(bgr);
    let recycled = pool.acquire(120, 160, 3, ElementType::U8)?;
    assert_eq!(recycled.data.as_ptr(), ptr_before);
    println!(
        "[4/4 MatPool]    recycled backing buffer pointer={:?} (0 allocations)",
        recycled.data.as_ptr()
    );

    println!("All pyramid, histogram, aligned buffer, and MatPool checks passed!");
    Ok(())
}
