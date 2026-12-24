//! Core [`Mat`] matrix types, zero-copy ROI views, padded strides, buffer reuse, and overflow
//! safety demonstration.
//!
//! This example depends only on `rustcv`'s core types (no camera, GUI, or image codec features
//! required) and showcases:
//! - Multi-type `Mat` creation: `U8` (BGR24), `U16` (synthetic Z16 depth map in millimeters), and
//!   `F32` (normalized float tensor) via [`Mat::try_new`] and [`Mat::try_new_with_type`].
//! - Colorimetry metadata (`ColorSpace` and `ColorRange`) and propagation across views/clones.
//! - Zero-copy read-only ([`MatView`]) and mutable ([`MatViewMut`]) Regions of Interest (ROIs)
//!   with in-place mutation verified against the parent `Mat`.
//! - Hardware DMA-style padded row strides (`step > cols * pixel_bytes`) via
//!   [`Mat::from_raw_parts`] and tight repacking with [`Mat::clone_packed`].
//! - Zero-allocation steady-state buffer reuse using [`Mat::ensure_size`] and [`ScratchBuf`].
//! - Zero-panic defense against negative dimensions, channel mismatches, and integer/address-space
//!   overflows returning structured [`RustCvError`] variants.
//!
//! Run with default features:
//! ```bash
//! cargo run -p rustcv --example mat_roi_demo
//! ```
//!
//! Run with zero optional features (minimal core / headless configuration):
//! ```bash
//! cargo run -p rustcv --no-default-features --example mat_roi_demo
//! ```

use std::time::Instant;

use rustcv::prelude::*;

fn main() -> Result<()> {
    let total_start = Instant::now();
    println!("=== RustCV: Mat, Zero-Copy ROI & Buffer Reuse Demo ===\n");

    // -------------------------------------------------------------------------
    // 1. Multi-type Mat construction: U8 (BGR), U16 (Z16 depth), F32 (tensor)
    // -------------------------------------------------------------------------
    println!("[1/6] Multi-type Mat creation (U8 BGR, U16 Z16 depth, F32 tensor)");

    let mut bgr = Mat::try_new(120, 160, 3)?;
    for y in 0..bgr.rows {
        for x in 0..bgr.cols {
            let b = ((x * 255) / (bgr.cols - 1)) as u8;
            let g = ((y * 255) / (bgr.rows - 1)) as u8;
            let r = (((x + y) * 127) / (bgr.cols + bgr.rows - 2)) as u8;
            if let Some(px) = bgr.at_bgr_mut(y, x) {
                px.copy_from_slice(&[b, g, r]);
            }
        }
    }
    assert_eq!(bgr.at_bgr(0, 0), Some([0, 0, 0]));
    assert_eq!(bgr.at_bgr(119, 159), Some([255, 255, 127]));
    println!(
        "  U8  BGR   : {}x{}x{} ({:?}), step={} bytes, total={} bytes, continuous={}",
        bgr.cols,
        bgr.rows,
        bgr.channels,
        bgr.elem_type,
        bgr.step,
        bgr.data.len(),
        bgr.is_continuous()
    );

    // Synthetic Z16 depth map in millimeters (range 500 mm .. ~3000 mm).
    let depth_rows = 64;
    let depth_cols = 80;
    let mut depth_mm = Mat::try_new_with_type(depth_rows, depth_cols, 1, ElementType::U16)?;
    for y in 0..depth_rows {
        let row = depth_mm.try_row_bytes_mut(y)?;
        for x in 0..depth_cols {
            let mm: u16 = 500 + (x as u16) * 20 + (y as u16) * 15;
            let off = (x as usize) * 2;
            row[off..off + 2].copy_from_slice(&mm.to_ne_bytes());
        }
    }
    let center_depth = depth_mm.at_u16(32, 40);
    assert_eq!(center_depth, Some(500 + 40 * 20 + 32 * 15));
    println!(
        "  U16 Depth : {}x{}x{} ({:?}), step={} bytes, sample(32,40)={:?} mm",
        depth_mm.cols,
        depth_mm.rows,
        depth_mm.channels,
        depth_mm.elem_type,
        depth_mm.step,
        center_depth
    );

    // Normalized F32 single-channel tensor in [0.0, 1.0].
    let mut tensor = Mat::try_new_with_type(depth_rows, depth_cols, 1, ElementType::F32)?;
    for y in 0..depth_rows {
        let row = tensor.try_row_bytes_mut(y)?;
        for x in 0..depth_cols {
            let depth = f32::from(depth_mm.at_u16(y, x).unwrap_or(0));
            let normalized = (depth - 500.0) / 3000.0;
            let off = (x as usize) * 4;
            row[off..off + 4].copy_from_slice(&normalized.to_ne_bytes());
        }
    }
    let center_f32 = tensor.at_f32(32, 40).unwrap_or(-1.0);
    assert!((center_f32 - (1280.0 / 3000.0)).abs() < 1e-6);
    println!(
        "  F32 Tensor: {}x{}x{} ({:?}), step={} bytes, sample(32,40)={:.4}\n",
        tensor.cols, tensor.rows, tensor.channels, tensor.elem_type, tensor.step, center_f32
    );

    // -------------------------------------------------------------------------
    // 2. ColorSpace & ColorRange metadata
    // -------------------------------------------------------------------------
    println!("[2/6] ColorSpace and ColorRange metadata");
    assert_eq!(bgr.color_space, ColorSpace::Srgb);
    assert_eq!(bgr.color_range, ColorRange::Full);
    println!(
        "  Default metadata  : color_space={:?}, color_range={:?}",
        bgr.color_space, bgr.color_range
    );

    // Simulate tagging a 720p/HD camera buffer with BT.709 limited-range video metadata.
    bgr.color_space = ColorSpace::Bt709;
    bgr.color_range = ColorRange::Limited;
    println!(
        "  Updated metadata  : color_space={:?}, color_range={:?}\n",
        bgr.color_space, bgr.color_range
    );

    // -------------------------------------------------------------------------
    // 3. Zero-copy ROI views (MatView & MatViewMut) + in-place mutation
    // -------------------------------------------------------------------------
    println!("[3/6] Zero-copy ROI views (Mat::roi / Mat::roi_mut)");

    let roi_rect = Rect::new(40, 30, 50, 40);
    let outside_top = bgr.at_bgr(roi_rect.y - 1, roi_rect.x);
    let outside_left = bgr.at_bgr(roi_rect.y, roi_rect.x - 1);
    let outside_right = bgr.at_bgr(roi_rect.y, roi_rect.x + roi_rect.width);
    let outside_bottom = bgr.at_bgr(roi_rect.y + roi_rect.height, roi_rect.x);
    let before_inside = bgr.at_bgr(roi_rect.y + 5, roi_rect.x + 5);

    // Read-only view borrows directly into parent memory without copying.
    let parent_base_addr = bgr.data.as_ptr() as usize;
    let expected_roi_addr = parent_base_addr
        + (roi_rect.y as usize) * bgr.step
        + (roi_rect.x as usize) * bgr.pixel_bytes();
    {
        let view: MatView<'_> = bgr.roi(roi_rect)?;
        let view_addr = view.row_bytes(0).as_ptr() as usize;
        assert_eq!(view_addr, expected_roi_addr);
        assert_eq!(
            (view.cols(), view.rows()),
            (roi_rect.width, roi_rect.height)
        );
        assert_eq!(view.step(), bgr.step);
        assert_eq!(view.color_space(), ColorSpace::Bt709);
        assert_eq!(view.color_range(), ColorRange::Limited);
        println!(
            "  MatView    : {}x{} (step={}), zero-copy ptr match (0x{:x} == 0x{:x}), metadata=({:?}, {:?})",
            view.cols(),
            view.rows(),
            view.step(),
            view_addr,
            expected_roi_addr,
            view.color_space(),
            view.color_range()
        );
    }

    // Mutate every pixel inside the ROI in-place via MatViewMut.
    let accent_bgr = [255u8, 190u8, 20u8];
    {
        let mut view_mut: MatViewMut<'_> = bgr.roi_mut(roi_rect)?;
        for r in 0..view_mut.rows() {
            let row = view_mut.row_bytes_mut(r);
            let (pixels, _) = row.as_chunks_mut::<3>();
            for px in pixels {
                *px = accent_bgr;
            }
        }
        let packed_roi = view_mut.as_view().to_mat();
        assert!(packed_roi.is_continuous());
        assert_eq!(packed_roi.at_bgr(0, 0), Some(accent_bgr));
    }

    // Verify parent Mat reflects the in-place ROI mutation while neighbors remain untouched.
    assert_eq!(bgr.at_bgr(roi_rect.y, roi_rect.x), Some(accent_bgr));
    assert_eq!(bgr.at_bgr(roi_rect.y + 5, roi_rect.x + 5), Some(accent_bgr));
    assert_ne!(before_inside, Some(accent_bgr));
    assert_eq!(bgr.at_bgr(roi_rect.y - 1, roi_rect.x), outside_top);
    assert_eq!(bgr.at_bgr(roi_rect.y, roi_rect.x - 1), outside_left);
    assert_eq!(
        bgr.at_bgr(roi_rect.y, roi_rect.x + roi_rect.width),
        outside_right
    );
    assert_eq!(
        bgr.at_bgr(roi_rect.y + roi_rect.height, roi_rect.x),
        outside_bottom
    );

    // Out-of-bounds ROI is rejected cleanly with RustCvError::InvalidRoi.
    let oob_err = bgr.roi(Rect::new(150, 100, 32, 32));
    assert!(matches!(oob_err, Err(RustCvError::InvalidRoi(_))));
    println!(
        "  MatViewMut : filled {:?} in-place with BGR {:?}; parent updated & border untouched",
        roi_rect, accent_bgr
    );
    println!(
        "  OOB ROI    : rejected safely ({:?})\n",
        oob_err.err().unwrap()
    );

    // -------------------------------------------------------------------------
    // 4. Padded-stride Mat::from_raw_parts and Mat::clone_packed()
    // -------------------------------------------------------------------------
    println!("[4/6] Stride-padded Mat::from_raw_parts & clone_packed()");

    let rows = 16;
    let cols = 21; // Active row = 21 * 3 = 63 bytes
    let packed_row_bytes = (cols as usize) * 3;
    let aligned_step = 96; // 32-byte DMA alignment -> 33 trailing padding bytes per row
    let sentinel = 0xAAu8;
    let mut dma_buf = vec![sentinel; (rows as usize) * aligned_step];
    for y in 0..rows {
        let row_start = (y as usize) * aligned_step;
        for x in 0..cols {
            let off = row_start + (x as usize) * 3;
            dma_buf[off] = ((x * 11) % 251) as u8;
            dma_buf[off + 1] = ((y * 13) % 251) as u8;
            dma_buf[off + 2] = (((x + y) * 7) % 251) as u8;
        }
    }

    let mut strided = Mat::from_raw_parts(dma_buf, rows, cols, aligned_step, 3, ElementType::U8)?;
    strided.color_space = ColorSpace::Bt601;
    strided.color_range = ColorRange::Limited;
    assert!(!strided.is_continuous());
    assert_eq!(strided.row_byte_width(), packed_row_bytes);

    let packed = strided.clone_packed();
    assert!(packed.is_continuous());
    assert_eq!(packed.step, packed_row_bytes);
    assert_eq!(packed.data.len(), (rows as usize) * packed_row_bytes);
    assert_eq!(packed.color_space, ColorSpace::Bt601);
    assert_eq!(packed.color_range, ColorRange::Limited);
    for y in 0..rows {
        assert_eq!(packed.row_bytes(y), strided.row_bytes(y));
    }
    println!(
        "  Strided Mat : {}x{}x3, row_width={} B, step={} B (pad={} B/row), continuous={}",
        strided.cols,
        strided.rows,
        strided.row_byte_width(),
        strided.step,
        strided.step - strided.row_byte_width(),
        strided.is_continuous()
    );
    println!(
        "  Packed Mat  : {}x{}x3, step={} B, total={} B, continuous={} (exact row parity verified)\n",
        packed.cols,
        packed.rows,
        packed.step,
        packed.data.len(),
        packed.is_continuous()
    );

    // -------------------------------------------------------------------------
    // 5. Steady-state buffer reuse: Mat::ensure_size + ScratchBuf
    // -------------------------------------------------------------------------
    println!("[5/6] Steady-state capacity reuse (Mat::ensure_size + ScratchBuf)");

    let mut frame_buf = Mat::empty();
    let mut scratch = ScratchBuf::new();

    // Warmup allocation.
    frame_buf.ensure_size(240, 320, 3, ElementType::U8)?;
    let _ = scratch.as_mut_slice(320 * 3 * 4);
    let mat_ptr_0 = frame_buf.data.as_ptr();
    let mat_cap_0 = frame_buf.data.capacity();
    let scratch_ptr_0 = scratch.as_mut_slice(320 * 3 * 4).as_ptr();
    let scratch_cap_0 = scratch.capacity();

    let iterations = 200;
    let mut tm = TickMeter::new();
    for i in 0..iterations {
        tm.start();
        // Alternate between 3-channel BGR and 1-channel grayscale within existing capacity.
        let ch = if i % 2 == 0 { 3 } else { 1 };
        frame_buf.ensure_size(240, 320, ch, ElementType::U8)?;
        let ws = scratch.as_zeroed_slice(320 * 3 * 2);
        ws[0] = (i & 0xFF) as u8;
        scratch.clear();
        tm.stop();

        assert_eq!(frame_buf.data.as_ptr(), mat_ptr_0);
        assert_eq!(frame_buf.data.capacity(), mat_cap_0);
        assert_eq!(scratch.capacity(), scratch_cap_0);
    }
    let scratch_ptr_after = scratch.as_mut_slice(320 * 3 * 4).as_ptr();
    assert_eq!(scratch_ptr_after, scratch_ptr_0);

    println!(
        "  Mat buffer  : ptr={:p} (stable across {} iters), capacity={} bytes",
        mat_ptr_0, iterations, mat_cap_0
    );
    println!(
        "  ScratchBuf  : ptr={:p} (stable across {} iters), capacity={} bytes",
        scratch_ptr_0, iterations, scratch_cap_0
    );
    println!(
        "  Reuse loop  : {} iterations @ {:.0} ops/sec\n",
        tm.get_counter(),
        tm.get_fps()
    );

    // -------------------------------------------------------------------------
    // 6. Zero-panic overflow & invalid-parameter defense
    // -------------------------------------------------------------------------
    println!("[6/6] Zero-panic overflow & negative-dimension defense");

    let neg_err = Mat::try_new(-1, 64, 3);
    assert!(matches!(neg_err, Err(RustCvError::InvalidDimensions(_))));
    println!(
        "  Mat::try_new(-1, 64, 3)               -> {:?}",
        neg_err.err().unwrap()
    );

    let overflow_err = Mat::try_new(i32::MAX, i32::MAX, 4);
    assert!(matches!(
        overflow_err,
        Err(RustCvError::MemoryLimitExceeded(_) | RustCvError::InvalidDimensions(_))
    ));
    println!(
        "  Mat::try_new(i32::MAX, i32::MAX, 4)   -> {:?}",
        overflow_err.err().unwrap()
    );

    let bad_ch_err = Mat::try_new(32, 32, 2);
    assert!(matches!(
        bad_ch_err,
        Err(RustCvError::UnsupportedChannels { actual: 2, .. })
    ));
    println!(
        "  Mat::try_new(32, 32, 2)               -> {:?}",
        bad_ch_err.err().unwrap()
    );

    println!(
        "\nAll mat_roi_demo checks passed in {:.2} ms.",
        total_start.elapsed().as_secs_f64() * 1_000.0
    );
    Ok(())
}
