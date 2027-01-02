use crate::core::f16::F16;
use crate::core::types::Rect;

use super::*;

#[test]
fn rejects_negative_dimensions_and_overflow_without_panicking() {
    assert!(Mat::try_new(-1, 10, 3).is_err());
    assert!(Mat::try_new(10, -5, 3).is_err());
    assert!(Mat::try_new(10, 10, 2).is_err());
    assert!(Mat::try_new(i32::MAX, i32::MAX, 4).is_err());

    // Legacy `new()` returns empty instead of panicking
    let bad = Mat::new(-4, 10, 3);
    assert!(bad.is_empty());
    assert!(bad.row_bytes(0).is_empty());
    assert!(bad.row_bytes(-1).is_empty());
}

#[test]
fn supports_multi_type_and_pixel_accessors() {
    let mut m = Mat::try_new(4, 5, 3).unwrap();
    if let Some(px) = m.at_bgr_mut(2, 3) {
        px.copy_from_slice(&[10, 20, 30]);
    }
    assert_eq!(m.at_bgr(2, 3), Some([10, 20, 30]));
    assert_eq!(m.at_bgr(4, 0), None);
    assert_eq!(m.at_bgr(0, -1), None);

    let mut depth = Mat::try_new_with_type(2, 2, 1, ElementType::U16).unwrap();
    depth.row_bytes_mut(1)[2..4].copy_from_slice(&1500u16.to_ne_bytes());
    assert_eq!(depth.at_u16(1, 1), Some(1500));

    let mut grad = Mat::try_new_with_type(2, 3, 1, ElementType::I16).unwrap();
    assert_eq!(grad.step, 6);
    assert!(grad.set_i16(1, 2, -1024));
    assert_eq!(grad.at_i16(1, 2), Some(-1024));
    assert_eq!(grad.at_i16(2, 0), None);
    assert!(!grad.set_i16(0, 3, 42));

    let mut fp16 = Mat::try_new_with_type(2, 2, 1, ElementType::F16).unwrap();
    assert_eq!(fp16.step, 4);
    let half_val = F16::from_f32(-3.5);
    assert!(fp16.set_f16(0, 1, half_val));
    assert_eq!(fp16.at_f16(0, 1), Some(half_val));
    assert_eq!(fp16.at_f16(0, 1).unwrap().to_f32(), -3.5);
    assert_eq!(fp16.at_i16(0, 1), None);

    let mut tensor = Mat::try_new_with_type(2, 2, 1, ElementType::F32).unwrap();
    tensor.row_bytes_mut(0)[0..4].copy_from_slice(&0.75f32.to_ne_bytes());
    assert_eq!(tensor.at_f32(0, 0), Some(0.75));
}

#[test]
fn zero_copy_roi_and_clone_packed() {
    // 4x4 BGR24 with 4 bytes of padding per row (step = 16)
    let mut mat = Mat::from_raw_parts(vec![0u8; 4 * 16], 4, 4, 16, 3, ElementType::U8).unwrap();
    for y in 0..4 {
        for x in 0..4 {
            if let Some(px) = mat.at_bgr_mut(y, x) {
                px[0] = x as u8;
                px[1] = y as u8;
                px[2] = 99;
            }
        }
    }

    // Mutable ROI at (1, 1, 2, 2) modifies parent Mat directly (zero-copy)
    {
        let mut roi = mat.roi_mut(Rect::new(1, 1, 2, 2)).unwrap();
        assert_eq!(roi.rows(), 2);
        assert_eq!(roi.cols(), 2);
        assert_eq!(roi.row_bytes(0), &[1, 1, 99, 2, 1, 99]);
        roi.row_bytes_mut(1)[0..3].copy_from_slice(&[7, 8, 9]);
    }
    assert_eq!(mat.at_bgr(2, 1), Some([7, 8, 9]));

    let view = mat.roi(Rect::new(1, 1, 2, 2)).unwrap();
    let owned = view.to_mat();
    assert!(owned.is_continuous());
    assert_eq!(owned.at_bgr(1, 0), Some([7, 8, 9]));

    let packed = mat.clone_packed();
    assert!(packed.is_continuous());
    assert_eq!(packed.step, 12);
    assert_eq!(packed.at_bgr(2, 1), Some([7, 8, 9]));

    // Out-of-bounds ROI rejected cleanly
    assert!(mat.roi(Rect::new(3, 3, 2, 2)).is_err());
    assert!(mat.roi(Rect::new(-1, 0, 2, 2)).is_err());
    assert!(mat.roi(Rect::new(0, 0, 0, 2)).is_err());

    // `MatView` & `MatViewMut` getters, `as_view()`, and OOB row_bytes never panic
    assert!(view.row_bytes(-1).is_empty());
    assert!(view.row_bytes(view.rows()).is_empty());
    assert_eq!(view.elem_type(), ElementType::U8);
    assert_eq!(view.color_space(), ColorSpace::Srgb);
    assert_eq!(view.color_range(), ColorRange::Full);
    assert!(!view.is_empty());

    let mut roi_mut = mat.roi_mut(Rect::new(0, 0, 2, 2)).unwrap();
    assert!(roi_mut.row_bytes(-1).is_empty());
    assert!(roi_mut.row_bytes(roi_mut.rows()).is_empty());
    assert!(roi_mut.row_bytes_mut(-1).is_empty());
    assert!(roi_mut.row_bytes_mut(roi_mut.rows()).is_empty());
    assert_eq!(roi_mut.as_view().row_bytes(0), roi_mut.row_bytes(0));
}

#[test]
fn scratch_buf_reuses_capacity_and_zeroes_on_demand() {
    let mut scratch = ScratchBuf::new();
    assert_eq!(scratch.capacity(), 0);

    let s = scratch.as_mut_slice(128);
    assert_eq!(s.len(), 128);
    s.fill(0xAB);
    let ptr = s.as_ptr();
    let cap = scratch.capacity();
    assert!(cap >= 128);

    // Smaller slice reuses allocation without reallocating
    let smaller = scratch.as_zeroed_slice(64);
    assert_eq!(smaller.as_ptr(), ptr);
    assert!(smaller.iter().all(|&b| b == 0));

    // `clear()` preserves capacity
    scratch.clear();
    assert_eq!(scratch.capacity(), cap);

    let pre = ScratchBuf::with_capacity(256);
    assert!(pre.capacity() >= 256);
}

#[test]
fn from_raw_parts_and_ensure_size_validate_invariants() {
    // `step < packed_row` rejected
    assert!(matches!(
        Mat::from_raw_parts(vec![0u8; 32], 2, 4, 8, 3, ElementType::U8),
        Err(RustCvError::InvalidDimensions(_))
    ));
    // Buffer shorter than `(rows - 1) * step + packed_row` rejected
    assert!(matches!(
        Mat::from_raw_parts(vec![0u8; 20], 2, 4, 16, 3, ElementType::U8),
        Err(RustCvError::InvalidDimensions(_))
    ));
    // Exact minimal strided buffer (`(2 - 1) * 16 + 12 = 28` bytes, no trailing pad on last row) succeeds
    let exact_last_row = Mat::from_raw_parts(vec![0u8; 28], 2, 4, 16, 3, ElementType::U8).unwrap();
    assert_eq!(exact_last_row.row_bytes(1).len(), 12);

    // `ensure_size` reuses allocation and preserves previous state on validation error
    let mut m = Mat::try_new(4, 4, 3).unwrap();
    let ptr = m.data.as_ptr();
    m.ensure_size(2, 4, 3, ElementType::U8).unwrap();
    assert_eq!(m.data.as_ptr(), ptr);
    assert_eq!((m.rows, m.cols, m.step), (2, 4, 12));

    assert!(m.ensure_size(-1, 4, 3, ElementType::U8).is_err());
    assert_eq!((m.rows, m.cols), (2, 4));
}

#[test]
fn scratch_buf_try_methods_reuse_zero_and_reject_overflow() {
    let mut scratch = ScratchBuf::new();

    let s = scratch.try_as_mut_slice(128).unwrap();
    assert_eq!(s.len(), 128);
    s.fill(0xCD);
    let ptr = s.as_ptr();
    let cap = scratch.capacity();
    assert!(cap >= 128);

    let zeroed = scratch.try_as_zeroed_slice(64).unwrap();
    assert_eq!(zeroed.as_ptr(), ptr);
    assert_eq!(zeroed.len(), 64);
    assert!(zeroed.iter().all(|&b| b == 0));

    assert!(matches!(
        scratch.try_as_mut_slice(usize::MAX),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
    assert!(matches!(
        scratch.try_as_zeroed_slice(usize::MAX),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
    assert!(matches!(
        scratch.try_as_mut_slice((isize::MAX as usize) + 1),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
    assert_eq!(scratch.capacity(), cap);
}

#[test]
fn roi_and_roi_mut_reject_base_offset_plus_span_overflow() {
    // Choose `step` so `base_offset` (`1 * step`) and `span` (`1 * step + 1`) each fit
    // individually in `usize`, while `base_offset + span` overflows `usize`.
    let step = (usize::MAX / 2) + 1;
    let mut mat = Mat {
        data: vec![0u8; 16],
        rows: 4,
        cols: 4,
        step,
        channels: 1,
        elem_type: ElementType::U8,
        color_space: ColorSpace::Srgb,
        color_range: ColorRange::Full,
        layout: TensorLayout::Hwc,
    };
    let rect = Rect::new(0, 1, 1, 2);

    assert!(matches!(mat.roi(rect), Err(RustCvError::InvalidRoi(_))));
    assert!(matches!(mat.roi_mut(rect), Err(RustCvError::InvalidRoi(_))));
}

#[test]
fn ensure_size_resets_colorimetry_on_success_and_preserves_on_error() {
    let mut m = Mat::try_new(4, 4, 3).unwrap();
    m.color_space = ColorSpace::Bt601;
    m.color_range = ColorRange::Limited;

    // Failed validation must leave existing colorimetry intact.
    assert!(m.ensure_size(-1, 4, 3, ElementType::U8).is_err());
    assert_eq!(m.color_space, ColorSpace::Bt601);
    assert_eq!(m.color_range, ColorRange::Limited);

    // Successful resize resets colorimetry to defaults so reused mats do not carry stale tags.
    m.ensure_size(2, 4, 3, ElementType::U8).unwrap();
    assert_eq!(m.color_space, ColorSpace::Srgb);
    assert_eq!(m.color_range, ColorRange::Full);
}

#[test]
fn tensor_layout_chw_allocation_planes_strided_clone_and_hwc_guards() {
    let mut chw = Mat::try_new_chw(4, 6, 3, ElementType::F32).unwrap();
    assert_eq!(chw.layout, TensorLayout::Chw);
    assert_eq!(chw.step, 6 * 4);
    assert_eq!(chw.row_byte_width(), 6 * 4);
    assert_eq!(chw.plane_bytes(), 4 * 6 * 4);
    assert_eq!(chw.data.len(), 3 * 4 * 6 * 4);
    assert!(chw.is_continuous());

    // Write distinct markers into each channel plane via `try_plane_row_bytes_mut`.
    for c in 0..3u8 {
        for r in 0..4i32 {
            let row = chw.try_plane_row_bytes_mut(c, r).unwrap();
            assert_eq!(row.len(), 6 * 4);
            let val = (c as f32) * 100.0 + (r as f32);
            row[0..4].copy_from_slice(&val.to_ne_bytes());
        }
    }
    assert_eq!(chw.try_plane_bytes(0).unwrap().len(), 4 * 6 * 4);
    assert_eq!(
        chw.try_plane_bytes(2).unwrap()[0..4],
        200.0f32.to_ne_bytes()
    );
    assert!(matches!(
        chw.try_plane_bytes(3),
        Err(RustCvError::UnsupportedChannels { .. })
    ));

    // HWC-only operations must reject CHW matrices cleanly instead of misinterpreting planes.
    assert!(matches!(
        chw.try_row_bytes(0),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        chw.roi(Rect::new(0, 0, 2, 2)),
        Err(RustCvError::InvalidRoi(_))
    ));
    assert!(matches!(
        chw.validate_hwc("test"),
        Err(RustCvError::UnsupportedFormat(_))
    ));

    // Strided CHW matrix + `clone_packed()` preserves layout and strips trailing row padding.
    let strided_step = 8usize; // 4 cols * 1 byte U8 + 4 bytes padding per row
    let mut raw = vec![0xAAu8; 3 * 2 * strided_step];
    for c in 0..3usize {
        for r in 0..2usize {
            let base = (c * 2 + r) * strided_step;
            raw[base..base + 4].copy_from_slice(&[c as u8, r as u8, 10, 20]);
        }
    }
    let strided = Mat::from_raw_parts_with_layout(
        raw,
        2,
        4,
        strided_step,
        3,
        ElementType::U8,
        TensorLayout::Chw,
    )
    .unwrap();
    assert!(!strided.is_continuous());
    let packed = strided.clone_packed();
    assert_eq!(packed.layout, TensorLayout::Chw);
    assert!(packed.is_continuous());
    assert_eq!(packed.step, 4);
    assert_eq!(packed.try_plane_row_bytes(2, 1).unwrap(), &[2, 1, 10, 20]);

    // `ensure_size_with_layout` reuses existing capacity without reallocation, and `ensure_size`
    // resets layout back to Hwc.
    let ptr = chw.data.as_ptr();
    chw.ensure_size_with_layout(2, 4, 3, ElementType::F16, TensorLayout::Chw)
        .unwrap();
    assert_eq!(chw.data.as_ptr(), ptr);
    assert_eq!(chw.layout, TensorLayout::Chw);
    assert_eq!(chw.step, 8);

    chw.ensure_size(2, 4, 3, ElementType::U8).unwrap();
    assert_eq!(chw.layout, TensorLayout::Hwc);
    assert_eq!(chw.step, 12);
    assert!(chw.validate_hwc("test").is_ok());

    // `try_plane_bytes` rejects HWC matrices.
    assert!(matches!(
        chw.try_plane_bytes(0),
        Err(RustCvError::UnsupportedFormat(_))
    ));
}

#[test]
fn try_new_aligned_and_ensure_size_aligned_round_step_to_power_of_two() {
    // 10 cols * 3 ch * 1 byte = 30 -> aligned to 64 bytes
    let m = Mat::try_new_aligned(4, 10, 3, ElementType::U8, TensorLayout::Hwc, 64).unwrap();
    assert_eq!(m.step, 64);
    assert_eq!(m.data.len(), 4 * 64);
    assert!(!m.is_continuous());
    assert_eq!(m.row_bytes(3).len(), 30);

    // CHW aligned: 10 cols * 4 bytes (F32) = 40 -> aligned to 64 bytes
    let mut chw = Mat::try_new_aligned(3, 10, 3, ElementType::F32, TensorLayout::Chw, 64).unwrap();
    assert_eq!(chw.step, 64);
    assert_eq!(chw.plane_bytes(), 3 * 64);
    assert_eq!(chw.data.len(), 3 * 3 * 64);

    // Non-power-of-two or > isize::MAX alignment rejected cleanly without mutating existing matrix.
    assert!(matches!(
        chw.ensure_size_aligned(2, 4, 3, ElementType::U8, TensorLayout::Hwc, 48),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        Mat::try_new_aligned(
            0,
            1,
            1,
            ElementType::U8,
            TensorLayout::Hwc,
            1usize << (usize::BITS - 1)
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert_eq!(chw.layout, TensorLayout::Chw);
    assert_eq!(chw.step, 64);

    // Empty zero-col CHW matrix reports `plane_bytes() == 0`.
    let empty_chw = Mat::from_raw_parts_with_layout(
        Vec::new(),
        4,
        0,
        64,
        3,
        ElementType::U8,
        TensorLayout::Chw,
    )
    .unwrap();
    assert!(empty_chw.is_empty());
    assert_eq!(empty_chw.plane_bytes(), 0);

    // Reusing existing capacity with `ensure_size_aligned` does not reallocate.
    let ptr = chw.data.as_ptr();
    chw.ensure_size_aligned(2, 5, 3, ElementType::U8, TensorLayout::Hwc, 64)
        .unwrap();
    assert_eq!(chw.data.as_ptr(), ptr);
    assert_eq!(chw.step, 64);
    assert_eq!(chw.layout, TensorLayout::Hwc);
}
