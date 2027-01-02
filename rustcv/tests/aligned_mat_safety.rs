//! Black-box acceptance tests for Issue #33:
//! First-class [`AlignedMat`], [`AlignedMatPool`], `Mat` <-> `AlignedMat` bridges,
//! `dlpack` and `ndarray` interoperability, and strict base-pointer + stride alignment.

use rustcv::{
    AlignedBuf, AlignedMat, AlignedMatPool, ColorRange, ColorSpace, DLPackVersion, ElementType,
    Mat, MatPool, RustCvError, TensorLayout, F16, PAGE_ALIGN, SIMD_ALIGN,
};

#[cfg(feature = "ndarray")]
use ndarray::Array3;

fn check_base_and_rows_aligned(mat: &AlignedMat, base_align: usize, row_align: usize) {
    let base_addr = mat.as_ptr() as usize;
    assert_eq!(
        base_addr % base_align,
        0,
        "base pointer 0x{base_addr:x} not aligned to {base_align}"
    );
    assert_eq!(
        mat.step() % row_align,
        0,
        "row step {} not aligned to {row_align}",
        mat.step()
    );
    assert!(
        mat.step() >= mat.row_byte_width(),
        "step {} < row_byte_width {}",
        mat.step(),
        mat.row_byte_width()
    );
    let ptr_align = base_align.min(row_align).max(mat.elem_type().byte_size());
    match mat.layout() {
        TensorLayout::Hwc => {
            for r in 0..mat.rows() {
                let row = mat.try_row_bytes(r).expect("valid HWC row");
                let r_addr = row.as_ptr() as usize;
                assert_eq!(
                    r_addr % row_align,
                    0,
                    "HWC row {r} pointer 0x{r_addr:x} not aligned to {row_align}"
                );
                assert_eq!(
                    r_addr % ptr_align,
                    0,
                    "HWC row {r} pointer 0x{r_addr:x} not aligned to {ptr_align}"
                );
            }
        }
        TensorLayout::Chw => {
            for c in 0..mat.channels() {
                for r in 0..mat.rows() {
                    let row = mat.try_plane_row_bytes(c, r).expect("valid CHW plane row");
                    let r_addr = row.as_ptr() as usize;
                    assert_eq!(
                        r_addr % row_align,
                        0,
                        "CHW plane {c} row {r} pointer 0x{r_addr:x} not aligned to {row_align}"
                    );
                    assert_eq!(
                        r_addr % ptr_align,
                        0,
                        "CHW plane {c} row {r} pointer 0x{r_addr:x} not aligned to {ptr_align}"
                    );
                }
            }
        }
        _ => panic!("unexpected TensorLayout"),
    }
}

#[test]
fn aligned_mat_guarantees_base_and_stride_alignment_for_simd_page_and_typed_elements() {
    // 1. SIMD alignment across HWC/CHW and U8/F32 with non-aligned logical row widths.
    for layout in [TensorLayout::Hwc, TensorLayout::Chw] {
        for elem_type in [ElementType::U8, ElementType::F32] {
            let mat = AlignedMat::try_new_simd(5, 7, 3, elem_type, layout)
                .expect("try_new_simd should succeed");
            assert_eq!(mat.alignment(), SIMD_ALIGN);
            assert_eq!(mat.rows(), 5);
            assert_eq!(mat.cols(), 7);
            assert_eq!(mat.channels(), 3);
            assert_eq!(mat.elem_type(), elem_type);
            assert_eq!(mat.layout(), layout);
            assert!(!mat.is_empty());
            check_base_and_rows_aligned(&mat, SIMD_ALIGN, SIMD_ALIGN);
        }
    }

    // 2. Page alignment (4096 bytes) for both base pointer and row stride.
    let page_hwc = AlignedMat::try_new_aligned(
        3,
        5,
        3,
        ElementType::U8,
        TensorLayout::Hwc,
        PAGE_ALIGN,
        PAGE_ALIGN,
    )
    .expect("try_new_aligned PAGE_ALIGN HWC");
    assert_eq!(page_hwc.alignment(), PAGE_ALIGN);
    check_base_and_rows_aligned(&page_hwc, PAGE_ALIGN, PAGE_ALIGN);

    let page_chw = AlignedMat::try_new_aligned(
        3,
        5,
        3,
        ElementType::F32,
        TensorLayout::Chw,
        PAGE_ALIGN,
        PAGE_ALIGN,
    )
    .expect("try_new_aligned PAGE_ALIGN CHW");
    assert_eq!(page_chw.alignment(), PAGE_ALIGN);
    check_base_and_rows_aligned(&page_chw, PAGE_ALIGN, PAGE_ALIGN);

    // 3. Typed elements guarantee base-pointer alignment >= elem_type.byte_size() even with row_align = 1.
    for elem_type in [
        ElementType::F32,
        ElementType::F16,
        ElementType::U16,
        ElementType::I16,
    ] {
        let typed = AlignedMat::try_new_with_type(4, 5, 3, elem_type)
            .expect("try_new_with_type should succeed");
        let min_align = elem_type.byte_size();
        assert!(
            typed.alignment() >= min_align,
            "alignment {} < elem byte_size {min_align} for {elem_type:?}",
            typed.alignment()
        );
        assert_eq!(
            (typed.as_ptr() as usize) % min_align,
            0,
            "base pointer not aligned to {min_align} for {elem_type:?}"
        );
        for r in 0..typed.rows() {
            let row = typed.try_row_bytes(r).expect("valid row");
            assert_eq!(
                (row.as_ptr() as usize) % min_align,
                0,
                "row {r} pointer not aligned to {min_align} for {elem_type:?}"
            );
        }

        // Also test explicit base_align = 1 with try_new_aligned for typed element: effective
        // base alignment must still be promoted to >= elem_type.byte_size().
        let promoted = AlignedMat::try_new_aligned(3, 3, 1, elem_type, TensorLayout::Hwc, 1, 1)
            .expect("try_new_aligned promotes base_align to elem_type.byte_size()");
        assert!(promoted.alignment() >= min_align);
        assert_eq!((promoted.as_ptr() as usize) % min_align, 0);
    }

    // 4. Empty AlignedMat and invalid alignment rejection.
    let empty = AlignedMat::empty(SIMD_ALIGN).expect("empty(SIMD_ALIGN)");
    assert!(empty.is_empty());
    assert_eq!(empty.alignment(), SIMD_ALIGN);
    assert_eq!((empty.as_ptr() as usize) % SIMD_ALIGN, 0);

    assert!(matches!(
        AlignedMat::empty(0),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        AlignedMat::empty(48),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        AlignedMat::try_new_aligned(4, 4, 3, ElementType::U8, TensorLayout::Hwc, 0, SIMD_ALIGN),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        AlignedMat::try_new_aligned(4, 4, 3, ElementType::U8, TensorLayout::Hwc, SIMD_ALIGN, 3),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn aligned_mat_from_buf_and_resize_reject_invalid_layouts_and_alignment() {
    // 1. Rejects AlignedBuf::new(1) for typed elements (F32 / F16 / U16 / I16).
    for elem_type in [
        ElementType::F32,
        ElementType::F16,
        ElementType::U16,
        ElementType::I16,
    ] {
        let unaligned_buf = AlignedBuf::new(1).expect("AlignedBuf::new(1)");
        let step = elem_type.byte_size();
        assert!(
            matches!(
                AlignedMat::from_buf(unaligned_buf, 1, 1, step, 1, elem_type, TensorLayout::Hwc),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "from_buf must reject align=1 buffer for {elem_type:?}"
        );

        let unaligned_empty_buf = AlignedBuf::new(1).expect("AlignedBuf::new(1)");
        assert!(
            matches!(
                AlignedMat::from_buf(
                    unaligned_empty_buf,
                    0,
                    0,
                    0,
                    1,
                    elem_type,
                    TensorLayout::Hwc
                ),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "from_buf must reject align=1 empty buffer for {elem_type:?}"
        );
    }

    // 2. Rejects step < packed_row, truncated buffer, and negative dims.
    let buf_big = AlignedBuf::simd_zeroed(256).expect("simd_zeroed(256)");
    assert!(matches!(
        AlignedMat::from_buf(buf_big, 4, 4, 8, 3, ElementType::U8, TensorLayout::Hwc),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // HWC 2x4x3 U8 with step=16 needs (2 - 1) * 16 + 12 = 28 bytes; 27 bytes must fail.
    let buf_short_hwc = AlignedBuf::simd_zeroed(27).expect("simd_zeroed(27)");
    assert!(matches!(
        AlignedMat::from_buf(
            buf_short_hwc,
            2,
            4,
            16,
            3,
            ElementType::U8,
            TensorLayout::Hwc
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // Exact minimal HWC buffer (28 bytes) succeeds.
    let buf_exact_hwc = AlignedBuf::simd_zeroed(28).expect("simd_zeroed(28)");
    let ok_hwc = AlignedMat::from_buf(
        buf_exact_hwc,
        2,
        4,
        16,
        3,
        ElementType::U8,
        TensorLayout::Hwc,
    )
    .expect("exact strided HWC buffer should succeed");
    assert_eq!(ok_hwc.try_row_bytes(1).expect("row 1").len(), 12);

    // CHW 2x4x3 U8 with step=16 needs 3 * 2 * 16 (or (3-1)*32 + 1*16 + 4 = 84); 80 bytes fails.
    let buf_short_chw = AlignedBuf::simd_zeroed(80).expect("simd_zeroed(80)");
    assert!(matches!(
        AlignedMat::from_buf(
            buf_short_chw,
            2,
            4,
            16,
            3,
            ElementType::U8,
            TensorLayout::Chw
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // Negative dimensions.
    assert!(matches!(
        AlignedMat::from_buf(
            AlignedBuf::simd_zeroed(64).unwrap(),
            -1,
            4,
            16,
            3,
            ElementType::U8,
            TensorLayout::Hwc
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        AlignedMat::from_buf(
            AlignedBuf::simd_zeroed(64).unwrap(),
            4,
            -2,
            16,
            3,
            ElementType::U8,
            TensorLayout::Hwc
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // 3. Rejects try_resize_aligned to F32/F16/U16/I16 when AlignedMat was created with align = 1 (U8).
    let mut u8_align1 =
        AlignedMat::try_new_aligned(4, 4, 3, ElementType::U8, TensorLayout::Hwc, 1, 1)
            .expect("U8 align=1");
    assert_eq!(u8_align1.alignment(), 1);
    for elem_type in [
        ElementType::F32,
        ElementType::F16,
        ElementType::U16,
        ElementType::I16,
    ] {
        assert!(
            matches!(
                u8_align1.try_resize_aligned(2, 2, 1, elem_type, TensorLayout::Hwc, 1),
                Err(RustCvError::InvalidDimensions(_))
            ),
            "try_resize_aligned on align=1 buffer must reject {elem_type:?}"
        );
    }
    // Failed resize preserves original dimensions and layout.
    assert_eq!(
        (u8_align1.rows(), u8_align1.cols(), u8_align1.elem_type()),
        (4, 4, ElementType::U8)
    );

    // 4. Steady-state zero-reallocation try_resize_aligned within capacity.
    let mut simd = AlignedMat::try_new_simd(32, 32, 3, ElementType::U8, TensorLayout::Hwc)
        .expect("initial SIMD AlignedMat");
    // Step for 32*3 = 96 rounded to 64 is 128 -> total 32 * 128 = 4096 bytes.
    let orig_ptr = simd.as_ptr();
    simd.set_color_space(ColorSpace::Bt709);
    simd.set_color_range(ColorRange::Limited);

    // Shrink within capacity.
    simd.try_resize_aligned(8, 8, 3, ElementType::U8, TensorLayout::Hwc, SIMD_ALIGN)
        .expect("shrink within capacity");
    assert_eq!(simd.as_ptr(), orig_ptr, "shrink must not reallocate");
    assert_eq!(simd.color_space(), ColorSpace::Srgb);
    assert_eq!(simd.color_range(), ColorRange::Full);
    check_base_and_rows_aligned(&simd, SIMD_ALIGN, SIMD_ALIGN);

    // Re-grow to a different layout and typed element still within 4096-byte capacity:
    // 16 * 8 * 3 * 4 = 1536 (with step = 128 -> 16 * 128 = 2048 <= 4096).
    simd.try_resize_aligned(16, 8, 3, ElementType::F32, TensorLayout::Hwc, SIMD_ALIGN)
        .expect("re-grow within capacity");
    assert_eq!(
        simd.as_ptr(),
        orig_ptr,
        "re-grow within capacity must not reallocate"
    );
    check_base_and_rows_aligned(&simd, SIMD_ALIGN, SIMD_ALIGN);
    assert!(simd.as_slice().iter().all(|&b| b == 0));
}

#[test]
fn aligned_mat_and_mat_conversions_preserve_pixels_and_metadata() {
    // 1. Padded-stride HWC Mat with non-default colorimetry -> to_aligned_mat -> to_mat.
    let mut src_hwc = Mat::try_new_aligned(6, 5, 3, ElementType::U8, TensorLayout::Hwc, 32)
        .expect("padded HWC Mat");
    src_hwc.color_space = ColorSpace::Bt709;
    src_hwc.color_range = ColorRange::Limited;
    for r in 0..src_hwc.rows {
        let row = src_hwc.try_row_bytes_mut(r).unwrap();
        for (i, b) in row.iter_mut().enumerate() {
            *b = ((r as usize * 31 + i * 17 + 5) & 0xFF) as u8;
        }
    }

    let aligned_hwc = src_hwc
        .to_aligned_mat(SIMD_ALIGN, SIMD_ALIGN)
        .expect("Mat::to_aligned_mat HWC");
    check_base_and_rows_aligned(&aligned_hwc, SIMD_ALIGN, SIMD_ALIGN);
    assert_eq!(aligned_hwc.color_space(), ColorSpace::Bt709);
    assert_eq!(aligned_hwc.color_range(), ColorRange::Limited);
    assert_eq!(aligned_hwc.layout(), TensorLayout::Hwc);
    for r in 0..src_hwc.rows {
        assert_eq!(
            aligned_hwc.try_row_bytes(r).unwrap(),
            src_hwc.try_row_bytes(r).unwrap()
        );
    }

    // as_view / as_view_mut preserve colorimetry and mutate in place.
    {
        let view = aligned_hwc.as_view().expect("HWC as_view");
        assert_eq!(view.color_space(), ColorSpace::Bt709);
        assert_eq!(view.color_range(), ColorRange::Limited);
        assert_eq!(view.rows(), 6);
        assert_eq!(view.cols(), 5);
        assert_eq!(view.row_bytes(2), src_hwc.try_row_bytes(2).unwrap());
    }

    let mut aligned_mut = aligned_hwc.clone();
    {
        let mut view_mut = aligned_mut.as_view_mut().expect("HWC as_view_mut");
        assert_eq!(view_mut.color_space(), ColorSpace::Bt709);
        assert_eq!(view_mut.color_range(), ColorRange::Limited);
        view_mut.row_bytes_mut(1)[0..3].copy_from_slice(&[201, 202, 203]);
    }
    assert_eq!(
        &aligned_mut.try_row_bytes(1).unwrap()[0..3],
        &[201, 202, 203]
    );

    let roundtrip_mat = aligned_mut.to_mat().expect("AlignedMat::to_mat HWC");
    assert_eq!(roundtrip_mat.color_space, ColorSpace::Bt709);
    assert_eq!(roundtrip_mat.color_range, ColorRange::Limited);
    assert_eq!(roundtrip_mat.layout, TensorLayout::Hwc);
    assert_eq!(
        &roundtrip_mat.try_row_bytes(1).unwrap()[0..3],
        &[201, 202, 203]
    );
    assert_eq!(
        roundtrip_mat.try_row_bytes(4).unwrap(),
        src_hwc.try_row_bytes(4).unwrap()
    );

    // 2. CHW F32 Mat -> AlignedMat::from_mat -> to_mat, and as_view rejected for CHW.
    let mut src_chw = Mat::try_new_chw(4, 5, 3, ElementType::F32).expect("CHW F32 Mat");
    src_chw.color_space = ColorSpace::Bt2020;
    src_chw.color_range = ColorRange::Full;
    for c in 0..3u8 {
        for r in 0..4 {
            let row = src_chw.try_plane_row_bytes_mut(c, r).unwrap();
            for x in 0..5 {
                let val = (c as f32) * 100.0 + (r as f32) * 10.0 + (x as f32);
                row[x * 4..x * 4 + 4].copy_from_slice(&val.to_ne_bytes());
            }
        }
    }

    let aligned_chw =
        AlignedMat::from_mat(&src_chw, SIMD_ALIGN, SIMD_ALIGN).expect("AlignedMat::from_mat CHW");
    check_base_and_rows_aligned(&aligned_chw, SIMD_ALIGN, SIMD_ALIGN);
    assert_eq!(aligned_chw.color_space(), ColorSpace::Bt2020);
    assert_eq!(aligned_chw.color_range(), ColorRange::Full);
    assert!(matches!(
        aligned_chw.as_view(),
        Err(RustCvError::UnsupportedFormat(_))
    ));

    let roundtrip_chw = aligned_chw.to_mat().expect("AlignedMat::to_mat CHW");
    assert_eq!(roundtrip_chw.layout, TensorLayout::Chw);
    assert_eq!(roundtrip_chw.color_space, ColorSpace::Bt2020);
    for c in 0..3u8 {
        for r in 0..4 {
            assert_eq!(
                roundtrip_chw.try_plane_row_bytes(c, r).unwrap(),
                src_chw.try_plane_row_bytes(c, r).unwrap()
            );
        }
    }

    // 3. Mat::from_aligned_buf and Mat::has_pointer_alignment.
    let mut abuf = AlignedBuf::zeroed(4 * 64, SIMD_ALIGN).expect("AlignedBuf");
    abuf.as_mut_slice()[0..6].copy_from_slice(&[11, 22, 33, 44, 55, 66]);
    let from_abuf = Mat::from_aligned_buf(&abuf, 4, 2, 64, 3, ElementType::U8, TensorLayout::Hwc)
        .expect("Mat::from_aligned_buf");
    assert_eq!(from_abuf.step, 64);
    assert_eq!(
        from_abuf.try_row_bytes(0).unwrap(),
        &[11, 22, 33, 44, 55, 66]
    );

    // Invalid step in Mat::from_aligned_buf must fail cleanly.
    assert!(matches!(
        Mat::from_aligned_buf(&abuf, 4, 2, 4, 3, ElementType::U8, TensorLayout::Hwc),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // has_pointer_alignment validates invalid alignments as false and valid alignments accurately.
    assert!(!from_abuf.has_pointer_alignment(0));
    assert!(!from_abuf.has_pointer_alignment(3));
    assert!(!from_abuf.has_pointer_alignment(48));
    assert!(from_abuf.has_pointer_alignment(1));
    let expected_simd_aligned = (from_abuf.data.as_ptr() as usize).is_multiple_of(SIMD_ALIGN);
    assert_eq!(
        from_abuf.has_pointer_alignment(SIMD_ALIGN),
        expected_simd_aligned
    );
}

#[test]
fn aligned_mat_dlpack_export_and_roundtrip_succeeds() {
    for layout in [TensorLayout::Hwc, TensorLayout::Chw] {
        for elem_type in [ElementType::F32, ElementType::F16, ElementType::U8] {
            let (rows, cols, channels): (i32, i32, u8) = (4, 5, 3);
            let mut mat = AlignedMat::try_new_simd(rows, cols, channels, elem_type, layout)
                .expect("try_new_simd");

            // Populate deterministic non-zero values.
            match (layout, elem_type) {
                (TensorLayout::Hwc, ElementType::F32) => {
                    for r in 0..rows {
                        let row = mat.try_row_bytes_mut(r).unwrap();
                        for x in 0..(cols as usize * channels as usize) {
                            let v = (r as f32) * 10.0 + (x as f32) * 0.25;
                            row[x * 4..x * 4 + 4].copy_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
                (TensorLayout::Chw, ElementType::F32) => {
                    for c in 0..channels {
                        for r in 0..rows {
                            let row = mat.try_plane_row_bytes_mut(c, r).unwrap();
                            for x in 0..cols as usize {
                                let v = (c as f32) * 100.0 + (r as f32) * 10.0 + (x as f32);
                                row[x * 4..x * 4 + 4].copy_from_slice(&v.to_ne_bytes());
                            }
                        }
                    }
                }
                (TensorLayout::Hwc, ElementType::F16) => {
                    for r in 0..rows {
                        let row = mat.try_row_bytes_mut(r).unwrap();
                        for x in 0..(cols as usize * channels as usize) {
                            let v = F16::from_f32((r as f32) + (x as f32) * 0.5);
                            row[x * 2..x * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
                (TensorLayout::Chw, ElementType::F16) => {
                    for c in 0..channels {
                        for r in 0..rows {
                            let row = mat.try_plane_row_bytes_mut(c, r).unwrap();
                            for x in 0..cols as usize {
                                let v = F16::from_f32(
                                    (c as f32) * 10.0 + (r as f32) + (x as f32) * 0.25,
                                );
                                row[x * 2..x * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                            }
                        }
                    }
                }
                (TensorLayout::Hwc, ElementType::U8) => {
                    for r in 0..rows {
                        let row = mat.try_row_bytes_mut(r).unwrap();
                        for (i, b) in row.iter_mut().enumerate() {
                            *b = ((r as usize * 37 + i * 11 + 3) & 0xFF) as u8;
                        }
                    }
                }
                (TensorLayout::Chw, ElementType::U8) => {
                    for c in 0..channels {
                        for r in 0..rows {
                            let row = mat.try_plane_row_bytes_mut(c, r).unwrap();
                            for (i, b) in row.iter_mut().enumerate() {
                                *b = ((c as usize * 53 + r as usize * 19 + i * 7 + 1) & 0xFF) as u8;
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }

            let expected_row_elem_stride = (mat.step() / elem_type.byte_size()) as i64;
            let h = i64::from(rows);
            let w = i64::from(cols);
            let c = i64::from(channels);
            let plane_elem_stride = h * expected_row_elem_stride;

            // 1. Borrowed 3D DLPack view (zero-copy).
            {
                let view3 = mat.as_dlpack_view().expect("as_dlpack_view");
                let dl3 = view3.as_dl_tensor();
                assert_eq!(dl3.data, mat.as_ptr() as *mut std::ffi::c_void);
                assert_eq!((dl3.data as usize) % SIMD_ALIGN, 0);
                match layout {
                    TensorLayout::Hwc => {
                        assert_eq!(view3.shape(), &[h, w, c]);
                        assert_eq!(view3.strides(), &[expected_row_elem_stride, c, 1]);
                    }
                    TensorLayout::Chw => {
                        assert_eq!(view3.shape(), &[c, h, w]);
                        assert_eq!(
                            view3.strides(),
                            &[plane_elem_stride, expected_row_elem_stride, 1]
                        );
                    }
                    _ => unreachable!(),
                }
            }

            // 2. Borrowed 4D DLPack view (zero-copy).
            {
                let view4 = mat.as_dlpack_view_4d().expect("as_dlpack_view_4d");
                let dl4 = view4.as_dl_tensor();
                assert_eq!(dl4.data, mat.as_ptr() as *mut std::ffi::c_void);
                assert_eq!((dl4.data as usize) % SIMD_ALIGN, 0);
                match layout {
                    TensorLayout::Hwc => {
                        assert_eq!(view4.shape(), &[1, h, w, c]);
                        assert_eq!(
                            view4.strides(),
                            &[plane_elem_stride, expected_row_elem_stride, c, 1]
                        );
                    }
                    TensorLayout::Chw => {
                        assert_eq!(view4.shape(), &[1, c, h, w]);
                        assert_eq!(
                            view4.strides(),
                            &[
                                c * plane_elem_stride,
                                plane_elem_stride,
                                expected_row_elem_stride,
                                1
                            ]
                        );
                    }
                    _ => unreachable!(),
                }
            }

            let reference_mat = mat.to_mat().expect("to_mat reference");

            // 3. Owned classic DlPackTensor preserves alignment and round-trips pixels.
            let dl_owned = mat.clone().into_dlpack().expect("into_dlpack");
            assert_eq!(
                (dl_owned.as_dl_tensor().data as usize) % SIMD_ALIGN,
                0,
                "owned DlPackTensor must preserve SIMD alignment"
            );
            if layout == TensorLayout::Hwc {
                let mat_view = dl_owned
                    .as_mat_view(TensorLayout::Hwc)
                    .expect("as_mat_view");
                assert_eq!(
                    mat_view.row_bytes(2),
                    reference_mat.try_row_bytes(2).unwrap()
                );
            }
            let imported = dl_owned.to_mat(layout).expect("DlPackTensor::to_mat");
            assert_eq!(
                (
                    imported.rows,
                    imported.cols,
                    imported.channels,
                    imported.layout
                ),
                (rows, cols, channels, layout)
            );
            match layout {
                TensorLayout::Hwc => {
                    for r in 0..rows {
                        assert_eq!(
                            imported.try_row_bytes(r).unwrap(),
                            reference_mat.try_row_bytes(r).unwrap()
                        );
                    }
                }
                TensorLayout::Chw => {
                    for ch in 0..channels {
                        for r in 0..rows {
                            assert_eq!(
                                imported.try_plane_row_bytes(ch, r).unwrap(),
                                reference_mat.try_plane_row_bytes(ch, r).unwrap()
                            );
                        }
                    }
                }
                _ => unreachable!(),
            }

            // 4. Owned versioned DlPackTensorVersioned preserves V1_0, alignment, and pixels.
            let dl_ver = mat.into_dlpack_versioned().expect("into_dlpack_versioned");
            assert_eq!(dl_ver.version(), DLPackVersion::V1_0);
            assert_eq!(
                (dl_ver.as_dl_tensor().data as usize) % SIMD_ALIGN,
                0,
                "owned DlPackTensorVersioned must preserve SIMD alignment"
            );
            let imported_ver = dl_ver
                .to_mat(layout)
                .expect("DlPackTensorVersioned::to_mat");
            match layout {
                TensorLayout::Hwc => {
                    for r in 0..rows {
                        assert_eq!(
                            imported_ver.try_row_bytes(r).unwrap(),
                            reference_mat.try_row_bytes(r).unwrap()
                        );
                    }
                }
                TensorLayout::Chw => {
                    for ch in 0..channels {
                        for r in 0..rows {
                            assert_eq!(
                                imported_ver.try_plane_row_bytes(ch, r).unwrap(),
                                reference_mat.try_plane_row_bytes(ch, r).unwrap()
                            );
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(feature = "ndarray")]
#[test]
fn aligned_mat_ndarray_interop_roundtrip() {
    // 1. F32 HWC & CHW zero-copy mutable/immutable 3D & 4D views + from_array_view3.
    for layout in [TensorLayout::Hwc, TensorLayout::Chw] {
        let mut f32_mat = AlignedMat::try_new_simd(4, 5, 3, ElementType::F32, layout)
            .expect("SIMD F32 AlignedMat");
        let base_ptr = f32_mat.as_ptr().cast::<f32>();
        assert_eq!((base_ptr as usize) % SIMD_ALIGN, 0);

        {
            let mut v3 = f32_mat
                .as_array_view_mut3::<f32>()
                .expect("as_array_view_mut3");
            assert_eq!(v3.as_ptr(), base_ptr);
            match layout {
                TensorLayout::Hwc => {
                    assert_eq!(v3.dim(), (4, 5, 3));
                    for r in 0..4 {
                        for x in 0..5 {
                            for c in 0..3 {
                                v3[[r, x, c]] = (r * 100 + x * 10 + c) as f32;
                            }
                        }
                    }
                }
                TensorLayout::Chw => {
                    assert_eq!(v3.dim(), (3, 4, 5));
                    for c in 0..3 {
                        for r in 0..4 {
                            for x in 0..5 {
                                v3[[c, r, x]] = (c * 100 + r * 10 + x) as f32;
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }

        {
            let mut v4 = f32_mat
                .as_array_view_mut4::<f32>()
                .expect("as_array_view_mut4");
            assert_eq!(v4.as_ptr(), base_ptr);
            match layout {
                TensorLayout::Hwc => {
                    assert_eq!(v4.dim(), (1, 4, 5, 3));
                    assert_eq!(v4[[0, 2, 3, 1]], 231.0);
                    v4[[0, 1, 4, 2]] = -9.5;
                }
                TensorLayout::Chw => {
                    assert_eq!(v4.dim(), (1, 3, 4, 5));
                    assert_eq!(v4[[0, 2, 3, 4]], 234.0);
                    v4[[0, 1, 2, 3]] = -7.25;
                }
                _ => unreachable!(),
            }
        }

        let ro4 = f32_mat.as_array_view4::<f32>().expect("as_array_view4");
        assert_eq!(ro4.as_ptr(), base_ptr);
        match layout {
            TensorLayout::Hwc => assert_eq!(ro4[[0, 1, 4, 2]], -9.5),
            TensorLayout::Chw => assert_eq!(ro4[[0, 1, 2, 3]], -7.25),
            _ => unreachable!(),
        }

        let ro3 = f32_mat.as_array_view3::<f32>().expect("as_array_view3");
        let imported = AlignedMat::from_array_view3(ro3, layout, SIMD_ALIGN, SIMD_ALIGN)
            .expect("AlignedMat::from_array_view3 F32");
        check_base_and_rows_aligned(&imported, SIMD_ALIGN, SIMD_ALIGN);
        assert_eq!(
            imported.as_array_view3::<f32>().unwrap(),
            f32_mat.as_array_view3::<f32>().unwrap()
        );
    }

    // 2. F16 and U8 round-trips (HWC and CHW).
    for layout in [TensorLayout::Hwc, TensorLayout::Chw] {
        let mut f16_mat = AlignedMat::try_new_simd(3, 4, 3, ElementType::F16, layout)
            .expect("SIMD F16 AlignedMat");
        {
            let mut v3 = f16_mat.as_array_view_mut3::<F16>().unwrap();
            v3[[1, 2, 2]] = F16::from_f32(6.5);
        }
        assert_eq!(
            f16_mat.as_array_view4::<F16>().unwrap()[[0, 1, 2, 2]].to_f32(),
            6.5
        );
        let f16_reimported = AlignedMat::from_array_view3(
            f16_mat.as_array_view3::<F16>().unwrap(),
            layout,
            SIMD_ALIGN,
            SIMD_ALIGN,
        )
        .unwrap();
        check_base_and_rows_aligned(&f16_reimported, SIMD_ALIGN, SIMD_ALIGN);
        assert_eq!(
            f16_reimported.as_array_view3::<F16>().unwrap()[[1, 2, 2]].to_f32(),
            6.5
        );

        let mut u8_mat =
            AlignedMat::try_new_simd(3, 4, 3, ElementType::U8, layout).expect("SIMD U8 AlignedMat");
        {
            let mut v4 = u8_mat.as_array_view_mut4::<u8>().unwrap();
            v4[[0, 2, 1, 0]] = 199;
        }
        assert_eq!(u8_mat.as_array_view3::<u8>().unwrap()[[2, 1, 0]], 199);

        // Type mismatch must return UnsupportedFormat.
        assert!(matches!(
            u8_mat.as_array_view3::<f32>(),
            Err(RustCvError::UnsupportedFormat(_))
        ));
    }

    // 3. Non-contiguous transposed Array3 -> AlignedMat::from_array_view3.
    let raw = Array3::from_shape_fn((5, 4, 3), |(x, y, c)| (x * 10 + y * 3 + c) as u8);
    let transposed = raw.view().permuted_axes([1, 0, 2]);
    assert!(!transposed.is_standard_layout());
    let from_transposed =
        AlignedMat::from_array_view3(transposed, TensorLayout::Hwc, SIMD_ALIGN, SIMD_ALIGN)
            .expect("from_array_view3 on non-contiguous view");
    check_base_and_rows_aligned(&from_transposed, SIMD_ALIGN, SIMD_ALIGN);
    assert_eq!(from_transposed.as_array_view3::<u8>().unwrap(), transposed);
}

#[test]
fn aligned_mat_pool_enforces_alignment_bounds_and_zero_alloc_reuse() {
    // 1. Rejects invalid base_align (0 or non-power-of-two).
    assert!(matches!(
        AlignedMatPool::new(2, 0),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        AlignedMatPool::new(2, 48),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // 2. Pool lifecycle, alignment, prewarm, zero-alloc reuse, max_pooled cap, and clear.
    let pool = AlignedMatPool::new(2, SIMD_ALIGN).expect("AlignedMatPool::new(2, SIMD_ALIGN)");
    assert!(pool.is_empty());
    assert_eq!(pool.max_pooled(), 2);
    assert_eq!(pool.alignment(), SIMD_ALIGN);

    pool.prewarm(
        2,
        16,
        16,
        3,
        ElementType::F32,
        TensorLayout::Hwc,
        SIMD_ALIGN,
    )
    .expect("prewarm");
    assert_eq!(pool.len(), 2);

    let (p1, p2) = {
        let a = pool
            .acquire_simd(16, 16, 3, ElementType::F32, TensorLayout::Hwc)
            .expect("acquire_simd a");
        let b = pool
            .acquire_simd(16, 16, 3, ElementType::F32, TensorLayout::Hwc)
            .expect("acquire_simd b");
        assert_eq!(pool.len(), 0);
        check_base_and_rows_aligned(&a, SIMD_ALIGN, SIMD_ALIGN);
        check_base_and_rows_aligned(&b, SIMD_ALIGN, SIMD_ALIGN);
        (a.as_ptr(), b.as_ptr())
    };
    assert_eq!(pool.len(), 2);

    // Re-acquiring smaller dimensions within prewarmed capacity reuses one of the exact pointers.
    {
        let c = pool
            .acquire_aligned(8, 8, 3, ElementType::U8, TensorLayout::Chw, SIMD_ALIGN)
            .expect("acquire_aligned reuse");
        check_base_and_rows_aligned(&c, SIMD_ALIGN, SIMD_ALIGN);
        assert!(
            c.as_ptr() == p1 || c.as_ptr() == p2,
            "reuse within capacity must not reallocate"
        );
    }
    assert_eq!(pool.len(), 2);

    // max_pooled caps idle buffers when >2 are checked out and dropped simultaneously.
    let m1 = pool
        .acquire_simd(4, 4, 3, ElementType::U8, TensorLayout::Hwc)
        .unwrap();
    let m2 = pool
        .acquire_simd(4, 4, 3, ElementType::U8, TensorLayout::Hwc)
        .unwrap();
    let m3 = pool
        .acquire_simd(4, 4, 3, ElementType::U8, TensorLayout::Hwc)
        .unwrap();
    assert_eq!(pool.len(), 0);
    drop(m1);
    drop(m2);
    drop(m3);
    assert_eq!(pool.len(), 2);

    // into_inner detaches without returning to pool.
    let detached_handle = pool
        .acquire_simd(4, 4, 3, ElementType::U8, TensorLayout::Hwc)
        .unwrap();
    let idle_before = pool.len();
    let detached = detached_handle.into_inner();
    check_base_and_rows_aligned(&detached, SIMD_ALIGN, SIMD_ALIGN);
    assert_eq!(pool.len(), idle_before);

    // clear empties pool cleanly.
    pool.clear();
    assert!(pool.is_empty());
    assert_eq!(pool.len(), 0);
}

#[cfg(all(not(miri), target_pointer_width = "64"))]
const fn pointer_width_oom_dims() -> (i32, i32) {
    (1_000_000_000, 1_000_000_000)
}

#[cfg(all(not(miri), target_pointer_width = "32"))]
const fn pointer_width_oom_dims() -> (i32, i32) {
    (32_768, 16_384)
}

#[test]
fn mat_pool_and_aligned_pool_oom_and_overflow_preserve_buffers_across_pointer_widths() {
    // Verify the 32-bit `u32` arithmetic invariant on every host (including 64-bit CI):
    // - (32_768, 16_384, F32) == 2 GiB == (i32::MAX as u32) + 1: fits in 32-bit `usize`
    //   without overflowing, yet exceeds `isize::MAX` so allocation rejects it as OOM.
    // - (1_000_000_000, 1_000_000_000, F32) overflows 32-bit `usize` (`u32`), which would
    //   yield `InvalidDimensions` instead of `MemoryLimitExceeded` on 32-bit targets.
    let bytes_32bit_oom = 32_768u32
        .checked_mul(16_384u32)
        .and_then(|elems| elems.checked_mul(ElementType::F32.byte_size() as u32));
    assert_eq!(bytes_32bit_oom, Some((i32::MAX as u32) + 1));
    assert!(bytes_32bit_oom.unwrap() > i32::MAX as u32);
    assert_eq!(1_000_000_000u32.checked_mul(4_000_000_000u32), None);

    // 1. Empty MatPool: OOM returns MemoryLimitExceeded, overflow returns InvalidDimensions,
    //    and neither pollutes the pool with a dummy buffer.
    // Miri aborts with host `resource exhaustion` on multi-exabyte allocation requests
    // instead of returning `TryReserveError`; skip only the OOM allocation calls under Miri.
    let empty_mat_pool = MatPool::new(4);
    #[cfg(not(miri))]
    {
        let (oom_rows, oom_cols) = pointer_width_oom_dims();
        assert!(matches!(
            empty_mat_pool.acquire(oom_rows, oom_cols, 1, ElementType::F32),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert!(empty_mat_pool.is_empty());
        assert_eq!(empty_mat_pool.len(), 0);

        assert!(matches!(
            empty_mat_pool.acquire_aligned(
                oom_rows,
                oom_cols,
                1,
                ElementType::F32,
                TensorLayout::Chw,
                SIMD_ALIGN,
            ),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert!(empty_mat_pool.is_empty());
    }

    assert!(matches!(
        empty_mat_pool.acquire(i32::MAX, i32::MAX, 4, ElementType::F32),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(empty_mat_pool.is_empty());

    // 2. Populated MatPool: both OOM and dimension overflow preserve len() and exact buffer ptr.
    let pop_mat_pool = MatPool::new(4);
    let mat_orig_ptr = {
        let m = pop_mat_pool.acquire(8, 8, 3, ElementType::U8).unwrap();
        m.data.as_ptr()
    };
    assert_eq!(pop_mat_pool.len(), 1);

    #[cfg(not(miri))]
    {
        let (oom_rows, oom_cols) = pointer_width_oom_dims();
        assert!(matches!(
            pop_mat_pool.acquire(oom_rows, oom_cols, 1, ElementType::F32),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert_eq!(pop_mat_pool.len(), 1);
    }

    assert!(matches!(
        pop_mat_pool.acquire(i32::MAX, i32::MAX, 4, ElementType::F32),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert_eq!(pop_mat_pool.len(), 1);

    let recovered_mat = pop_mat_pool.acquire(8, 8, 3, ElementType::U8).unwrap();
    assert_eq!(recovered_mat.data.as_ptr(), mat_orig_ptr);

    // 3. Empty AlignedMatPool: OOM returns MemoryLimitExceeded, overflow returns InvalidDimensions.
    let empty_aligned_pool = AlignedMatPool::new(4, SIMD_ALIGN).unwrap();
    #[cfg(not(miri))]
    {
        let (oom_rows, oom_cols) = pointer_width_oom_dims();
        assert!(matches!(
            empty_aligned_pool.acquire_aligned(
                oom_rows,
                oom_cols,
                1,
                ElementType::F32,
                TensorLayout::Hwc,
                SIMD_ALIGN,
            ),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert!(empty_aligned_pool.is_empty());
        assert_eq!(empty_aligned_pool.len(), 0);

        assert!(matches!(
            empty_aligned_pool.acquire_simd(
                oom_rows,
                oom_cols,
                1,
                ElementType::F32,
                TensorLayout::Chw
            ),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert!(empty_aligned_pool.is_empty());
    }

    assert!(matches!(
        empty_aligned_pool.acquire_aligned(
            i32::MAX,
            i32::MAX,
            4,
            ElementType::F32,
            TensorLayout::Hwc,
            SIMD_ALIGN,
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(empty_aligned_pool.is_empty());

    // 4. Populated AlignedMatPool: both OOM and overflow preserve len() and exact aligned ptr.
    let pop_aligned_pool = AlignedMatPool::new(4, SIMD_ALIGN).unwrap();
    let aligned_orig_ptr = {
        let m = pop_aligned_pool
            .acquire_simd(8, 8, 3, ElementType::U8, TensorLayout::Hwc)
            .unwrap();
        check_base_and_rows_aligned(&m, SIMD_ALIGN, SIMD_ALIGN);
        m.as_ptr()
    };
    assert_eq!(pop_aligned_pool.len(), 1);

    #[cfg(not(miri))]
    {
        let (oom_rows, oom_cols) = pointer_width_oom_dims();
        assert!(matches!(
            pop_aligned_pool.acquire_aligned(
                oom_rows,
                oom_cols,
                1,
                ElementType::F32,
                TensorLayout::Hwc,
                SIMD_ALIGN,
            ),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert_eq!(pop_aligned_pool.len(), 1);
    }

    assert!(matches!(
        pop_aligned_pool.acquire_aligned(
            i32::MAX,
            i32::MAX,
            4,
            ElementType::F32,
            TensorLayout::Hwc,
            SIMD_ALIGN,
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert_eq!(pop_aligned_pool.len(), 1);

    let recovered_aligned = pop_aligned_pool
        .acquire_simd(8, 8, 3, ElementType::U8, TensorLayout::Hwc)
        .unwrap();
    assert_eq!(recovered_aligned.as_ptr(), aligned_orig_ptr);
    check_base_and_rows_aligned(&recovered_aligned, SIMD_ALIGN, SIMD_ALIGN);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "static source contract test reads src/core/pool.rs from disk; covered by cargo test"
)]
fn pool_test_uses_pointer_width_safe_oom_dims() {
    let pool_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/core/pool.rs");
    if !pool_path.exists() {
        return;
    }
    let src = std::fs::read_to_string(&pool_path).expect("read src/core/pool.rs");
    let (_, tests_section) = src
        .split_once("#[cfg(test)]")
        .expect("pool.rs must contain #[cfg(test)] unit tests");

    let fn_marker =
        "fn mat_pool_validates_prewarm_handles_zero_cap_and_huge_count_without_panicking";
    let fn_start = tests_section
        .find(fn_marker)
        .expect("pool.rs must contain mat_pool_validates_prewarm_handles_zero_cap_and_huge_count_without_panicking");
    let after_sig = &tests_section[fn_start..];
    let body_start = after_sig.find('{').expect("test fn opening brace");
    let mut depth = 0usize;
    let mut body_end = after_sig.len();
    for (idx, ch) in after_sig[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    body_end = body_start + idx + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    let test_body = &after_sig[..body_end];

    assert!(
        tests_section.contains("target_pointer_width = \"64\""),
        "pool.rs unit tests must guard (1_000_000_000, 1_000_000_000) behind #[cfg(target_pointer_width = \"64\")] so 32-bit targets do not hit usize overflow"
    );
    assert!(
        tests_section.contains("32_768") && tests_section.contains("16_384"),
        "pool.rs unit tests must provide 32-bit pointer-width-safe OOM dimensions (32_768, 16_384)"
    );
    if !test_body.contains("target_pointer_width") {
        assert!(
            !test_body.contains("1_000_000_000"),
            "mat_pool_validates_prewarm_handles_zero_cap_and_huge_count_without_panicking must not pass hardcoded 1_000_000_000 unconditionally across 32-bit targets"
        );
    }
}
