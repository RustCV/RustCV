//! Geometric flip and 90-degree rotation operators (`flip`, `flip_into`, `rotate`, `rotate_into`).

use crate::core::mat::Mat;
use crate::error::{Result, RustCvError};

/// Axis along which to flip an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlipCode {
    /// Mirror left-to-right around the vertical Y-axis (OpenCV `flipCode > 0`).
    Horizontal,
    /// Mirror top-to-bottom around the horizontal X-axis (OpenCV `flipCode == 0`).
    Vertical,
    /// Mirror around both axes simultaneously (equivalent to 180-degree rotation).
    Both,
}

/// 90-degree increment rotation angle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotateCode {
    /// Rotate 90 degrees clockwise (`(rows, cols) -> (cols, rows)`).
    Rotate90Cw,
    /// Rotate 180 degrees (`(rows, cols) -> (rows, cols)`).
    Rotate180,
    /// Rotate 90 degrees counter-clockwise (`(rows, cols) -> (cols, rows)`).
    Rotate90Ccw,
}

/// Flip `src` along the axis specified by `code`, returning a newly allocated tightly packed [`Mat`].
pub fn flip(src: &Mat, code: FlipCode) -> Result<Mat> {
    let mut dst = Mat::empty();
    flip_into(src, &mut dst, code)?;
    Ok(dst)
}

/// Flip `src` into `dst`, reusing `dst`'s backing allocation when capacity suffices.
///
/// Works for all [`crate::core::mat::ElementType`]s (`U8`, `U16`, `F32`) and 1/3/4 channels,
/// while respecting arbitrary `src.step` row padding.
pub fn flip_into(src: &Mat, dst: &mut Mat, code: FlipCode) -> Result<()> {
    validate_src(src)?;

    dst.ensure_size(src.rows, src.cols, src.channels, src.elem_type)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let rows = src.rows;
    let pixel_bytes = src.pixel_bytes();

    match code {
        FlipCode::Horizontal => {
            for r in 0..rows {
                let src_row = src.try_row_bytes(r)?;
                let dst_row = dst.try_row_bytes_mut(r)?;
                copy_row_reversed(src_row, dst_row, pixel_bytes);
            }
        }
        FlipCode::Vertical => {
            for r in 0..rows {
                let src_row = src.try_row_bytes(rows - 1 - r)?;
                let dst_row = dst.try_row_bytes_mut(r)?;
                dst_row.copy_from_slice(src_row);
            }
        }
        FlipCode::Both => {
            for r in 0..rows {
                let src_row = src.try_row_bytes(rows - 1 - r)?;
                let dst_row = dst.try_row_bytes_mut(r)?;
                copy_row_reversed(src_row, dst_row, pixel_bytes);
            }
        }
    }

    Ok(())
}

/// Rotate `src` by a multiple of 90 degrees, returning a newly allocated tightly packed [`Mat`].
pub fn rotate(src: &Mat, code: RotateCode) -> Result<Mat> {
    let mut dst = Mat::empty();
    rotate_into(src, &mut dst, code)?;
    Ok(dst)
}

/// Rotate `src` into `dst`, reusing `dst`'s backing allocation when capacity suffices.
///
/// Works for all [`crate::core::mat::ElementType`]s (`U8`, `U16`, `F32`) and 1/3/4 channels,
/// while respecting arbitrary `src.step` row padding. Note that [`RotateCode::Rotate90Cw`]
/// and [`RotateCode::Rotate90Ccw`] swap dimensions `(rows, cols) -> (cols, rows)`.
pub fn rotate_into(src: &Mat, dst: &mut Mat, code: RotateCode) -> Result<()> {
    match code {
        RotateCode::Rotate180 => flip_into(src, dst, FlipCode::Both),
        RotateCode::Rotate90Cw => {
            validate_src(src)?;
            dst.ensure_size(src.cols, src.rows, src.channels, src.elem_type)?;
            dst.color_space = src.color_space;
            dst.color_range = src.color_range;
            dispatch_rotate_90_cw(src, dst)
        }
        RotateCode::Rotate90Ccw => {
            validate_src(src)?;
            dst.ensure_size(src.cols, src.rows, src.channels, src.elem_type)?;
            dst.color_space = src.color_space;
            dst.color_range = src.color_range;
            dispatch_rotate_90_ccw(src, dst)
        }
    }
}

fn validate_src(src: &Mat) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "source Mat is empty".to_string(),
        ));
    }
    if !matches!(src.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;
    Ok(())
}

fn copy_row_reversed_fixed<const N: usize>(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<N>();
    let (dst_px, _) = dst_row.as_chunks_mut::<N>();
    for (s, d) in src_px.iter().rev().zip(dst_px.iter_mut()) {
        *d = *s;
    }
}

fn copy_row_reversed(src_row: &[u8], dst_row: &mut [u8], pixel_bytes: usize) {
    match pixel_bytes {
        1 => copy_row_reversed_fixed::<1>(src_row, dst_row),
        2 => copy_row_reversed_fixed::<2>(src_row, dst_row),
        3 => copy_row_reversed_fixed::<3>(src_row, dst_row),
        4 => copy_row_reversed_fixed::<4>(src_row, dst_row),
        6 => copy_row_reversed_fixed::<6>(src_row, dst_row),
        8 => copy_row_reversed_fixed::<8>(src_row, dst_row),
        12 => copy_row_reversed_fixed::<12>(src_row, dst_row),
        16 => copy_row_reversed_fixed::<16>(src_row, dst_row),
        _ => {
            let n_px = src_row.len().checked_div(pixel_bytes).unwrap_or(0);
            for i in 0..n_px {
                let s_off = (n_px - 1 - i) * pixel_bytes;
                let d_off = i * pixel_bytes;
                dst_row[d_off..d_off + pixel_bytes]
                    .copy_from_slice(&src_row[s_off..s_off + pixel_bytes]);
            }
        }
    }
}

fn rotate_90_cw_fixed<const N: usize>(src: &Mat, dst: &mut Mat) -> Result<()> {
    let src_rows = src.rows;
    let dst_step = dst.step;
    for r in 0..src_rows {
        let src_row = src.try_row_bytes(r)?;
        let (src_px, _) = src_row.as_chunks::<N>();
        let dst_col_byte = ((src_rows - 1 - r) as usize) * N;
        for (c, px) in src_px.iter().enumerate() {
            let dst_off = c * dst_step + dst_col_byte;
            dst.data[dst_off..dst_off + N].copy_from_slice(px);
        }
    }
    Ok(())
}

fn dispatch_rotate_90_cw(src: &Mat, dst: &mut Mat) -> Result<()> {
    let pixel_bytes = src.pixel_bytes();
    match pixel_bytes {
        1 => rotate_90_cw_fixed::<1>(src, dst),
        2 => rotate_90_cw_fixed::<2>(src, dst),
        3 => rotate_90_cw_fixed::<3>(src, dst),
        4 => rotate_90_cw_fixed::<4>(src, dst),
        6 => rotate_90_cw_fixed::<6>(src, dst),
        8 => rotate_90_cw_fixed::<8>(src, dst),
        12 => rotate_90_cw_fixed::<12>(src, dst),
        16 => rotate_90_cw_fixed::<16>(src, dst),
        _ => {
            let src_rows = src.rows;
            let src_cols = src.cols as usize;
            let dst_step = dst.step;
            for r in 0..src_rows {
                let src_row = src.try_row_bytes(r)?;
                let dst_col_byte = ((src_rows - 1 - r) as usize) * pixel_bytes;
                for c in 0..src_cols {
                    let s_off = c * pixel_bytes;
                    let d_off = c * dst_step + dst_col_byte;
                    dst.data[d_off..d_off + pixel_bytes]
                        .copy_from_slice(&src_row[s_off..s_off + pixel_bytes]);
                }
            }
            Ok(())
        }
    }
}

fn rotate_90_ccw_fixed<const N: usize>(src: &Mat, dst: &mut Mat) -> Result<()> {
    let src_rows = src.rows;
    let src_cols = src.cols as usize;
    let dst_step = dst.step;
    for r in 0..src_rows {
        let src_row = src.try_row_bytes(r)?;
        let (src_px, _) = src_row.as_chunks::<N>();
        let dst_col_byte = (r as usize) * N;
        for (c, px) in src_px.iter().enumerate() {
            let dst_row = src_cols - 1 - c;
            let dst_off = dst_row * dst_step + dst_col_byte;
            dst.data[dst_off..dst_off + N].copy_from_slice(px);
        }
    }
    Ok(())
}

fn dispatch_rotate_90_ccw(src: &Mat, dst: &mut Mat) -> Result<()> {
    let pixel_bytes = src.pixel_bytes();
    match pixel_bytes {
        1 => rotate_90_ccw_fixed::<1>(src, dst),
        2 => rotate_90_ccw_fixed::<2>(src, dst),
        3 => rotate_90_ccw_fixed::<3>(src, dst),
        4 => rotate_90_ccw_fixed::<4>(src, dst),
        6 => rotate_90_ccw_fixed::<6>(src, dst),
        8 => rotate_90_ccw_fixed::<8>(src, dst),
        12 => rotate_90_ccw_fixed::<12>(src, dst),
        16 => rotate_90_ccw_fixed::<16>(src, dst),
        _ => {
            let src_rows = src.rows;
            let src_cols = src.cols as usize;
            let dst_step = dst.step;
            for r in 0..src_rows {
                let src_row = src.try_row_bytes(r)?;
                let dst_col_byte = (r as usize) * pixel_bytes;
                for c in 0..src_cols {
                    let s_off = c * pixel_bytes;
                    let dst_row = src_cols - 1 - c;
                    let d_off = dst_row * dst_step + dst_col_byte;
                    dst.data[d_off..d_off + pixel_bytes]
                        .copy_from_slice(&src_row[s_off..s_off + pixel_bytes]);
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mat::ElementType;

    fn make_rect_u8_1ch() -> Mat {
        // 2x3 image:
        // [1, 2, 3]
        // [4, 5, 6]
        let mut m = Mat::try_new(2, 3, 1).unwrap();
        m.row_bytes_mut(0).copy_from_slice(&[1, 2, 3]);
        m.row_bytes_mut(1).copy_from_slice(&[4, 5, 6]);
        m
    }

    #[test]
    fn flip_rectangular_all_codes() {
        let src = make_rect_u8_1ch();

        let fh = flip(&src, FlipCode::Horizontal).unwrap();
        assert_eq!(fh.rows, 2);
        assert_eq!(fh.cols, 3);
        assert_eq!(fh.row_bytes(0), &[3, 2, 1]);
        assert_eq!(fh.row_bytes(1), &[6, 5, 4]);

        let fv = flip(&src, FlipCode::Vertical).unwrap();
        assert_eq!(fv.row_bytes(0), &[4, 5, 6]);
        assert_eq!(fv.row_bytes(1), &[1, 2, 3]);

        let fb = flip(&src, FlipCode::Both).unwrap();
        assert_eq!(fb.row_bytes(0), &[6, 5, 4]);
        assert_eq!(fb.row_bytes(1), &[3, 2, 1]);

        // Double flip is identity for every FlipCode.
        for code in [FlipCode::Horizontal, FlipCode::Vertical, FlipCode::Both] {
            let once = flip(&src, code).unwrap();
            let twice = flip(&once, code).unwrap();
            assert_eq!(twice.data, src.data);
        }
    }

    #[test]
    fn rotate_rectangular_all_codes_and_four_rotations_identity() {
        let src = make_rect_u8_1ch();

        // 90 CW:
        // [4, 1]
        // [5, 2]
        // [6, 3]
        let cw = rotate(&src, RotateCode::Rotate90Cw).unwrap();
        assert_eq!((cw.rows, cw.cols), (3, 2));
        assert_eq!(cw.row_bytes(0), &[4, 1]);
        assert_eq!(cw.row_bytes(1), &[5, 2]);
        assert_eq!(cw.row_bytes(2), &[6, 3]);

        // 180:
        // [6, 5, 4]
        // [3, 2, 1]
        let r180 = rotate(&src, RotateCode::Rotate180).unwrap();
        assert_eq!((r180.rows, r180.cols), (2, 3));
        assert_eq!(r180.row_bytes(0), &[6, 5, 4]);
        assert_eq!(r180.row_bytes(1), &[3, 2, 1]);

        // 90 CCW:
        // [3, 6]
        // [2, 5]
        // [1, 4]
        let ccw = rotate(&src, RotateCode::Rotate90Ccw).unwrap();
        assert_eq!((ccw.rows, ccw.cols), (3, 2));
        assert_eq!(ccw.row_bytes(0), &[3, 6]);
        assert_eq!(ccw.row_bytes(1), &[2, 5]);
        assert_eq!(ccw.row_bytes(2), &[1, 4]);

        // 90 CW followed by 90 CCW is identity.
        let back = rotate(&cw, RotateCode::Rotate90Ccw).unwrap();
        assert_eq!((back.rows, back.cols), (src.rows, src.cols));
        assert_eq!(back.data, src.data);

        // 4 x 90 CW and 4 x 90 CCW are identity.
        let mut cur_cw = src.clone();
        let mut cur_ccw = src.clone();
        for _ in 0..4 {
            cur_cw = rotate(&cur_cw, RotateCode::Rotate90Cw).unwrap();
            cur_ccw = rotate(&cur_ccw, RotateCode::Rotate90Ccw).unwrap();
        }
        assert_eq!((cur_cw.rows, cur_cw.cols), (src.rows, src.cols));
        assert_eq!(cur_cw.data, src.data);
        assert_eq!((cur_ccw.rows, cur_ccw.cols), (src.rows, src.cols));
        assert_eq!(cur_ccw.data, src.data);
    }

    #[test]
    fn supports_all_channels_and_element_types() {
        for elem_type in [ElementType::U8, ElementType::U16, ElementType::F32] {
            for channels in [1u8, 3u8, 4u8] {
                let mut src = Mat::try_new_with_type(2, 3, channels, elem_type).unwrap();
                for (i, b) in src.data.iter_mut().enumerate() {
                    *b = ((i * 17 + 3) % 251) as u8;
                }

                // Double flip identity
                let fh = flip(
                    &flip(&src, FlipCode::Horizontal).unwrap(),
                    FlipCode::Horizontal,
                )
                .unwrap();
                assert_eq!(fh.data, src.data);

                let fv =
                    flip(&flip(&src, FlipCode::Vertical).unwrap(), FlipCode::Vertical).unwrap();
                assert_eq!(fv.data, src.data);

                // 90 CW then 90 CCW identity
                let cw = rotate(&src, RotateCode::Rotate90Cw).unwrap();
                assert_eq!((cw.rows, cw.cols), (3, 2));
                assert_eq!(cw.channels, channels);
                assert_eq!(cw.elem_type, elem_type);

                let roundtrip = rotate(&cw, RotateCode::Rotate90Ccw).unwrap();
                assert_eq!((roundtrip.rows, roundtrip.cols), (2, 3));
                assert_eq!(roundtrip.data, src.data);

                // Verify exact pixel preservation for U16 1ch and F32 1ch
                if elem_type == ElementType::U16 && channels == 1 {
                    let p00 = src.at_u16(0, 0).unwrap();
                    let p12 = src.at_u16(1, 2).unwrap();
                    assert_eq!(cw.at_u16(0, 1), Some(p00));
                    assert_eq!(cw.at_u16(2, 0), Some(p12));
                } else if elem_type == ElementType::F32 && channels == 1 {
                    let p00 = src.at_f32(0, 0).unwrap().to_bits();
                    let p12 = src.at_f32(1, 2).unwrap().to_bits();
                    assert_eq!(cw.at_f32(0, 1).unwrap().to_bits(), p00);
                    assert_eq!(cw.at_f32(2, 0).unwrap().to_bits(), p12);
                }
            }
        }
    }

    #[test]
    fn respects_padded_strides() {
        // 2x3 BGR24 with packed row = 9 bytes, padded step = 16 bytes.
        let mut raw = vec![0xEEu8; 2 * 16];
        raw[0..9].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        raw[16..25].copy_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18]);

        let strided = Mat::from_raw_parts(raw, 2, 3, 16, 3, ElementType::U8).unwrap();
        assert!(!strided.is_continuous());

        let fh = flip(&strided, FlipCode::Horizontal).unwrap();
        assert!(fh.is_continuous());
        assert_eq!(fh.at_bgr(0, 0), Some([7, 8, 9]));
        assert_eq!(fh.at_bgr(0, 2), Some([1, 2, 3]));
        assert_eq!(fh.at_bgr(1, 0), Some([16, 17, 18]));
        assert_eq!(fh.at_bgr(1, 2), Some([10, 11, 12]));

        let cw = rotate(&strided, RotateCode::Rotate90Cw).unwrap();
        assert!(cw.is_continuous());
        assert_eq!((cw.rows, cw.cols), (3, 2));
        assert_eq!(cw.at_bgr(0, 0), Some([10, 11, 12]));
        assert_eq!(cw.at_bgr(0, 1), Some([1, 2, 3]));
        assert_eq!(cw.at_bgr(2, 0), Some([16, 17, 18]));
        assert_eq!(cw.at_bgr(2, 1), Some([7, 8, 9]));
    }

    #[test]
    fn into_variants_reuse_dst_allocation() {
        let mut src = Mat::try_new(3, 5, 3).unwrap();
        src.at_bgr_mut(0, 0).unwrap().copy_from_slice(&[11, 22, 33]);

        let mut dst = Mat::empty();
        flip_into(&src, &mut dst, FlipCode::Horizontal).unwrap();
        let ptr = dst.data.as_ptr();
        let cap = dst.data.capacity();

        // Reuse for flip Vertical and rotate 90 CW (same byte count = 3*5*3 = 45)
        flip_into(&src, &mut dst, FlipCode::Vertical).unwrap();
        assert_eq!(dst.data.as_ptr(), ptr);
        assert_eq!(dst.data.capacity(), cap);
        assert_eq!(dst.at_bgr(2, 0), Some([11, 22, 33]));

        rotate_into(&src, &mut dst, RotateCode::Rotate90Cw).unwrap();
        assert_eq!(dst.data.as_ptr(), ptr);
        assert_eq!(dst.data.capacity(), cap);
        assert_eq!((dst.rows, dst.cols), (5, 3));
        assert_eq!(dst.at_bgr(0, 2), Some([11, 22, 33]));

        rotate_into(&src, &mut dst, RotateCode::Rotate90Ccw).unwrap();
        assert_eq!(dst.data.as_ptr(), ptr);
        assert_eq!(dst.at_bgr(4, 0), Some([11, 22, 33]));
    }

    #[test]
    fn rejects_empty_source() {
        let empty = Mat::empty();
        assert!(matches!(
            flip(&empty, FlipCode::Horizontal),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            rotate(&empty, RotateCode::Rotate90Cw),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }
}
