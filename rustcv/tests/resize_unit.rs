//! Public-API unit tests for `rustcv::imgproc::resize` and `letterbox`.

use rustcv::core::mat::{ColorRange, ColorSpace, ElementType, Mat};
use rustcv::error::RustCvError;
use rustcv::imgproc::{
    letterbox, letterbox_into, resize, resize_into, Interpolation, LetterboxInfo,
};
use rustcv::{Rect, Scalar};

const PAD_SENTINEL: u8 = 0xA5;

fn make_strided_pattern(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
    let packed_row = (cols as usize) * usize::from(channels);
    let step = packed_row + extra_pad;
    let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for ch in 0..usize::from(channels) {
                data[r * step + c * usize::from(channels) + ch] =
                    ((r * 19 + c * 11 + ch * 67 + 5) % 256) as u8;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

fn ref_bilinear_f64(src: &Mat, dst_w: i32, dst_h: i32) -> Mat {
    let ch = usize::from(src.channels);
    let mut out = Mat::try_new(dst_h, dst_w, src.channels).unwrap();
    let scale_x = f64::from(src.cols) / f64::from(dst_w);
    let scale_y = f64::from(src.rows) / f64::from(dst_h);

    for dy in 0..dst_h {
        let sy = ((f64::from(dy) + 0.5) * scale_y - 0.5).clamp(0.0, f64::from(src.rows - 1));
        let y0 = sy.floor() as i32;
        let y1 = (y0 + 1).min(src.rows - 1);
        let wy = sy - f64::from(y0);
        let row0 = src.row_bytes(y0);
        let row1 = src.row_bytes(y1);
        let dst_row = out.row_bytes_mut(dy);

        for dx in 0..dst_w {
            let sx = ((f64::from(dx) + 0.5) * scale_x - 0.5).clamp(0.0, f64::from(src.cols - 1));
            let x0 = sx.floor() as i32;
            let x1 = (x0 + 1).min(src.cols - 1);
            let wx = sx - f64::from(x0);

            for c in 0..ch {
                let v00 = f64::from(row0[(x0 as usize) * ch + c]);
                let v01 = f64::from(row0[(x1 as usize) * ch + c]);
                let v10 = f64::from(row1[(x0 as usize) * ch + c]);
                let v11 = f64::from(row1[(x1 as usize) * ch + c]);
                let top = v00 + (v01 - v00) * wx;
                let bot = v10 + (v11 - v10) * wx;
                dst_row[(dx as usize) * ch + c] =
                    (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn ref_nearest_f64(src: &Mat, dst_w: i32, dst_h: i32) -> Mat {
    let ch = usize::from(src.channels);
    let mut out = Mat::try_new(dst_h, dst_w, src.channels).unwrap();
    let scale_x = f64::from(src.cols) / f64::from(dst_w);
    let scale_y = f64::from(src.rows) / f64::from(dst_h);

    for dy in 0..dst_h {
        let sy = ((f64::from(dy) + 0.5) * scale_y)
            .floor()
            .clamp(0.0, f64::from(src.rows - 1)) as i32;
        let src_row = src.row_bytes(sy);
        let dst_row = out.row_bytes_mut(dy);

        for dx in 0..dst_w {
            let sx = ((f64::from(dx) + 0.5) * scale_x)
                .floor()
                .clamp(0.0, f64::from(src.cols - 1)) as usize;
            let s_off = sx * ch;
            let d_off = (dx as usize) * ch;
            dst_row[d_off..d_off + ch].copy_from_slice(&src_row[s_off..s_off + ch]);
        }
    }
    out
}

fn max_abs_diff(a: &Mat, b: &Mat) -> u8 {
    assert_eq!((a.rows, a.cols, a.channels), (b.rows, b.cols, b.channels));
    let mut max_d = 0u8;
    for r in 0..a.rows {
        for (&pa, &pb) in a.row_bytes(r).iter().zip(b.row_bytes(r).iter()) {
            max_d = max_d.max(pa.abs_diff(pb));
        }
    }
    max_d
}

#[test]
fn bilinear_matches_f64_reference_across_channels_dims_and_tiles() {
    for &ch in &[1u8, 3, 4] {
        // Includes prime sizes, 1x1, thin strips, and > X_TILE / Y_TILE dimensions
        let cases = [
            ((17, 23), (11, 9)),
            ((17, 23), (47, 35)),
            ((17, 23), (1, 1)),
            ((1, 1), (1, 1)),
            ((1, 1), (7, 5)),
            ((1, 11), (5, 3)),
            ((11, 1), (3, 5)),
            ((13, 19), (271, 263)), // exercises multiple X_TILE (128) & Y_TILE (256) bands
        ];
        for &((sh, sw), (dw, dh)) in &cases {
            let src = make_strided_pattern(sh, sw, ch, 13);
            let actual = resize(&src, dw, dh, Interpolation::Bilinear).unwrap();
            let expected = ref_bilinear_f64(&src, dw, dh);
            assert!(actual.is_continuous());
            let diff = max_abs_diff(&actual, &expected);
            assert!(
                diff <= 1,
                "bilinear ch={ch} {sw}x{sh} -> {dw}x{dh}: max_abs_diff={diff}"
            );
        }
    }
}

#[test]
fn bilinear_preserves_uniform_images_exactly() {
    for &val in &[0u8, 1, 127, 128, 254, 255] {
        for &ch in &[1u8, 3, 4] {
            let mut src = Mat::try_new(11, 13, ch).unwrap();
            src.data.fill(val);
            let out = resize(&src, 29, 17, Interpolation::Bilinear).unwrap();
            assert!(
                out.data.iter().all(|&b| b == val),
                "uniform value {val} drifted for {ch}ch"
            );
        }
    }
}

#[test]
fn nearest_matches_exact_reference_across_channels_dims_and_tiles() {
    for &ch in &[1u8, 3, 4] {
        let cases = [
            ((13, 19), (19, 13)),
            ((13, 19), (1, 1)),
            ((13, 19), (7, 5)),
            ((13, 19), (265, 261)), // exercises multiple X_TILE & Y_TILE bands
            ((1, 1), (5, 4)),
            ((1, 9), (4, 3)),
            ((9, 1), (3, 4)),
        ];
        for &((sh, sw), (dw, dh)) in &cases {
            let src = make_strided_pattern(sh, sw, ch, 9);
            let actual = resize(&src, dw, dh, Interpolation::Nearest).unwrap();
            let expected = ref_nearest_f64(&src, dw, dh);
            assert!(actual.is_continuous());
            assert_eq!(
                max_abs_diff(&actual, &expected),
                0,
                "nearest ch={ch} {sw}x{sh} -> {dw}x{dh}"
            );
        }
    }
}

#[test]
fn identity_resize_strips_stride_and_preserves_colorimetry() {
    let mut src = make_strided_pattern(15, 21, 3, 17);
    src.color_space = ColorSpace::Bt709;
    src.color_range = ColorRange::Limited;

    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        let dst = resize(&src, 21, 15, interp).unwrap();
        assert!(dst.is_continuous());
        assert_eq!(dst.color_space, ColorSpace::Bt709);
        assert_eq!(dst.color_range, ColorRange::Limited);
        assert_eq!(max_abs_diff(&dst, &src.clone_packed()), 0);
    }
}

#[test]
fn into_variants_reuse_capacity_and_overwrite_stale_buffer_contents() {
    let src = make_strided_pattern(24, 36, 3, 10);
    let mut dst = Mat::try_new(64, 64, 4).unwrap();
    let ptr = dst.data.as_ptr();
    let cap = dst.data.capacity();

    // Poison destination buffer with stale sentinel bytes before each call.
    dst.data.fill(0xEE);
    resize_into(&src, &mut dst, 20, 15, Interpolation::Bilinear).unwrap();
    assert_eq!(dst.data.as_ptr(), ptr);
    assert_eq!(dst.data.capacity(), cap);
    assert_eq!((dst.rows, dst.cols, dst.channels), (15, 20, 3));
    assert!(max_abs_diff(&dst, &ref_bilinear_f64(&src, 20, 15)) <= 1);

    dst.data.fill(0xEE);
    resize_into(&src, &mut dst, 18, 12, Interpolation::Nearest).unwrap();
    assert_eq!(dst.data.as_ptr(), ptr);
    assert_eq!(dst.data.capacity(), cap);
    assert_eq!(max_abs_diff(&dst, &ref_nearest_f64(&src, 18, 12)), 0);

    dst.data.fill(0xEE);
    let pad = Scalar::new(11, 22, 33);
    let info = letterbox_into(&src, &mut dst, 64, 64, pad, Interpolation::Bilinear).unwrap();
    assert_eq!(dst.data.as_ptr(), ptr);
    assert_eq!(dst.data.capacity(), cap);
    assert_eq!((dst.rows, dst.cols, dst.channels), (64, 64, 3));
    // Confirm top, bottom, and any odd trailing row contain pad color (no stale 0xEE).
    for r in 0..info.pad_y {
        for c in 0..64 {
            assert_eq!(dst.at_bgr(r, c), Some([11, 22, 33]));
        }
    }
    for r in (info.pad_y + info.resized_height)..64 {
        for c in 0..64 {
            assert_eq!(dst.at_bgr(r, c), Some([11, 22, 33]));
        }
    }
}

#[test]
fn letterbox_landscape_portrait_square_odd_margins_and_all_channels() {
    let pad = Scalar::new(10, 20, 30);

    // (src_h, src_w, dst_w, dst_h) covering landscape, portrait, square, odd remainders, 1x1
    let shapes = [
        (80, 160, 64, 64), // landscape -> top/bottom pad
        (160, 80, 64, 64), // portrait -> left/right pad
        (50, 50, 64, 64),  // square -> no pad
        (80, 160, 64, 65), // odd vertical padding remainder (16 top, 17 bottom)
        (160, 80, 65, 64), // odd horizontal padding remainder (16 left, 17 right)
        (1, 1, 5, 7),      // 1x1 source into rectangular canvas
        (25, 13, 1, 1),    // arbitrary source into 1x1 canvas
    ];

    for &ch in &[1u8, 3, 4] {
        let expected_pad: &[u8] = match ch {
            1 => &[pad.v0],
            3 => &[pad.v0, pad.v1, pad.v2],
            4 => &[pad.v0, pad.v1, pad.v2, 255],
            _ => unreachable!(),
        };
        let ch_usize = usize::from(ch);

        for &(sh, sw, dw, dh) in &shapes {
            let mut src = make_strided_pattern(sh, sw, ch, 7);
            src.color_space = ColorSpace::Bt601;
            src.color_range = ColorRange::Limited;

            let (lb, info) = letterbox(&src, dw, dh, pad, Interpolation::Bilinear).unwrap();
            assert_eq!((lb.rows, lb.cols, lb.channels), (dh, dw, ch));
            assert_eq!(lb.color_space, ColorSpace::Bt601);
            assert_eq!(lb.color_range, ColorRange::Limited);
            assert_eq!((info.src_width, info.src_height), (sw, sh));
            assert!(info.resized_width >= 1 && info.resized_width <= dw);
            assert!(info.resized_height >= 1 && info.resized_height <= dh);
            assert!(info.pad_x >= 0 && info.pad_x + info.resized_width <= dw);
            assert!(info.pad_y >= 0 && info.pad_y + info.resized_height <= dh);

            // Independent resized interior for exact pixel-for-pixel comparison
            let expected_interior = resize(
                &src,
                info.resized_width,
                info.resized_height,
                Interpolation::Bilinear,
            )
            .unwrap();

            for r in 0..dh {
                let row = lb.row_bytes(r);
                for c in 0..dw {
                    let px = &row[(c as usize) * ch_usize..(c as usize + 1) * ch_usize];
                    let in_x = c >= info.pad_x && c < info.pad_x + info.resized_width;
                    let in_y = r >= info.pad_y && r < info.pad_y + info.resized_height;
                    if in_x && in_y {
                        let ir = r - info.pad_y;
                        let ic = c - info.pad_x;
                        let exp_row = expected_interior.row_bytes(ir);
                        let exp_px =
                            &exp_row[(ic as usize) * ch_usize..(ic as usize + 1) * ch_usize];
                        assert_eq!(
                            px, exp_px,
                            "interior mismatch ch={ch} {sw}x{sh}->{dw}x{dh} at ({r},{c})"
                        );
                    } else {
                        assert_eq!(
                            px, expected_pad,
                            "border mismatch ch={ch} {sw}x{sh}->{dw}x{dh} at ({r},{c})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn letterbox_info_inverse_mapping_and_clipping() {
    // Portrait 80x160 -> 64x64: scale = 0.4, resized = 32x64, pad_x = 16, pad_y = 0
    let info = LetterboxInfo {
        scale: 0.4,
        pad_x: 16,
        pad_y: 0,
        resized_width: 32,
        resized_height: 64,
        src_width: 80,
        src_height: 160,
    };

    // Interior point roundtrip
    let (sx, sy) = info.map_point_to_src(32.0, 32.0);
    assert!((sx - 40.0).abs() < 1e-9);
    assert!((sy - 80.0).abs() < 1e-9);

    // Points inside left/right padding bands clamp to [0, src_width]
    assert_eq!(info.map_point_to_src(0.0, -5.0), (0.0, 0.0));
    assert_eq!(info.map_point_to_src(15.0, 100.0), (0.0, 160.0));
    assert_eq!(info.map_point_to_src(60.0, 32.0), (80.0, 80.0));

    // NaN inputs degrade safely to 0.0
    assert_eq!(info.map_point_to_src(f64::NAN, f64::NAN), (0.0, 0.0));

    // Rect partially overlapping left padding and extending past right edge
    let clipped = info.map_rect_to_src(Rect::new(8, 10, 48, 20));
    assert_eq!(clipped, Rect::new(0, 25, 80, 50));

    // Rect completely inside left padding band collapses to width 0
    let in_pad = info.map_rect_to_src(Rect::new(0, 10, 12, 20));
    assert_eq!(in_pad, Rect::new(0, 25, 0, 50));

    // Negative width/height rect yields non-negative dimensions
    let neg = info.map_rect_to_src(Rect::new(32, 32, -8, -8));
    assert_eq!(neg.width, 0);
    assert_eq!(neg.height, 0);

    // Extreme i32 coordinates must not overflow
    let extreme = info.map_rect_to_src(Rect::new(i32::MAX - 10, 0, 1000, i32::MAX));
    assert_eq!(extreme, Rect::new(80, 0, 0, 160));

    // Degenerate scale / dimensions return origin cleanly without panicking
    for bad_scale in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        let degenerate = LetterboxInfo {
            scale: bad_scale,
            ..info
        };
        assert_eq!(degenerate.map_point_to_src(20.0, 20.0), (0.0, 0.0));
        assert_eq!(
            degenerate.map_rect_to_src(Rect::new(10, 10, 20, 20)),
            Rect::new(0, 0, 0, 0)
        );
    }
    for bad_info in [
        LetterboxInfo {
            resized_width: 0,
            ..info
        },
        LetterboxInfo {
            resized_height: -1,
            ..info
        },
        LetterboxInfo {
            src_width: 0,
            ..info
        },
        LetterboxInfo {
            src_height: -4,
            ..info
        },
    ] {
        assert_eq!(bad_info.map_point_to_src(20.0, 20.0), (0.0, 0.0));
        assert_eq!(
            bad_info.map_rect_to_src(Rect::new(10, 10, 20, 20)),
            Rect::new(0, 0, 0, 0)
        );
    }

    // Extreme clamping: 25x13 source letterboxed into 1x1 clamps both resized dims to 1x1.
    // Using actual applied axis scales recovers the exact source center (12.5, 6.5) from (0.5, 0.5).
    let src_25x13 = make_strided_pattern(13, 25, 3, 4);
    let (_, info_1x1) =
        letterbox(&src_25x13, 1, 1, Scalar::all(0), Interpolation::Bilinear).unwrap();
    assert_eq!((info_1x1.resized_width, info_1x1.resized_height), (1, 1));
    let (cx, cy) = info_1x1.map_point_to_src(0.5, 0.5);
    assert!(
        (cx - 12.5).abs() < 1e-9 && (cy - 6.5).abs() < 1e-9,
        "expected exact center (12.5, 6.5) for 25x13->1x1, got ({cx}, {cy})"
    );
    assert_eq!(
        info_1x1.map_rect_to_src(Rect::new(0, 0, 1, 1)),
        Rect::new(0, 0, 25, 13)
    );
}

#[test]
fn validation_errors_preserve_dst_strong_exception_safety() {
    let mut sentinel_dst = Mat::try_new(4, 5, 3).unwrap();
    sentinel_dst.data.fill(0x77);
    sentinel_dst.color_space = ColorSpace::Bt709;
    let snapshot = sentinel_dst.data.clone();

    // 1. Empty source
    let empty = Mat::empty();
    assert!(matches!(
        resize_into(&empty, &mut sentinel_dst, 8, 8, Interpolation::Bilinear),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        letterbox_into(
            &empty,
            &mut sentinel_dst,
            8,
            8,
            Scalar::all(0),
            Interpolation::Bilinear
        ),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // 2. Non-positive target dimensions
    let valid = Mat::try_new(8, 8, 3).unwrap();
    for &(dw, dh) in &[(0, 8), (8, 0), (-3, 8), (8, -1)] {
        assert!(matches!(
            resize_into(&valid, &mut sentinel_dst, dw, dh, Interpolation::Nearest),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            letterbox_into(
                &valid,
                &mut sentinel_dst,
                dw,
                dh,
                Scalar::all(0),
                Interpolation::Nearest
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }

    // 3. Unsupported ElementType (U16, F32)
    for et in [ElementType::U16, ElementType::F32] {
        let typed = Mat::try_new_with_type(4, 4, 1, et).unwrap();
        assert!(matches!(
            resize_into(&typed, &mut sentinel_dst, 8, 8, Interpolation::Bilinear),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            letterbox_into(
                &typed,
                &mut sentinel_dst,
                8,
                8,
                Scalar::all(0),
                Interpolation::Bilinear
            ),
            Err(RustCvError::UnsupportedFormat(_))
        ));
    }

    // 4. Unsupported channel count
    let mut bad_ch = Mat::try_new(4, 4, 3).unwrap();
    bad_ch.channels = 2;
    assert!(matches!(
        resize_into(&bad_ch, &mut sentinel_dst, 8, 8, Interpolation::Bilinear),
        Err(RustCvError::UnsupportedChannels { actual: 2, .. })
    ));

    // 5. Truncated source backing buffer
    let mut truncated = Mat::try_new(4, 4, 3).unwrap();
    truncated.data.truncate(10);
    assert!(matches!(
        resize_into(&truncated, &mut sentinel_dst, 8, 8, Interpolation::Bilinear),
        Err(RustCvError::InvalidDimensions(_))
    ));

    // Verify `sentinel_dst` was completely untouched by every failed call above.
    assert_eq!(
        (sentinel_dst.rows, sentinel_dst.cols, sentinel_dst.channels),
        (4, 5, 3)
    );
    assert_eq!(sentinel_dst.color_space, ColorSpace::Bt709);
    assert_eq!(sentinel_dst.data, snapshot);
}
