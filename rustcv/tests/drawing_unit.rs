//! Public-API unit tests for `rustcv::imgproc::drawing`.

use rustcv::core::mat::{ElementType, Mat, TensorLayout};
#[cfg(feature = "ttf-font")]
use rustcv::imgproc::Font;
use rustcv::imgproc::{circle, line, polylines, put_text, rectangle};
use rustcv::{Point, Rect, Scalar};

fn gray_px(mat: &Mat, r: i32, c: i32) -> u8 {
    mat.row_bytes(r)[c as usize]
}

#[test]
fn rectangle_stroked_and_filled_bgr_and_gray() {
    let color = Scalar::new(10, 20, 30);

    // Stroked 3ch rectangle
    let mut bgr = Mat::try_new(10, 10, 3).unwrap();
    rectangle(&mut bgr, Rect::new(2, 2, 5, 5), color, 1);
    assert_eq!(bgr.at_bgr(2, 2), Some([10, 20, 30]));
    assert_eq!(bgr.at_bgr(6, 6), Some([10, 20, 30]));
    assert_eq!(bgr.at_bgr(4, 4), Some([0, 0, 0])); // hollow interior
    assert_eq!(bgr.at_bgr(1, 2), Some([0, 0, 0])); // outside

    // Filled 3ch rectangle (thickness = -1)
    let mut bgr_fill = Mat::try_new(10, 10, 3).unwrap();
    rectangle(&mut bgr_fill, Rect::new(2, 3, 4, 3), color, -1);
    for y in 0..10 {
        for x in 0..10 {
            let expected = if (2..6).contains(&x) && (3..6).contains(&y) {
                [10, 20, 30]
            } else {
                [0, 0, 0]
            };
            assert_eq!(bgr_fill.at_bgr(y, x), Some(expected));
        }
    }

    // 1ch grayscale filled & stroked
    let mut gray = Mat::try_new(8, 8, 1).unwrap();
    rectangle(&mut gray, Rect::new(1, 1, 5, 5), Scalar::all(200), 1);
    assert_eq!(gray_px(&gray, 1, 1), 200);
    assert_eq!(gray_px(&gray, 3, 3), 0);
    rectangle(&mut gray, Rect::new(2, 2, 3, 3), Scalar::all(128), -1);
    assert_eq!(gray_px(&gray, 3, 3), 128);

    // thickness == 0 is a no-op
    let mut zero = Mat::try_new(6, 6, 1).unwrap();
    rectangle(&mut zero, Rect::new(1, 1, 4, 4), Scalar::all(255), 0);
    assert!(zero.data.iter().all(|&b| b == 0));
}

#[test]
fn line_horizontal_vertical_diagonal_and_thick() {
    let mut gray = Mat::try_new(12, 12, 1).unwrap();

    // Horizontal
    line(
        &mut gray,
        Point::new(1, 2),
        Point::new(8, 2),
        Scalar::all(100),
        1,
    );
    for x in 1..=8 {
        assert_eq!(gray_px(&gray, 2, x), 100);
    }
    assert_eq!(gray_px(&gray, 2, 0), 0);
    assert_eq!(gray_px(&gray, 2, 9), 0);

    // Vertical
    line(
        &mut gray,
        Point::new(10, 1),
        Point::new(10, 9),
        Scalar::all(150),
        1,
    );
    for y in 1..=9 {
        assert_eq!(gray_px(&gray, y, 10), 150);
    }

    // Diagonal
    let mut bgr = Mat::try_new(10, 10, 3).unwrap();
    line(
        &mut bgr,
        Point::new(1, 1),
        Point::new(7, 7),
        Scalar::new(5, 6, 7),
        1,
    );
    for i in 1..=7 {
        assert_eq!(bgr.at_bgr(i, i), Some([5, 6, 7]));
    }
    assert_eq!(bgr.at_bgr(1, 2), Some([0, 0, 0]));

    // Thick line widens stroke around centerline
    let mut thick = Mat::try_new(11, 11, 1).unwrap();
    line(
        &mut thick,
        Point::new(2, 5),
        Point::new(8, 5),
        Scalar::all(255),
        3,
    );
    assert_eq!(gray_px(&thick, 4, 5), 255);
    assert_eq!(gray_px(&thick, 5, 5), 255);
    assert_eq!(gray_px(&thick, 6, 5), 255);
    assert_eq!(gray_px(&thick, 3, 5), 0);

    // Moderately thick long line switches to bounded canvas scan (L * t^2 > 2 * cols * rows)
    // and renders exact capsule geometry without redundant brush-stamping blowup.
    let mut large_thick = Mat::try_new(200, 200, 1).unwrap();
    line(
        &mut large_thick,
        Point::new(20, 100),
        Point::new(180, 100),
        Scalar::all(222),
        41,
    );
    assert_eq!(gray_px(&large_thick, 100, 100), 222);
    assert_eq!(gray_px(&large_thick, 80, 100), 222); // dy = -20 <= 20.5
    assert_eq!(gray_px(&large_thick, 120, 100), 222); // dy = +20 <= 20.5
    assert_eq!(gray_px(&large_thick, 79, 100), 0); // dy = -21 > 20.5
    assert_eq!(gray_px(&large_thick, 121, 100), 0); // dy = +21 > 20.5
    assert_eq!(gray_px(&large_thick, 0, 0), 0);
}

#[test]
fn circle_filled_and_stroked_gray_and_bgr() {
    // Filled circle (1ch)
    let mut filled = Mat::try_new(21, 21, 1).unwrap();
    circle(&mut filled, Point::new(10, 10), 5, Scalar::all(200), -1);
    assert_eq!(gray_px(&filled, 10, 10), 200);
    assert_eq!(gray_px(&filled, 10, 15), 200);
    assert_eq!(gray_px(&filled, 10, 5), 200);
    assert_eq!(gray_px(&filled, 15, 10), 200);
    assert_eq!(gray_px(&filled, 5, 10), 200);
    assert_eq!(gray_px(&filled, 10, 16), 0);
    assert_eq!(gray_px(&filled, 14, 14), 0); // 4^2 + 4^2 = 32 > 25

    // Stroked 1px circle (3ch)
    let mut ring = Mat::try_new(21, 21, 3).unwrap();
    let c = Scalar::new(1, 2, 3);
    circle(&mut ring, Point::new(10, 10), 5, c, 1);
    assert_eq!(ring.at_bgr(10, 10), Some([0, 0, 0])); // hollow center
    assert_eq!(ring.at_bgr(10, 15), Some([1, 2, 3]));
    assert_eq!(ring.at_bgr(10, 5), Some([1, 2, 3]));
    assert_eq!(ring.at_bgr(15, 10), Some([1, 2, 3]));
    assert_eq!(ring.at_bgr(5, 10), Some([1, 2, 3]));
    assert_eq!(ring.at_bgr(10, 16), Some([0, 0, 0]));

    // Thick stroked ring (thickness = 3)
    let mut thick_ring = Mat::try_new(25, 25, 1).unwrap();
    circle(&mut thick_ring, Point::new(12, 12), 6, Scalar::all(255), 3);
    assert_eq!(gray_px(&thick_ring, 12, 12), 0); // hollow center
    assert_eq!(gray_px(&thick_ring, 12, 17), 255); // d = 5
    assert_eq!(gray_px(&thick_ring, 12, 18), 255); // d = 6
    assert_eq!(gray_px(&thick_ring, 12, 19), 255); // d = 7
    assert_eq!(gray_px(&thick_ring, 12, 20), 0); // d = 8
}

#[test]
fn polylines_open_and_closed() {
    let pts = [Point::new(2, 2), Point::new(8, 2), Point::new(8, 8)];

    // Open polyline: top edge and right edge drawn, diagonal (8,8)->(2,2) NOT drawn.
    let mut open = Mat::try_new(11, 11, 1).unwrap();
    polylines(&mut open, &pts, false, Scalar::all(180), 1);
    assert_eq!(gray_px(&open, 2, 5), 180);
    assert_eq!(gray_px(&open, 5, 8), 180);
    assert_eq!(gray_px(&open, 5, 5), 0);

    // Closed polyline: also draws closing segment (8,8)->(2,2) through (5,5).
    let mut closed = Mat::try_new(11, 11, 1).unwrap();
    polylines(&mut closed, &pts, true, Scalar::all(180), 1);
    assert_eq!(gray_px(&closed, 2, 5), 180);
    assert_eq!(gray_px(&closed, 5, 8), 180);
    assert_eq!(gray_px(&closed, 5, 5), 180);
}

#[test]
fn put_text_renders_mixed_ascii_on_bgr_and_gray() {
    // Render mixed-case + symbols on 3ch BGR
    let mut bgr = Mat::try_new(30, 120, 3).unwrap();
    put_text(
        &mut bgr,
        "RustCV v0.3!",
        Point::new(4, 20),
        0.5,
        Scalar::new(10, 200, 50),
    );
    let lit_bgr = bgr
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|px| **px == [10, 200, 50])
        .count();
    assert!(lit_bgr > 50);

    // Render on 1ch grayscale
    let mut gray = Mat::try_new(30, 120, 1).unwrap();
    put_text(
        &mut gray,
        "hello_123?",
        Point::new(4, 20),
        1.0,
        Scalar::all(240),
    );
    let lit_gray = gray.data.iter().filter(|&&b| b == 240).count();
    assert!(lit_gray > 100);
}

#[test]
fn out_of_bounds_huge_thickness_and_non_drawable_never_panic() {
    let mut bgr = Mat::try_new(16, 16, 3).unwrap();
    let c = Scalar::new(255, 128, 64);

    // Extreme coordinates and huge thickness must clip cleanly without panic or hang.
    rectangle(&mut bgr, Rect::new(-100, -100, 50, 50), c, 3);
    assert!(bgr.data.iter().all(|&b| b == 0));

    // Partial off-screen stroked rect draws visible right/bottom edges, not fake edges at x=0/y=0.
    rectangle(&mut bgr, Rect::new(-5, -5, 10, 10), c, 1);
    assert_eq!(bgr.at_bgr(0, 0), Some([0, 0, 0]));
    assert_eq!(bgr.at_bgr(4, 4), Some([255, 128, 64]));
    assert_eq!(bgr.at_bgr(4, 0), Some([255, 128, 64]));
    assert_eq!(bgr.at_bgr(0, 4), Some([255, 128, 64]));

    rectangle(&mut bgr, Rect::new(0, 0, 10, 10), c, i32::MAX);
    rectangle(
        &mut bgr,
        Rect::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX),
        c,
        -1,
    );

    line(
        &mut bgr,
        Point::new(-1000, -1000),
        Point::new(-500, -500),
        c,
        1,
    );
    line(
        &mut bgr,
        Point::new(i32::MIN, 8),
        Point::new(i32::MAX, 8),
        c,
        1,
    );
    line(
        &mut bgr,
        Point::new(-1000, 8),
        Point::new(1000, 8),
        c,
        i32::MAX,
    );

    circle(&mut bgr, Point::new(-100, -100), 10, c, -1);
    circle(&mut bgr, Point::new(8, 8), i32::MAX, c, 1);
    circle(&mut bgr, Point::new(8, 8), 5, c, i32::MAX);
    circle(&mut bgr, Point::new(8, 8), -5, c, -1);

    polylines(&mut bgr, &[], true, c, 1);
    polylines(&mut bgr, &[Point::new(5, 5)], true, c, 1);

    put_text(&mut bgr, "clip!", Point::new(-50, -50), 1.0, c);
    put_text(&mut bgr, "huge", Point::new(0, 10), 1e12, c);
    put_text(&mut bgr, "nan", Point::new(0, 10), f32::NAN, c);
    put_text(&mut bgr, "neg", Point::new(0, 10), -2.0, c);

    // Empty and non-U8 Mats are safe no-ops.
    let mut empty = Mat::empty();
    rectangle(&mut empty, Rect::new(0, 0, 5, 5), c, -1);
    line(&mut empty, Point::new(0, 0), Point::new(5, 5), c, 1);
    circle(&mut empty, Point::new(2, 2), 2, c, -1);
    put_text(&mut empty, "hi", Point::new(0, 5), 1.0, c);

    let mut f32_mat = Mat::try_new_with_type(8, 8, 3, ElementType::F32).unwrap();
    rectangle(&mut f32_mat, Rect::new(0, 0, 4, 4), c, -1);
    assert!(f32_mat.data.iter().all(|&b| b == 0));
}

#[cfg(feature = "ttf-font")]
#[test]
fn ttf_font_rejects_invalid_bytes_and_missing_file() {
    assert!(Font::from_bytes(vec![0, 1, 2, 3]).is_err());
    assert!(Font::from_file("/nonexistent/path/to/font.ttf").is_err());
}

#[test]
fn drawing_on_strided_mats_preserves_trailing_padding_bytes() {
    const SENTINEL: u8 = 0xA5;

    fn make_strided_canvas(rows: i32, cols: i32, step: usize, channels: u8) -> Mat {
        let raw = vec![SENTINEL; (rows as usize) * step];
        let mut mat =
            Mat::from_raw_parts(raw, rows, cols, step, channels, ElementType::U8).unwrap();
        assert!(!mat.is_continuous());
        for r in 0..rows {
            mat.row_bytes_mut(r).fill(0);
        }
        mat
    }

    fn assert_padding_intact(mat: &Mat) {
        let row_w = mat.row_byte_width();
        assert!(mat.step > row_w);
        for r in 0..mat.rows {
            let start = (r as usize) * mat.step + row_w;
            let end = (r as usize + 1) * mat.step;
            let pad = &mat.data[start..end];
            assert!(
                pad.iter().all(|&b| b == SENTINEL),
                "trailing padding corrupted on row {r} ({}ch): {pad:?}",
                mat.channels
            );
        }
    }

    fn assert_px(mat: &Mat, r: i32, c: i32, expected: Scalar) {
        match mat.channels {
            1 => assert_eq!(gray_px(mat, r, c), expected.v0, "1ch pixel ({r}, {c})"),
            3 => assert_eq!(
                mat.at_bgr(r, c),
                Some([expected.v0, expected.v1, expected.v2]),
                "3ch pixel ({r}, {c})"
            ),
            other => panic!("unexpected channels: {other}"),
        }
    }

    let zero = Scalar::all(0);
    let c_rect_fill = Scalar::new(10, 20, 30);
    let c_rect_stroke = Scalar::new(40, 50, 60);
    let c_line_diag = Scalar::new(70, 80, 90);
    let c_line_thick = Scalar::new(100, 110, 120);
    let c_circ_fill = Scalar::new(130, 140, 150);
    let c_circ_stroke = Scalar::new(160, 170, 180);
    let c_poly = Scalar::new(190, 200, 210);
    let c_text = Scalar::new(220, 230, 240);

    for (channels, step) in [(1u8, 32usize), (3u8, 80usize)] {
        let mut mat = make_strided_canvas(24, 24, step, channels);
        assert_padding_intact(&mat);

        // Filled rectangle: x in [1, 6), y in [1, 5).
        rectangle(&mut mat, Rect::new(1, 1, 5, 4), c_rect_fill, -1);
        assert_px(&mat, 2, 3, c_rect_fill);
        assert_px(&mat, 0, 0, zero);
        assert_padding_intact(&mat);

        // Stroked rectangle flush with the rightmost column (x = 23).
        rectangle(&mut mat, Rect::new(18, 1, 6, 5), c_rect_stroke, 1);
        assert_px(&mat, 1, 23, c_rect_stroke);
        assert_px(&mat, 5, 18, c_rect_stroke);
        assert_px(&mat, 3, 20, zero);
        assert_padding_intact(&mat);

        // Diagonal 1px line and thick line extending to the right boundary.
        line(
            &mut mat,
            Point::new(1, 8),
            Point::new(6, 13),
            c_line_diag,
            1,
        );
        assert_px(&mat, 8, 1, c_line_diag);
        assert_px(&mat, 10, 3, c_line_diag);
        assert_px(&mat, 13, 6, c_line_diag);

        line(
            &mut mat,
            Point::new(16, 9),
            Point::new(23, 9),
            c_line_thick,
            3,
        );
        assert_px(&mat, 8, 23, c_line_thick);
        assert_px(&mat, 9, 23, c_line_thick);
        assert_px(&mat, 10, 23, c_line_thick);
        assert_padding_intact(&mat);

        // Filled circle and stroked circle touching the right and bottom borders.
        circle(&mut mat, Point::new(4, 19), 3, c_circ_fill, -1);
        assert_px(&mat, 19, 4, c_circ_fill);
        assert_px(&mat, 19, 1, c_circ_fill);
        assert_px(&mat, 16, 4, c_circ_fill);

        circle(&mut mat, Point::new(19, 19), 4, c_circ_stroke, 1);
        assert_px(&mat, 19, 19, zero);
        assert_px(&mat, 19, 23, c_circ_stroke);
        assert_px(&mat, 23, 19, c_circ_stroke);
        assert_px(&mat, 15, 19, c_circ_stroke);
        assert_padding_intact(&mat);

        // Closed polyline triangle: top, right, and closing diagonal through (12, 4).
        let tri = [Point::new(9, 1), Point::new(15, 1), Point::new(15, 7)];
        polylines(&mut mat, &tri, true, c_poly, 1);
        assert_px(&mat, 1, 12, c_poly);
        assert_px(&mat, 4, 15, c_poly);
        assert_px(&mat, 4, 12, c_poly);
        assert_padding_intact(&mat);

        // Bitmap text: 'A' at baseline (9, 18), scale = 1 -> rows 11..18, cols 9..14.
        put_text(&mut mat, "A", Point::new(9, 18), 0.5, c_text);
        assert_px(&mat, 11, 11, c_text);
        assert_px(&mat, 14, 9, c_text);
        assert_px(&mat, 14, 13, c_text);
        assert_px(&mat, 17, 11, zero);
        assert_padding_intact(&mat);

        // Clip text across the right boundary to confirm padding stays untouched.
        put_text(&mut mat, "Z", Point::new(22, 18), 0.5, c_text);
        assert_px(&mat, 11, 22, c_text);
        assert_px(&mat, 11, 23, c_text);
        assert_padding_intact(&mat);
    }
}

#[test]
fn line_steep_reverse_and_1x1_canvas() {
    let color = Scalar::all(200);
    let segments = [
        (Point::new(2, 1), Point::new(5, 11)), // steep positive (|dy| > |dx|)
        (Point::new(1, 9), Point::new(11, 4)), // shallow negative slope
        (Point::new(8, 1), Point::new(5, 11)), // steep negative slope (|dy| > |dx|)
        (Point::new(11, 10), Point::new(2, 3)), // right-to-left and bottom-to-top
        (Point::new(10, 6), Point::new(2, 6)), // pure right-to-left
        (Point::new(6, 11), Point::new(6, 1)), // pure bottom-to-top
    ];

    for (a, b) in segments {
        let mut fwd = Mat::try_new(14, 14, 1).unwrap();
        let mut rev = Mat::try_new(14, 14, 1).unwrap();
        line(&mut fwd, a, b, color, 1);
        line(&mut rev, b, a, color, 1);

        // Both endpoints must be lit in both traversal directions.
        assert_eq!(
            gray_px(&fwd, a.y, a.x),
            200,
            "fwd start missing for {a:?}->{b:?}"
        );
        assert_eq!(
            gray_px(&fwd, b.y, b.x),
            200,
            "fwd end missing for {a:?}->{b:?}"
        );
        assert_eq!(
            gray_px(&rev, a.y, a.x),
            200,
            "rev end missing for {b:?}->{a:?}"
        );
        assert_eq!(
            gray_px(&rev, b.y, b.x),
            200,
            "rev start missing for {b:?}->{a:?}"
        );

        // 1px Bresenham draws exactly max(|dx|, |dy|) + 1 pixels inside the segment's AABB.
        let expected_count = ((b.x - a.x).abs().max((b.y - a.y).abs()) + 1) as usize;
        let fwd_count = fwd.data.iter().filter(|&&v| v == 200).count();
        let rev_count = rev.data.iter().filter(|&&v| v == 200).count();
        assert_eq!(fwd_count, expected_count, "fwd count for {a:?}->{b:?}");
        assert_eq!(rev_count, expected_count, "rev count for {b:?}->{a:?}");

        let x_min = a.x.min(b.x);
        let x_max = a.x.max(b.x);
        let y_min = a.y.min(b.y);
        let y_max = a.y.max(b.y);
        for y in 0..14 {
            for x in 0..14 {
                if !(x_min..=x_max).contains(&x) || !(y_min..=y_max).contains(&y) {
                    assert_eq!(gray_px(&fwd, y, x), 0);
                    assert_eq!(gray_px(&rev, y, x), 0);
                }
            }
        }

        // Axis-aligned segments produce identical rasters in both directions.
        if a.x == b.x || a.y == b.y {
            assert_eq!(fwd.data, rev.data);
        }
    }

    // Drawing on a 1x1 canvas: point segment, crossing diagonal, thick scan fallback, and miss.
    let mut tiny_gray = Mat::try_new(1, 1, 1).unwrap();
    line(
        &mut tiny_gray,
        Point::new(0, 0),
        Point::new(0, 0),
        Scalar::all(99),
        1,
    );
    assert_eq!(gray_px(&tiny_gray, 0, 0), 99);

    let mut tiny_bgr = Mat::try_new(1, 1, 3).unwrap();
    line(
        &mut tiny_bgr,
        Point::new(-5, -5),
        Point::new(5, 5),
        Scalar::new(11, 22, 33),
        1,
    );
    assert_eq!(tiny_bgr.at_bgr(0, 0), Some([11, 22, 33]));

    let mut tiny_thick = Mat::try_new(1, 1, 1).unwrap();
    line(
        &mut tiny_thick,
        Point::new(0, 0),
        Point::new(0, 0),
        Scalar::all(77),
        5,
    );
    assert_eq!(gray_px(&tiny_thick, 0, 0), 77);

    let mut tiny_miss = Mat::try_new(1, 1, 1).unwrap();
    line(
        &mut tiny_miss,
        Point::new(3, 3),
        Point::new(8, 8),
        Scalar::all(255),
        1,
    );
    assert_eq!(gray_px(&tiny_miss, 0, 0), 0);
}

#[test]
fn circle_small_radii_and_symmetry() {
    let color = Scalar::all(200);
    let center = Point::new(5, 5);

    // radius = 0: both stroked (thickness = 1) and filled (thickness = -1) set only center.
    for thickness in [1, -1] {
        let mut m = Mat::try_new(11, 11, 1).unwrap();
        circle(&mut m, center, 0, color, thickness);
        for y in 0..11 {
            for x in 0..11 {
                let expected = if x == center.x && y == center.y {
                    200
                } else {
                    0
                };
                assert_eq!(
                    gray_px(&m, y, x),
                    expected,
                    "radius=0 thickness={thickness} mismatch at ({y}, {x})"
                );
            }
        }
    }

    // radius = 1: stroked lights 4 cardinal neighbors; filled lights center + 4 cardinal neighbors.
    let mut r1_stroked = Mat::try_new(11, 11, 1).unwrap();
    circle(&mut r1_stroked, center, 1, color, 1);
    for y in 0..11 {
        for x in 0..11 {
            let d2 = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y);
            let expected = if d2 == 1 { 200 } else { 0 };
            assert_eq!(gray_px(&r1_stroked, y, x), expected);
        }
    }

    let mut r1_filled = Mat::try_new(11, 11, 1).unwrap();
    circle(&mut r1_filled, center, 1, color, -1);
    for y in 0..11 {
        for x in 0..11 {
            let d2 = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y);
            let expected = if d2 <= 1 { 200 } else { 0 };
            assert_eq!(gray_px(&r1_filled, y, x), expected);
        }
    }

    // radius = 2: stroked midpoint ring (12 pixels, hollow 3x3 interior);
    // filled disk lights exact integer lattice points with dx^2 + dy^2 <= 4 (13 pixels).
    let mut r2_stroked = Mat::try_new(11, 11, 1).unwrap();
    circle(&mut r2_stroked, center, 2, color, 1);
    assert_eq!(r2_stroked.data.iter().filter(|&&v| v == 200).count(), 12);
    for dy in -1..=1 {
        for dx in -1..=1 {
            assert_eq!(gray_px(&r2_stroked, center.y + dy, center.x + dx), 0);
        }
    }
    for (dx, dy) in [
        (2, 0),
        (-2, 0),
        (0, 2),
        (0, -2),
        (2, 1),
        (-2, -1),
        (1, -2),
        (-1, 2),
    ] {
        assert_eq!(gray_px(&r2_stroked, center.y + dy, center.x + dx), 200);
    }

    let mut r2_filled = Mat::try_new(11, 11, 1).unwrap();
    circle(&mut r2_filled, center, 2, color, -1);
    assert_eq!(r2_filled.data.iter().filter(|&&v| v == 200).count(), 13);
    for y in 0..11 {
        for x in 0..11 {
            let d2 = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y);
            let expected = if d2 <= 4 { 200 } else { 0 };
            assert_eq!(gray_px(&r2_filled, y, x), expected);
        }
    }

    // radius = 7: verify 4-way horizontal/vertical mirror symmetry around center
    // for stroked (thickness = 1 and thickness = 3) and filled (thickness = -1) circles.
    let c7 = Point::new(10, 10);
    for thickness in [1, 3, -1] {
        let mut m = Mat::try_new(21, 21, 1).unwrap();
        circle(&mut m, c7, 7, color, thickness);

        let expected_center = if thickness < 0 { 200 } else { 0 };
        assert_eq!(gray_px(&m, c7.y, c7.x), expected_center);
        assert_eq!(gray_px(&m, c7.y, c7.x + 7), 200);
        assert_eq!(gray_px(&m, c7.y, c7.x - 7), 200);
        assert_eq!(gray_px(&m, c7.y + 7, c7.x), 200);
        assert_eq!(gray_px(&m, c7.y - 7, c7.x), 200);

        for dy in 0..=10 {
            for dx in 0..=10 {
                let q1 = gray_px(&m, c7.y + dy, c7.x + dx);
                let q2 = gray_px(&m, c7.y + dy, c7.x - dx);
                let q3 = gray_px(&m, c7.y - dy, c7.x + dx);
                let q4 = gray_px(&m, c7.y - dy, c7.x - dx);
                assert_eq!(
                    (q1, q1, q1),
                    (q2, q3, q4),
                    "4-way symmetry failed for radius=7 thickness={thickness} at offset ({dx}, {dy})"
                );
            }
        }
    }
}

#[test]
fn drawing_ignores_chw_matrices_without_mutation() {
    let color = Scalar::new(255, 128, 64);
    for channels in [1u8, 3u8] {
        let mut chw =
            Mat::try_new_with_layout(16, 16, channels, ElementType::U8, TensorLayout::Chw).unwrap();
        chw.data.fill(0x5A);
        let before = chw.data.clone();

        rectangle(&mut chw, Rect::new(1, 1, 10, 10), color, -1);
        rectangle(&mut chw, Rect::new(2, 2, 8, 8), color, 2);
        line(&mut chw, Point::new(0, 0), Point::new(15, 15), color, 2);
        circle(&mut chw, Point::new(8, 8), 4, color, -1);
        circle(&mut chw, Point::new(8, 8), 5, color, 1);
        polylines(
            &mut chw,
            &[Point::new(1, 1), Point::new(14, 1), Point::new(8, 14)],
            true,
            color,
            1,
        );
        put_text(&mut chw, "CHW", Point::new(1, 10), 1.0, color);

        assert_eq!(
            chw.data, before,
            "drawing mutated a {channels}-channel CHW Mat"
        );
    }
}
