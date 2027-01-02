use rustcv_camera::PixelFormat;
use rustcv_simulation::{Pattern, SimulatedCamera};

#[test]
fn yuyv_rows_initialize_every_pixel_and_preserve_padding() {
    for width in [0, 1, 2, 3, 4, 5, 16, 17] {
        for height in [0, 1, 2, 3] {
            for padding in [4, 0, 1, 2, 7] {
                let mut camera = SimulatedCamera::new(width, height)
                    .with_pixel_format(PixelFormat::Yuyv)
                    .with_pattern(Pattern::SolidBgr(0, 0, 0))
                    .with_row_padding(padding);
                let frame = camera.next_frame().unwrap();
                let row_bytes = width as usize * 2;
                let stride = row_bytes + padding;
                let case = format!("{width}x{height}, padding={padding}");

                assert_eq!((frame.width(), frame.height()), (width, height), "{case}");
                assert_eq!(frame.pixel_format(), PixelFormat::Yuyv, "{case}");
                assert_eq!(frame.stride(), stride, "{case}");
                assert_eq!(frame.data().len(), stride * height as usize, "{case}");

                for y in 0..height as usize {
                    let row = &frame.data()[y * stride..(y + 1) * stride];
                    // Limited-range BT.601 black has Y=16 and U=V=128,
                    // including the trailing Y/U half-pair at odd widths.
                    let (pixels, _) = row[..row_bytes].as_chunks::<2>();
                    for (x, pixel) in pixels.iter().enumerate() {
                        assert_eq!(pixel, &[16, 128], "{case}, pixel=({x}, {y})");
                    }
                    assert!(
                        row[row_bytes..].iter().all(|&byte| byte == 0xA5),
                        "{case}, row={y}: padding overwritten: {:?}",
                        &row[row_bytes..]
                    );
                }
            }
        }
    }
}

#[test]
fn yuyv_color_bars_preserve_pairs_and_odd_tail_after_resize() {
    // Width 5 produces white, white, red, green, blue. The red/green
    // pair shares averaged U/V, and the final blue pixel retains Y/U.
    let expected_row = [235, 128, 235, 128, 82, 72, 144, 137, 41, 240];

    for height in [1, 3] {
        for padding in [0, 1, 4] {
            for resize in [false, true] {
                let mut camera = SimulatedCamera::new(if resize { 4 } else { 5 }, height)
                    .with_pixel_format(PixelFormat::Yuyv)
                    .with_pattern(Pattern::ColorBars)
                    .with_row_padding(padding);
                if resize {
                    // Exercise changing an already-used even-width generator.
                    camera.next_frame().unwrap();
                    camera.set_resolution(5, height);
                }
                let frame = camera.next_frame().unwrap();
                let case = format!("height={height}, padding={padding}, resize={resize}");

                assert_eq!(frame.width(), 5, "{case}");
                assert_eq!(frame.stride(), expected_row.len() + padding, "{case}");
                for y in 0..height as usize {
                    let start = y * frame.stride();
                    let row = &frame.data()[start..start + frame.stride()];
                    assert_eq!(&row[..expected_row.len()], &expected_row, "{case}, row={y}");
                    assert!(
                        row[expected_row.len()..].iter().all(|&byte| byte == 0xA5),
                        "{case}, row={y}: padding overwritten"
                    );
                }
            }
        }
    }
}
