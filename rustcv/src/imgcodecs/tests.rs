use crate::core::mat::{ElementType, Mat};
use crate::error::RustCvError;

use super::decode::max_input_bytes_for_limits;
use super::encode::try_alloc_encode_buf;
use super::*;

struct TempFile(std::path::PathBuf);

impl TempFile {
    fn new(label: &str, ext: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rustcv_imgcodecs_{}_{label}.{ext}",
            std::process::id()
        ));
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn make_strided_gray(rows: i32, cols: i32, pad_bytes: usize) -> Mat {
    let step = (cols as usize) + pad_bytes;
    let mut data = vec![0xAAu8; (rows as usize) * step];
    for y in 0..rows {
        let row_start = (y as usize) * step;
        for x in 0..cols {
            data[row_start + (x as usize)] = ((x * 31 + y * 19 + 5) & 0xFF) as u8;
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8).unwrap()
}

fn make_strided_bgr(rows: i32, cols: i32, pad_bytes: usize) -> Mat {
    let step = (cols as usize) * 3 + pad_bytes;
    let mut data = vec![0xAAu8; (rows as usize) * step];
    for y in 0..rows {
        let row_start = (y as usize) * step;
        for x in 0..cols {
            let off = row_start + (x as usize) * 3;
            data[off] = ((x * 29 + y * 17) & 0xFF) as u8;
            data[off + 1] = ((x * 13 + y * 43) & 0xFF) as u8;
            data[off + 2] = ((x * 53 + y * 7 + 11) & 0xFF) as u8;
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, 3, ElementType::U8).unwrap()
}

fn make_strided_bgra(rows: i32, cols: i32, pad_bytes: usize) -> Mat {
    let step = (cols as usize) * 4 + pad_bytes;
    let mut data = vec![0xAAu8; (rows as usize) * step];
    for y in 0..rows {
        let row_start = (y as usize) * step;
        for x in 0..cols {
            let off = row_start + (x as usize) * 4;
            data[off] = ((x * 37 + y * 11) & 0xFF) as u8;
            data[off + 1] = ((x * 17 + y * 29) & 0xFF) as u8;
            data[off + 2] = ((x * 7 + y * 59) & 0xFF) as u8;
            data[off + 3] = match (x + y) % 4 {
                0 => 0,
                1 => 64,
                2 => 192,
                _ => 255,
            };
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, 4, ElementType::U8).unwrap()
}

fn assert_mats_equal(expected: &Mat, actual: &Mat) {
    assert_eq!(expected.rows, actual.rows);
    assert_eq!(expected.cols, actual.cols);
    assert_eq!(expected.channels, actual.channels);
    assert_eq!(expected.elem_type, actual.elem_type);
    for y in 0..expected.rows {
        assert_eq!(
            expected.row_bytes(y),
            actual.row_bytes(y),
            "pixel mismatch on row {y}"
        );
    }
}

#[test]
fn png_lossless_roundtrip_strided_bgr_gray_bgra() {
    // 3-channel BGR24 with non-zero stride padding (memory + disk)
    let bgr = make_strided_bgr(5, 7, 11);
    assert!(!bgr.is_continuous());

    let png_bgr = imencode(ImageFormat::Png, &bgr).unwrap();
    let dec_bgr_color = imdecode(&png_bgr, ImreadMode::Color).unwrap();
    let dec_bgr_unchanged = imdecode(&png_bgr, ImreadMode::Unchanged).unwrap();
    assert_mats_equal(&bgr, &dec_bgr_color);
    assert_mats_equal(&bgr, &dec_bgr_unchanged);

    let bgr_file = TempFile::new("png_bgr", "png");
    imwrite(&bgr_file.0, &bgr).unwrap();
    let read_bgr = imread(&bgr_file.0).unwrap();
    assert_mats_equal(&bgr, &read_bgr);

    // 1-channel Grayscale with stride padding (memory + disk)
    let gray = make_strided_gray(6, 9, 7);
    let png_gray = imencode(ImageFormat::Png, &gray).unwrap();
    let dec_gray_unchanged = imdecode(&png_gray, ImreadMode::Unchanged).unwrap();
    let dec_gray_mode = imdecode(&png_gray, ImreadMode::Grayscale).unwrap();
    assert_mats_equal(&gray, &dec_gray_unchanged);
    assert_mats_equal(&gray, &dec_gray_mode);

    let gray_file = TempFile::new("png_gray", "png");
    imwrite(&gray_file.0, &gray).unwrap();
    let read_gray = imread_with_mode(&gray_file.0, ImreadMode::Unchanged).unwrap();
    assert_mats_equal(&gray, &read_gray);

    // 4-channel BGRA32 with stride padding (memory + disk)
    let bgra = make_strided_bgra(4, 6, 8);
    let png_bgra = imencode(ImageFormat::Png, &bgra).unwrap();
    let dec_bgra = imdecode(&png_bgra, ImreadMode::Unchanged).unwrap();
    assert_mats_equal(&bgra, &dec_bgra);

    let bgra_file = TempFile::new("png_bgra", "png");
    imwrite(&bgra_file.0, &bgra).unwrap();
    let read_bgra = imread_with_mode(&bgra_file.0, ImreadMode::Unchanged).unwrap();
    assert_mats_equal(&bgra, &read_bgra);
}

#[test]
fn bmp_lossless_roundtrip_strided_bgr_gray_bgra() {
    // 3-channel BGR24 with non-zero stride padding (memory + disk)
    let bgr = make_strided_bgr(5, 7, 13);
    let bmp_bgr = imencode(ImageFormat::Bmp, &bgr).unwrap();
    let dec_bgr = imdecode(&bmp_bgr, ImreadMode::Color).unwrap();
    assert_mats_equal(&bgr, &dec_bgr);

    let bgr_file = TempFile::new("bmp_bgr", "bmp");
    imwrite(&bgr_file.0, &bgr).unwrap();
    let read_bgr = imread(&bgr_file.0).unwrap();
    assert_mats_equal(&bgr, &read_bgr);

    // 1-channel Grayscale with stride padding (memory + disk)
    let gray = make_strided_gray(6, 5, 6);
    let bmp_gray = imencode(ImageFormat::Bmp, &gray).unwrap();
    let dec_gray = imdecode(&bmp_gray, ImreadMode::Grayscale).unwrap();
    assert_mats_equal(&gray, &dec_gray);

    let gray_file = TempFile::new("bmp_gray", "bmp");
    imwrite(&gray_file.0, &gray).unwrap();
    let read_gray = imread_with_mode(&gray_file.0, ImreadMode::Grayscale).unwrap();
    assert_mats_equal(&gray, &read_gray);

    // 4-channel BGRA32 with stride padding (memory + disk)
    let bgra = make_strided_bgra(4, 5, 12);
    let bmp_bgra = imencode(ImageFormat::Bmp, &bgra).unwrap();
    let dec_bgra = imdecode(&bmp_bgra, ImreadMode::Unchanged).unwrap();
    assert_mats_equal(&bgra, &dec_bgra);

    let bgra_file = TempFile::new("bmp_bgra", "bmp");
    imwrite(&bgra_file.0, &bgra).unwrap();
    let read_bgra = imread_with_mode(&bgra_file.0, ImreadMode::Unchanged).unwrap();
    assert_mats_equal(&bgra, &read_bgra);
}

#[test]
fn jpeg_encode_decode_roundtrip() {
    // Uniform BGR24 image with stride padding for predictable lossy round-trip.
    let step = 16 * 3 + 16;
    let mut data = vec![0x55u8; 16 * step];
    for y in 0..16 {
        let row_start = y * step;
        for x in 0..16 {
            let off = row_start + x * 3;
            data[off] = 40; // B
            data[off + 1] = 130; // G
            data[off + 2] = 210; // R
        }
    }
    let bgr = Mat::from_raw_parts(data, 16, 16, step, 3, ElementType::U8).unwrap();

    let jpeg = imencode(ImageFormat::Jpeg, &bgr).unwrap();
    let decoded = imdecode(&jpeg, ImreadMode::Color).unwrap();
    assert_eq!(decoded.rows, 16);
    assert_eq!(decoded.cols, 16);
    assert_eq!(decoded.channels, 3);
    let px = decoded.at_bgr(8, 8).unwrap();
    assert!(px[0].abs_diff(40) <= 15, "blue mismatch: {px:?}");
    assert!(px[1].abs_diff(130) <= 15, "green mismatch: {px:?}");
    assert!(px[2].abs_diff(210) <= 15, "red mismatch: {px:?}");

    // Grayscale JPEG round-trip
    let mut gray = Mat::try_new(16, 16, 1).unwrap();
    gray.data.fill(160);
    let jpeg_gray = imencode(ImageFormat::Jpeg, &gray).unwrap();
    let dec_gray = imdecode(&jpeg_gray, ImreadMode::Grayscale).unwrap();
    assert_eq!(dec_gray.rows, 16);
    assert_eq!(dec_gray.cols, 16);
    assert_eq!(dec_gray.channels, 1);
    assert!(dec_gray.row_bytes(8)[8].abs_diff(160) <= 10);

    // 4-channel BGRA32 encodes cleanly to JPEG (drops alpha)
    let bgra = make_strided_bgra(16, 16, 8);
    let jpeg_bgra = imencode(ImageFormat::Jpeg, &bgra).unwrap();
    let dec_bgra = imdecode(&jpeg_bgra, ImreadMode::Color).unwrap();
    assert_eq!(dec_bgra.rows, 16);
    assert_eq!(dec_bgra.cols, 16);
    assert_eq!(dec_bgra.channels, 3);
}

#[test]
fn exif_orientation_rotate90_applied_automatically() {
    // Build a 16x8 landscape BGR24 image: left half bright red, right half bright blue.
    let mut src = Mat::try_new(8, 16, 3).unwrap();
    for y in 0..8 {
        for x in 0..16 {
            let px = src.at_bgr_mut(y, x).unwrap();
            if x < 8 {
                px.copy_from_slice(&[20, 30, 230]); // Red in BGR
            } else {
                px.copy_from_slice(&[230, 30, 20]); // Blue in BGR
            }
        }
    }

    let jpeg = imencode(ImageFormat::Jpeg, &src).unwrap();
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);

    // Minimal valid APP1 EXIF segment specifying Orientation = 6 (Rotate 90° CW).
    let app1_exif: [u8; 36] = [
        0xFF, 0xE1, // APP1 marker
        0x00, 0x22, // Length = 34 bytes (includes these 2 bytes)
        b'E', b'x', b'i', b'f', 0x00, 0x00, // EXIF header
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // Little-endian TIFF header
        0x01, 0x00, // 1 IFD0 entry
        0x12, 0x01, // Tag 0x0112 (Orientation)
        0x03, 0x00, // Type SHORT
        0x01, 0x00, 0x00, 0x00, // Count = 1
        0x06, 0x00, 0x00, 0x00, // Value = 6 (Rotate90 CW)
        0x00, 0x00, 0x00, 0x00, // Next IFD offset = 0
    ];

    let mut jpeg_with_exif = Vec::with_capacity(jpeg.len() + app1_exif.len());
    jpeg_with_exif.extend_from_slice(&jpeg[..2]);
    jpeg_with_exif.extend_from_slice(&app1_exif);
    jpeg_with_exif.extend_from_slice(&jpeg[2..]);

    // Verify via imdecode
    let decoded = imdecode(&jpeg_with_exif, ImreadMode::Color).unwrap();
    assert_eq!(decoded.cols, 8);
    assert_eq!(decoded.rows, 16);
    let top = decoded.at_bgr(2, 4).unwrap();
    let bottom = decoded.at_bgr(13, 4).unwrap();
    assert!(
        top[2] > 180 && top[0] < 60,
        "expected red top half, got {top:?}"
    );
    assert!(
        bottom[0] > 180 && bottom[2] < 60,
        "expected blue bottom half, got {bottom:?}"
    );

    // Verify via imread as well
    let exif_file = TempFile::new("exif_rot90", "jpg");
    std::fs::write(&exif_file.0, &jpeg_with_exif).unwrap();
    let from_disk = imread(&exif_file.0).unwrap();
    assert_eq!(from_disk.cols, 8);
    assert_eq!(from_disk.rows, 16);
}

#[test]
fn decode_limits_reject_oversized_images() {
    let img = Mat::try_new(64, 64, 3).unwrap();
    let png = imencode(ImageFormat::Png, &img).unwrap();

    let width_limit = ImageDecodeLimits::default().with_max_dimensions(32, 64);
    let err = imdecode_with_limits(&png, ImreadMode::Color, &width_limit);
    assert!(
        matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
        "expected MemoryLimitExceeded for max_width, got {err:?}"
    );

    let height_limit = ImageDecodeLimits::default().with_max_dimensions(64, 32);
    let err = imdecode_with_limits(&png, ImreadMode::Color, &height_limit);
    assert!(
        matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
        "expected MemoryLimitExceeded for max_height, got {err:?}"
    );

    let alloc_limit = ImageDecodeLimits::default().with_max_alloc_bytes(1024);
    let err = imdecode_with_limits(&png, ImreadMode::Color, &alloc_limit);
    assert!(
        matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
        "expected MemoryLimitExceeded for max_alloc_bytes, got {err:?}"
    );

    // Exact fit succeeds
    let exact_limit = ImageDecodeLimits::default().with_max_dimensions(64, 64);
    let ok = imdecode_with_limits(&png, ImreadMode::Color, &exact_limit).unwrap();
    assert_eq!(ok.rows, 64);
    assert_eq!(ok.cols, 64);
}

#[test]
fn invalid_and_corrupt_bytes_return_image_codec_error() {
    assert!(matches!(
        imdecode(&[], ImreadMode::Color),
        Err(RustCvError::ImageCodec(_))
    ));
    assert!(matches!(
        imdecode(b"not a valid image payload", ImreadMode::Color),
        Err(RustCvError::ImageCodec(_))
    ));

    let valid = imencode(ImageFormat::Png, &Mat::try_new(8, 8, 3).unwrap()).unwrap();
    let truncated = &valid[..16];
    assert!(matches!(
        imdecode(truncated, ImreadMode::Color),
        Err(RustCvError::ImageCodec(_))
    ));
}

#[test]
fn encode_rejects_empty_and_unsupported_mats() {
    assert!(matches!(
        imencode(ImageFormat::Png, &Mat::empty()),
        Err(RustCvError::InvalidDimensions(_))
    ));

    let u16_mat = Mat::try_new_with_type(4, 4, 1, ElementType::U16).unwrap();
    for fmt in [ImageFormat::Jpeg, ImageFormat::Bmp] {
        assert!(
            matches!(
                imencode(fmt, &u16_mat),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "expected UnsupportedFormat for U16 with {fmt:?}"
        );
    }

    for bad_ty in [ElementType::I16, ElementType::F16, ElementType::F32] {
        let unsupported = Mat::try_new_with_type(4, 4, 1, bad_ty).unwrap();
        assert!(
            matches!(
                imencode(ImageFormat::Png, &unsupported),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "expected UnsupportedFormat for {bad_ty:?} PNG"
        );
    }

    let mut bad_channels = Mat::try_new(4, 4, 3).unwrap();
    bad_channels.channels = 2;
    assert!(matches!(
        imencode(ImageFormat::Png, &bad_channels),
        Err(RustCvError::UnsupportedChannels { actual: 2, .. })
    ));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuadrantColor {
    Red,
    Green,
    Blue,
    Yellow,
}

struct OrientationCase {
    orientation: u8,
    expected_rows: i32,
    expected_cols: i32,
    tl: QuadrantColor,
    tr: QuadrantColor,
    bl: QuadrantColor,
    br: QuadrantColor,
}

/// Inject a minimal valid APP1 EXIF segment carrying TIFF Orientation (`1..=8`)
/// immediately after the JPEG SOI marker (`0xFF 0xD8`).
fn inject_exif_orientation(jpeg: &[u8], orientation: u8) -> Vec<u8> {
    assert!(
        (1..=8).contains(&orientation),
        "EXIF orientation must be in 1..=8, got {orientation}"
    );
    assert!(
        jpeg.starts_with(&[0xFF, 0xD8]),
        "expected JPEG starting with SOI marker 0xFF 0xD8"
    );

    let app1_exif: [u8; 36] = [
        0xFF,
        0xE1, // APP1 marker
        0x00,
        0x22, // Length = 34 bytes (includes these 2 bytes)
        b'E',
        b'x',
        b'i',
        b'f',
        0x00,
        0x00, // EXIF header
        b'I',
        b'I',
        0x2A,
        0x00,
        0x08,
        0x00,
        0x00,
        0x00, // Little-endian TIFF header
        0x01,
        0x00, // 1 IFD0 entry
        0x12,
        0x01, // Tag 0x0112 (Orientation)
        0x03,
        0x00, // Type SHORT (u16)
        0x01,
        0x00,
        0x00,
        0x00, // Count = 1
        orientation,
        0x00,
        0x00,
        0x00, // Value = orientation (1..=8)
        0x00,
        0x00,
        0x00,
        0x00, // Next IFD offset = 0
    ];

    let mut out = Vec::with_capacity(jpeg.len() + app1_exif.len());
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&app1_exif);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// Build a 16x8 (`cols=16`, `rows=8`) landscape BGR24 image with four distinct
/// asymmetric quadrants: TL=Red, TR=Green, BL=Blue, BR=Yellow.
fn make_four_quadrant_16x8_bgr() -> Mat {
    let mut src = Mat::try_new(8, 16, 3).unwrap();
    for y in 0..8 {
        for x in 0..16 {
            let bgr: [u8; 3] = match (y < 4, x < 8) {
                (true, true) => [0, 0, 255],     // TL: Red
                (true, false) => [0, 255, 0],    // TR: Green
                (false, true) => [255, 0, 0],    // BL: Blue
                (false, false) => [0, 255, 255], // BR: Yellow
            };
            src.at_bgr_mut(y, x).unwrap().copy_from_slice(&bgr);
        }
    }
    src
}

fn assert_quadrant_color(
    mat: &Mat,
    row: i32,
    col: i32,
    expected: QuadrantColor,
    orientation: u8,
    corner_label: &str,
) {
    let [b, g, r] = mat.at_bgr(row, col).unwrap();
    let matches_color = match expected {
        QuadrantColor::Red => r > 160 && g < 95 && b < 95,
        QuadrantColor::Green => r < 95 && g > 160 && b < 95,
        QuadrantColor::Blue => r < 95 && g < 95 && b > 160,
        QuadrantColor::Yellow => r > 160 && g > 160 && b < 95,
    };
    assert!(
        matches_color,
        "EXIF orientation {orientation} {corner_label} at ({row}, {col}): \
         expected {expected:?}, got BGR=[{b}, {g}, {r}]"
    );
}

#[test]
fn exif_all_eight_orientations_preserve_corners_and_dimensions() {
    let src = make_four_quadrant_16x8_bgr();
    let base_jpeg = imencode(ImageFormat::Jpeg, &src).unwrap();

    let cases = [
        // 1: Normal (identity) -> 16x8
        OrientationCase {
            orientation: 1,
            expected_rows: 8,
            expected_cols: 16,
            tl: QuadrantColor::Red,
            tr: QuadrantColor::Green,
            bl: QuadrantColor::Blue,
            br: QuadrantColor::Yellow,
        },
        // 2: FlipHorizontal -> 16x8
        OrientationCase {
            orientation: 2,
            expected_rows: 8,
            expected_cols: 16,
            tl: QuadrantColor::Green,
            tr: QuadrantColor::Red,
            bl: QuadrantColor::Yellow,
            br: QuadrantColor::Blue,
        },
        // 3: Rotate180 -> 16x8
        OrientationCase {
            orientation: 3,
            expected_rows: 8,
            expected_cols: 16,
            tl: QuadrantColor::Yellow,
            tr: QuadrantColor::Blue,
            bl: QuadrantColor::Green,
            br: QuadrantColor::Red,
        },
        // 4: FlipVertical -> 16x8
        OrientationCase {
            orientation: 4,
            expected_rows: 8,
            expected_cols: 16,
            tl: QuadrantColor::Blue,
            tr: QuadrantColor::Yellow,
            bl: QuadrantColor::Red,
            br: QuadrantColor::Green,
        },
        // 5: Transpose (Rotate90CW then FlipHorizontal; swaps x and y) -> 8x16
        OrientationCase {
            orientation: 5,
            expected_rows: 16,
            expected_cols: 8,
            tl: QuadrantColor::Red,
            tr: QuadrantColor::Blue,
            bl: QuadrantColor::Green,
            br: QuadrantColor::Yellow,
        },
        // 6: Rotate90CW -> 8x16
        OrientationCase {
            orientation: 6,
            expected_rows: 16,
            expected_cols: 8,
            tl: QuadrantColor::Blue,
            tr: QuadrantColor::Red,
            bl: QuadrantColor::Yellow,
            br: QuadrantColor::Green,
        },
        // 7: Transverse (Rotate270CW then FlipHorizontal) -> 8x16
        OrientationCase {
            orientation: 7,
            expected_rows: 16,
            expected_cols: 8,
            tl: QuadrantColor::Yellow,
            tr: QuadrantColor::Green,
            bl: QuadrantColor::Blue,
            br: QuadrantColor::Red,
        },
        // 8: Rotate270CW (90CCW) -> 8x16
        OrientationCase {
            orientation: 8,
            expected_rows: 16,
            expected_cols: 8,
            tl: QuadrantColor::Green,
            tr: QuadrantColor::Yellow,
            bl: QuadrantColor::Red,
            br: QuadrantColor::Blue,
        },
    ];

    for case in cases {
        let jpeg = inject_exif_orientation(&base_jpeg, case.orientation);
        let decoded = imdecode(&jpeg, ImreadMode::Color).unwrap();
        assert_eq!(
            (decoded.rows, decoded.cols, decoded.channels),
            (case.expected_rows, case.expected_cols, 3),
            "dimension mismatch for EXIF orientation {}",
            case.orientation
        );

        let last_row = decoded.rows - 1;
        let last_col = decoded.cols - 1;

        // Verify outer corners (maximally distant from inter-quadrant edges)
        assert_quadrant_color(&decoded, 0, 0, case.tl, case.orientation, "TL outer");
        assert_quadrant_color(&decoded, 0, last_col, case.tr, case.orientation, "TR outer");
        assert_quadrant_color(&decoded, last_row, 0, case.bl, case.orientation, "BL outer");
        assert_quadrant_color(
            &decoded,
            last_row,
            last_col,
            case.br,
            case.orientation,
            "BR outer",
        );

        // Verify inset quadrant samples (1 px inside each corner)
        assert_quadrant_color(&decoded, 1, 1, case.tl, case.orientation, "TL inset");
        assert_quadrant_color(
            &decoded,
            1,
            last_col - 1,
            case.tr,
            case.orientation,
            "TR inset",
        );
        assert_quadrant_color(
            &decoded,
            last_row - 1,
            1,
            case.bl,
            case.orientation,
            "BL inset",
        );
        assert_quadrant_color(
            &decoded,
            last_row - 1,
            last_col - 1,
            case.br,
            case.orientation,
            "BR inset",
        );
    }
}

#[test]
fn exif_transposing_orientation_enforces_asymmetric_decode_limits() {
    let src = make_four_quadrant_16x8_bgr();
    let base_jpeg = imencode(ImageFormat::Jpeg, &src).unwrap();

    let landscape_limit = ImageDecodeLimits::default().with_max_dimensions(16, 8);
    let portrait_limit = ImageDecodeLimits::default().with_max_dimensions(8, 16);
    let square_limit = ImageDecodeLimits::default().with_max_dimensions(16, 16);

    // Control: non-transposing orientation 1 fits inside the 16x8 landscape limit.
    let jpeg_normal = inject_exif_orientation(&base_jpeg, 1);
    let normal = imdecode_with_limits(&jpeg_normal, ImreadMode::Color, &landscape_limit)
        .expect("EXIF orientation 1 (16x8) should succeed within 16x8 limits");
    assert_eq!((normal.cols, normal.rows), (16, 8));

    // EXIF orientation 6 (Rotate90CW) rotates raw 16x8 into oriented 8x16.
    let jpeg_rot90 = inject_exif_orientation(&base_jpeg, 6);

    // Post-orientation height (16) exceeds max_height (8), even though raw 16x8 fits.
    let err_post_exif = imdecode_with_limits(&jpeg_rot90, ImreadMode::Color, &landscape_limit);
    assert!(
        matches!(err_post_exif, Err(RustCvError::MemoryLimitExceeded(_))),
        "expected post-EXIF MemoryLimitExceeded for 16x8 limit, got {err_post_exif:?}"
    );

    // Pre-orientation raw width (16) exceeds max_width (8), so pre-decode check also rejects.
    let err_pre_decode = imdecode_with_limits(&jpeg_rot90, ImreadMode::Color, &portrait_limit);
    assert!(
        matches!(err_pre_decode, Err(RustCvError::MemoryLimitExceeded(_))),
        "expected pre-decode MemoryLimitExceeded for 8x16 limit, got {err_pre_decode:?}"
    );

    // Symmetric 16x16 limit accommodates both raw (16x8) and oriented (8x16) sizes.
    let rotated = imdecode_with_limits(&jpeg_rot90, ImreadMode::Color, &square_limit)
        .expect("EXIF orientation 6 should succeed within 16x16 limits");
    assert_eq!(rotated.cols, 8);
    assert_eq!(rotated.rows, 16);
    assert_eq!(rotated.channels, 3);
    assert_quadrant_color(&rotated, 0, 0, QuadrantColor::Blue, 6, "TL");
    assert_quadrant_color(&rotated, 0, 7, QuadrantColor::Red, 6, "TR");
    assert_quadrant_color(&rotated, 15, 0, QuadrantColor::Yellow, 6, "BL");
    assert_quadrant_color(&rotated, 15, 7, QuadrantColor::Green, 6, "BR");

    // All remaining transposing EXIF orientations (5, 7, 8) must also fail 16x8 limits.
    for orientation in [5u8, 7, 8] {
        let jpeg = inject_exif_orientation(&base_jpeg, orientation);
        let err = imdecode_with_limits(&jpeg, ImreadMode::Color, &landscape_limit);
        assert!(
            matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
            "expected post-EXIF MemoryLimitExceeded for orientation {orientation}, got {err:?}"
        );
    }
}

#[test]
fn edge_case_dimensions_1x1_and_thin_strips_lossless_roundtrip() {
    for (rows, cols) in [(1i32, 1i32), (1, 7), (7, 1)] {
        for pad_bytes in [0usize, 5] {
            // 1-channel Grayscale with non-zero pixel values even on 1x1.
            let gray_step = (cols as usize) + pad_bytes;
            let mut gray_data = vec![0xA5u8; (rows as usize) * gray_step];
            for y in 0..rows {
                let row_start = (y as usize) * gray_step;
                for x in 0..cols {
                    gray_data[row_start + (x as usize)] = ((x * 37 + y * 53 + 91) & 0xFF) as u8;
                }
            }
            let gray =
                Mat::from_raw_parts(gray_data, rows, cols, gray_step, 1, ElementType::U8).unwrap();

            // 3-channel BGR24 with distinct non-zero B/G/R channels even on 1x1.
            let bgr_step = (cols as usize) * 3 + pad_bytes;
            let mut bgr_data = vec![0xA5u8; (rows as usize) * bgr_step];
            for y in 0..rows {
                let row_start = (y as usize) * bgr_step;
                for x in 0..cols {
                    let off = row_start + (x as usize) * 3;
                    bgr_data[off] = ((x * 29 + y * 17 + 31) & 0xFF) as u8;
                    bgr_data[off + 1] = ((x * 13 + y * 43 + 117) & 0xFF) as u8;
                    bgr_data[off + 2] = ((x * 53 + y * 7 + 211) & 0xFF) as u8;
                }
            }
            let bgr =
                Mat::from_raw_parts(bgr_data, rows, cols, bgr_step, 3, ElementType::U8).unwrap();

            // 4-channel BGRA32 with distinct non-zero channels on 1x1 and full alpha spread.
            let bgra_step = (cols as usize) * 4 + pad_bytes;
            let mut bgra_data = vec![0xA5u8; (rows as usize) * bgra_step];
            for y in 0..rows {
                let row_start = (y as usize) * bgra_step;
                for x in 0..cols {
                    let off = row_start + (x as usize) * 4;
                    bgra_data[off] = ((x * 37 + y * 11 + 41) & 0xFF) as u8;
                    bgra_data[off + 1] = ((x * 17 + y * 29 + 127) & 0xFF) as u8;
                    bgra_data[off + 2] = ((x * 7 + y * 59 + 223) & 0xFF) as u8;
                    bgra_data[off + 3] = match (x + y) % 4 {
                        0 => 192,
                        1 => 64,
                        2 => 255,
                        _ => 0,
                    };
                }
            }
            let bgra =
                Mat::from_raw_parts(bgra_data, rows, cols, bgra_step, 4, ElementType::U8).unwrap();

            for fmt in [ImageFormat::Png, ImageFormat::Bmp] {
                // 1-channel Grayscale round-trip
                let encoded_gray = imencode(fmt, &gray).unwrap();
                let decoded_gray = imdecode(&encoded_gray, ImreadMode::Grayscale).unwrap();
                assert!(
                    decoded_gray.is_continuous(),
                    "{fmt:?} gray {rows}x{cols} (pad={pad_bytes}) should decode continuous"
                );
                assert_mats_equal(&gray, &decoded_gray);
                if fmt == ImageFormat::Png {
                    let decoded_gray_unchanged =
                        imdecode(&encoded_gray, ImreadMode::Unchanged).unwrap();
                    assert_mats_equal(&gray, &decoded_gray_unchanged);
                }

                // 3-channel BGR24 round-trip
                let encoded_bgr = imencode(fmt, &bgr).unwrap();
                let decoded_bgr_color = imdecode(&encoded_bgr, ImreadMode::Color).unwrap();
                let decoded_bgr_unchanged = imdecode(&encoded_bgr, ImreadMode::Unchanged).unwrap();
                assert!(decoded_bgr_color.is_continuous());
                assert!(decoded_bgr_unchanged.is_continuous());
                assert_mats_equal(&bgr, &decoded_bgr_color);
                assert_mats_equal(&bgr, &decoded_bgr_unchanged);

                // 4-channel BGRA32 round-trip
                let encoded_bgra = imencode(fmt, &bgra).unwrap();
                let decoded_bgra = imdecode(&encoded_bgra, ImreadMode::Unchanged).unwrap();
                assert!(decoded_bgra.is_continuous());
                assert_mats_equal(&bgra, &decoded_bgra);
            }
        }
    }
}

#[test]
fn imwrite_io_failure_preserves_io_error_variant() {
    let img = Mat::try_new(4, 4, 3).unwrap();
    let bad_path = std::env::temp_dir()
        .join(format!("rustcv_nonexistent_dir_{}", std::process::id()))
        .join("out.png");
    let err = imwrite(&bad_path, &img);
    assert!(
        matches!(err, Err(RustCvError::Io(_))),
        "expected RustCvError::Io for nonexistent parent directory, got {err:?}"
    );
}

#[test]
fn try_alloc_encode_buf_rejects_excessive_allocation() {
    assert!(matches!(
        try_alloc_encode_buf(usize::MAX),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
}

#[test]
fn imencode_rejects_chw_matrices() {
    use crate::core::mat::TensorLayout;

    for channels in [1u8, 3u8, 4u8] {
        let chw =
            Mat::try_new_with_layout(4, 4, channels, ElementType::U8, TensorLayout::Chw).unwrap();
        assert!(
            matches!(
                imencode(ImageFormat::Png, &chw),
                Err(RustCvError::UnsupportedFormat(_))
            ),
            "expected UnsupportedFormat when encoding {channels}ch CHW Mat"
        );
    }
}

// ─── Issue #76: JPEG Input Cap & Progressive/Multi-Scan Working-Set Limits ─

fn build_minimal_jpeg_header(sof_marker: u8, width: u16, height: u16, sos_ns: u8) -> Vec<u8> {
    let mut jpeg = vec![0xFF, 0xD8]; // SOI
                                     // SOF with 3 components (YCbCr 4:4:4, 1x1 sampling)
    jpeg.extend_from_slice(&[0xFF, sof_marker, 0x00, 17, 8]);
    jpeg.extend_from_slice(&height.to_be_bytes());
    jpeg.extend_from_slice(&width.to_be_bytes());
    jpeg.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    // SOS with `sos_ns` components
    let sos_len = (6 + 2 * usize::from(sos_ns)) as u16;
    jpeg.extend_from_slice(&[0xFF, 0xDA]);
    jpeg.extend_from_slice(&sos_len.to_be_bytes());
    jpeg.push(sos_ns);
    for c in 1..=sos_ns {
        jpeg.extend_from_slice(&[c, 0x00]);
    }
    jpeg.extend_from_slice(&[0, 63, 0, 0x00, 0xFF, 0xD9]);
    jpeg
}

#[test]
fn jpeg_raw_input_cap_enforced_in_imdecode_and_imread() {
    let limits = ImageDecodeLimits::default().with_max_alloc_bytes(64 * 1024);
    let cap = max_input_bytes_for_limits(&limits) as usize;
    let mut oversized = vec![0xFF, 0xD8];
    oversized.resize(cap + 1, 0x00);

    // In-memory `imdecode_with_limits` rejects before `JpegDecoder::new()` copies the slice.
    assert!(matches!(
        imdecode_with_limits(&oversized, ImreadMode::Color, &limits),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));

    // File-based `imread_with_limits` rejects via metadata/bounded read before reading full file.
    let path = std::env::temp_dir().join(format!(
        "rustcv_issue76_oversized_{}.jpg",
        std::process::id()
    ));
    std::fs::write(&path, &oversized).unwrap();
    let res = imread_with_limits(&path, ImreadMode::Color, &limits);
    let _ = std::fs::remove_file(&path);
    assert!(matches!(res, Err(RustCvError::MemoryLimitExceeded(_))));
}

#[test]
fn imread_with_limits_rejects_non_regular_file() {
    let dir = std::env::temp_dir();
    let res = imread_with_limits(&dir, ImreadMode::Color, &ImageDecodeLimits::default());
    assert!(matches!(res, Err(RustCvError::Io(_))));
}

#[test]
fn jpeg_progressive_and_multiscan_working_set_limits_enforced_pre_decode() {
    // 256x256 3-channel RGB output = 196,608 bytes.
    // 1. Progressive SOF2: 3 * 1024 blocks * 129 B = 396,288 B -> total = 592,896 B.
    let prog = build_minimal_jpeg_header(0xC2, 256, 256, 3);
    let prog_limit = ImageDecodeLimits::default().with_max_alloc_bytes(250_000);
    assert!(matches!(
        imdecode_with_limits(&prog, ImreadMode::Color, &prog_limit),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));

    // 2. Multi-scan baseline SOF0 (ns=1 < 3): 3 * 1024 blocks * 256 B (i32) = 786,432 B
    //    -> total = 983,040 B.
    let multiscan = build_minimal_jpeg_header(0xC0, 256, 256, 1);
    let ms_limit = ImageDecodeLimits::default().with_max_alloc_bytes(500_000);
    assert!(matches!(
        imdecode_with_limits(&multiscan, ImreadMode::Color, &ms_limit),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));

    // 3. Oversized dimensions rejected before `JpegDecoder` parses with `usize::MAX`.
    let huge = build_minimal_jpeg_header(0xC0, 30_000, 30_000, 3);
    let dim_limit = ImageDecodeLimits::default().with_max_dimensions(1024, 1024);
    assert!(matches!(
        imdecode_with_limits(&huge, ImreadMode::Color, &dim_limit),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
}

#[test]
fn imwrite_failure_preserves_existing_file_and_leaves_no_temp_files() {
    let dir = std::env::temp_dir().join(format!(
        "rustcv_issue149_atomic_imwrite_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out_jpg = dir.join("out.jpg");
    let original = Mat::new(4, 4, 3);
    imwrite(&out_jpg, &original).unwrap();
    let original_bytes = std::fs::read(&out_jpg).unwrap();
    assert!(!original_bytes.is_empty());

    // 1 x 65536 exceeds JPEG's 65535 dimension limit and must fail WITHOUT truncating `out.jpg`.
    let invalid_for_jpeg = Mat::new(1, 65_536, 3);
    let err = imwrite(&out_jpg, &invalid_for_jpeg);
    assert!(
        matches!(err, Err(RustCvError::ImageCodec(_))),
        "expected ImageCodec error for 1x65536 JPEG, got {err:?}"
    );
    assert_eq!(
        std::fs::read(&out_jpg).unwrap(),
        original_bytes,
        "existing file bytes must remain completely intact on failed imwrite"
    );

    // Overwriting an existing PNG atomically succeeds and leaves no temp files behind.
    let out_png = dir.join("out.png");
    imwrite(&out_png, &original).unwrap();
    let replacement = Mat::new(8, 8, 3);
    imwrite(&out_png, &replacement).unwrap();
    let decoded = imread(&out_png).unwrap();
    assert_eq!((decoded.rows, decoded.cols), (8, 8));

    let entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(
        entries.len(),
        2,
        "no leftover temporary files may remain in {dir:?}: {entries:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn png_oversized_exif_chunk_rejected_before_triple_clone() {
    let base_png = imencode(ImageFormat::Png, &Mat::new(1, 1, 3)).unwrap();
    assert!(base_png.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    // IHDR is always 8 (sig) + 4 (len) + 4 ("IHDR") + 13 (data) + 4 (crc) = 33 bytes.
    let ihdr_end = 33;

    let make_png_with_exif = |exif_len: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(base_png.len() + 12 + exif_len);
        out.extend_from_slice(&base_png[..ihdr_end]);
        out.extend_from_slice(&(exif_len as u32).to_be_bytes());
        out.extend_from_slice(b"eXIf");
        out.resize(out.len() + exif_len, 0u8);
        // CRC placeholder (pre-decode check rejects oversized eXIf before CRC parsing).
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&base_png[ihdr_end..]);
        out
    };

    let limits = ImageDecodeLimits::default().with_max_alloc_bytes(1_000_000);

    // 300 KiB eXIf exceeds `max_alloc_bytes / 4` (250 KiB) -> rejected pre-decode.
    let oversized_png = make_png_with_exif(300_000);
    let err = imdecode_with_limits(&oversized_png, ImreadMode::Color, &limits);
    assert!(
        matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
        "expected MemoryLimitExceeded for oversized PNG eXIf chunk, got {err:?}"
    );

    // Base PNG without oversized eXIf still decodes cleanly under the same limit.
    let decoded = imdecode_with_limits(&base_png, ImreadMode::Color, &limits).unwrap();
    assert_eq!((decoded.rows, decoded.cols), (1, 1));
}

// ─── Wave 2 Stage 1: 16-Bit PNG (`ElementType::U16`) Read & Write ─────────

fn make_strided_u16(rows: i32, cols: i32, channels: u8, pad_bytes: usize) -> Mat {
    let ch = usize::from(channels);
    let row_bytes = (cols as usize) * ch * 2;
    let step = row_bytes + pad_bytes;
    let mut data = vec![0xA5u8; (rows as usize) * step];
    for y in 0..rows as usize {
        for x in 0..cols as usize {
            for c in 0..ch {
                let v: u16 = match (y, x, c) {
                    (0, 0, 0) => 0,
                    (0, 1, 0) => 1,
                    (0, 2, 0) => 255,
                    (0, 3, 0) => 256,
                    (1, 0, 0) => 32_767,
                    (1, 1, 0) => 32_768,
                    (1, 2, 0) => 65_534,
                    (1, 3, 0) => 65_535,
                    _ => ((y * 4099 + x * 2053 + c * 17_389 + 137) & 0xFFFF) as u16,
                };
                let off = y * step + (x * ch + c) * 2;
                data[off..off + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U16).unwrap()
}

fn png_crc32(chunk_type: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(payload.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn inject_png_exif_orientation(base_png: &[u8], orientation: u8) -> Vec<u8> {
    assert!(base_png.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    let ihdr_end = 33usize;
    // Standard raw TIFF EXIF payload for PNG `eXIf` chunk (no "Exif\0\0" JPEG APP1 prefix).
    let exif_payload: [u8; 26] = [
        b'I',
        b'I',
        0x2A,
        0x00,
        0x08,
        0x00,
        0x00,
        0x00, // Little-endian TIFF header
        0x01,
        0x00, // 1 IFD0 entry
        0x12,
        0x01, // Tag 0x0112 (Orientation)
        0x03,
        0x00, // Type SHORT
        0x01,
        0x00,
        0x00,
        0x00, // Count = 1
        orientation,
        0x00,
        0x00,
        0x00, // Orientation value (1..=8)
        0x00,
        0x00,
        0x00,
        0x00, // Next IFD offset = 0
    ];
    let crc = png_crc32(b"eXIf", &exif_payload);
    let mut out = Vec::with_capacity(base_png.len() + 12 + exif_payload.len());
    out.extend_from_slice(&base_png[..ihdr_end]);
    out.extend_from_slice(&(exif_payload.len() as u32).to_be_bytes());
    out.extend_from_slice(b"eXIf");
    out.extend_from_slice(&exif_payload);
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&base_png[ihdr_end..]);
    out
}

#[test]
fn png_16bit_lossless_roundtrip_strided_luma16_bgr16_bgra16() {
    for &ch in &[1u8, 3, 4] {
        for &pad in &[0usize, 10] {
            let src = make_strided_u16(6, 8, ch, pad);
            let encoded = imencode(ImageFormat::Png, &src).unwrap();
            let decoded = imdecode(&encoded, ImreadMode::Unchanged).unwrap();
            assert_eq!(decoded.elem_type, ElementType::U16);
            assert_eq!(decoded.channels, ch);
            assert!(decoded.is_continuous());
            assert_mats_equal(&src, &decoded);

            let file = TempFile::new(&format!("png16_ch{ch}_pad{pad}"), "png");
            imwrite(&file.0, &src).unwrap();
            let from_disk = imread_with_mode(&file.0, ImreadMode::Unchanged).unwrap();
            assert_eq!(from_disk.elem_type, ElementType::U16);
            assert_mats_equal(&src, &from_disk);
        }
    }
}

#[test]
fn png_16bit_downconversion_color_and_grayscale_modes() {
    // 16-bit BGR pixel with distinct high/low bytes verifying channel order and >> 8 downscale.
    let mut src = Mat::try_new_with_type(2, 3, 3, ElementType::U16).unwrap();
    let sample_bgr: [u16; 3] = [0x1234, 0x8000, 0xFEDC];
    for r in 0..2 {
        let row = src.row_bytes_mut(r);
        for c in 0..3usize {
            row[c * 6..c * 6 + 2].copy_from_slice(&sample_bgr[0].to_ne_bytes());
            row[c * 6 + 2..c * 6 + 4].copy_from_slice(&sample_bgr[1].to_ne_bytes());
            row[c * 6 + 4..c * 6 + 6].copy_from_slice(&sample_bgr[2].to_ne_bytes());
        }
    }

    let png = imencode(ImageFormat::Png, &src).unwrap();

    let color = imdecode(&png, ImreadMode::Color).unwrap();
    assert_eq!((color.rows, color.cols, color.channels), (2, 3, 3));
    assert_eq!(color.elem_type, ElementType::U8);
    assert_eq!(color.at_bgr(0, 0), Some([0x12, 0x80, 0xFE]));

    let gray = imdecode(&png, ImreadMode::Grayscale).unwrap();
    assert_eq!((gray.rows, gray.cols, gray.channels), (2, 3, 1));
    assert_eq!(gray.elem_type, ElementType::U8);

    // 16-bit grayscale downconverted under Color -> 3ch U8, Grayscale -> 1ch U8.
    let mut g16 = Mat::try_new_with_type(2, 2, 1, ElementType::U16).unwrap();
    for r in 0..2 {
        for c in 0..2usize {
            g16.row_bytes_mut(r)[c * 2..c * 2 + 2].copy_from_slice(&0xAB55u16.to_ne_bytes());
        }
    }
    let g16_png = imencode(ImageFormat::Png, &g16).unwrap();
    let g_as_gray = imdecode(&g16_png, ImreadMode::Grayscale).unwrap();
    assert_eq!(g_as_gray.elem_type, ElementType::U8);
    assert_eq!(g_as_gray.channels, 1);
    assert_eq!(g_as_gray.row_bytes(0)[0], 0xAB);

    let g_as_color = imdecode(&g16_png, ImreadMode::Color).unwrap();
    assert_eq!(g_as_color.elem_type, ElementType::U8);
    assert_eq!(g_as_color.channels, 3);
    assert_eq!(g_as_color.at_bgr(0, 0), Some([0xAB, 0xAB, 0xAB]));
}

#[test]
fn png_16bit_exif_orientations_and_decode_limits() {
    // 4x2 (cols=4, rows=2) 16-bit BGR image with unique 16-bit corner markers.
    let mut src = Mat::try_new_with_type(2, 4, 3, ElementType::U16).unwrap();
    let set_px = |m: &mut Mat, r: i32, c: usize, bgr: [u16; 3]| {
        let row = m.row_bytes_mut(r);
        row[c * 6..c * 6 + 2].copy_from_slice(&bgr[0].to_ne_bytes());
        row[c * 6 + 2..c * 6 + 4].copy_from_slice(&bgr[1].to_ne_bytes());
        row[c * 6 + 4..c * 6 + 6].copy_from_slice(&bgr[2].to_ne_bytes());
    };
    let get_px = |m: &Mat, r: i32, c: usize| -> [u16; 3] {
        let row = m.row_bytes(r);
        [
            u16::from_ne_bytes([row[c * 6], row[c * 6 + 1]]),
            u16::from_ne_bytes([row[c * 6 + 2], row[c * 6 + 3]]),
            u16::from_ne_bytes([row[c * 6 + 4], row[c * 6 + 5]]),
        ]
    };

    let tl = [0x1111, 0x2222, 0x3333];
    let tr = [0x4444, 0x5555, 0x6666];
    let bl = [0x7777, 0x8888, 0x9999];
    let br = [0xAAAA, 0xBBBB, 0xCCCC];
    set_px(&mut src, 0, 0, tl);
    set_px(&mut src, 0, 3, tr);
    set_px(&mut src, 1, 0, bl);
    set_px(&mut src, 1, 3, br);

    let base_png = imencode(ImageFormat::Png, &src).unwrap();

    // Orientation 6 (Rotate90CW): 4x2 -> 2x4 (cols=2, rows=4), TL moves to top-right (0, 1),
    // BL moves to top-left (0, 0), TR moves to bottom-right (3, 1), BR moves to bottom-left (3, 0).
    let rot90_png = inject_png_exif_orientation(&base_png, 6);
    let rot90 = imdecode(&rot90_png, ImreadMode::Unchanged).unwrap();
    assert_eq!(rot90.elem_type, ElementType::U16);
    assert_eq!((rot90.rows, rot90.cols, rot90.channels), (4, 2, 3));
    assert_eq!(get_px(&rot90, 0, 0), bl);
    assert_eq!(get_px(&rot90, 0, 1), tl);
    assert_eq!(get_px(&rot90, 3, 0), br);
    assert_eq!(get_px(&rot90, 3, 1), tr);

    // Orientation 3 (Rotate180): 4x2 -> 4x2, TL and BR swap.
    let rot180_png = inject_png_exif_orientation(&base_png, 3);
    let rot180 = imdecode(&rot180_png, ImreadMode::Unchanged).unwrap();
    assert_eq!(rot180.elem_type, ElementType::U16);
    assert_eq!((rot180.rows, rot180.cols), (2, 4));
    assert_eq!(get_px(&rot180, 0, 0), br);
    assert_eq!(get_px(&rot180, 1, 3), tl);

    // All 8 orientations preserve `ElementType::U16` and exact oriented dimensions.
    for orientation in 1u8..=8 {
        let oriented_png = inject_png_exif_orientation(&base_png, orientation);
        let dec = imdecode(&oriented_png, ImreadMode::Unchanged).unwrap();
        assert_eq!(dec.elem_type, ElementType::U16);
        let (exp_r, exp_c) = if orientation >= 5 { (4, 2) } else { (2, 4) };
        assert_eq!(
            (dec.rows, dec.cols),
            (exp_r, exp_c),
            "16-bit PNG orientation {orientation} dimensions mismatch"
        );
    }

    // `ImageDecodeLimits`: 4 * 2 * 3 * 2 = 48 bytes for U16 BGR.
    // A 47-byte allocation limit must reject, while a generous limit accepts.
    let too_tight = ImageDecodeLimits::default().with_max_alloc_bytes(47);
    assert!(matches!(
        imdecode_with_limits(&base_png, ImreadMode::Unchanged, &too_tight),
        Err(RustCvError::MemoryLimitExceeded(_))
    ));
    let exact_or_more = ImageDecodeLimits::default().with_max_alloc_bytes(4096);
    let ok = imdecode_with_limits(&base_png, ImreadMode::Unchanged, &exact_or_more).unwrap();
    assert_eq!(ok.elem_type, ElementType::U16);
    assert_eq!(ok.data.len(), 48);
}

#[test]
fn non_png_formats_reject_u16_without_touching_files() {
    let u16_mat = make_strided_u16(4, 4, 3, 4);

    // Existing file must NOT be truncated or overwritten when `imwrite` rejects `U16` on JPEG/BMP.
    for ext in ["jpg", "bmp"] {
        let existing = TempFile::new(&format!("u16_keep_{ext}"), ext);
        std::fs::write(&existing.0, b"EXISTING_SENTINEL").unwrap();
        let err = imwrite(&existing.0, &u16_mat);
        assert!(
            matches!(err, Err(RustCvError::UnsupportedFormat(_))),
            "expected UnsupportedFormat for U16 .{ext}, got {err:?}"
        );
        assert_eq!(std::fs::read(&existing.0).unwrap(), b"EXISTING_SENTINEL");

        // Non-existent file must NOT be created.
        let fresh = TempFile::new(&format!("u16_nocreate_{ext}"), ext);
        let _ = std::fs::remove_file(&fresh.0);
        assert!(matches!(
            imwrite(&fresh.0, &u16_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(!fresh.0.exists(), "failed U16 .{ext} imwrite created file");
    }
}
