//! Hardened image file and memory codecs (`imread`, `imwrite`, `imdecode`, `imencode`).
//!
//! Supports PNG, JPEG, and BMP containers via the pure-Rust `image` crate (`0.25`),
//! enforcing configurable decompression limits ([`ImageDecodeLimits`]), automatic
//! EXIF orientation normalization (orientations `1`–`8`), and stride-aware encoding
//! for 1-channel grayscale, 3-channel BGR24, and 4-channel BGRA32 [`Mat`] buffers.

use std::io::{BufRead, Cursor, Seek};
use std::path::Path;

use image::ImageDecoder;

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

/// Supported image container formats for in-memory encoding via [`imencode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// Lossless Portable Network Graphics (`.png`).
    Png,
    /// Lossy Joint Photographic Experts Group (`.jpg` / `.jpeg`).
    Jpeg,
    /// Uncompressed Windows Bitmap (`.bmp`).
    Bmp,
}

impl ImageFormat {
    const fn into_image_format(self) -> image::ImageFormat {
        match self {
            Self::Png => image::ImageFormat::Png,
            Self::Jpeg => image::ImageFormat::Jpeg,
            Self::Bmp => image::ImageFormat::Bmp,
        }
    }
}

/// Resource limits enforced during image decoding to prevent decompression bombs and OOM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDecodeLimits {
    /// Maximum permitted image width in pixels.
    pub max_width: u32,
    /// Maximum permitted image height in pixels.
    pub max_height: u32,
    /// Maximum permitted decoder and output buffer allocation in bytes.
    pub max_alloc_bytes: u64,
}

impl Default for ImageDecodeLimits {
    fn default() -> Self {
        Self {
            max_width: 16_384,
            max_height: 16_384,
            max_alloc_bytes: 512 * 1024 * 1024,
        }
    }
}

impl ImageDecodeLimits {
    /// Return a copy with updated maximum width and height in pixels.
    pub const fn with_max_dimensions(mut self, max_width: u32, max_height: u32) -> Self {
        self.max_width = max_width;
        self.max_height = max_height;
        self
    }

    /// Return a copy with updated maximum allocation size in bytes.
    pub const fn with_max_alloc_bytes(mut self, max_alloc_bytes: u64) -> Self {
        self.max_alloc_bytes = max_alloc_bytes;
        self
    }
}

/// Channel layout mode used when decoding images via [`imread_with_mode`] or [`imdecode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImreadMode {
    /// Decode as 3-channel 8-bit BGR (`BGR24`, OpenCV default).
    #[default]
    Color,
    /// Decode as 1-channel 8-bit grayscale (`U8`).
    Grayscale,
    /// Preserve source channel layout as 1-channel grayscale, 3-channel BGR, or 4-channel BGRA.
    Unchanged,
}

/// Read an image file as a 3-channel BGR24 [`Mat`] using [`ImageDecodeLimits::default()`].
///
/// Supports PNG, JPEG, and BMP containers and automatically applies EXIF orientation (`1`–`8`).
pub fn imread<P: AsRef<Path>>(path: P) -> Result<Mat> {
    imread_with_limits(path, ImreadMode::Color, &ImageDecodeLimits::default())
}

/// Read an image file with a specific [`ImreadMode`] using [`ImageDecodeLimits::default()`].
///
/// Automatically applies EXIF orientation (`1`–`8`).
pub fn imread_with_mode<P: AsRef<Path>>(path: P, mode: ImreadMode) -> Result<Mat> {
    imread_with_limits(path, mode, &ImageDecodeLimits::default())
}

/// Read an image file with explicit [`ImreadMode`] and [`ImageDecodeLimits`].
///
/// Automatically applies EXIF orientation (`1`–`8`) and returns
/// [`RustCvError::MemoryLimitExceeded`] when the image violates any configured limit.
pub fn imread_with_limits<P: AsRef<Path>>(
    path: P,
    mode: ImreadMode,
    limits: &ImageDecodeLimits,
) -> Result<Mat> {
    let reader = image::ImageReader::open(path)?.with_guessed_format()?;
    decode_reader(reader, mode, limits)
}

/// Decode an image from an in-memory byte slice using [`ImageDecodeLimits::default()`].
///
/// Automatically detects the container format (PNG, JPEG, BMP) and applies EXIF orientation (`1`–`8`).
pub fn imdecode(buf: &[u8], mode: ImreadMode) -> Result<Mat> {
    imdecode_with_limits(buf, mode, &ImageDecodeLimits::default())
}

/// Decode an image from an in-memory byte slice with explicit [`ImageDecodeLimits`].
///
/// Automatically detects the container format (PNG, JPEG, BMP), applies EXIF orientation (`1`–`8`),
/// and returns [`RustCvError::MemoryLimitExceeded`] when the image violates any configured limit.
pub fn imdecode_with_limits(
    buf: &[u8],
    mode: ImreadMode,
    limits: &ImageDecodeLimits,
) -> Result<Mat> {
    let reader = image::ImageReader::new(Cursor::new(buf))
        .with_guessed_format()
        .map_err(|e| RustCvError::ImageCodec(e.to_string()))?;
    decode_reader(reader, mode, limits)
}

/// Save a `U8` [`Mat`] (1-channel grayscale, 3-channel BGR24, or 4-channel BGRA32) to a file.
///
/// The container format is inferred from the file extension (`.png`, `.jpg`/`.jpeg`, `.bmp`).
/// Row stride padding (`mat.step > mat.row_byte_width()`) is respected transparently.
pub fn imwrite<P: AsRef<Path>>(path: P, mat: &Mat) -> Result<()> {
    let path_ref = path.as_ref();
    let img = mat_to_dynamic_image(mat)?;
    let img = if matches!(
        image::ImageFormat::from_path(path_ref),
        Ok(image::ImageFormat::Jpeg)
    ) && matches!(img, image::DynamicImage::ImageRgba8(_))
    {
        image::DynamicImage::ImageRgb8(img.into_rgb8())
    } else {
        img
    };
    img.save(path_ref).map_err(map_image_error)?;
    Ok(())
}

/// Encode a `U8` [`Mat`] (1-channel grayscale, 3-channel BGR24, or 4-channel BGRA32) into bytes.
///
/// Supports [`ImageFormat::Png`], [`ImageFormat::Jpeg`], and [`ImageFormat::Bmp`].
/// Row stride padding (`mat.step > mat.row_byte_width()`) is respected transparently.
pub fn imencode(format: ImageFormat, mat: &Mat) -> Result<Vec<u8>> {
    let img = mat_to_dynamic_image(mat)?;
    let img = if format == ImageFormat::Jpeg && matches!(img, image::DynamicImage::ImageRgba8(_)) {
        image::DynamicImage::ImageRgb8(img.into_rgb8())
    } else {
        img
    };
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), format.into_image_format())
        .map_err(map_image_error)?;
    Ok(out)
}

fn map_image_error(err: image::ImageError) -> RustCvError {
    match err {
        image::ImageError::Limits(limit_err) => {
            RustCvError::MemoryLimitExceeded(limit_err.to_string())
        }
        other => RustCvError::ImageCodec(other.to_string()),
    }
}

fn decode_reader<R: BufRead + Seek>(
    mut reader: image::ImageReader<R>,
    mode: ImreadMode,
    decode_limits: &ImageDecodeLimits,
) -> Result<Mat> {
    let mut img_limits = image::Limits::default();
    img_limits.max_image_width = Some(decode_limits.max_width);
    img_limits.max_image_height = Some(decode_limits.max_height);
    img_limits.max_alloc = Some(decode_limits.max_alloc_bytes);
    reader.limits(img_limits);

    let mut decoder = reader.into_decoder().map_err(map_image_error)?;

    // Defensively verify header dimensions and allocation size before reading pixels,
    // since individual format decoders may treat `max_alloc` as non-strict.
    let (raw_w, raw_h) = decoder.dimensions();
    if raw_w > decode_limits.max_width || raw_h > decode_limits.max_height {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "image dimensions {raw_w}x{raw_h} exceed configured limit {}x{}",
            decode_limits.max_width, decode_limits.max_height
        )));
    }
    let decoded_bytes = decoder.total_bytes();
    if decoded_bytes > decode_limits.max_alloc_bytes {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "decoded buffer size {decoded_bytes} bytes exceeds configured limit {} bytes",
            decode_limits.max_alloc_bytes
        )));
    }

    // Read EXIF orientation metadata BEFORE consuming the decoder.
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);

    let mut img = image::DynamicImage::from_decoder(decoder).map_err(map_image_error)?;
    img.apply_orientation(orientation);

    let (final_w, final_h) = (img.width(), img.height());
    if final_w > decode_limits.max_width || final_h > decode_limits.max_height {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "oriented image dimensions {final_w}x{final_h} exceed configured limit {}x{}",
            decode_limits.max_width, decode_limits.max_height
        )));
    }

    dynamic_image_to_mat(img, mode, decode_limits.max_alloc_bytes)
}

fn checked_output_layout(
    width: u32,
    height: u32,
    channels: u8,
    max_alloc_bytes: u64,
) -> Result<(i32, i32, usize)> {
    let cols = i32::try_from(width).map_err(|_| {
        RustCvError::InvalidDimensions(format!("image width {width} exceeds i32::MAX"))
    })?;
    let rows = i32::try_from(height).map_err(|_| {
        RustCvError::InvalidDimensions(format!("image height {height} exceeds i32::MAX"))
    })?;
    let total_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(u64::from(channels)))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("output image byte size overflow".to_string())
        })?;
    if total_bytes > max_alloc_bytes {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "output Mat size {total_bytes} bytes exceeds configured limit {max_alloc_bytes} bytes"
        )));
    }
    let step = (width as usize)
        .checked_mul(channels as usize)
        .ok_or_else(|| RustCvError::InvalidDimensions("row stride overflow".to_string()))?;
    Ok((rows, cols, step))
}

fn dynamic_image_to_mat(
    img: image::DynamicImage,
    mode: ImreadMode,
    max_alloc_bytes: u64,
) -> Result<Mat> {
    match mode {
        ImreadMode::Color => dynamic_image_to_bgr(img, max_alloc_bytes),
        ImreadMode::Grayscale => dynamic_image_to_gray(img, max_alloc_bytes),
        ImreadMode::Unchanged => match img.color() {
            image::ColorType::L8 | image::ColorType::L16 => {
                dynamic_image_to_gray(img, max_alloc_bytes)
            }
            image::ColorType::La8
            | image::ColorType::La16
            | image::ColorType::Rgba8
            | image::ColorType::Rgba16
            | image::ColorType::Rgba32F => dynamic_image_to_bgra(img, max_alloc_bytes),
            _ => dynamic_image_to_bgr(img, max_alloc_bytes),
        },
    }
}

fn dynamic_image_to_gray(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(img.width(), img.height(), 1, max_alloc_bytes)?;
    let data = img.into_luma8().into_raw();
    Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8)
}

fn dynamic_image_to_bgr(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(img.width(), img.height(), 3, max_alloc_bytes)?;
    let mut data = img.into_rgb8().into_raw();
    let (pixels, _) = data.as_chunks_mut::<3>();
    for px in pixels {
        px.swap(0, 2);
    }
    Mat::from_raw_parts(data, rows, cols, step, 3, ElementType::U8)
}

fn dynamic_image_to_bgra(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(img.width(), img.height(), 4, max_alloc_bytes)?;
    let mut data = img.into_rgba8().into_raw();
    let (pixels, _) = data.as_chunks_mut::<4>();
    for px in pixels {
        px.swap(0, 2);
    }
    Mat::from_raw_parts(data, rows, cols, step, 4, ElementType::U8)
}

fn mat_to_dynamic_image(mat: &Mat) -> Result<image::DynamicImage> {
    if mat.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "cannot encode an empty Mat".to_string(),
        ));
    }
    if mat.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "image encoding requires ElementType::U8, got {:?}",
            mat.elem_type
        )));
    }
    let width = u32::try_from(mat.cols).map_err(|_| {
        RustCvError::InvalidDimensions(format!("invalid image width: {}", mat.cols))
    })?;
    let height = u32::try_from(mat.rows).map_err(|_| {
        RustCvError::InvalidDimensions(format!("invalid image height: {}", mat.rows))
    })?;

    match mat.channels {
        1 => {
            let total = (width as usize)
                .checked_mul(height as usize)
                .ok_or_else(|| {
                    RustCvError::InvalidDimensions("image buffer size overflow".to_string())
                })?;
            let mut luma = Vec::with_capacity(total);
            for r in 0..mat.rows {
                luma.extend_from_slice(mat.try_row_bytes(r)?);
            }
            let buf = image::GrayImage::from_raw(width, height, luma).ok_or_else(|| {
                RustCvError::ImageCodec("failed to construct grayscale image buffer".to_string())
            })?;
            Ok(image::DynamicImage::ImageLuma8(buf))
        }
        3 => {
            let total = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| {
                    RustCvError::InvalidDimensions("image buffer size overflow".to_string())
                })?;
            let mut rgb = Vec::with_capacity(total);
            for r in 0..mat.rows {
                let row = mat.try_row_bytes(r)?;
                let (pixels, _) = row.as_chunks::<3>();
                for &[b, g, red] in pixels {
                    rgb.push(red);
                    rgb.push(g);
                    rgb.push(b);
                }
            }
            let buf = image::RgbImage::from_raw(width, height, rgb).ok_or_else(|| {
                RustCvError::ImageCodec("failed to construct RGB image buffer".to_string())
            })?;
            Ok(image::DynamicImage::ImageRgb8(buf))
        }
        4 => {
            let total = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| {
                    RustCvError::InvalidDimensions("image buffer size overflow".to_string())
                })?;
            let mut rgba = Vec::with_capacity(total);
            for r in 0..mat.rows {
                let row = mat.try_row_bytes(r)?;
                let (pixels, _) = row.as_chunks::<4>();
                for &[b, g, red, a] in pixels {
                    rgba.push(red);
                    rgba.push(g);
                    rgba.push(b);
                    rgba.push(a);
                }
            }
            let buf = image::RgbaImage::from_raw(width, height, rgba).ok_or_else(|| {
                RustCvError::ImageCodec("failed to construct RGBA image buffer".to_string())
            })?;
            Ok(image::DynamicImage::ImageRgba8(buf))
        }
        actual => Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual,
        }),
    }
}

#[cfg(test)]
mod tests {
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
        assert!(matches!(
            imencode(ImageFormat::Png, &u16_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let f32_mat = Mat::try_new_with_type(4, 4, 1, ElementType::F32).unwrap();
        assert!(matches!(
            imencode(ImageFormat::Png, &f32_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let mut bad_channels = Mat::try_new(4, 4, 3).unwrap();
        bad_channels.channels = 2;
        assert!(matches!(
            imencode(ImageFormat::Png, &bad_channels),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));
    }
}
