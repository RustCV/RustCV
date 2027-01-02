//! Stride-aware image encoding (`imwrite`, `imencode`) with atomic file replacement.

use std::io::Cursor;
use std::path::Path;

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

use super::{map_image_error, ImageFormat};

/// Validate container-specific dimension/payload ceilings before opening or truncating
/// any output file on disk.
fn validate_encode_format_limits(
    format: image::ImageFormat,
    img: &image::DynamicImage,
) -> Result<()> {
    let w = img.width();
    let h = img.height();
    match format {
        image::ImageFormat::Jpeg => {
            if w > u32::from(u16::MAX) || h > u32::from(u16::MAX) {
                return Err(RustCvError::ImageCodec(format!(
                    "JPEG dimensions {w}x{h} exceed maximum 65535x65535"
                )));
            }
        }
        image::ImageFormat::Bmp => {
            let bpp: u64 = match img {
                image::DynamicImage::ImageLuma8(_) => 1,
                image::DynamicImage::ImageRgb8(_) => 3,
                image::DynamicImage::ImageRgba8(_) => 4,
                _ => 4,
            };
            let padded_row = u64::from(w)
                .checked_mul(bpp)
                .and_then(|v| v.checked_add(3))
                .map(|v| v & !3u64);
            let total_size = padded_row
                .and_then(|r| r.checked_mul(u64::from(h)))
                .and_then(|bytes| bytes.checked_add(54));
            if total_size.is_none_or(|sz| sz > u64::from(u32::MAX)) {
                return Err(RustCvError::ImageCodec(format!(
                    "BMP dimensions {w}x{h} exceed 32-bit BMP file size limit"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

/// RAII guard that removes a staging temporary file on error or unwind unless disarmed.
struct TempFileGuard {
    path: Option<std::path::PathBuf>,
}

impl TempFileGuard {
    fn new(path: std::path::PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn defuse(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Save a `U8` [`Mat`] (1-channel grayscale, 3-channel `BGR24`, or 4-channel `BGRA32`) to a file.
///
/// The container format is inferred from the file extension (`.png`, `.jpg`/`.jpeg`, `.bmp`).
/// Row stride padding (`mat.step > mat.row_byte_width()`) is packed transparently via
/// [`Mat::try_row_bytes`]. When writing a 4-channel `BGRA32` matrix to JPEG, the alpha channel
/// is dropped automatically because baseline JPEG has no alpha plane.
///
/// Writes atomically via a unique sibling temporary file (`create_new(true)`) followed by
/// `std::fs::rename`, so a failed encode or I/O error never truncates or destroys an existing
/// file at `path`.
///
/// # Errors
/// Returns [`RustCvError::InvalidDimensions`] if `mat` is empty or has invalid/truncated row
/// storage, [`RustCvError::UnsupportedFormat`] if `mat.elem_type != ElementType::U8`,
/// [`RustCvError::UnsupportedChannels`] if `mat.channels` is not `1`, `3`, or `4`,
/// [`RustCvError::MemoryLimitExceeded`] if allocating the packed staging buffer fails,
/// [`RustCvError::Io`] if writing the file fails, or [`RustCvError::ImageCodec`] if encoding fails.
pub fn imwrite<P: AsRef<Path>>(path: P, mat: &Mat) -> Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    let path_ref = path.as_ref();
    let format = image::ImageFormat::from_path(path_ref).map_err(map_image_error)?;
    let img = mat_to_dynamic_image(mat)?;
    // Baseline JFIF/JPEG supports only 1-channel grayscale and 3-channel RGB/YCbCr; `image` 0.25
    // rejects `DynamicImage::ImageRgba8` when saving to JPEG rather than silently ignoring alpha.
    // Drop the alpha plane via `into_rgb8()` (non-premultiplied) for OpenCV `cv::imwrite` parity,
    // while PNG and BMP preserve all 4 channels untouched.
    let img = if format == image::ImageFormat::Jpeg
        && matches!(img, image::DynamicImage::ImageRgba8(_))
    {
        image::DynamicImage::ImageRgb8(img.into_rgb8())
    } else {
        img
    };

    // Reject format-invalid dimensions before creating any file on disk.
    validate_encode_format_limits(format, &img)?;

    let parent = path_ref
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Create a unique sibling staging file so existing files at `path_ref` remain untouched
    // until encoding and flushing complete.
    let pid = std::process::id();
    let mut created: Option<(std::fs::File, std::path::PathBuf)> = None;
    for _ in 0..64 {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".rustcv-imwrite-{pid}-{seq}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((file, candidate));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(RustCvError::Io(err)),
        }
    }
    let (tmp_file, tmp_path) = created.ok_or_else(|| {
        RustCvError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to create unique temporary file for imwrite",
        ))
    })?;

    let mut guard = TempFileGuard::new(tmp_path.clone());
    {
        let mut writer = std::io::BufWriter::new(tmp_file);
        img.write_to(&mut writer, format).map_err(map_image_error)?;
        writer.flush()?;
    }
    // `tmp_file` is closed here before `rename` (required on Windows).
    std::fs::rename(&tmp_path, path_ref)?;
    guard.defuse();
    Ok(())
}

/// Encode a `U8` [`Mat`] (1-channel grayscale, 3-channel `BGR24`, or 4-channel `BGRA32`) into bytes.
///
/// Supports [`ImageFormat::Png`], [`ImageFormat::Jpeg`], and [`ImageFormat::Bmp`].
/// Row stride padding (`mat.step > mat.row_byte_width()`) is packed transparently via
/// [`Mat::try_row_bytes`]. When encoding a 4-channel `BGRA32` matrix as [`ImageFormat::Jpeg`],
/// the alpha channel is dropped automatically because baseline JPEG has no alpha plane.
///
/// # Errors
/// Returns [`RustCvError::InvalidDimensions`] if `mat` is empty or has invalid/truncated row
/// storage, [`RustCvError::UnsupportedFormat`] if `mat.elem_type != ElementType::U8`,
/// [`RustCvError::UnsupportedChannels`] if `mat.channels` is not `1`, `3`, or `4`,
/// [`RustCvError::MemoryLimitExceeded`] if allocating the packed staging buffer fails, or
/// [`RustCvError::ImageCodec`] if the container encoder fails.
pub fn imencode(format: ImageFormat, mat: &Mat) -> Result<Vec<u8>> {
    let img = mat_to_dynamic_image(mat)?;
    // Drop alpha on 4-channel `BGRA32` inputs when targeting JPEG: JFIF/JPEG has no alpha channel
    // and `image` 0.25 errors on `ImageRgba8` JPEG writes. Converting to `ImageRgb8` strips the
    // alpha byte cleanly without premultiplication, matching OpenCV's `cv::imencode` behavior.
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

/// Fallibly pre-allocate a staging byte buffer for image encoding without aborting on OOM.
pub(super) fn try_alloc_encode_buf(total: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(total).map_err(|_| {
        RustCvError::MemoryLimitExceeded(format!(
            "failed to allocate {total} bytes for image encoding"
        ))
    })?;
    Ok(buf)
}

/// Convert a `U8` [`Mat`] (1ch grayscale, 3ch `BGR24`, or 4ch `BGRA32`) into a tightly packed
/// `image::DynamicImage` suitable for container encoding.
///
/// The `image` crate's `*Image::from_raw` constructors strictly require contiguous buffers of
/// exact length `width * height * channels` with zero inter-row padding. Because a [`Mat`] may
/// carry alignment stride padding (`mat.step > mat.row_byte_width()`), every branch iterates
/// scanlines via [`Mat::try_row_bytes`], which simultaneously validates buffer bounds and slices
/// strictly the active `cols * channels` payload bytes—skipping trailing stride padding.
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
    mat.validate_hwc("image encoding")?;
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
            // Pack active scanlines directly into a contiguous `Luma8` buffer, stripping any
            // trailing stride padding (`step - cols`) on every row via `try_row_bytes`.
            let mut luma = try_alloc_encode_buf(total)?;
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
            // Fuse stride stripping (`try_row_bytes` excludes trailing `step - cols * 3` bytes)
            // with `BGR → RGB` swizzling via `as_chunks::<3>()` in a single pass into one
            // pre-sized output allocation, avoiding an intermediate de-strided buffer.
            let mut rgb = try_alloc_encode_buf(total)?;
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
            // Fuse stride stripping (`try_row_bytes` excludes trailing `step - cols * 4` bytes)
            // with `BGRA → RGBA` swizzling via `as_chunks::<4>()` in a single pass into one
            // pre-sized output allocation.
            let mut rgba = try_alloc_encode_buf(total)?;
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
