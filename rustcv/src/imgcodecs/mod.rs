//! Hardened image file and memory codecs (`imread`, `imwrite`, `imdecode`, `imencode`).
//!
//! Supports PNG, JPEG, and BMP containers via the pure-Rust `image` crate (`0.25`),
//! producing and consuming OpenCV-compatible `U8` [`Mat`] buffers (1-channel grayscale,
//! 3-channel `BGR24`, and 4-channel `BGRA32`).
//!
//! ## Decompression-Bomb Defense
//!
//! Untrusted image payloads pass through a four-stage safety pipeline before any output
//! [`Mat`] is returned:
//! 1. **Decoder-level limits**: [`ImageDecodeLimits`] are installed as `image::Limits` on
//!    `image::ImageReader` before container header parsing begins.
//! 2. **Pre-decode header & EXIF dimension verification**: `decoder.dimensions()`,
//!    `decoder.total_bytes()`, and the post-EXIF oriented dimensions (for transposing
//!    orientations `5`–`8`) are checked explicitly *before* pixel decoding or allocation,
//!    preventing rejected decompression bombs from allocating full framebuffers.
//! 3. **Post-EXIF defense-in-depth verification**: Final oriented dimensions are re-checked
//!    after applying EXIF orientation transforms.
//! 4. **Post-conversion layout verification**: Overflow-checked output byte size
//!    (`width * height * target_channels`) is validated against `max_alloc_bytes` to guard
//!    against channel expansion (e.g., 1-channel grayscale expanded to 3-channel `BGR24`).
//!
//! ## EXIF Orientation & Zero-Copy Channel Swizzling
//!
//! EXIF orientation metadata (`1`–`8`) is queried from `ImageDecoder::orientation()`
//! *before* `DynamicImage::from_decoder` consumes the decoder, then applied to normalize
//! the decoded raster to upright display orientation. RGB/RGBA buffers produced by `image`
//! are converted to OpenCV BGR/BGRA order **in-place** via `slice::as_chunks_mut` and
//! moved directly into [`Mat::from_raw_parts`] with zero additional heap allocation.
//!
//! ## Stride-Aware Encoding
//!
//! Both [`imwrite`] and [`imencode`] pack non-continuous [`Mat`] buffers
//! (`mat.step > mat.row_byte_width()`) safely through [`Mat::try_row_bytes`], skipping
//! trailing alignment bytes on every row. When encoding 4-channel `BGRA32` data to JPEG,
//! the unsupported alpha channel is dropped automatically to match OpenCV semantics.

use std::io::{BufRead, Cursor, Seek};
use std::path::Path;

use image::ImageDecoder;

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

/// Supported image container formats for in-memory encoding via [`imencode`].
#[non_exhaustive]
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
///
/// Defaults to `16_384 × 16_384` pixels and a `512 MiB` buffer ceiling. Limits are applied
/// both inside the underlying `image` decoder and via explicit pre-decode, post-EXIF, and
/// output-`Mat` safety checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDecodeLimits {
    /// Maximum permitted image width in pixels (checked both before and after EXIF orientation).
    pub max_width: u32,
    /// Maximum permitted image height in pixels (checked both before and after EXIF orientation).
    pub max_height: u32,
    /// Maximum permitted decoder and output [`Mat`] buffer allocation in bytes.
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

/// Channel layout mode used when decoding images via [`imread_with_mode`],
/// [`imread_with_limits`], [`imdecode`], or [`imdecode_with_limits`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImreadMode {
    /// Decode as 3-channel 8-bit BGR (`BGR24`, OpenCV default).
    #[default]
    Color,
    /// Decode as 1-channel 8-bit grayscale (`U8`) using the `image` crate's
    /// Rec. 709 luma weights (`0.2126 R + 0.7152 G + 0.0722 B`).
    Grayscale,
    /// Preserve source channel layout as 8-bit (`U8`) pixels: 1-channel grayscale
    /// (`L8`/`L16`), 4-channel `BGRA32` (for any alpha-bearing `La*`/`Rgba*` source), or
    /// 3-channel `BGR24`. Higher bit-depth sources (e.g. 16-bit images) are converted to
    /// 8-bit in `v0.3.0`.
    Unchanged,
}

/// Read an image file as a 3-channel `BGR24` [`Mat`] using [`ImageDecodeLimits::default()`].
///
/// Supports PNG, JPEG, and BMP containers and automatically applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::Io`] if opening or reading the file fails,
/// [`RustCvError::MemoryLimitExceeded`] if the image exceeds [`ImageDecodeLimits::default()`],
/// or [`RustCvError::ImageCodec`] if the payload is unsupported or corrupt.
pub fn imread<P: AsRef<Path>>(path: P) -> Result<Mat> {
    imread_with_limits(path, ImreadMode::Color, &ImageDecodeLimits::default())
}

/// Read an image file with a specific [`ImreadMode`] using [`ImageDecodeLimits::default()`].
///
/// Automatically applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::Io`] if opening or reading the file fails,
/// [`RustCvError::MemoryLimitExceeded`] if the image exceeds [`ImageDecodeLimits::default()`],
/// or [`RustCvError::ImageCodec`] if the payload is unsupported or corrupt.
pub fn imread_with_mode<P: AsRef<Path>>(path: P, mode: ImreadMode) -> Result<Mat> {
    imread_with_limits(path, mode, &ImageDecodeLimits::default())
}

/// Read an image file with explicit [`ImreadMode`] and [`ImageDecodeLimits`].
///
/// Container format is sniffed from magic bytes via `with_guessed_format()`. Automatically
/// applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::Io`] if opening or reading the file fails,
/// [`RustCvError::MemoryLimitExceeded`] if the image violates `limits` (before or after EXIF
/// orientation, or after channel conversion), [`RustCvError::InvalidDimensions`] if output
/// dimensions overflow `i32`, or [`RustCvError::ImageCodec`] on decode failure.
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
///
/// # Errors
/// Returns [`RustCvError::MemoryLimitExceeded`] if the image exceeds
/// [`ImageDecodeLimits::default()`], or [`RustCvError::ImageCodec`] if the buffer is empty,
/// truncated, or not a recognized format.
pub fn imdecode(buf: &[u8], mode: ImreadMode) -> Result<Mat> {
    imdecode_with_limits(buf, mode, &ImageDecodeLimits::default())
}

/// Decode an image from an in-memory byte slice with explicit [`ImageDecodeLimits`].
///
/// Automatically detects the container format (PNG, JPEG, BMP) and applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::MemoryLimitExceeded`] if the image violates `limits` (before or after
/// EXIF orientation, or after channel conversion), [`RustCvError::InvalidDimensions`] if output
/// dimensions overflow `i32`, or [`RustCvError::ImageCodec`] if the buffer cannot be decoded.
pub fn imdecode_with_limits(
    buf: &[u8],
    mode: ImreadMode,
    limits: &ImageDecodeLimits,
) -> Result<Mat> {
    let reader = image::ImageReader::new(Cursor::new(buf))
        .with_guessed_format()
        .map_err(|e| RustCvError::ImageCodec(e.to_string()))?;
    decode_reader(reader, mode, limits).map_err(|err| match err {
        // In-memory `Cursor<&[u8]>` never performs OS/disk I/O; any I/O error raised
        // during in-memory decoding (e.g., `UnexpectedEof` or invalid negative seek)
        // indicates a truncated or malformed image payload.
        RustCvError::Io(io_err) => RustCvError::ImageCodec(io_err.to_string()),
        other => other,
    })
}

/// Save a `U8` [`Mat`] (1-channel grayscale, 3-channel `BGR24`, or 4-channel `BGRA32`) to a file.
///
/// The container format is inferred from the file extension (`.png`, `.jpg`/`.jpeg`, `.bmp`).
/// Row stride padding (`mat.step > mat.row_byte_width()`) is packed transparently via
/// [`Mat::try_row_bytes`]. When writing a 4-channel `BGRA32` matrix to JPEG, the alpha channel
/// is dropped automatically because baseline JPEG has no alpha plane.
///
/// # Errors
/// Returns [`RustCvError::InvalidDimensions`] if `mat` is empty or has invalid/truncated row
/// storage, [`RustCvError::UnsupportedFormat`] if `mat.elem_type != ElementType::U8`,
/// [`RustCvError::UnsupportedChannels`] if `mat.channels` is not `1`, `3`, or `4`,
/// [`RustCvError::MemoryLimitExceeded`] if allocating the packed staging buffer fails,
/// [`RustCvError::Io`] if writing the file fails, or [`RustCvError::ImageCodec`] if encoding fails.
pub fn imwrite<P: AsRef<Path>>(path: P, mat: &Mat) -> Result<()> {
    let path_ref = path.as_ref();
    let img = mat_to_dynamic_image(mat)?;
    // Baseline JFIF/JPEG supports only 1-channel grayscale and 3-channel RGB/YCbCr; `image` 0.25
    // rejects `DynamicImage::ImageRgba8` when saving to JPEG rather than silently ignoring alpha.
    // Drop the alpha plane via `into_rgb8()` (non-premultiplied) for OpenCV `cv::imwrite` parity,
    // while PNG and BMP preserve all 4 channels untouched.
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

/// Classify `image` crate errors into structured `RustCvError` variants so callers can
/// distinguish decompression-bomb / policy rejections (`MemoryLimitExceeded`), underlying
/// filesystem or stream I/O failures (`Io`), and corrupt or unsupported payloads (`ImageCodec`).
fn map_image_error(err: image::ImageError) -> RustCvError {
    match err {
        image::ImageError::Limits(limit_err) => {
            RustCvError::MemoryLimitExceeded(limit_err.to_string())
        }
        // Truncated container streams surface as `UnexpectedEof` from the reader; classify
        // them as codec errors while preserving all real disk/permission failures as `Io`.
        image::ImageError::IoError(io_err)
            if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
        {
            RustCvError::ImageCodec(io_err.to_string())
        }
        image::ImageError::IoError(io_err) => RustCvError::Io(io_err),
        other => RustCvError::ImageCodec(other.to_string()),
    }
}

/// Validate `(width, height)` against configured [`ImageDecodeLimits`].
fn validate_decoded_dimensions(
    width: u32,
    height: u32,
    limits: &ImageDecodeLimits,
    label: &str,
) -> Result<()> {
    if width > limits.max_width || height > limits.max_height {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "{label} {width}x{height} exceed configured limit {}x{}",
            limits.max_width, limits.max_height
        )));
    }
    Ok(())
}

/// Core hardened decoding pipeline shared by [`imread_with_limits`] and [`imdecode_with_limits`].
///
/// Enforces decompression-bomb defenses before and after pixel decoding, extracts and applies
/// EXIF orientation (`1`–`8`), and converts the resulting raster into an OpenCV-layout [`Mat`].
fn decode_reader<R: BufRead + Seek>(
    mut reader: image::ImageReader<R>,
    mode: ImreadMode,
    decode_limits: &ImageDecodeLimits,
) -> Result<Mat> {
    // Stage 1 (decompression-bomb defense): Install `image::Limits` on the reader *before*
    // constructing the format decoder so container header parsers and internal decoder
    // allocations abort early when encountering hostile dimensions or compressed bombs.
    let mut img_limits = image::Limits::default();
    img_limits.max_image_width = Some(decode_limits.max_width);
    img_limits.max_image_height = Some(decode_limits.max_height);
    img_limits.max_alloc = Some(decode_limits.max_alloc_bytes);
    reader.limits(img_limits);

    let mut decoder = reader.into_decoder().map_err(map_image_error)?;

    // Stage 2 (pre-decode explicit header check): Verify header dimensions and raw decoded
    // byte count *before* allocating or decompressing the pixel raster. Individual container
    // decoders inside `image` may treat `Limits::max_alloc` as non-strict or defer checks
    // until mid-decode; checking here guarantees a fail-fast `MemoryLimitExceeded`.
    let (raw_w, raw_h) = decoder.dimensions();
    validate_decoded_dimensions(raw_w, raw_h, decode_limits, "image dimensions")?;
    let decoded_bytes = decoder.total_bytes();
    if decoded_bytes > decode_limits.max_alloc_bytes {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "decoded buffer size {decoded_bytes} bytes exceeds configured limit {} bytes",
            decode_limits.max_alloc_bytes
        )));
    }

    // Query EXIF orientation metadata *before* calling `DynamicImage::from_decoder(decoder)`:
    // `from_decoder` consumes `decoder` by value (dropping its parsed container/EXIF metadata)
    // and returns a pixel-only `DynamicImage` that does not retain EXIF tags. Containers
    // without EXIF (e.g., BMP or stripped PNG/JPEG) fall back cleanly to `NoTransforms` (1).
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);

    // Pre-decode oriented dimension check: EXIF orientations 5–8 transpose width and height
    // (90°/270° rotation with or without flip). Checking the post-rotation dimensions *before*
    // decoding prevents rejected asymmetric inputs from allocating decoded + rotated buffers.
    let (oriented_w, oriented_h) = match orientation {
        image::metadata::Orientation::Rotate90
        | image::metadata::Orientation::Rotate270
        | image::metadata::Orientation::Rotate90FlipH
        | image::metadata::Orientation::Rotate270FlipH => (raw_h, raw_w),
        _ => (raw_w, raw_h),
    };
    validate_decoded_dimensions(
        oriented_w,
        oriented_h,
        decode_limits,
        "oriented image dimensions",
    )?;

    let mut img = image::DynamicImage::from_decoder(decoder).map_err(map_image_error)?;
    img.apply_orientation(orientation);

    // Stage 3 (post-EXIF defense-in-depth dimension check): Re-validate the actual oriented
    // `DynamicImage` dimensions in case a decoder reports adjusted dimensions post-decode.
    validate_decoded_dimensions(
        img.width(),
        img.height(),
        decode_limits,
        "oriented image dimensions",
    )?;

    dynamic_image_to_mat(img, mode, decode_limits.max_alloc_bytes)
}

/// Stage 4 (post-conversion output layout check): Validate `i32` OpenCV dimensions, stride,
/// and final `Mat` byte footprint against `max_alloc_bytes`.
///
/// Channel expansion during conversion (e.g., decoding 1-channel grayscale as 3-channel
/// `ImreadMode::Color`, or promoting 2-channel `La8` to 4-channel `BGRA32` under
/// `ImreadMode::Unchanged`) can multiply memory usage by 2×–3× beyond `decoder.total_bytes()`,
/// so this final check prevents expanded buffers from breaching `max_alloc_bytes`.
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

/// Dispatch a decoded `DynamicImage` to the target `U8` [`Mat`] layout according to [`ImreadMode`].
///
/// Under [`ImreadMode::Unchanged`], grayscale sources (`L8`/`L16`) remain 1-channel, any
/// alpha-bearing source (`La*`/`Rgba*`) is preserved as 4-channel `BGRA32`, and all other
/// color types default to 3-channel `BGR24`.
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

/// Convert a `DynamicImage` into a tightly packed 1-channel `U8` grayscale [`Mat`],
/// transferring ownership of the underlying `Vec<u8>` directly without an extra copy.
fn dynamic_image_to_gray(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(img.width(), img.height(), 1, max_alloc_bytes)?;
    let data = img.into_luma8().into_raw();
    Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8)
}

/// Convert a `DynamicImage` into a tightly packed 3-channel `BGR24` [`Mat`] with zero extra
/// allocation by swapping `R ↔ B` in-place on the owned RGB buffer.
fn dynamic_image_to_bgr(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(img.width(), img.height(), 3, max_alloc_bytes)?;
    // Take ownership of the tightly packed RGB `Vec<u8>` (zero-copy when already `ImageRgb8`),
    // then reinterpret it as fixed-width `[u8; 3]` pixel chunks via `as_chunks_mut::<3>()`.
    // Swapping indices 0 and 2 (`R ↔ B`, leaving `G` untouched) converts RGB → BGR directly
    // in place with zero extra heap allocation, and the statically known 3-byte chunk width
    // eliminates per-pixel bounds checks so LLVM can auto-vectorize the loop.
    let mut data = img.into_rgb8().into_raw();
    let (pixels, _) = data.as_chunks_mut::<3>();
    for px in pixels {
        px.swap(0, 2);
    }
    Mat::from_raw_parts(data, rows, cols, step, 3, ElementType::U8)
}

/// Convert a `DynamicImage` into a tightly packed 4-channel `BGRA32` [`Mat`] with zero extra
/// allocation by swapping `R ↔ B` in-place on the owned RGBA buffer.
fn dynamic_image_to_bgra(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(img.width(), img.height(), 4, max_alloc_bytes)?;
    // Take ownership of the tightly packed RGBA `Vec<u8>` (zero-copy when already `ImageRgba8`),
    // chunk it into `&mut [[u8; 4]]` via `as_chunks_mut::<4>()`, and swap indices 0 and 2
    // (`R ↔ B`) in place while preserving `G` (index 1) and `A` (index 3). This avoids
    // allocating a second full-frame buffer and eliminates bounds checks in the inner loop.
    let mut data = img.into_rgba8().into_raw();
    let (pixels, _) = data.as_chunks_mut::<4>();
    for px in pixels {
        px.swap(0, 2);
    }
    Mat::from_raw_parts(data, rows, cols, step, 4, ElementType::U8)
}

/// Fallibly pre-allocate a staging byte buffer for image encoding without aborting on OOM.
fn try_alloc_encode_buf(total: usize) -> Result<Vec<u8>> {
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
                    Mat::from_raw_parts(gray_data, rows, cols, gray_step, 1, ElementType::U8)
                        .unwrap();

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
                let bgr = Mat::from_raw_parts(bgr_data, rows, cols, bgr_step, 3, ElementType::U8)
                    .unwrap();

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
                    Mat::from_raw_parts(bgra_data, rows, cols, bgra_step, 4, ElementType::U8)
                        .unwrap();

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
                    let decoded_bgr_unchanged =
                        imdecode(&encoded_bgr, ImreadMode::Unchanged).unwrap();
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
            let chw = Mat::try_new_with_layout(4, 4, channels, ElementType::U8, TensorLayout::Chw)
                .unwrap();
            assert!(
                matches!(
                    imencode(ImageFormat::Png, &chw),
                    Err(RustCvError::UnsupportedFormat(_))
                ),
                "expected UnsupportedFormat when encoding {channels}ch CHW Mat"
            );
        }
    }
}
