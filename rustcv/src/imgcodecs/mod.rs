//! Hardened image file and memory codecs (`imread`, `imwrite`, `imdecode`, `imencode`).
//!
//! Supports PNG, JPEG, and BMP containers via the pure-Rust `image` crate (`0.25`),
//! producing and consuming OpenCV-compatible [`crate::core::mat::Mat`] buffers:
//! - `ElementType::U8` (1-channel grayscale, 3-channel `BGR24`, and 4-channel `BGRA32`) across
//!   PNG, JPEG, and BMP.
//! - `ElementType::U16` (1-channel 16-bit grayscale, 3-channel 16-bit `BGR`, and 4-channel
//!   16-bit `BGRA`, native-endian) for lossless 16-bit PNG read (`ImreadMode::Unchanged`) and
//!   write (`imwrite` / `imencode(ImageFormat::Png, ...)`).
//!
//! ## Decompression-Bomb Defense
//!
//! Untrusted image payloads pass through a four-stage safety pipeline before any output
//! [`crate::core::mat::Mat`] is returned:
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
//! moved directly into [`crate::core::mat::Mat::from_raw_parts`] with zero additional heap allocation.
//!
//! ## Stride-Aware Encoding
//!
//! Both [`imwrite`] and [`imencode`] pack non-continuous [`crate::core::mat::Mat`] buffers
//! (`mat.step > mat.row_byte_width()`) safely through [`crate::core::mat::Mat::try_row_bytes`], skipping
//! trailing alignment bytes on every row. When encoding 4-channel `BGRA32` data to JPEG,
//! the unsupported alpha channel is dropped automatically to match OpenCV semantics.

use crate::error::RustCvError;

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
    /// Maximum permitted decoder and output [`crate::core::mat::Mat`] buffer allocation in bytes.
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
    /// Decode as 3-channel 8-bit BGR (`BGR24`, OpenCV default). 16-bit inputs (such as 16-bit
    /// PNGs) are deterministically downconverted to 8-bit (`v >> 8`) in BGR order.
    #[default]
    Color,
    /// Decode as 1-channel 8-bit grayscale (`U8`) using the `image` crate's
    /// Rec. 709 luma weights (`0.2126 R + 0.7152 G + 0.0722 B`). 16-bit inputs are
    /// deterministically downconverted to 8-bit.
    Grayscale,
    /// Preserve both source channel layout and 8-bit / 16-bit sample depth:
    /// - 8-bit sources yield `ElementType::U8` (1ch grayscale for `L8`, 4ch `BGRA32` for
    ///   `La8`/`Rgba8`, or 3ch `BGR24`).
    /// - 16-bit sources (such as 16-bit PNGs) yield `ElementType::U16` in native endianness
    ///   (1ch for `L16`, 3ch BGR for `Rgb16`, or 4ch BGRA for `La16`/`Rgba16`).
    Unchanged,
}

mod decode;
mod encode;

#[cfg(test)]
mod tests;

pub use decode::{imdecode, imdecode_with_limits, imread, imread_with_limits, imread_with_mode};
pub use encode::{imencode, imwrite};

/// Classify `image` crate errors into structured `RustCvError` variants so callers can
/// distinguish decompression-bomb / policy rejections (`MemoryLimitExceeded`), underlying
/// filesystem or stream I/O failures (`Io`), and corrupt or unsupported payloads (`ImageCodec`).
pub(super) fn map_image_error(err: image::ImageError) -> RustCvError {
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
