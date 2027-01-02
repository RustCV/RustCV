//! Primitive element types, colorimetry metadata, and tensor layout enums for [`super::Mat`].

/// Primitive element type stored inside a [`super::Mat`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElementType {
    /// 8-bit unsigned integer (standard RGB/BGR/Grayscale images).
    #[default]
    U8,
    /// 16-bit unsigned integer (e.g., Z16 depth maps, 16-bit grayscale).
    U16,
    /// 32-bit IEEE 754 floating-point (e.g., normalized AI tensors, depth in meters).
    F32,
    /// 16-bit signed integer (e.g., Sobel/Scharr gradients, disparity maps).
    I16,
    /// 16-bit IEEE-754 binary16 half-precision float (e.g., FP16 AI inference tensors).
    F16,
}

impl ElementType {
    /// Size of a single element in bytes.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Color space metadata carried alongside pixel data.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpace {
    /// Standard sRGB / IEC 61966-2-1 color space (default for decoded BGR/RGB images).
    #[default]
    Srgb,
    /// ITU-R BT.601 color matrix (standard-definition video and most UVC YUYV cameras).
    Bt601,
    /// ITU-R BT.709 color matrix (high-definition video streams, 720p/1080p).
    Bt709,
    /// ITU-R BT.2020 wide-gamut color matrix (UHD / HDR video streams).
    Bt2020,
}

/// Dynamic range metadata for pixel values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorRange {
    /// Full-range quantization (`[0, 255]` for 8-bit channels).
    #[default]
    Full,
    /// Studio / video-range quantization (`Y ∈ [16, 235]`, `Cb/Cr ∈ [16, 240]` for 8-bit).
    Limited,
}

/// Memory layout of channel data inside a [`super::Mat`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TensorLayout {
    /// Row-major, channel-interleaved (`[H, W, C]`), standard OpenCV image layout.
    #[default]
    Hwc,
    /// Planar channel-first (`[C, H, W]`), standard AI/DL inference tensor layout.
    Chw,
}
