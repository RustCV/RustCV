//! Pixel format representation using V4L2 FourCC conventions.

/// Common pixel formats for camera capture.
///
/// Using an enum (instead of raw `u32`) provides compile-time exhaustiveness and type safety
/// while `Other(u32)` preserves extensibility for vendor-specific FourCCs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Motion JPEG compressed format (low USB bandwidth, requires CPU/hardware decoding).
    Mjpeg,

    /// YUYV 4:2:2 packed uncompressed format (2 bytes per pixel).
    Yuyv,

    /// NV12 (YUV 4:2:0 semi-planar) uncompressed format (1.5 bytes per pixel).
    Nv12,

    /// BGR 24-bit interleaved format (Blue-Green-Red, OpenCV default).
    Bgr24,

    /// RGB 24-bit interleaved format (Red-Green-Blue).
    Rgb24,

    /// BGRA 32-bit interleaved format (native output of macOS AVFoundation `kCVPixelFormatType_32BGRA`).
    Bgra32,

    /// 16-bit single-channel monochrome / depth / thermal luminance (`Y16 `).
    /// Reserved for high-bit-depth thermal, infrared, and depth pipelines.
    Y16,

    /// 10-bit 4:2:0 semi-planar YUV stored in 16-bit words (`P010`).
    /// Reserved for 10-bit HDR capture pipelines.
    P010,

    /// Unknown or vendor-specific format stored as raw FourCC value.
    Other(u32),
}

/// Helper function to build a little-endian FourCC `u32` from 4 ASCII bytes.
const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// Well-known FourCC constants matching V4L2 / kernel definitions.
pub mod fcc {
    use super::fourcc;
    /// Motion JPEG (`MJPG`).
    pub const MJPEG: u32 = fourcc(b'M', b'J', b'P', b'G');
    /// Packed YUV 4:2:2 (`YUYV`).
    pub const YUYV: u32 = fourcc(b'Y', b'U', b'Y', b'V');
    /// Semi-planar YUV 4:2:0 (`NV12`).
    pub const NV12: u32 = fourcc(b'N', b'V', b'1', b'2');
    /// 24-bit BGR (`BGR3`).
    pub const BGR24: u32 = fourcc(b'B', b'G', b'R', b'3');
    /// 24-bit RGB (`RGB3`).
    pub const RGB24: u32 = fourcc(b'R', b'G', b'B', b'3');
    /// 32-bit BGRA (`BGR4`, matches macOS `kCVPixelFormatType_32BGRA`).
    pub const BGRA32: u32 = fourcc(b'B', b'G', b'R', b'4');
    /// 16-bit grayscale / depth (`Y16 `).
    pub const Y16: u32 = fourcc(b'Y', b'1', b'6', b' ');
    /// 10-bit semi-planar YUV 4:2:0 (`P010`).
    pub const P010: u32 = fourcc(b'P', b'0', b'1', b'0');
}

impl PixelFormat {
    /// Convert a V4L2 FourCC `u32` to a [`PixelFormat`].
    pub fn from_fourcc(fourcc: u32) -> Self {
        match fourcc {
            fcc::MJPEG => Self::Mjpeg,
            fcc::YUYV => Self::Yuyv,
            fcc::NV12 => Self::Nv12,
            fcc::BGR24 => Self::Bgr24,
            fcc::RGB24 => Self::Rgb24,
            fcc::BGRA32 => Self::Bgra32,
            fcc::Y16 => Self::Y16,
            fcc::P010 => Self::P010,
            other => Self::Other(other),
        }
    }

    /// Convert back to a V4L2 FourCC `u32`.
    pub fn to_fourcc(self) -> u32 {
        match self {
            Self::Mjpeg => fcc::MJPEG,
            Self::Yuyv => fcc::YUYV,
            Self::Nv12 => fcc::NV12,
            Self::Bgr24 => fcc::BGR24,
            Self::Rgb24 => fcc::RGB24,
            Self::Bgra32 => fcc::BGRA32,
            Self::Y16 => fcc::Y16,
            Self::P010 => fcc::P010,
            Self::Other(v) => v,
        }
    }

    /// Return a human-readable FourCC string (e.g., `"MJPG"`).
    pub fn fourcc_str(self) -> String {
        let v = self.to_fourcc();
        let bytes = [
            (v & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            ((v >> 16) & 0xFF) as u8,
            ((v >> 24) & 0xFF) as u8,
        ];
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.fourcc_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_roundtrip() {
        let formats = [
            (PixelFormat::Mjpeg, fcc::MJPEG, "MJPG"),
            (PixelFormat::Yuyv, fcc::YUYV, "YUYV"),
            (PixelFormat::Nv12, fcc::NV12, "NV12"),
            (PixelFormat::Y16, fcc::Y16, "Y16 "),
            (PixelFormat::P010, fcc::P010, "P010"),
        ];
        for (fmt, expected_fcc, expected_str) in formats {
            assert_eq!(fmt.to_fourcc(), expected_fcc);
            assert_eq!(PixelFormat::from_fourcc(expected_fcc), fmt);
            assert_eq!(fmt.fourcc_str(), expected_str);
        }
    }

    #[test]
    fn unknown_fourcc_preserved() {
        let unknown = 0xDEADBEEF;
        let fmt = PixelFormat::from_fourcc(unknown);
        assert_eq!(fmt, PixelFormat::Other(unknown));
        assert_eq!(fmt.to_fourcc(), unknown);
    }
}
