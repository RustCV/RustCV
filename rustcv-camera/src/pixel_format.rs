/// Pixel format representation using V4L2 FourCC conventions.
///
/// FourCC is a 4-byte code packed into a `u32`, where each byte is an ASCII character.
/// For example, MJPG = `b'M' | (b'J' << 8) | (b'P' << 16) | (b'G' << 24)`.
///
/// Common pixel formats for camera capture.
///
/// Using an enum (instead of raw `u32`) provides:
/// - Exhaustive match checking at compile time
/// - Type safety (cannot accidentally pass a width as a format)
/// - `Other(u32)` preserves extensibility for unknown formats
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Motion JPEG compressed format.
    /// Most common compressed format for USB cameras.
    /// Low bandwidth, requires CPU decoding.
    Mjpeg,

    /// YUYV 4:2:2 uncompressed format.
    /// Most common uncompressed format for USB cameras.
    /// 2 bytes per pixel, simple CPU conversion to BGR.
    Yuyv,

    /// NV12 (YUV 4:2:0 semi-planar) format.
    /// Common on mobile/embedded devices.
    /// 1.5 bytes per pixel.
    Nv12,

    /// BGR 24-bit format (Blue-Green-Red).
    /// OpenCV's default channel order. Already decoded, no conversion needed.
    Bgr24,

    /// RGB 24-bit format (Red-Green-Blue).
    /// Standard display order. Needs channel swap for OpenCV compatibility.
    Rgb24,

    /// BGRA 32-bit format (Blue-Green-Red-Alpha, 4 bytes per pixel).
    /// Native output from macOS AVFoundation (kCVPixelFormatType_32BGRA).
    /// The Alpha channel is ignored during decode; only BGR is used.
    Bgra32,

    /// Unknown or unsupported format, stored as raw FourCC value.
    Other(u32),
}

/// Helper function to build a FourCC u32 from 4 ASCII bytes.
const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// Well-known FourCC constants matching V4L2 / kernel definitions.
pub mod fcc {
    use super::fourcc;
    pub const MJPEG: u32 = fourcc(b'M', b'J', b'P', b'G');
    pub const YUYV: u32 = fourcc(b'Y', b'U', b'Y', b'V');
    pub const NV12: u32 = fourcc(b'N', b'V', b'1', b'2');
    pub const BGR24: u32 = fourcc(b'B', b'G', b'R', b'3');
    pub const RGB24: u32 = fourcc(b'R', b'G', b'B', b'3');
    /// BGRA32 FourCC — matches V4L2 BGR4 / macOS kCVPixelFormatType_32BGRA.
    pub const BGRA32: u32 = fourcc(b'B', b'G', b'R', b'4');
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
            Self::Other(v) => v,
        }
    }

    /// Returns a human-readable FourCC string (e.g., "MJPG").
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
        // Verify that from_fourcc and to_fourcc are inverse operations.
        let formats = [
            (PixelFormat::Mjpeg, fcc::MJPEG, "MJPG"),
            (PixelFormat::Yuyv, fcc::YUYV, "YUYV"),
            (PixelFormat::Nv12, fcc::NV12, "NV12"),
        ];
        for (fmt, expected_fcc, expected_str) in formats {
            assert_eq!(fmt.to_fourcc(), expected_fcc);
            assert_eq!(PixelFormat::from_fourcc(expected_fcc), fmt);
            assert_eq!(fmt.fourcc_str(), expected_str);
        }
    }

    #[test]
    fn unknown_fourcc_preserved() {
        // Unknown FourCC values should round-trip through Other(u32).
        let unknown = 0xDEADBEEF;
        let fmt = PixelFormat::from_fourcc(unknown);
        assert_eq!(fmt, PixelFormat::Other(unknown));
        assert_eq!(fmt.to_fourcc(), unknown);
    }
}
