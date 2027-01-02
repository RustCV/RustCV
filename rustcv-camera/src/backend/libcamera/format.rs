//! Pure-Rust Linux `libcamera` DRM FourCC, colorimetry, metadata, and buffer span helpers.
//!
//! Compiled under `#[cfg(any(all(target_os = "linux", feature = "libcamera"), test))]`
//! with zero OS/C++ dependencies so unit tests and Miri strict-provenance verification
//! cover every format, colorimetry, metadata, and bounds check on all hosts.

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};
use crate::hal::{ColorRange, ColorSpace, FrameMetadata};
use crate::pixel_format::PixelFormat;

const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// Linux DRM FourCC for semi-planar YUV 4:2:0 (`NV12`).
pub const DRM_FORMAT_NV12: u32 = fourcc(b'N', b'V', b'1', b'2');
/// Linux DRM FourCC for packed YUV 4:2:2 (`YUYV`).
pub const DRM_FORMAT_YUYV: u32 = fourcc(b'Y', b'U', b'Y', b'V');
/// Linux DRM FourCC `DRM_FORMAT_RGB888` (`RG24`): `[B, G, R]` in little-endian memory -> [`PixelFormat::Bgr24`].
pub const DRM_FORMAT_RGB888: u32 = fourcc(b'R', b'G', b'2', b'4');
/// Linux DRM FourCC `DRM_FORMAT_BGR888` (`BG24`): `[R, G, B]` in little-endian memory -> [`PixelFormat::Rgb24`].
pub const DRM_FORMAT_BGR888: u32 = fourcc(b'B', b'G', b'2', b'4');
/// Linux DRM FourCC for Motion JPEG (`MJPG`).
pub const DRM_FORMAT_MJPEG: u32 = fourcc(b'M', b'J', b'P', b'G');
/// Linux DRM FourCC for 16-bit single-channel luminance (`R16 `, libcamera `formats::R16`).
pub const DRM_FORMAT_R16: u32 = fourcc(b'R', b'1', b'6', b' ');
/// V4L2/DRM alias for 16-bit single-channel luminance (`Y16 `).
pub const DRM_FORMAT_Y16: u32 = fourcc(b'Y', b'1', b'6', b' ');

/// Bridge ABI color space ID: unknown / unspecified.
pub const LC_COLORSPACE_UNKNOWN: i32 = 0;
/// Bridge ABI color space ID: sRGB / Rec. 709 primaries.
pub const LC_COLORSPACE_SRGB: i32 = 1;
/// Bridge ABI color space ID: ITU-R BT.601 / SMPTE 170M.
pub const LC_COLORSPACE_BT601: i32 = 2;
/// Bridge ABI color space ID: ITU-R BT.709 / Rec. 709.
pub const LC_COLORSPACE_BT709: i32 = 3;
/// Bridge ABI color space ID: ITU-R BT.2020 / Rec. 2020.
pub const LC_COLORSPACE_BT2020: i32 = 4;

/// Bridge ABI color range ID: unknown / unspecified.
pub const LC_COLORRANGE_UNKNOWN: i32 = 0;
/// Bridge ABI color range ID: full range (`[0, 255]`).
pub const LC_COLORRANGE_FULL: i32 = 1;
/// Bridge ABI color range ID: limited / studio range (`Y ∈ [16, 235]`).
pub const LC_COLORRANGE_LIMITED: i32 = 2;

/// Convert a Linux DRM / `libcamera::PixelFormat` FourCC into [`PixelFormat`].
///
/// Note the Linux DRM little-endian byte order convention:
/// - `DRM_FORMAT_RGB888` (`RG24`) stores bytes `[B, G, R]` in memory -> [`PixelFormat::Bgr24`].
/// - `DRM_FORMAT_BGR888` (`BG24`) stores bytes `[R, G, B]` in memory -> [`PixelFormat::Rgb24`].
pub fn pixel_format_from_drm_fourcc(drm_fourcc: u32) -> PixelFormat {
    match drm_fourcc {
        DRM_FORMAT_NV12 => PixelFormat::Nv12,
        DRM_FORMAT_YUYV => PixelFormat::Yuyv,
        DRM_FORMAT_RGB888 => PixelFormat::Bgr24,
        DRM_FORMAT_BGR888 => PixelFormat::Rgb24,
        DRM_FORMAT_MJPEG => PixelFormat::Mjpeg,
        DRM_FORMAT_R16 | DRM_FORMAT_Y16 => PixelFormat::Y16,
        other => PixelFormat::Other(other),
    }
}

/// Convert a [`PixelFormat`] into its corresponding Linux DRM / `libcamera` FourCC, if supported.
pub fn drm_fourcc_from_pixel_format(pf: PixelFormat) -> Option<u32> {
    match pf {
        PixelFormat::Nv12 => Some(DRM_FORMAT_NV12),
        PixelFormat::Yuyv => Some(DRM_FORMAT_YUYV),
        PixelFormat::Bgr24 => Some(DRM_FORMAT_RGB888),
        PixelFormat::Rgb24 => Some(DRM_FORMAT_BGR888),
        PixelFormat::Mjpeg => Some(DRM_FORMAT_MJPEG),
        PixelFormat::Y16 => Some(DRM_FORMAT_R16),
        PixelFormat::Other(fcc) => Some(fcc),
        PixelFormat::Bgra32 | PixelFormat::P010 => None,
    }
}

/// Map a bridge color space identifier (`LC_COLORSPACE_*`) into HAL [`ColorSpace`].
pub const fn color_space_from_libcamera(id: i32) -> ColorSpace {
    match id {
        LC_COLORSPACE_SRGB => ColorSpace::Srgb,
        LC_COLORSPACE_BT601 => ColorSpace::Bt601,
        LC_COLORSPACE_BT709 => ColorSpace::Bt709,
        LC_COLORSPACE_BT2020 => ColorSpace::Bt2020,
        _ => ColorSpace::Unknown,
    }
}

/// Map a bridge color range identifier (`LC_COLORRANGE_*`) into HAL [`ColorRange`].
pub const fn color_range_from_libcamera(id: i32) -> ColorRange {
    match id {
        LC_COLORRANGE_FULL => ColorRange::Full,
        LC_COLORRANGE_LIMITED => ColorRange::Limited,
        _ => ColorRange::Unknown,
    }
}

/// Convert `libcamera` per-frame `ExposureTime` (µs) and `AnalogueGain` metadata into [`FrameMetadata`].
///
/// Non-positive exposure times and non-finite or negative gains are omitted. Returns `None`
/// if neither field is valid.
pub fn frame_metadata_from_libcamera(
    exposure_time_us: i64,
    analogue_gain: f32,
) -> Option<FrameMetadata> {
    let exposure_time_us = if exposure_time_us > 0 {
        Some(exposure_time_us as u64)
    } else {
        None
    };
    let gain = if analogue_gain.is_finite() && analogue_gain >= 0.0 {
        Some(analogue_gain)
    } else {
        None
    };
    if exposure_time_us.is_none() && gain.is_none() {
        None
    } else {
        Some(FrameMetadata {
            exposure_time_us,
            gain,
            rolling_shutter_readout_us: None,
        })
    }
}

/// Validate a `libcamera` mapped frame buffer length, dimensions, stride, and [`FrameDecodeLimits`].
///
/// Returns the validated effective row stride in bytes (`0` for compressed formats such as MJPEG).
pub fn validate_libcamera_buffer(
    data_len: usize,
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: PixelFormat,
    limits: FrameDecodeLimits,
) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(CameraError::DecodeError(format!(
            "libcamera frame has zero dimension ({width}x{height})"
        )));
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(CameraError::DecodeError(format!(
            "libcamera frame {width}x{height} exceeds FrameDecodeLimits ({}x{})",
            limits.max_width, limits.max_height
        )));
    }
    if data_len == 0 || data_len > limits.max_output_bytes {
        return Err(CameraError::DecodeError(format!(
            "libcamera frame size {data_len} outside (0, {}]",
            limits.max_output_bytes
        )));
    }

    let w = usize::try_from(width)
        .map_err(|_| CameraError::DecodeError("libcamera width overflow".to_string()))?;
    let h = usize::try_from(height)
        .map_err(|_| CameraError::DecodeError("libcamera height overflow".to_string()))?;

    match pixel_format {
        PixelFormat::Mjpeg => {
            if data_len < 2 {
                return Err(CameraError::DecodeError(
                    "libcamera MJPEG frame too short (< 2 bytes)".to_string(),
                ));
            }
            Ok(0)
        }
        PixelFormat::Nv12 => {
            let min_row = w.div_ceil(2).checked_mul(2).ok_or_else(|| {
                CameraError::DecodeError("libcamera NV12 stride overflow".to_string())
            })?;
            let eff_stride = if stride == 0 { min_row } else { stride };
            if eff_stride < min_row {
                return Err(CameraError::DecodeError(format!(
                    "libcamera NV12 stride {eff_stride} < required {min_row}"
                )));
            }
            let uv_h = h.div_ceil(2);
            let min_bytes = h
                .checked_add(uv_h)
                .and_then(|rows| rows.checked_mul(eff_stride))
                .ok_or_else(|| {
                    CameraError::DecodeError("libcamera NV12 size overflow".to_string())
                })?;
            if data_len < min_bytes {
                return Err(CameraError::DecodeError(format!(
                    "libcamera NV12 buffer too short ({data_len} < {min_bytes} bytes)"
                )));
            }
            Ok(eff_stride)
        }
        PixelFormat::Yuyv | PixelFormat::Y16 => validate_packed_rows(data_len, w, h, 2, stride),
        PixelFormat::Bgr24 | PixelFormat::Rgb24 => validate_packed_rows(data_len, w, h, 3, stride),
        PixelFormat::Bgra32 => validate_packed_rows(data_len, w, h, 4, stride),
        PixelFormat::P010 | PixelFormat::Other(_) => Ok(stride),
    }
}

fn validate_packed_rows(
    data_len: usize,
    width: usize,
    height: usize,
    bpp: usize,
    stride: usize,
) -> Result<usize> {
    let min_row = width
        .checked_mul(bpp)
        .ok_or_else(|| CameraError::DecodeError("libcamera row byte width overflow".to_string()))?;
    let eff_stride = if stride == 0 { min_row } else { stride };
    if eff_stride < min_row {
        return Err(CameraError::DecodeError(format!(
            "libcamera row stride {eff_stride} < required {min_row}"
        )));
    }
    let min_bytes = (height - 1)
        .checked_mul(eff_stride)
        .and_then(|v| v.checked_add(min_row))
        .ok_or_else(|| CameraError::DecodeError("libcamera buffer size overflow".to_string()))?;
    if data_len < min_bytes {
        return Err(CameraError::DecodeError(format!(
            "libcamera buffer too short ({data_len} < {min_bytes} bytes)"
        )));
    }
    Ok(eff_stride)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drm_fourcc_roundtrips_and_handles_rgb_bgr_endian_convention() {
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_NV12),
            PixelFormat::Nv12
        );
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_YUYV),
            PixelFormat::Yuyv
        );
        // DRM RGB888 (RG24) is [B, G, R] in memory -> PixelFormat::Bgr24.
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_RGB888),
            PixelFormat::Bgr24
        );
        // DRM BGR888 (BG24) is [R, G, B] in memory -> PixelFormat::Rgb24.
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_BGR888),
            PixelFormat::Rgb24
        );
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_MJPEG),
            PixelFormat::Mjpeg
        );
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_R16),
            PixelFormat::Y16
        );
        assert_eq!(
            pixel_format_from_drm_fourcc(DRM_FORMAT_Y16),
            PixelFormat::Y16
        );

        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Nv12),
            Some(DRM_FORMAT_NV12)
        );
        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Yuyv),
            Some(DRM_FORMAT_YUYV)
        );
        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Bgr24),
            Some(DRM_FORMAT_RGB888)
        );
        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Rgb24),
            Some(DRM_FORMAT_BGR888)
        );
        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Mjpeg),
            Some(DRM_FORMAT_MJPEG)
        );
        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Y16),
            Some(DRM_FORMAT_R16)
        );

        let vendor = fourcc(b'X', b'Y', b'Z', b'1');
        assert_eq!(
            pixel_format_from_drm_fourcc(vendor),
            PixelFormat::Other(vendor)
        );
        assert_eq!(
            drm_fourcc_from_pixel_format(PixelFormat::Other(vendor)),
            Some(vendor)
        );
    }

    #[test]
    fn colorimetry_and_frame_metadata_mapping_handle_valid_and_invalid_values() {
        assert_eq!(
            color_space_from_libcamera(LC_COLORSPACE_SRGB),
            ColorSpace::Srgb
        );
        assert_eq!(
            color_space_from_libcamera(LC_COLORSPACE_BT601),
            ColorSpace::Bt601
        );
        assert_eq!(
            color_space_from_libcamera(LC_COLORSPACE_BT709),
            ColorSpace::Bt709
        );
        assert_eq!(
            color_space_from_libcamera(LC_COLORSPACE_BT2020),
            ColorSpace::Bt2020
        );
        assert_eq!(color_space_from_libcamera(99), ColorSpace::Unknown);

        assert_eq!(
            color_range_from_libcamera(LC_COLORRANGE_FULL),
            ColorRange::Full
        );
        assert_eq!(
            color_range_from_libcamera(LC_COLORRANGE_LIMITED),
            ColorRange::Limited
        );
        assert_eq!(color_range_from_libcamera(-1), ColorRange::Unknown);

        let meta = frame_metadata_from_libcamera(16_667, 2.5).expect("valid metadata");
        assert_eq!(meta.exposure_time_us, Some(16_667));
        assert_eq!(meta.gain, Some(2.5));
        assert_eq!(meta.rolling_shutter_readout_us, None);

        let only_exp = frame_metadata_from_libcamera(8_000, f32::NAN).expect("only exposure");
        assert_eq!(only_exp.exposure_time_us, Some(8_000));
        assert_eq!(only_exp.gain, None);

        assert!(frame_metadata_from_libcamera(0, -1.0).is_none());
        assert!(frame_metadata_from_libcamera(-5, f32::INFINITY).is_none());
    }

    #[test]
    fn validate_libcamera_buffer_enforces_strides_sizes_and_limits() {
        let limits = FrameDecodeLimits::default()
            .with_max_dimensions(1920, 1080)
            .with_max_output_bytes(8 * 1024 * 1024);

        // Tight NV12 640x480
        let nv12_len = 640 * 480 * 3 / 2;
        assert_eq!(
            validate_libcamera_buffer(nv12_len, 640, 480, 640, PixelFormat::Nv12, limits).unwrap(),
            640
        );
        // Padded YUYV 640x480 (stride = 1344)
        assert_eq!(
            validate_libcamera_buffer(1344 * 480, 640, 480, 1344, PixelFormat::Yuyv, limits)
                .unwrap(),
            1344
        );
        // Y16 640x512
        assert_eq!(
            validate_libcamera_buffer(640 * 512 * 2, 640, 512, 0, PixelFormat::Y16, limits)
                .unwrap(),
            1280
        );
        // MJPEG compressed frame
        assert_eq!(
            validate_libcamera_buffer(4096, 1280, 720, 0, PixelFormat::Mjpeg, limits).unwrap(),
            0
        );

        // Reject truncated buffers, zero dims, bad strides, and limits overflow.
        assert!(
            validate_libcamera_buffer(nv12_len - 1, 640, 480, 640, PixelFormat::Nv12, limits)
                .is_err()
        );
        assert!(validate_libcamera_buffer(100, 0, 480, 0, PixelFormat::Yuyv, limits).is_err());
        assert!(
            validate_libcamera_buffer(640 * 480 * 2, 640, 480, 100, PixelFormat::Yuyv, limits)
                .is_err()
        );
        assert!(
            validate_libcamera_buffer(640 * 480 * 3, 2000, 480, 0, PixelFormat::Bgr24, limits)
                .is_err()
        );
        assert!(validate_libcamera_buffer(1, 640, 480, 0, PixelFormat::Mjpeg, limits).is_err());

        let tiny = FrameDecodeLimits::default().with_max_output_bytes(1024);
        assert!(validate_libcamera_buffer(2048, 640, 480, 0, PixelFormat::Mjpeg, tiny).is_err());
    }
}
