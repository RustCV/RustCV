//! Color space conversion operators ([`cvt_color`], [`cvt_color_into`]).
//!
//! All conversions operate on 8-bit ([`ElementType::U8`]) matrices row-by-row, supporting
//! arbitrary padded source strides (`src.step`) while writing tightly packed output rows.
//! Grayscale conversion uses fixed-point ITU-R BT.601 luma arithmetic, and HSV output
//! follows OpenCV's 8-bit integer ranges (`H ∈ [0, 179]`, `S ∈ [0, 255]`, `V ∈ [0, 255]`).

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

/// Supported color space conversions for 8-bit ([`ElementType::U8`]) images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorConversionCode {
    /// Convert 3-channel BGR to 3-channel RGB by swapping channels 0 (Blue) and 2 (Red).
    BgrToRgb,
    /// Convert 3-channel RGB to 3-channel BGR by swapping channels 0 (Red) and 2 (Blue).
    RgbToBgr,
    /// Convert 3-channel BGR to 1-channel grayscale using fixed-point BT.601 luma
    /// `Y = (77*R + 150*G + 29*B + 128) >> 8`.
    BgrToGray,
    /// Convert 1-channel grayscale to 3-channel BGR by replicating luma `[Y, Y, Y]` across channels.
    GrayToBgr,
    /// Convert 3-channel BGR to 3-channel HSV using OpenCV 8-bit ranges
    /// (`H ∈ [0, 179]` in half-degrees, `S ∈ [0, 255]`, `V ∈ [0, 255]`).
    BgrToHsv,
    /// Convert 4-channel BGRA to 3-channel BGR by dropping the alpha channel (channel 3).
    BgraToBgr,
    /// Convert 3-channel BGR to 4-channel BGRA by appending an opaque alpha channel (`255`).
    BgrToBgra,
}

impl ColorConversionCode {
    /// Returns `(expected_src_channels, dst_channels)` for this conversion code.
    const fn channel_spec(self) -> (u8, u8) {
        match self {
            Self::BgrToRgb | Self::RgbToBgr | Self::BgrToHsv => (3, 3),
            Self::BgrToGray => (3, 1),
            Self::GrayToBgr => (1, 3),
            Self::BgraToBgr => (4, 3),
            Self::BgrToBgra => (3, 4),
        }
    }
}

/// Convert `src` to another color space, returning a newly allocated tightly packed [`Mat`].
///
/// For steady-state video pipelines, prefer [`cvt_color_into`] to reuse a pre-allocated
/// destination buffer across frames without per-frame heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty ([`RustCvError::InvalidDimensions`]), does not use
/// [`ElementType::U8`] ([`RustCvError::UnsupportedFormat`]), has a channel count incompatible
/// with `code` ([`RustCvError::UnsupportedChannels`]), or has a truncated backing buffer.
pub fn cvt_color(src: &Mat, code: ColorConversionCode) -> Result<Mat> {
    let mut dst = Mat::empty();
    cvt_color_into(src, &mut dst, code)?;
    Ok(dst)
}

/// Convert `src` into `dst`, reusing `dst`'s backing allocation when capacity suffices.
///
/// ## Allocation Reuse
///
/// Output sizing delegates to [`Mat::ensure_size`], which computes the tightly packed byte
/// footprint (`rows * cols * dst_channels`) and only calls `Vec::try_reserve_exact` when the
/// required byte length exceeds `dst.data.capacity()`. Whenever `dst` already has sufficient
/// capacity (including steady-state same-size frames or transitions to fewer channels such as
/// BGR to grayscale), `ensure_size` updates `dst`'s logical length and metadata in-place with
/// zero heap allocations.
///
/// ## Layout & Validation
///
/// Respects arbitrary `src.step` row padding while writing tightly packed rows into `dst`.
/// Source validity (including last-row buffer bounds) is verified before mutating `dst`,
/// leaving `dst` untouched on error.
///
/// # Errors
///
/// Returns an error if `src` is empty ([`RustCvError::InvalidDimensions`]), does not use
/// [`ElementType::U8`] ([`RustCvError::UnsupportedFormat`]), has a channel count incompatible
/// with `code` ([`RustCvError::UnsupportedChannels`]), or if `dst` allocation fails.
pub fn cvt_color_into(src: &Mat, dst: &mut Mat, code: ColorConversionCode) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "source Mat is empty".to_string(),
        ));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "cvt_color requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }

    let (expected_src_ch, dst_ch) = code.channel_spec();
    if src.channels != expected_src_ch {
        return Err(RustCvError::UnsupportedChannels {
            expected: expected_src_ch.to_string(),
            actual: src.channels,
        });
    }

    // Validate that the source backing buffer covers the final row before mutating `dst`,
    // preserving strong exception safety if `src` has malformed dimensions or stride.
    let _ = src.try_row_bytes(src.rows - 1)?;

    // Reuse `dst.data`'s existing heap capacity whenever `rows * cols * dst_ch <= capacity()`,
    // avoiding per-frame allocations in streaming pipelines.
    dst.ensure_size(src.rows, src.cols, dst_ch, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    // Process one active pixel row at a time so trailing `src.step` padding bytes are skipped
    // while `dst` rows remain tightly packed.
    for r in 0..src.rows {
        let src_row = src.try_row_bytes(r)?;
        let dst_row = dst.try_row_bytes_mut(r)?;
        match code {
            ColorConversionCode::BgrToRgb | ColorConversionCode::RgbToBgr => {
                swap_rb_row(src_row, dst_row);
            }
            ColorConversionCode::BgrToGray => {
                bgr_to_gray_row(src_row, dst_row);
            }
            ColorConversionCode::GrayToBgr => {
                gray_to_bgr_row(src_row, dst_row);
            }
            ColorConversionCode::BgrToHsv => {
                bgr_to_hsv_row(src_row, dst_row);
            }
            ColorConversionCode::BgraToBgr => {
                bgra_to_bgr_row(src_row, dst_row);
            }
            ColorConversionCode::BgrToBgra => {
                bgr_to_bgra_row(src_row, dst_row);
            }
        }
    }

    Ok(())
}

/// Swaps channel 0 and channel 2 across a tightly-sliced 3-channel row (`BGR <-> RGB`).
///
/// Viewing the row as fixed 3-byte chunks (`&[[u8; 3]]`) lets the compiler prove every
/// `[0..3]` access is in-bounds, eliminating per-pixel bounds checks in the inner loop.
fn swap_rb_row(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
}

/// Converts a 3-channel BGR row to 1-channel grayscale using Q8 fixed-point ITU-R BT.601 luma.
///
/// ## Fixed-Point Derivation
///
/// The ITU-R BT.601 luma equation is:
///
/// `Y = 0.299 * R + 0.587 * G + 0.114 * B`
///
/// Scaling each coefficient by `2^8 = 256` yields integer weights:
/// - `0.299 * 256 =  76.544 ->  77`
/// - `0.587 * 256 = 150.272 -> 150`
/// - `0.114 * 256 =  29.184 ->  29`
///
/// These weights sum to exactly `77 + 150 + 29 = 256`, preserving unity gain for neutral grays
/// (`R = G = B = v` maps identically to `v`) and bounding the maximum sum to
/// `256 * 255 + 128 = 65_408`, so `(sum >> 8) <= 255` never overflows `u8`.
///
/// ## Rounding Bias (`+ 128`)
///
/// Because `>> 8` truncates downward (`floor(x / 256)` for non-negative integers), adding
/// `128 = 2^8 / 2` (half an output LSB) shifts the threshold to `0.5`, performing
/// nearest-integer rounding (round half up):
///
/// `Y = (77 * R + 150 * G + 29 * B + 128) >> 8`
fn bgr_to_gray_row(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    for (s, d) in src_px.iter().zip(dst_row.iter_mut()) {
        let b = u32::from(s[0]);
        let g = u32::from(s[1]);
        let r = u32::from(s[2]);
        *d = ((29 * b + 150 * g + 77 * r + 128) >> 8) as u8;
    }
}

/// Expands a 1-channel grayscale row into 3-channel BGR by broadcasting `[Y, Y, Y]`.
fn gray_to_bgr_row(src_row: &[u8], dst_row: &mut [u8]) {
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (&g, d) in src_row.iter().zip(dst_px.iter_mut()) {
        *d = [g, g, g];
    }
}

/// Strips the trailing alpha channel from a 4-channel BGRA row into 3-channel BGR.
fn bgra_to_bgr_row(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<4>();
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
}

/// Appends an opaque alpha byte (`255`) to each pixel of a 3-channel BGR row to produce BGRA.
fn bgr_to_bgra_row(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let (dst_px, _) = dst_row.as_chunks_mut::<4>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = 255;
    }
}

/// Converts a 3-channel BGR row into 3-channel HSV following OpenCV's 8-bit integer convention.
///
/// ## OpenCV 8-Bit HSV Range Convention
///
/// - **Hue (`H ∈ [0, 179]`)**: stores `degrees / 2` so the full `[0°, 360°)` color wheel fits
///   in a single `u8` byte (`0° -> 0`, `60° -> 30`, `120° -> 60`, `180° -> 90`, `240° -> 120`,
///   `300° -> 150`, with `360°` wrapping back to `0`).
/// - **Saturation (`S ∈ [0, 255]`)**: `S = 0` when `cmax == 0`, otherwise
///   `S = round(255 * delta / cmax)` computed without floating point as
///   `(delta * 255 + cmax / 2) / cmax` where `delta = cmax - cmin`.
/// - **Value (`V ∈ [0, 255]`)**: `V = cmax = max(R, G, B)`.
///
/// ## Sector Arithmetic and Negative Wrap-Around
///
/// In full degrees, the dominant RGB channel selects one of three `120°`-spaced sectors with a
/// `60°` linear interpolation slope across `diff / delta`:
/// - `cmax == R`: `0°   + 60° * (G - B) / delta`
/// - `cmax == G`: `120° + 60° * (B - R) / delta`
/// - `cmax == B`: `240° + 60° * (R - G) / delta`
///
/// Halving to OpenCV's `[0, 180)` half-degree scale maps bases `(0°, 120°, 240°)` to
/// `(0, 60, 120)` and the `60°` multiplier to `30`: `H_raw = base + round(30 * diff / delta)`.
/// Because `diff` can be negative (for instance, magenta-red pixels with `cmax == R` and
/// `B > G` yield negative values just below `0`), rounding adds `+delta/2` for `num >= 0` and
/// subtracts `delta/2` for `num < 0` before truncating integer division. When `delta == 0`
/// (achromatic pixels), `checked_div(0)` short-circuits to `H = 0`. Finally,
/// `(base + q).rem_euclid(180)` performs Euclidean modulo `180`, wrapping negative hues cleanly
/// into `[150, 179]` and folding exact `180` back to `0` so `H` is strictly within `[0, 179]`.
fn bgr_to_hsv_row(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        let b = s[0];
        let g = s[1];
        let r = s[2];

        let max_val = r.max(g).max(b);
        let min_val = r.min(g).min(b);
        let delta = max_val - min_val;

        // S = round(255 * delta / cmax), with S = 0 when cmax == 0 (pure black).
        let max_u32 = u32::from(max_val);
        let s_out = (u32::from(delta) * 255 + max_u32 / 2)
            .checked_div(max_u32)
            .unwrap_or(0) as u8;

        // Half-degree sector base (0, 60, 120) and signed numerator `30 * diff`.
        let delta_i32 = i32::from(delta);
        let half_delta = delta_i32 / 2;
        let (base, diff) = if max_val == r {
            (0i32, i32::from(g) - i32::from(b))
        } else if max_val == g {
            (60i32, i32::from(b) - i32::from(r))
        } else {
            (120i32, i32::from(r) - i32::from(g))
        };
        let num = 30 * diff;
        // Symmetric half-away-from-zero bias prior to Rust's truncating integer division.
        let rounded = if num >= 0 {
            num + half_delta
        } else {
            num - half_delta
        };
        // Euclidean remainder wraps negative red-sector hues (e.g. -1 -> 179) and folds 180 -> 0.
        let h_out = rounded
            .checked_div(delta_i32)
            .map_or(0, |q| (base + q).rem_euclid(180)) as u8;

        d[0] = h_out;
        d[1] = s_out;
        d[2] = max_val;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgr_rgb_roundtrip() {
        let mut src = Mat::try_new(2, 2, 3).unwrap();
        src.at_bgr_mut(0, 0).unwrap().copy_from_slice(&[10, 20, 30]);
        src.at_bgr_mut(0, 1).unwrap().copy_from_slice(&[40, 50, 60]);
        src.at_bgr_mut(1, 0).unwrap().copy_from_slice(&[70, 80, 90]);
        src.at_bgr_mut(1, 1)
            .unwrap()
            .copy_from_slice(&[100, 110, 120]);

        let rgb = cvt_color(&src, ColorConversionCode::BgrToRgb).unwrap();
        assert_eq!(rgb.at_bgr(0, 0), Some([30, 20, 10]));
        assert_eq!(rgb.at_bgr(1, 1), Some([120, 110, 100]));

        let back = cvt_color(&rgb, ColorConversionCode::RgbToBgr).unwrap();
        assert_eq!(back.data, src.data);
    }

    #[test]
    fn bgr_to_gray_and_gray_to_bgr() {
        let mut bgr = Mat::try_new(1, 5, 3).unwrap();
        // Black, White, Pure Blue, Pure Green, Pure Red (BGR order)
        bgr.at_bgr_mut(0, 0).unwrap().copy_from_slice(&[0, 0, 0]);
        bgr.at_bgr_mut(0, 1)
            .unwrap()
            .copy_from_slice(&[255, 255, 255]);
        bgr.at_bgr_mut(0, 2).unwrap().copy_from_slice(&[255, 0, 0]);
        bgr.at_bgr_mut(0, 3).unwrap().copy_from_slice(&[0, 255, 0]);
        bgr.at_bgr_mut(0, 4).unwrap().copy_from_slice(&[0, 0, 255]);

        let gray = cvt_color(&bgr, ColorConversionCode::BgrToGray).unwrap();
        assert_eq!(gray.channels, 1);
        assert_eq!(gray.rows, 1);
        assert_eq!(gray.cols, 5);
        assert_eq!(gray.row_bytes(0), &[0, 255, 29, 149, 77]);

        let expanded = cvt_color(&gray, ColorConversionCode::GrayToBgr).unwrap();
        assert_eq!(expanded.channels, 3);
        assert_eq!(expanded.at_bgr(0, 0), Some([0, 0, 0]));
        assert_eq!(expanded.at_bgr(0, 1), Some([255, 255, 255]));
        assert_eq!(expanded.at_bgr(0, 2), Some([29, 29, 29]));
        assert_eq!(expanded.at_bgr(0, 3), Some([149, 149, 149]));
        assert_eq!(expanded.at_bgr(0, 4), Some([77, 77, 77]));
    }

    #[test]
    fn bgr_bgra_conversions() {
        let mut bgr = Mat::try_new(2, 2, 3).unwrap();
        bgr.at_bgr_mut(0, 0).unwrap().copy_from_slice(&[12, 34, 56]);
        bgr.at_bgr_mut(1, 1).unwrap().copy_from_slice(&[98, 76, 54]);

        let mut bgra = cvt_color(&bgr, ColorConversionCode::BgrToBgra).unwrap();
        assert_eq!(bgra.channels, 4);
        assert_eq!(&bgra.row_bytes(0)[0..4], &[12, 34, 56, 255]);
        assert_eq!(&bgra.row_bytes(1)[4..8], &[98, 76, 54, 255]);

        // Mutate alpha and verify BgraToBgr drops it cleanly.
        bgra.row_bytes_mut(0)[3] = 42;
        let stripped = cvt_color(&bgra, ColorConversionCode::BgraToBgr).unwrap();
        assert_eq!(stripped.channels, 3);
        assert_eq!(stripped.data, bgr.data);
    }

    #[test]
    fn bgr_to_hsv_opencv_convention() {
        // Test primary, secondary, gray, black, white, partial saturation, and near-wrap red (BGR).
        let samples: [([u8; 3], [u8; 3]); 11] = [
            ([0, 0, 0], [0, 0, 0]),           // Black
            ([255, 255, 255], [0, 0, 255]),   // White
            ([128, 128, 128], [0, 0, 128]),   // Mid-gray
            ([0, 0, 255], [0, 255, 255]),     // Pure Red -> H=0
            ([0, 255, 255], [30, 255, 255]),  // Yellow -> H=30 (60 deg / 2)
            ([0, 255, 0], [60, 255, 255]),    // Pure Green -> H=60 (120 deg / 2)
            ([255, 255, 0], [90, 255, 255]),  // Cyan -> H=90 (180 deg / 2)
            ([255, 0, 0], [120, 255, 255]),   // Pure Blue -> H=120 (240 deg / 2)
            ([255, 0, 255], [150, 255, 255]), // Magenta -> H=150 (300 deg / 2)
            ([5, 0, 255], [179, 255, 255]),   // Just below red wraps to H=179 (never 180)
            ([64, 64, 192], [0, 170, 192]),   // Partial saturation (delta=128, max=192 -> S=170)
        ];

        let mut bgr = Mat::try_new(1, samples.len() as i32, 3).unwrap();
        for (i, (px, _)) in samples.iter().enumerate() {
            bgr.at_bgr_mut(0, i as i32).unwrap().copy_from_slice(px);
        }

        let hsv = cvt_color(&bgr, ColorConversionCode::BgrToHsv).unwrap();
        for (i, (_, expected)) in samples.iter().enumerate() {
            let actual = hsv.at_bgr(0, i as i32).unwrap();
            assert_eq!(actual, *expected, "mismatch at sample {i}");
            assert!(actual[0] < 180, "hue out of OpenCV [0, 179] range");
        }
    }

    #[test]
    fn respects_strided_input_padding() {
        // 3x2 BGR image with 6 bytes of trailing padding per row (packed=6, step=12).
        let mut raw = vec![0xAAu8; 3 * 12];
        // Row 0: [10, 20, 30], [40, 50, 60]
        raw[0..6].copy_from_slice(&[10, 20, 30, 40, 50, 60]);
        // Row 1: [70, 80, 90], [100, 110, 120]
        raw[12..18].copy_from_slice(&[70, 80, 90, 100, 110, 120]);
        // Row 2: [0, 255, 0], [0, 0, 255]
        raw[24..30].copy_from_slice(&[0, 255, 0, 0, 0, 255]);

        let strided = Mat::from_raw_parts(raw, 3, 2, 12, 3, ElementType::U8).unwrap();
        assert!(!strided.is_continuous());

        let rgb = cvt_color(&strided, ColorConversionCode::BgrToRgb).unwrap();
        assert!(rgb.is_continuous());
        assert_eq!(rgb.step, 6);
        assert_eq!(rgb.at_bgr(0, 0), Some([30, 20, 10]));
        assert_eq!(rgb.at_bgr(0, 1), Some([60, 50, 40]));
        assert_eq!(rgb.at_bgr(1, 0), Some([90, 80, 70]));
        assert_eq!(rgb.at_bgr(1, 1), Some([120, 110, 100]));
        assert_eq!(rgb.at_bgr(2, 0), Some([0, 255, 0]));
        assert_eq!(rgb.at_bgr(2, 1), Some([255, 0, 0]));

        let gray = cvt_color(&strided, ColorConversionCode::BgrToGray).unwrap();
        assert_eq!(gray.row_bytes(2), &[149, 77]);
    }

    #[test]
    fn cvt_color_into_reuses_dst_allocation() {
        let mut src1 = Mat::try_new(4, 6, 3).unwrap();
        src1.at_bgr_mut(2, 3)
            .unwrap()
            .copy_from_slice(&[10, 20, 30]);

        let mut dst = Mat::empty();
        cvt_color_into(&src1, &mut dst, ColorConversionCode::BgrToRgb).unwrap();
        let ptr_after_warmup = dst.data.as_ptr();
        let cap_after_warmup = dst.data.capacity();
        assert_eq!(dst.at_bgr(2, 3), Some([30, 20, 10]));

        // Second call with same size reuses exact backing allocation.
        src1.at_bgr_mut(2, 3)
            .unwrap()
            .copy_from_slice(&[50, 60, 70]);
        cvt_color_into(&src1, &mut dst, ColorConversionCode::BgrToRgb).unwrap();
        assert_eq!(dst.data.as_ptr(), ptr_after_warmup);
        assert_eq!(dst.data.capacity(), cap_after_warmup);
        assert_eq!(dst.at_bgr(2, 3), Some([70, 60, 50]));

        // Converting to smaller output (gray) also reuses existing capacity without reallocation.
        cvt_color_into(&src1, &mut dst, ColorConversionCode::BgrToGray).unwrap();
        assert_eq!(dst.data.as_ptr(), ptr_after_warmup);
        assert_eq!(dst.channels, 1);
    }

    #[test]
    fn rejects_empty_wrong_channels_and_non_u8() {
        let empty = Mat::empty();
        assert!(matches!(
            cvt_color(&empty, ColorConversionCode::BgrToGray),
            Err(RustCvError::InvalidDimensions(_))
        ));

        let gray = Mat::try_new(4, 4, 1).unwrap();
        assert!(matches!(
            cvt_color(&gray, ColorConversionCode::BgrToRgb),
            Err(RustCvError::UnsupportedChannels { actual: 1, .. })
        ));
        assert!(matches!(
            cvt_color(&gray, ColorConversionCode::BgraToBgr),
            Err(RustCvError::UnsupportedChannels { actual: 1, .. })
        ));

        let bgr = Mat::try_new(4, 4, 3).unwrap();
        assert!(matches!(
            cvt_color(&bgr, ColorConversionCode::GrayToBgr),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));
        assert!(matches!(
            cvt_color(&bgr, ColorConversionCode::BgraToBgr),
            Err(RustCvError::UnsupportedChannels { actual: 3, .. })
        ));

        let u16_mat = Mat::try_new_with_type(4, 4, 3, ElementType::U16).unwrap();
        assert!(matches!(
            cvt_color(&u16_mat, ColorConversionCode::BgrToRgb),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let f32_mat = Mat::try_new_with_type(4, 4, 3, ElementType::F32).unwrap();
        assert!(matches!(
            cvt_color(&f32_mat, ColorConversionCode::BgrToHsv),
            Err(RustCvError::UnsupportedFormat(_))
        ));
    }

    /// Computes OpenCV 8-bit HSV reference `(H in 0..180, S in 0..=255, V in 0..=255)` in `f64`.
    fn hsv_f64_reference(b: u8, g: u8, r: u8) -> (i32, u8, u8) {
        let cmax = r.max(g).max(b);
        let cmin = r.min(g).min(b);
        let delta = cmax - cmin;
        if delta == 0 {
            return (0, 0, cmax);
        }

        let delta_f = f64::from(delta);
        let s_ref = (255.0 * delta_f / f64::from(cmax)).round() as u8;

        let h_deg = if cmax == r {
            60.0 * (f64::from(g) - f64::from(b)) / delta_f
        } else if cmax == g {
            120.0 + 60.0 * (f64::from(b) - f64::from(r)) / delta_f
        } else {
            240.0 + 60.0 * (f64::from(r) - f64::from(g)) / delta_f
        };
        let h_deg_wrapped = if h_deg < 0.0 { h_deg + 360.0 } else { h_deg };
        let h_ref = ((h_deg_wrapped / 2.0).round() as i32).rem_euclid(180);

        (h_ref, s_ref, cmax)
    }

    #[test]
    fn dense_rgb_cube_bt601_and_hsv_match_f64_reference() {
        // Sweep a 16x16x16 RGB grid ([0, 17, 34, ..., 255]) packed into a 64x64 BGR24 Mat.
        let mut bgr = Mat::try_new(64, 64, 3).unwrap();
        let mut colors = Vec::with_capacity(4096);
        for ri in 0u8..16 {
            let r = ri * 17;
            for gi in 0u8..16 {
                let g = gi * 17;
                for bi in 0u8..16 {
                    let b = bi * 17;
                    let idx = colors.len();
                    let row = (idx / 64) as i32;
                    let col = (idx % 64) as i32;
                    bgr.at_bgr_mut(row, col)
                        .unwrap()
                        .copy_from_slice(&[b, g, r]);
                    colors.push((b, g, r));
                }
            }
        }
        assert_eq!(colors.len(), 4096);

        let gray = cvt_color(&bgr, ColorConversionCode::BgrToGray).unwrap();
        assert_eq!((gray.rows, gray.cols, gray.channels), (64, 64, 1));
        assert!(gray.is_continuous());

        let hsv = cvt_color(&bgr, ColorConversionCode::BgrToHsv).unwrap();
        assert_eq!((hsv.rows, hsv.cols, hsv.channels), (64, 64, 3));
        assert!(hsv.is_continuous());

        for (idx, &(b, g, r)) in colors.iter().enumerate() {
            let row = (idx / 64) as i32;
            let col = (idx % 64) as i32;

            // Verify BT.601 luma matches the f64 reference within <= 1 LSB.
            let y_actual = gray.row_bytes(row)[col as usize];
            let y_ref =
                (0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b)).round() as u8;
            assert!(
                y_actual.abs_diff(y_ref) <= 1,
                "BT.601 mismatch for RGB({r}, {g}, {b}): actual={y_actual}, ref={y_ref}"
            );

            // Verify OpenCV 8-bit HSV invariants and accuracy against the f64 reference.
            let [h, s, v] = hsv.at_bgr(row, col).unwrap();
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            let delta = cmax - cmin;

            assert!(
                h <= 179,
                "H out of [0, 179] for RGB({r}, {g}, {b}): got {h}"
            );
            assert_eq!(
                v, cmax,
                "V mismatch for RGB({r}, {g}, {b}): actual={v}, expected={cmax}"
            );

            if delta == 0 {
                assert_eq!(
                    (h, s),
                    (0, 0),
                    "achromatic RGB({r}, {g}, {b}) must have H=0, S=0; got H={h}, S={s}"
                );
            } else {
                let (h_ref, s_ref, _) = hsv_f64_reference(b, g, r);
                assert!(
                    s.abs_diff(s_ref) <= 1,
                    "S mismatch for RGB({r}, {g}, {b}): actual={s}, ref={s_ref}"
                );
                let raw_diff = (i32::from(h) - h_ref).abs();
                let circ_diff = raw_diff.min(180 - raw_diff);
                assert!(
                    circ_diff <= 1,
                    "H circular mismatch for RGB({r}, {g}, {b}): actual={h}, ref={h_ref}, dist={circ_diff}"
                );
            }
        }
    }

    #[test]
    fn edge_case_dimensions_1x1_and_thin_strips() {
        let all_codes = [
            ColorConversionCode::BgrToRgb,
            ColorConversionCode::RgbToBgr,
            ColorConversionCode::BgrToGray,
            ColorConversionCode::GrayToBgr,
            ColorConversionCode::BgrToHsv,
            ColorConversionCode::BgraToBgr,
            ColorConversionCode::BgrToBgra,
        ];

        for (rows, cols) in [(1, 1), (1, 7), (7, 1)] {
            let mut bgr_src = Mat::try_new(rows, cols, 3).unwrap();
            let mut gray_src = Mat::try_new(rows, cols, 1).unwrap();
            let mut bgra_src = Mat::try_new(rows, cols, 4).unwrap();

            for r in 0..rows {
                for c in 0..cols {
                    let idx = (r * cols + c) as u8;
                    let b = idx.wrapping_mul(37).wrapping_add(11);
                    let g = idx.wrapping_mul(73).wrapping_add(53);
                    let r_ch = idx.wrapping_mul(109).wrapping_add(197);
                    let y = idx.wrapping_mul(41).wrapping_add(17);
                    let a = idx.wrapping_mul(29).wrapping_add(123);

                    bgr_src
                        .at_bgr_mut(r, c)
                        .unwrap()
                        .copy_from_slice(&[b, g, r_ch]);
                    gray_src.row_bytes_mut(r)[c as usize] = y;
                    let off = (c as usize) * 4;
                    bgra_src.row_bytes_mut(r)[off..off + 4].copy_from_slice(&[b, g, r_ch, a]);
                }
            }

            for code in all_codes {
                let (src, expected_dst_ch) = match code {
                    ColorConversionCode::BgrToRgb
                    | ColorConversionCode::RgbToBgr
                    | ColorConversionCode::BgrToHsv => (&bgr_src, 3u8),
                    ColorConversionCode::BgrToGray => (&bgr_src, 1u8),
                    ColorConversionCode::GrayToBgr => (&gray_src, 3u8),
                    ColorConversionCode::BgraToBgr => (&bgra_src, 3u8),
                    ColorConversionCode::BgrToBgra => (&bgr_src, 4u8),
                };

                let dst = cvt_color(src, code).unwrap();
                assert_eq!(
                    (dst.rows, dst.cols, dst.channels, dst.elem_type),
                    (rows, cols, expected_dst_ch, ElementType::U8),
                    "metadata mismatch for {code:?} on {rows}x{cols}"
                );
                assert!(dst.is_continuous());
                assert_eq!(
                    dst.data.len(),
                    (rows * cols) as usize * usize::from(expected_dst_ch)
                );

                for r in 0..rows {
                    for c in 0..cols {
                        let [b, g, r_ch] = bgr_src.at_bgr(r, c).unwrap();
                        let y = gray_src.row_bytes(r)[c as usize];
                        match code {
                            ColorConversionCode::BgrToRgb | ColorConversionCode::RgbToBgr => {
                                assert_eq!(dst.at_bgr(r, c), Some([r_ch, g, b]));
                            }
                            ColorConversionCode::BgrToGray => {
                                let expected = ((29 * u32::from(b)
                                    + 150 * u32::from(g)
                                    + 77 * u32::from(r_ch)
                                    + 128)
                                    >> 8) as u8;
                                assert_eq!(dst.row_bytes(r)[c as usize], expected);
                            }
                            ColorConversionCode::GrayToBgr => {
                                assert_eq!(dst.at_bgr(r, c), Some([y, y, y]));
                            }
                            ColorConversionCode::BgrToHsv => {
                                let [h, s, v] = dst.at_bgr(r, c).unwrap();
                                let (h_ref, s_ref, v_ref) = hsv_f64_reference(b, g, r_ch);
                                assert!(h <= 179);
                                assert_eq!(v, v_ref);
                                assert!(s.abs_diff(s_ref) <= 1);
                                let raw_diff = (i32::from(h) - h_ref).abs();
                                assert!(raw_diff.min(180 - raw_diff) <= 1);
                            }
                            ColorConversionCode::BgraToBgr => {
                                assert_eq!(dst.at_bgr(r, c), Some([b, g, r_ch]));
                            }
                            ColorConversionCode::BgrToBgra => {
                                let off = (c as usize) * 4;
                                assert_eq!(&dst.row_bytes(r)[off..off + 4], &[b, g, r_ch, 255]);
                            }
                        }
                    }
                }
            }
        }
    }
}
