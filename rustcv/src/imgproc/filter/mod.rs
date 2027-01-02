//! Spatial filtering, edge detection, thresholding, local contrast enhancement (CLAHE),
//! and false-color LUT mapping operators.
//!
//! Every operator provides both a convenience allocating wrapper and a zero-allocation `*_into`
//! variant (borrowing `&mut ScratchBuf` whenever intermediate planes are needed) so real-time
//! video and WebAssembly loops execute with zero steady-state heap allocations.
//!
//! Spatial neighborhood operators use **edge-replicate border clamping** so arbitrary image sizes
//! (including `1×1` and `2×2`) are handled safely without artificial dark borders.

mod blur;
mod contrast;
mod edges;

#[cfg(test)]
mod tests;

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

pub use blur::{box_blur, box_blur_into, gaussian_blur, gaussian_blur_into, sharpen, sharpen_into};
pub use contrast::{
    apply_color_map, apply_color_map_into, clahe, clahe_into, threshold, threshold_into,
};
pub use edges::{canny, canny_into, sobel, sobel_into};

/// Separable discrete binomial Gaussian kernel size for [`gaussian_blur`] / [`gaussian_blur_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlurKernel {
    /// 3×3 separable kernel `[1, 2, 1] / 4` (σ ≈ 0.85).
    Size3,
    /// 5×5 separable kernel `[1, 4, 6, 4, 1] / 16` (σ ≈ 1.1).
    #[default]
    Size5,
}

/// Thresholding strategy for [`threshold`] and [`threshold_into`].
///
/// Every strategy applies the inclusive rule `px >= thresh ? 255 : 0`. Consequently, a uniform
/// constant image—including an all-black image of all `0`s where [`ThresholdType::Mean`] and
/// [`ThresholdType::Otsu`] compute `thresh = 0` (or [`ThresholdType::Binary`]`(0)`)—maps every
/// pixel to `255` rather than `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdType {
    /// Fixed binary threshold: pixels `>= thresh` become `255`, otherwise `0`.
    /// Note that `Binary(0)` maps every pixel (including `0`) to `255`.
    Binary(u8),
    /// Global mean adaptive threshold: computes the integer floor mean luma `μ` and thresholds
    /// at `>= μ`. On any constant image (including all-black `0`), `μ` equals that constant so
    /// all pixels map to `255`.
    Mean,
    /// Automatic Otsu thresholding: selects the threshold maximizing between-class variance
    /// (`σ_B^2(t)`) over the 256-bin intensity histogram and applies `>= thresh`. On any constant
    /// image (including all-black `0`), returns that constant intensity and maps all pixels to
    /// `255`.
    Otsu,
}

/// False-color lookup table for [`apply_color_map`] and [`apply_color_map_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMap {
    /// Classic high-contrast rainbow/thermal Jet palette (blue → cyan → yellow → red).
    Jet,
    /// Perceptually uniform Inferno palette (black → indigo → magenta → orange → bright yellow).
    Inferno,
}

/// Validates that `src` is a non-empty `U8` matrix with `1`, `3`, or `4` channels and a
/// backing buffer large enough to cover the final row.
pub(super) fn validate_u8_multi_channel(src: &Mat, op: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: source Mat is empty"
        )));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op} requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if !matches!(src.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;
    Ok(())
}

/// Validates that `src` is a non-empty single-channel `U8` matrix with valid backing storage.
pub(super) fn validate_u8_single_channel(src: &Mat, op: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op}: source Mat is empty"
        )));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op} requires ElementType::U8, got {:?}",
            src.elem_type
        )));
    }
    if src.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;
    Ok(())
}

/// Guards scratch byte requests against arithmetic overflow and Rust's `isize::MAX` slice limit.
pub(super) fn checked_scratch_bytes(len: Option<usize>, op: &str) -> Result<usize> {
    let bytes = len.ok_or_else(|| {
        RustCvError::InvalidDimensions(format!("{op}: scratch buffer byte size overflow"))
    })?;
    if bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "{op}: scratch buffer size {bytes} exceeds address space limit"
        )));
    }
    Ok(bytes)
}
