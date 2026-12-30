//! OpenCV-compatible BGR image container ([`Mat`]) used by `rustcv-camera`.

use crate::error::{CameraError, Result};
use crate::hal::{ColorRange, ColorSpace};

/// BGR image container compatible with OpenCV `Mat` semantics.
///
/// Stores decoded pixel data in BGR channel order (Blue, Green, Red), which is
/// OpenCV's default. The data is contiguous in memory, row by row, with no
/// inter-row padding.
///
/// The internal `Vec<u8>` is reused across frames to avoid per-frame allocation.
/// Call [`crate::VideoCapture::read()`] repeatedly with the same `Mat` for
/// zero-allocation steady-state capture.
///
/// Cloning copies pixels and metadata, leaving the clone's reusable decode staging buffer empty.
#[derive(Debug)]
pub struct Mat {
    /// Raw BGR pixel data in `[B, G, R, B, G, R, ...]` layout.
    pub(crate) data: Vec<u8>,

    /// Number of rows (image height in pixels).
    pub(crate) rows: u32,

    /// Number of columns (image width in pixels).
    pub(crate) cols: u32,

    /// Number of interleaved channels (always `3` for decoded BGR frames).
    pub(crate) channels: u32,

    /// Row step in bytes (`cols * channels`).
    pub(crate) step: usize,

    /// Color space metadata propagated from the decoded capture frame.
    pub(crate) color_space: ColorSpace,

    /// Quantization range metadata propagated from the decoded capture frame.
    pub(crate) color_range: ColorRange,

    /// Reusable staging buffer for MJPEG decode (`zune-jpeg` and `turbojpeg`) when `Mat` is decoded directly.
    pub(crate) scratch: Vec<u8>,
}

impl Mat {
    /// Create an empty `Mat` with no allocated data.
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            rows: 0,
            cols: 0,
            channels: 3,
            step: 0,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            scratch: Vec::new(),
        }
    }

    /// Wrap an existing buffer for zero-copy reuse across wrapper types.
    pub fn from_buf(data: Vec<u8>) -> Self {
        Self {
            data,
            rows: 0,
            cols: 0,
            channels: 3,
            step: 0,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            scratch: Vec::new(),
        }
    }

    /// Consume this `Mat` and return its backing pixel buffer without copying.
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    /// Fallibly resize the internal buffer for the given dimensions without silent overflow
    /// or aborting on out-of-memory.
    ///
    /// If the existing allocation already has sufficient capacity, no heap reallocation occurs.
    /// Dimension metadata (`rows`, `cols`, `channels`, `step`) is updated only after checked
    /// arithmetic and reservation succeed, leaving prior state untouched on failure.
    pub(crate) fn try_resize(&mut self, rows: u32, cols: u32, channels: u32) -> Result<()> {
        let step = (cols as usize)
            .checked_mul(channels as usize)
            .ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "row stride overflow for {}x{}x{} image",
                    cols, rows, channels
                ))
            })?;
        let needed = (rows as usize).checked_mul(step).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "buffer size overflow for {}x{}x{} image",
                cols, rows, channels
            ))
        })?;
        if needed > isize::MAX as usize {
            return Err(CameraError::DecodeError(format!(
                "buffer size {} exceeds address space limit for {}x{}x{} image",
                needed, cols, rows, channels
            )));
        }
        if needed > self.data.capacity() {
            let additional = needed - self.data.len();
            self.data.try_reserve_exact(additional).map_err(|_| {
                CameraError::DecodeError(format!(
                    "failed to allocate {} bytes for {}x{}x{} image",
                    needed, cols, rows, channels
                ))
            })?;
        }
        if self.data.len() != needed {
            self.data.resize(needed, 0);
        }
        self.rows = rows;
        self.cols = cols;
        self.channels = channels;
        self.step = step;
        Ok(())
    }

    /// Replace this `Mat`'s backing storage with an already-decoded tightly packed BGR24 buffer
    /// without copying.
    ///
    /// Validates checked dimensions and buffer length before mutating any field so invalid inputs
    /// leave the prior `Mat` untouched.
    #[allow(dead_code)]
    pub(crate) fn try_replace_bgr_buf(
        &mut self,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
    ) -> Result<()> {
        let step = (cols as usize).checked_mul(3).ok_or_else(|| {
            CameraError::DecodeError(format!("row stride overflow for {}x{}x3 image", cols, rows))
        })?;
        let needed = (rows as usize).checked_mul(step).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "buffer size overflow for {}x{}x3 image",
                cols, rows
            ))
        })?;
        if needed > isize::MAX as usize {
            return Err(CameraError::DecodeError(format!(
                "buffer size {} exceeds address space limit for {}x{}x3 image",
                needed, cols, rows
            )));
        }
        if data.len() != needed {
            return Err(CameraError::DecodeError(format!(
                "BGR buffer length mismatch for {}x{}: got {} bytes, expected {}",
                cols,
                rows,
                data.len(),
                needed
            )));
        }
        self.data = data;
        self.rows = rows;
        self.cols = cols;
        self.channels = 3;
        self.step = step;
        Ok(())
    }

    /// Clear dimension metadata to zero while preserving the backing buffer's capacity.
    #[allow(dead_code)]
    pub(crate) fn clear_metadata(&mut self) {
        self.rows = 0;
        self.cols = 0;
        self.channels = 0;
        self.step = 0;
    }

    /// Update the colorimetry metadata carried by this decoded matrix.
    pub fn set_colorimetry(&mut self, color_space: ColorSpace, color_range: ColorRange) {
        self.color_space = color_space;
        self.color_range = color_range;
    }

    /// Color space metadata of this decoded image.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Quantization range metadata of this decoded image.
    pub fn color_range(&self) -> ColorRange {
        self.color_range
    }

    /// Returns `true` if this `Mat` contains no pixels.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() || self.rows == 0 || self.cols == 0
    }

    /// Access the raw pixel data as a byte slice.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Access the raw pixel data as a mutable byte slice.
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Image height (number of rows).
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Image width (number of columns).
    pub fn cols(&self) -> u32 {
        self.cols
    }

    /// Number of channels (always `3` for decoded BGR frames).
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// Row step in bytes.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Total number of pixels (`rows * cols`, saturating on overflow).
    pub fn total(&self) -> usize {
        (self.rows as usize).saturating_mul(self.cols as usize)
    }
}

impl Clone for Mat {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            rows: self.rows,
            cols: self.cols,
            channels: self.channels,
            step: self.step,
            color_space: self.color_space,
            color_range: self.color_range,
            scratch: Vec::new(),
        }
    }
}

impl Default for Mat {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clone_preserves_pixels_and_metadata_without_mjpeg_scratch() {
        let mut source = Mat::new();
        source.try_resize(2, 4, 3).unwrap();
        source.data.fill(42);
        source.set_colorimetry(ColorSpace::Bt709, ColorRange::Limited);
        source.scratch = vec![0xA5; 128 * 128 * 3];
        let scratch_ptr = source.scratch.as_ptr();

        let mut cloned = source.clone();
        assert_eq!(cloned.data(), source.data());
        assert_ne!(cloned.data().as_ptr(), source.data().as_ptr());
        assert_eq!(
            (
                cloned.rows(),
                cloned.cols(),
                cloned.channels(),
                cloned.step()
            ),
            (
                source.rows(),
                source.cols(),
                source.channels(),
                source.step()
            )
        );
        assert_eq!(cloned.color_space(), ColorSpace::Bt709);
        assert_eq!(cloned.color_range(), ColorRange::Limited);
        assert!(cloned.scratch.is_empty());
        assert_eq!(cloned.scratch.capacity(), 0);

        cloned.data[0] = 17;
        assert_eq!(source.data[0], 42);
        assert_eq!(source.scratch.as_ptr(), scratch_ptr);
        assert!(source.scratch.iter().all(|&byte| byte == 0xA5));
    }

    #[test]
    fn try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state() {
        let mut mat = Mat::new();
        mat.try_resize(4, 6, 3).unwrap();
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (4, 6, 3, 18)
        );
        assert_eq!(mat.data().len(), 72);
        let ptr = mat.data().as_ptr();

        // Shrinking within existing capacity does not reallocate.
        mat.try_resize(2, 4, 3).unwrap();
        assert_eq!(mat.data().as_ptr(), ptr);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (2, 4, 3, 12)
        );

        // Overflowing or unallocatable dimensions fail cleanly and preserve previous metadata.
        let err = mat.try_resize(u32::MAX, u32::MAX, 3);
        assert!(matches!(err, Err(CameraError::DecodeError(_))));
        assert_eq!(mat.data().as_ptr(), ptr);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (2, 4, 3, 12)
        );
        assert_eq!(mat.data().len(), 24);
    }

    #[test]
    fn try_replace_bgr_buf_moves_without_copy_and_rejects_invalid_inputs() {
        let mut mat = Mat::new();

        // Empty -> valid buffer (zero-copy ownership transfer).
        let buf1 = vec![0x11u8; 4 * 6 * 3];
        let ptr1 = buf1.as_ptr();
        mat.try_replace_bgr_buf(4, 6, buf1).unwrap();
        assert_eq!(mat.data().as_ptr(), ptr1);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (4, 6, 3, 18)
        );

        // Smaller -> larger.
        let buf2 = vec![0x22u8; 8 * 10 * 3];
        let ptr2 = buf2.as_ptr();
        mat.try_replace_bgr_buf(8, 10, buf2).unwrap();
        assert_eq!(mat.data().as_ptr(), ptr2);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (8, 10, 3, 30)
        );

        // Larger -> smaller.
        let buf3 = vec![0x33u8; 2 * 3 * 3];
        let ptr3 = buf3.as_ptr();
        mat.try_replace_bgr_buf(2, 3, buf3).unwrap();
        assert_eq!(mat.data().as_ptr(), ptr3);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (2, 3, 3, 9)
        );

        // Length mismatch must fail without mutating prior Mat state.
        let err = mat.try_replace_bgr_buf(2, 3, vec![0x44u8; 2 * 3 * 3 - 1]);
        assert!(matches!(err, Err(CameraError::DecodeError(_))));
        assert_eq!(mat.data().as_ptr(), ptr3);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (2, 3, 3, 9)
        );
        assert_eq!(mat.data(), &[0x33u8; 2 * 3 * 3]);

        // Dimension overflow must fail without mutating prior Mat state.
        let err = mat.try_replace_bgr_buf(u32::MAX, u32::MAX, Vec::new());
        assert!(matches!(err, Err(CameraError::DecodeError(_))));
        assert_eq!(mat.data().as_ptr(), ptr3);
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            (2, 3, 3, 9)
        );
    }
}
