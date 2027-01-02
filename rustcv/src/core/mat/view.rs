//! Zero-copy, bounds-checked read-only ([`MatView`]) and mutable ([`MatViewMut`]) ROI views.

use std::fmt;

use crate::core::types::Rect;
use crate::error::{Result, RustCvError};

use super::{ColorRange, ColorSpace, ElementType, Mat, TensorLayout};

impl Mat {
    /// Borrow a zero-copy, bounds-checked read-only Region of Interest (ROI).
    pub fn roi(&self, rect: Rect) -> Result<MatView<'_>> {
        let (base_offset, span) = self.validate_roi(rect)?;
        let end = base_offset
            .checked_add(span)
            .ok_or_else(|| RustCvError::InvalidRoi("ROI end offset overflow".to_string()))?;
        let slice = self.data.get(base_offset..end).ok_or_else(|| {
            RustCvError::InvalidRoi("ROI exceeds backing buffer length".to_string())
        })?;
        Ok(MatView {
            data: slice,
            rows: rect.height,
            cols: rect.width,
            step: self.step,
            channels: self.channels,
            elem_type: self.elem_type,
            color_space: self.color_space,
            color_range: self.color_range,
        })
    }

    /// Borrow a zero-copy, bounds-checked mutable Region of Interest (ROI).
    pub fn roi_mut(&mut self, rect: Rect) -> Result<MatViewMut<'_>> {
        let (base_offset, span) = self.validate_roi(rect)?;
        let end = base_offset
            .checked_add(span)
            .ok_or_else(|| RustCvError::InvalidRoi("ROI end offset overflow".to_string()))?;
        let step = self.step;
        let channels = self.channels;
        let elem_type = self.elem_type;
        let color_space = self.color_space;
        let color_range = self.color_range;
        let slice = self.data.get_mut(base_offset..end).ok_or_else(|| {
            RustCvError::InvalidRoi("ROI exceeds backing buffer length".to_string())
        })?;
        Ok(MatViewMut {
            data: slice,
            rows: rect.height,
            cols: rect.width,
            step,
            channels,
            elem_type,
            color_space,
            color_range,
        })
    }

    /// Validate an ROI rectangle against this matrix and compute `(base_offset, byte_span)`.
    ///
    /// Principle: the sub-slice starts at `(rect.x, rect.y)` (`y * step + x * pixel_bytes`).
    /// Its minimal contiguous span covering all `rect.height` rows is
    /// `(rect.height - 1) * step + rect.width * pixel_bytes`—NOT `rect.height * step`—because
    /// the last row of an ROI touching the right/bottom boundary does not require trailing
    /// parent columns past `rect.x + rect.width`.
    fn validate_roi(&self, rect: Rect) -> Result<(usize, usize)> {
        if self.layout != TensorLayout::Hwc {
            return Err(RustCvError::InvalidRoi(format!(
                "ROI views require TensorLayout::Hwc, got {:?}",
                self.layout
            )));
        }
        if self.is_empty() {
            return Err(RustCvError::InvalidRoi(
                "cannot take ROI of empty Mat".to_string(),
            ));
        }
        if rect.x < 0 || rect.y < 0 || rect.width <= 0 || rect.height <= 0 {
            return Err(RustCvError::InvalidRoi(format!(
                "ROI must have non-negative origin and positive size: {:?}",
                rect
            )));
        }
        let x_end = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| RustCvError::InvalidRoi("ROI x+width overflow".to_string()))?;
        let y_end = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| RustCvError::InvalidRoi("ROI y+height overflow".to_string()))?;
        if x_end > self.cols || y_end > self.rows {
            return Err(RustCvError::InvalidRoi(format!(
                "ROI {:?} out of bounds for {}x{} Mat",
                rect, self.cols, self.rows
            )));
        }

        let px_bytes = self.pixel_bytes();
        let parent_row_bytes = (self.cols as usize)
            .checked_mul(px_bytes)
            .ok_or_else(|| RustCvError::InvalidRoi("parent row width overflow".to_string()))?;
        if self.step < parent_row_bytes {
            return Err(RustCvError::InvalidRoi(format!(
                "step ({}) is smaller than packed row bytes ({})",
                self.step, parent_row_bytes
            )));
        }
        let base_offset = (rect.y as usize)
            .checked_mul(self.step)
            .and_then(|row_off| {
                (rect.x as usize)
                    .checked_mul(px_bytes)?
                    .checked_add(row_off)
            })
            .ok_or_else(|| RustCvError::InvalidRoi("ROI offset overflow".to_string()))?;
        let roi_row_bytes = (rect.width as usize)
            .checked_mul(px_bytes)
            .ok_or_else(|| RustCvError::InvalidRoi("ROI row width overflow".to_string()))?;
        let span = ((rect.height as usize) - 1)
            .checked_mul(self.step)
            .and_then(|v| v.checked_add(roi_row_bytes))
            .ok_or_else(|| RustCvError::InvalidRoi("ROI byte span overflow".to_string()))?;
        Ok((base_offset, span))
    }
}

/// Zero-copy read-only view over a [`Mat`] or sub-region (ROI).
#[derive(Clone, Copy)]
pub struct MatView<'a> {
    data: &'a [u8],
    rows: i32,
    cols: i32,
    step: usize,
    channels: u8,
    elem_type: ElementType,
    color_space: ColorSpace,
    color_range: ColorRange,
}

impl<'a> MatView<'a> {
    /// Construct a [`MatView`] from pre-validated slice and HWC geometry metadata.
    pub(crate) fn from_validated_slice(
        data: &'a [u8],
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
    ) -> Self {
        Self::from_validated_slice_with_color(
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            ColorSpace::Srgb,
            ColorRange::Full,
        )
    }

    /// Construct a [`MatView`] from pre-validated slice, HWC geometry, and colorimetry metadata.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_validated_slice_with_color(
        data: &'a [u8],
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
        color_space: ColorSpace,
        color_range: ColorRange,
    ) -> Self {
        Self {
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            color_space,
            color_range,
        }
    }

    /// Raw backing byte slice starting at pixel `(0, 0)` of this view.
    #[cfg(feature = "ndarray")]
    pub(crate) fn raw_data(&self) -> &'a [u8] {
        self.data
    }

    /// Image height of this view in pixels (number of rows).
    pub fn rows(&self) -> i32 {
        self.rows
    }

    /// Image width of this view in pixels (number of columns).
    pub fn cols(&self) -> i32 {
        self.cols
    }

    /// Parent row stride in bytes between consecutive rows of this view.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of interleaved channels per pixel.
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// Primitive element type of each channel.
    pub fn elem_type(&self) -> ElementType {
        self.elem_type
    }

    /// Color space metadata inherited from the parent matrix.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Quantization range metadata inherited from the parent matrix.
    pub fn color_range(&self) -> ColorRange {
        self.color_range
    }

    /// Returns `true` if this view contains no pixels.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() || self.rows <= 0 || self.cols <= 0
    }

    /// Bytes per pixel (`channels * elem_type.byte_size()`).
    pub fn pixel_bytes(&self) -> usize {
        (self.channels as usize).saturating_mul(self.elem_type.byte_size())
    }

    /// Zero-panic read-only row slice (returns `&[]` if out of bounds).
    pub fn row_bytes(&self, row: i32) -> &'a [u8] {
        if row < 0 || row >= self.rows || self.cols <= 0 {
            return &[];
        }
        let Some(start) = (row as usize).checked_mul(self.step) else {
            return &[];
        };
        let Some(width_bytes) = (self.cols as usize).checked_mul(self.pixel_bytes()) else {
            return &[];
        };
        if self.step < width_bytes {
            return &[];
        }
        let Some(end) = start.checked_add(width_bytes) else {
            return &[];
        };
        self.data.get(start..end).unwrap_or(&[])
    }

    /// Copy this view into a newly allocated tightly packed [`Mat`].
    pub fn to_mat(&self) -> Mat {
        let Ok(mut out) =
            Mat::try_new_with_type(self.rows, self.cols, self.channels, self.elem_type)
        else {
            return Mat::empty();
        };
        out.color_space = self.color_space;
        out.color_range = self.color_range;
        for r in 0..self.rows {
            let src = self.row_bytes(r);
            let dst = out.row_bytes_mut(r);
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
        }
        out
    }
}

/// Zero-copy mutable view over a [`Mat`] sub-region (ROI).
pub struct MatViewMut<'a> {
    data: &'a mut [u8],
    rows: i32,
    cols: i32,
    step: usize,
    channels: u8,
    elem_type: ElementType,
    color_space: ColorSpace,
    color_range: ColorRange,
}

impl<'a> MatViewMut<'a> {
    /// Construct a [`MatViewMut`] from pre-validated slice, HWC geometry, and colorimetry metadata.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_validated_slice_with_color(
        data: &'a mut [u8],
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
        color_space: ColorSpace,
        color_range: ColorRange,
    ) -> Self {
        Self {
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            color_space,
            color_range,
        }
    }

    /// Raw mutable backing byte slice starting at pixel `(0, 0)` of this view.
    #[cfg(feature = "ndarray")]
    pub(crate) fn raw_data_mut(&mut self) -> &mut [u8] {
        self.data
    }

    /// Image height of this view in pixels (number of rows).
    pub fn rows(&self) -> i32 {
        self.rows
    }

    /// Image width of this view in pixels (number of columns).
    pub fn cols(&self) -> i32 {
        self.cols
    }

    /// Parent row stride in bytes between consecutive rows of this view.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of interleaved channels per pixel.
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// Primitive element type of each channel.
    pub fn elem_type(&self) -> ElementType {
        self.elem_type
    }

    /// Color space metadata inherited from the parent matrix.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Quantization range metadata inherited from the parent matrix.
    pub fn color_range(&self) -> ColorRange {
        self.color_range
    }

    /// Returns `true` if this view contains no pixels.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() || self.rows <= 0 || self.cols <= 0
    }

    /// Bytes per pixel (`channels * elem_type.byte_size()`).
    pub fn pixel_bytes(&self) -> usize {
        (self.channels as usize).saturating_mul(self.elem_type.byte_size())
    }

    /// Zero-panic read-only row slice.
    pub fn row_bytes(&self, row: i32) -> &[u8] {
        if row < 0 || row >= self.rows || self.cols <= 0 {
            return &[];
        }
        let Some(start) = (row as usize).checked_mul(self.step) else {
            return &[];
        };
        let Some(width_bytes) = (self.cols as usize).checked_mul(self.pixel_bytes()) else {
            return &[];
        };
        if self.step < width_bytes {
            return &[];
        }
        let Some(end) = start.checked_add(width_bytes) else {
            return &[];
        };
        self.data.get(start..end).unwrap_or(&[])
    }

    /// Zero-panic mutable row slice.
    pub fn row_bytes_mut(&mut self, row: i32) -> &mut [u8] {
        if row < 0 || row >= self.rows || self.cols <= 0 {
            return &mut [];
        }
        let Some(start) = (row as usize).checked_mul(self.step) else {
            return &mut [];
        };
        let Some(width_bytes) = (self.cols as usize).checked_mul(self.pixel_bytes()) else {
            return &mut [];
        };
        if self.step < width_bytes {
            return &mut [];
        }
        let Some(end) = start.checked_add(width_bytes) else {
            return &mut [];
        };
        self.data.get_mut(start..end).unwrap_or(&mut [])
    }

    /// Downgrade to a read-only [`MatView`].
    pub fn as_view(&self) -> MatView<'_> {
        MatView {
            data: self.data,
            rows: self.rows,
            cols: self.cols,
            step: self.step,
            channels: self.channels,
            elem_type: self.elem_type,
            color_space: self.color_space,
            color_range: self.color_range,
        }
    }
}

impl fmt::Debug for MatView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatView")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("channels", &self.channels)
            .field("elem_type", &self.elem_type)
            .field("step", &self.step)
            .finish()
    }
}

impl fmt::Debug for MatViewMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatViewMut")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("channels", &self.channels)
            .field("elem_type", &self.elem_type)
            .field("step", &self.step)
            .finish()
    }
}
