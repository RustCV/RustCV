//! Zero-copy `ndarray` interoperability for [`Mat`], [`MatView`], and [`MatViewMut`]
//! (opt-in `ndarray` feature).
//!
//! Provides stride- and layout-aware borrowed views ([`Mat::as_array_view3`],
//! [`Mat::as_array_view_mut3`], [`Mat::as_array_view4`], [`Mat::as_array_view_mut4`], plus
//! [`MatView::as_array_view3`] and [`MatViewMut::as_array_view_mut3`]) as well as
//! [`Mat::from_array_view3`] for importing arbitrary strided `ndarray` views back into RustCV.
//!
//! Axis ordering matches [`TensorLayout`]:
//! - [`TensorLayout::Hwc`]: 3D `(H, W, C)` and 4D `(1, H, W, C)` with row stride `step / size_of::<T>()`.
//! - [`TensorLayout::Chw`]: 3D `(C, H, W)` and 4D `(1, C, H, W)` with plane stride `H * (step / size_of::<T>())`.

use std::mem::{align_of, size_of};
use std::slice;

use ndarray::{ArrayView3, ArrayView4, ArrayViewMut3, ArrayViewMut4, ShapeBuilder};

use crate::core::aligned::AlignedMat;
use crate::core::f16::F16;
use crate::core::mat::{ElementType, Mat, MatView, MatViewMut, TensorLayout};
use crate::error::{Result, RustCvError};

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
    impl Sealed for crate::core::f16::F16 {}
    impl Sealed for f32 {}
}

/// Sealed trait mapping Rust primitive scalar types to RustCV [`ElementType`] values.
///
/// Implemented for `u8`, `u16`, `i16`, [`F16`], and `f32`. All implementing types are plain
/// fixed-size value types with no invalid bit patterns (`#[repr(transparent)]` for `F16`).
pub trait MatElement: Copy + sealed::Sealed {
    /// Corresponding RustCV [`ElementType`].
    const ELEM_TYPE: ElementType;

    /// Copy the native-endian byte representation of `self` into `dst` (must be `size_of::<Self>()`).
    fn write_ne_bytes(self, dst: &mut [u8]);
}

impl MatElement for u8 {
    const ELEM_TYPE: ElementType = ElementType::U8;
    #[inline]
    fn write_ne_bytes(self, dst: &mut [u8]) {
        dst[0] = self;
    }
}

impl MatElement for u16 {
    const ELEM_TYPE: ElementType = ElementType::U16;
    #[inline]
    fn write_ne_bytes(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_ne_bytes());
    }
}

impl MatElement for i16 {
    const ELEM_TYPE: ElementType = ElementType::I16;
    #[inline]
    fn write_ne_bytes(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_ne_bytes());
    }
}

impl MatElement for F16 {
    const ELEM_TYPE: ElementType = ElementType::F16;
    #[inline]
    fn write_ne_bytes(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_ne_bytes());
    }
}

impl MatElement for f32 {
    const ELEM_TYPE: ElementType = ElementType::F32;
    #[inline]
    fn write_ne_bytes(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_ne_bytes());
    }
}

struct StridedLayout3 {
    shape: (usize, usize, usize),
    strides: (usize, usize, usize),
    batch_stride: usize,
    total_elems: usize,
}

#[allow(clippy::too_many_arguments)]
fn validate_ndarray_layout<T: MatElement>(
    data_ptr: *const u8,
    data_len: usize,
    rows: i32,
    cols: i32,
    step: usize,
    channels: u8,
    elem_type: ElementType,
    layout: TensorLayout,
) -> Result<StridedLayout3> {
    if rows <= 0 || cols <= 0 || channels == 0 || data_len == 0 {
        return Err(RustCvError::InvalidDimensions(
            "ndarray view requires a non-empty matrix".to_string(),
        ));
    }
    if elem_type != T::ELEM_TYPE {
        return Err(RustCvError::UnsupportedFormat(format!(
            "ndarray element type mismatch: matrix holds {:?}, requested {:?}",
            elem_type,
            T::ELEM_TYPE
        )));
    }
    if !matches!(channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: channels,
        });
    }

    let elem_size = size_of::<T>();
    let elem_align = align_of::<T>();
    if !(data_ptr as usize).is_multiple_of(elem_align) {
        return Err(RustCvError::InvalidDimensions(format!(
            "matrix data pointer (0x{:x}) is not aligned to {elem_align} bytes for {:?}",
            data_ptr as usize,
            T::ELEM_TYPE
        )));
    }
    if !step.is_multiple_of(elem_size) {
        return Err(RustCvError::InvalidDimensions(format!(
            "matrix byte step ({step}) is not divisible by element size ({elem_size})"
        )));
    }

    let h = rows as usize;
    let w = cols as usize;
    let c = usize::from(channels);
    let packed_row_bytes = match layout {
        TensorLayout::Hwc => w.checked_mul(c).and_then(|v| v.checked_mul(elem_size)),
        TensorLayout::Chw => w.checked_mul(elem_size),
    }
    .ok_or_else(|| RustCvError::InvalidDimensions("ndarray row byte width overflow".to_string()))?;

    if step < packed_row_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "matrix step ({step}) is smaller than packed row width ({packed_row_bytes})"
        )));
    }

    let row_elems = step / elem_size;
    let plane_elems = h.checked_mul(row_elems).ok_or_else(|| {
        RustCvError::InvalidDimensions("ndarray plane stride overflow".to_string())
    })?;

    let (shape, strides, batch_stride, required_bytes) = match layout {
        TensorLayout::Hwc => {
            let req = (h - 1)
                .checked_mul(step)
                .and_then(|v| v.checked_add(packed_row_bytes))
                .ok_or_else(|| {
                    RustCvError::InvalidDimensions("ndarray HWC footprint overflow".to_string())
                })?;
            ((h, w, c), (row_elems, c, 1), plane_elems, req)
        }
        TensorLayout::Chw => {
            let plane_bytes = h.checked_mul(step).ok_or_else(|| {
                RustCvError::InvalidDimensions("ndarray CHW plane bytes overflow".to_string())
            })?;
            let req = (c - 1)
                .checked_mul(plane_bytes)
                .and_then(|base| (h - 1).checked_mul(step).and_then(|r| base.checked_add(r)))
                .and_then(|v| v.checked_add(packed_row_bytes))
                .ok_or_else(|| {
                    RustCvError::InvalidDimensions("ndarray CHW footprint overflow".to_string())
                })?;
            let batch = c.checked_mul(plane_elems).ok_or_else(|| {
                RustCvError::InvalidDimensions("ndarray CHW batch stride overflow".to_string())
            })?;
            ((c, h, w), (plane_elems, row_elems, 1), batch, req)
        }
    };

    // `ndarray` interprets element strides as signed `isize` values (e.g., `(stride as isize).abs()`
    // inside `ArrayViewMut::from_shape`), so every element stride must fit in `0..=isize::MAX`.
    if row_elems > isize::MAX as usize
        || plane_elems > isize::MAX as usize
        || batch_stride > isize::MAX as usize
    {
        return Err(RustCvError::InvalidDimensions(
            "ndarray element stride exceeds isize::MAX".to_string(),
        ));
    }

    if data_len < required_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "matrix buffer too small for ndarray view (got {data_len} bytes, need at least {required_bytes})"
        )));
    }

    Ok(StridedLayout3 {
        shape,
        strides,
        batch_stride,
        total_elems: required_bytes / elem_size,
    })
}

impl Mat {
    /// Borrow this [`Mat`] as a zero-copy 3D [`ndarray::ArrayView3`] respecting row `step` and
    /// [`TensorLayout`] (`(H, W, C)` for `Hwc`, `(C, H, W)` for `Chw`).
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::UnsupportedFormat`] if `T::ELEM_TYPE != self.elem_type`, or
    /// [`RustCvError::InvalidDimensions`] if `self` is empty, truncated, misaligned for `T`,
    /// or its byte `step` is not a multiple of `size_of::<T>()`.
    pub fn as_array_view3<T: MatElement>(&self) -> Result<ArrayView3<'_, T>> {
        let info = validate_ndarray_layout::<T>(
            self.data.as_ptr(),
            self.data.len(),
            self.rows,
            self.cols,
            self.step,
            self.channels,
            self.elem_type,
            self.layout,
        )?;
        // SAFETY: `validate_ndarray_layout` verified non-null aligned `self.data.as_ptr()`,
        // `total_elems * size_of::<T>() <= self.data.len()`, and `T` is a plain value type with
        // no invalid bit patterns.
        let typed =
            unsafe { slice::from_raw_parts(self.data.as_ptr().cast::<T>(), info.total_elems) };
        ArrayView3::from_shape(info.shape.strides(info.strides), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view3 error: {e}")))
    }

    /// Borrow this [`Mat`] as a zero-copy mutable 3D [`ndarray::ArrayViewMut3`] respecting row
    /// `step` and [`TensorLayout`] (`(H, W, C)` for `Hwc`, `(C, H, W)` for `Chw`).
    pub fn as_array_view_mut3<T: MatElement>(&mut self) -> Result<ArrayViewMut3<'_, T>> {
        let info = validate_ndarray_layout::<T>(
            self.data.as_ptr(),
            self.data.len(),
            self.rows,
            self.cols,
            self.step,
            self.channels,
            self.elem_type,
            self.layout,
        )?;
        // SAFETY: Same verified alignment, bounds, and valid-bit-pattern invariants as
        // `as_array_view3`, plus non-overlapping rows (`step >= packed_row_bytes`) and unique `&mut`.
        let typed = unsafe {
            slice::from_raw_parts_mut(self.data.as_mut_ptr().cast::<T>(), info.total_elems)
        };
        ArrayViewMut3::from_shape(info.shape.strides(info.strides), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view_mut3 error: {e}")))
    }

    /// Borrow this [`Mat`] as a zero-copy batched 4D [`ndarray::ArrayView4`] (`(1, H, W, C)` for
    /// `Hwc`, `(1, C, H, W)` for `Chw`) suitable for direct ONNX Runtime / inference input.
    pub fn as_array_view4<T: MatElement>(&self) -> Result<ArrayView4<'_, T>> {
        let info = validate_ndarray_layout::<T>(
            self.data.as_ptr(),
            self.data.len(),
            self.rows,
            self.cols,
            self.step,
            self.channels,
            self.elem_type,
            self.layout,
        )?;
        // SAFETY: Same verified invariants as `as_array_view3`.
        let typed =
            unsafe { slice::from_raw_parts(self.data.as_ptr().cast::<T>(), info.total_elems) };
        let shape4 = (1, info.shape.0, info.shape.1, info.shape.2);
        let strides4 = (
            info.batch_stride,
            info.strides.0,
            info.strides.1,
            info.strides.2,
        );
        ArrayView4::from_shape(shape4.strides(strides4), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view4 error: {e}")))
    }

    /// Borrow this [`Mat`] as a zero-copy mutable batched 4D [`ndarray::ArrayViewMut4`].
    pub fn as_array_view_mut4<T: MatElement>(&mut self) -> Result<ArrayViewMut4<'_, T>> {
        let info = validate_ndarray_layout::<T>(
            self.data.as_ptr(),
            self.data.len(),
            self.rows,
            self.cols,
            self.step,
            self.channels,
            self.elem_type,
            self.layout,
        )?;
        // SAFETY: Same verified invariants as `as_array_view_mut3`.
        let typed = unsafe {
            slice::from_raw_parts_mut(self.data.as_mut_ptr().cast::<T>(), info.total_elems)
        };
        let shape4 = (1, info.shape.0, info.shape.1, info.shape.2);
        let strides4 = (
            info.batch_stride,
            info.strides.0,
            info.strides.1,
            info.strides.2,
        );
        ArrayViewMut4::from_shape(shape4.strides(strides4), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view_mut4 error: {e}")))
    }

    /// Copy any 3D [`ndarray::ArrayView3`] (including non-contiguous or transposed views) into an
    /// owned tightly packed [`Mat`] with the specified [`TensorLayout`].
    ///
    /// - `TensorLayout::Hwc` interprets `view.dim()` as `(rows, cols, channels)`.
    /// - `TensorLayout::Chw` interprets `view.dim()` as `(channels, rows, cols)`.
    pub fn from_array_view3<T: MatElement>(
        view: ArrayView3<'_, T>,
        layout: TensorLayout,
    ) -> Result<Self> {
        let (d0, d1, d2) = view.dim();
        let (rows_u, cols_u, ch_u) = match layout {
            TensorLayout::Hwc => (d0, d1, d2),
            TensorLayout::Chw => (d1, d2, d0),
        };
        if rows_u == 0 || cols_u == 0 || rows_u > i32::MAX as usize || cols_u > i32::MAX as usize {
            return Err(RustCvError::InvalidDimensions(format!(
                "ndarray dimensions {rows_u}x{cols_u} must be in 1..=i32::MAX"
            )));
        }
        if !matches!(ch_u, 1 | 3 | 4) {
            return Err(RustCvError::UnsupportedChannels {
                expected: "1, 3, or 4".to_string(),
                actual: u8::try_from(ch_u).unwrap_or(u8::MAX),
            });
        }

        let elem_size = size_of::<T>();
        let mut out = Self::try_new_with_layout(
            rows_u as i32,
            cols_u as i32,
            ch_u as u8,
            T::ELEM_TYPE,
            layout,
        )?;
        match layout {
            TensorLayout::Hwc => {
                for r in 0..rows_u {
                    let row = out.row_bytes_mut(r as i32);
                    for x in 0..cols_u {
                        for c in 0..ch_u {
                            let off = (x * ch_u + c) * elem_size;
                            view[[r, x, c]].write_ne_bytes(&mut row[off..off + elem_size]);
                        }
                    }
                }
            }
            TensorLayout::Chw => {
                for c in 0..ch_u {
                    for r in 0..rows_u {
                        let row = out.try_plane_row_bytes_mut(c as u8, r as i32)?;
                        for x in 0..cols_u {
                            let off = x * elem_size;
                            view[[c, r, x]].write_ne_bytes(&mut row[off..off + elem_size]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

fn validate_array_view3_dims<T: MatElement>(
    view: ArrayView3<'_, T>,
    layout: TensorLayout,
) -> Result<(usize, usize, usize)> {
    let (d0, d1, d2) = view.dim();
    let (rows_u, cols_u, ch_u) = match layout {
        TensorLayout::Hwc => (d0, d1, d2),
        TensorLayout::Chw => (d1, d2, d0),
    };
    if rows_u == 0 || cols_u == 0 || rows_u > i32::MAX as usize || cols_u > i32::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "ndarray dimensions {rows_u}x{cols_u} must be in 1..=i32::MAX"
        )));
    }
    if !matches!(ch_u, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: u8::try_from(ch_u).unwrap_or(u8::MAX),
        });
    }
    Ok((rows_u, cols_u, ch_u))
}

impl AlignedMat {
    /// Borrow this [`AlignedMat`] as a zero-copy 3D [`ndarray::ArrayView3`] respecting row `step`
    /// and [`TensorLayout`] (`(H, W, C)` for `Hwc`, `(C, H, W)` for `Chw`).
    pub fn as_array_view3<T: MatElement>(&self) -> Result<ArrayView3<'_, T>> {
        let slice = self.as_slice();
        let info = validate_ndarray_layout::<T>(
            slice.as_ptr(),
            slice.len(),
            self.rows(),
            self.cols(),
            self.step(),
            self.channels(),
            self.elem_type(),
            self.layout(),
        )?;
        // SAFETY: `validate_ndarray_layout` verified non-null aligned pointer,
        // `total_elems * size_of::<T>() <= slice.len()`, and `T` has no invalid bit patterns.
        let typed = unsafe { slice::from_raw_parts(slice.as_ptr().cast::<T>(), info.total_elems) };
        ArrayView3::from_shape(info.shape.strides(info.strides), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view3 error: {e}")))
    }

    /// Borrow this [`AlignedMat`] as a zero-copy mutable 3D [`ndarray::ArrayViewMut3`] respecting
    /// row `step` and [`TensorLayout`] (`(H, W, C)` for `Hwc`, `(C, H, W)` for `Chw`).
    pub fn as_array_view_mut3<T: MatElement>(&mut self) -> Result<ArrayViewMut3<'_, T>> {
        let rows = self.rows();
        let cols = self.cols();
        let step = self.step();
        let channels = self.channels();
        let elem_type = self.elem_type();
        let layout = self.layout();
        let slice = self.as_mut_slice();
        let info = validate_ndarray_layout::<T>(
            slice.as_ptr(),
            slice.len(),
            rows,
            cols,
            step,
            channels,
            elem_type,
            layout,
        )?;
        // SAFETY: Same verified alignment, bounds, non-overlapping rows, and unique `&mut`.
        let typed =
            unsafe { slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), info.total_elems) };
        ArrayViewMut3::from_shape(info.shape.strides(info.strides), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view_mut3 error: {e}")))
    }

    /// Borrow this [`AlignedMat`] as a zero-copy batched 4D [`ndarray::ArrayView4`] (`(1, H, W, C)`
    /// for `Hwc`, `(1, C, H, W)` for `Chw`).
    pub fn as_array_view4<T: MatElement>(&self) -> Result<ArrayView4<'_, T>> {
        let slice = self.as_slice();
        let info = validate_ndarray_layout::<T>(
            slice.as_ptr(),
            slice.len(),
            self.rows(),
            self.cols(),
            self.step(),
            self.channels(),
            self.elem_type(),
            self.layout(),
        )?;
        // SAFETY: Same verified invariants as `as_array_view3`.
        let typed = unsafe { slice::from_raw_parts(slice.as_ptr().cast::<T>(), info.total_elems) };
        let shape4 = (1, info.shape.0, info.shape.1, info.shape.2);
        let strides4 = (
            info.batch_stride,
            info.strides.0,
            info.strides.1,
            info.strides.2,
        );
        ArrayView4::from_shape(shape4.strides(strides4), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view4 error: {e}")))
    }

    /// Borrow this [`AlignedMat`] as a zero-copy mutable batched 4D [`ndarray::ArrayViewMut4`].
    pub fn as_array_view_mut4<T: MatElement>(&mut self) -> Result<ArrayViewMut4<'_, T>> {
        let rows = self.rows();
        let cols = self.cols();
        let step = self.step();
        let channels = self.channels();
        let elem_type = self.elem_type();
        let layout = self.layout();
        let slice = self.as_mut_slice();
        let info = validate_ndarray_layout::<T>(
            slice.as_ptr(),
            slice.len(),
            rows,
            cols,
            step,
            channels,
            elem_type,
            layout,
        )?;
        // SAFETY: Same verified invariants as `as_array_view_mut3`.
        let typed =
            unsafe { slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), info.total_elems) };
        let shape4 = (1, info.shape.0, info.shape.1, info.shape.2);
        let strides4 = (
            info.batch_stride,
            info.strides.0,
            info.strides.1,
            info.strides.2,
        );
        ArrayViewMut4::from_shape(shape4.strides(strides4), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray view_mut4 error: {e}")))
    }

    /// Copy any 3D [`ndarray::ArrayView3`] (including non-contiguous or transposed views) into an
    /// owned [`AlignedMat`] with base-pointer alignment `base_align.max(size_of::<T>())` and
    /// row-stride alignment `row_align`.
    pub fn from_array_view3<T: MatElement>(
        view: ArrayView3<'_, T>,
        layout: TensorLayout,
        base_align: usize,
        row_align: usize,
    ) -> Result<Self> {
        let (rows_u, cols_u, ch_u) = validate_array_view3_dims(view, layout)?;
        let elem_size = size_of::<T>();
        let mut out = Self::try_new_aligned(
            rows_u as i32,
            cols_u as i32,
            ch_u as u8,
            T::ELEM_TYPE,
            layout,
            base_align,
            row_align,
        )?;
        match layout {
            TensorLayout::Hwc => {
                for r in 0..rows_u {
                    let row = out.try_row_bytes_mut(r as i32)?;
                    for x in 0..cols_u {
                        for c in 0..ch_u {
                            let off = (x * ch_u + c) * elem_size;
                            view[[r, x, c]].write_ne_bytes(&mut row[off..off + elem_size]);
                        }
                    }
                }
            }
            TensorLayout::Chw => {
                for c in 0..ch_u {
                    for r in 0..rows_u {
                        let row = out.try_plane_row_bytes_mut(c as u8, r as i32)?;
                        for x in 0..cols_u {
                            let off = x * elem_size;
                            view[[c, r, x]].write_ne_bytes(&mut row[off..off + elem_size]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

impl<'a> MatView<'a> {
    /// Borrow this zero-copy ROI [`MatView`] as a 3D [`ndarray::ArrayView3`] with shape `(H, W, C)`
    /// respecting the parent matrix's row `step`.
    pub fn as_array_view3<T: MatElement>(&self) -> Result<ArrayView3<'a, T>> {
        let raw = self.raw_data();
        let info = validate_ndarray_layout::<T>(
            raw.as_ptr(),
            raw.len(),
            self.rows(),
            self.cols(),
            self.step(),
            self.channels(),
            self.elem_type(),
            TensorLayout::Hwc,
        )?;
        // SAFETY: Verified alignment, bounds, and plain-value invariants over lifetime `'a`.
        let typed = unsafe { slice::from_raw_parts(raw.as_ptr().cast::<T>(), info.total_elems) };
        ArrayView3::from_shape(info.shape.strides(info.strides), typed)
            .map_err(|e| RustCvError::InvalidDimensions(format!("ndarray ROI view3 error: {e}")))
    }
}

impl<'a> MatViewMut<'a> {
    /// Borrow this mutable zero-copy ROI [`MatViewMut`] as a 3D [`ndarray::ArrayViewMut3`] with
    /// shape `(H, W, C)` respecting the parent matrix's row `step`.
    pub fn as_array_view_mut3<T: MatElement>(&mut self) -> Result<ArrayViewMut3<'_, T>> {
        let rows = self.rows();
        let cols = self.cols();
        let step = self.step();
        let channels = self.channels();
        let elem_type = self.elem_type();
        let raw = self.raw_data_mut();
        let info = validate_ndarray_layout::<T>(
            raw.as_ptr(),
            raw.len(),
            rows,
            cols,
            step,
            channels,
            elem_type,
            TensorLayout::Hwc,
        )?;
        // SAFETY: Verified alignment, bounds, non-overlapping rows, and unique `&mut`.
        let typed =
            unsafe { slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<T>(), info.total_elems) };
        ArrayViewMut3::from_shape(info.shape.strides(info.strides), typed).map_err(|e| {
            RustCvError::InvalidDimensions(format!("ndarray ROI view_mut3 error: {e}"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::aligned::SIMD_ALIGN;
    use crate::core::types::Rect;

    #[test]
    fn ndarray_views_respect_hwc_chw_strides_mutation_and_all_element_types() {
        // 1. Strided 64B-aligned CHW F32 -> 3D (C, H, W) and 4D (1, C, H, W)
        // (`Vec<u8>` may legitimately be 1-byte aligned under Miri.)
        let mut chw =
            Mat::try_new_aligned(5, 7, 3, ElementType::F32, TensorLayout::Chw, SIMD_ALIGN).unwrap();
        assert_eq!(chw.step, 64);
        let base_ptr = chw.data.as_ptr().cast::<f32>();

        if cfg!(not(miri))
            || (chw.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
        {
            {
                let mut v3 = chw.as_array_view_mut3::<f32>().unwrap();
                assert_eq!(v3.dim(), (3, 5, 7));
                assert_eq!(v3.as_ptr(), base_ptr);
                for c in 0..3 {
                    for r in 0..5 {
                        for x in 0..7 {
                            v3[[c, r, x]] = (c as f32) * 100.0 + (r as f32) * 10.0 + (x as f32);
                        }
                    }
                }
            }

            let v4 = chw.as_array_view4::<f32>().unwrap();
            assert_eq!(v4.dim(), (1, 3, 5, 7));
            assert_eq!(v4.as_ptr(), base_ptr);
            assert_eq!(v4[[0, 2, 4, 6]], 246.0);
            assert_eq!(v4[[0, 1, 3, 2]], 132.0);

            // Round-trip `from_array_view3`
            let imported =
                Mat::from_array_view3(chw.as_array_view3::<f32>().unwrap(), TensorLayout::Chw)
                    .unwrap();
            assert_eq!(imported.step, 7 * 4);
            let row = imported.try_plane_row_bytes(2, 4).unwrap();
            assert_eq!(
                f32::from_ne_bytes(row[6 * 4..7 * 4].try_into().unwrap()),
                246.0
            );
            if cfg!(not(miri))
                || (imported.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
            {
                assert_eq!(imported.as_array_view3::<f32>().unwrap()[[2, 4, 6]], 246.0);
            } else {
                assert!(matches!(
                    imported.as_array_view3::<f32>(),
                    Err(RustCvError::InvalidDimensions(_))
                ));
            }
        } else {
            assert!(matches!(
                chw.as_array_view_mut3::<f32>(),
                Err(RustCvError::InvalidDimensions(_))
            ));
            assert!(matches!(
                chw.as_array_view4::<f32>(),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        // 2. Strided HWC U8 + zero-copy ROI MatView / MatViewMut
        let mut hwc =
            Mat::try_new_aligned(8, 10, 3, ElementType::U8, TensorLayout::Hwc, 64).unwrap();
        {
            let mut v = hwc.as_array_view_mut3::<u8>().unwrap();
            assert_eq!(v.dim(), (8, 10, 3));
            for r in 0..8 {
                for x in 0..10 {
                    v[[r, x, 0]] = r as u8;
                    v[[r, x, 1]] = x as u8;
                    v[[r, x, 2]] = (r + x) as u8;
                }
            }
        }
        {
            let mut roi = hwc.roi_mut(Rect::new(2, 3, 4, 3)).unwrap();
            let mut rv = roi.as_array_view_mut3::<u8>().unwrap();
            assert_eq!(rv.dim(), (3, 4, 3));
            assert_eq!(rv[[0, 0, 0]], 3);
            assert_eq!(rv[[0, 0, 1]], 2);
            rv[[2, 3, 2]] = 250;
        }
        let roi_ro = hwc.roi(Rect::new(2, 3, 4, 3)).unwrap();
        assert_eq!(roi_ro.as_array_view3::<u8>().unwrap()[[2, 3, 2]], 250);
        assert_eq!(hwc.as_array_view3::<u8>().unwrap()[[5, 5, 2]], 250);

        // 3. F16, I16, U16 support
        let mut f16_mat = Mat::try_new_chw(3, 4, 3, ElementType::F16).unwrap();
        if cfg!(not(miri))
            || (f16_mat.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<F16>())
        {
            f16_mat.as_array_view_mut3::<F16>().unwrap()[[1, 2, 3]] = F16::from_f32(3.5);
            assert_eq!(
                f16_mat.as_array_view4::<F16>().unwrap()[[0, 1, 2, 3]].to_f32(),
                3.5
            );
        } else {
            assert!(matches!(
                f16_mat.as_array_view_mut3::<F16>(),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        let mut i16_mat = Mat::try_new_with_type(2, 3, 1, ElementType::I16).unwrap();
        if cfg!(not(miri))
            || (i16_mat.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<i16>())
        {
            i16_mat.as_array_view_mut4::<i16>().unwrap()[[0, 1, 2, 0]] = -1234;
            assert_eq!(i16_mat.at_i16(1, 2), Some(-1234));
        } else {
            assert!(matches!(
                i16_mat.as_array_view_mut4::<i16>(),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        let mut u16_mat = Mat::try_new_with_type(2, 3, 1, ElementType::U16).unwrap();
        if cfg!(not(miri))
            || (u16_mat.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<u16>())
        {
            u16_mat.as_array_view_mut3::<u16>().unwrap()[[1, 2, 0]] = 54321;
            assert_eq!(u16_mat.at_u16(1, 2), Some(54321));
        } else {
            assert!(matches!(
                u16_mat.as_array_view_mut3::<u16>(),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }
    }

    #[test]
    fn ndarray_views_reject_type_mismatch_empty_bad_step_and_misalignment() {
        let u8_mat = Mat::try_new(4, 4, 3).unwrap();
        assert!(matches!(
            u8_mat.as_array_view3::<f32>(),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            Mat::empty().as_array_view3::<u8>(),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Odd byte step on F32 rejected cleanly
        let bad_step = Mat {
            data: vec![0u8; 64],
            rows: 2,
            cols: 2,
            step: 10,
            channels: 1,
            elem_type: ElementType::F32,
            color_space: crate::core::mat::ColorSpace::Srgb,
            color_range: crate::core::mat::ColorRange::Full,
            layout: TensorLayout::Hwc,
        };
        assert!(matches!(
            bad_step.as_array_view3::<f32>(),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Craft a strictly misaligned (odd-address) `MatView` slice for `U16` (align = 2).
        #[repr(align(4))]
        struct Aligned32([u8; 32]);
        let aligned_bytes = Aligned32([0u8; 32]);
        let unaligned_view =
            MatView::from_validated_slice(&aligned_bytes.0[1..], 2, 2, 4, 1, ElementType::U16);
        assert!(matches!(
            unaligned_view.as_array_view3::<u16>(),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Strides exceeding `isize::MAX` (reachable on 1-row `Mat::from_raw_parts`!) must return
        // `Err` cleanly rather than panicking inside `ndarray`'s signed stride handling.
        let mut huge_step = Mat::from_raw_parts(
            vec![0u8; 4],
            1,
            1,
            (isize::MAX as usize) + 1,
            1,
            ElementType::U8,
        )
        .unwrap();
        assert!(matches!(
            huge_step.as_array_view3::<u8>(),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            huge_step.as_array_view_mut3::<u8>(),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            huge_step.as_array_view4::<u8>(),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            huge_step.as_array_view_mut4::<u8>(),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Multi-row CHW where `batch_stride = c * h * row_elems > isize::MAX` also rejected cleanly
        let huge_chw_batch = Mat {
            data: vec![0u8; 4],
            rows: 1,
            cols: 1,
            step: (isize::MAX as usize) / 2 + 1,
            channels: 3,
            elem_type: ElementType::U8,
            color_space: crate::core::mat::ColorSpace::Srgb,
            color_range: crate::core::mat::ColorRange::Full,
            layout: TensorLayout::Chw,
        };
        assert!(matches!(
            huge_chw_batch.as_array_view4::<u8>(),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }
}
