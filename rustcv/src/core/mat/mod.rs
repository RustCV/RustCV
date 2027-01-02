//! Multi-type, stride-aware image matrix ([`Mat`]) and zero-copy ROI views
//! ([`MatView`] / [`MatViewMut`]).
//!
//! ## Memory Layout
//!
//! Pixel storage supports both row-major channel-interleaved ([`TensorLayout::Hwc`], default)
//! and planar channel-first ([`TensorLayout::Chw`]) layouts. In `Hwc`, row `r` begins at byte
//! offset `r * step` and spans `cols * channels * elem_type.byte_size()` active bytes; in `Chw`,
//! channel plane `c` begins at `c * rows * step` and each plane row spans
//! `cols * elem_type.byte_size()` active bytes. When `step > row_byte_width()`, the trailing bytes
//! on each row are alignment padding (common in hardware DMA / V4L2 / CoreVideo / Media
//! Foundation / 64-byte SIMD buffers) and must never be interpreted as pixel data.
//!
//! ## Zero-Panic & Overflow Defense
//!
//! Every allocation and index computation uses `checked_mul` / `checked_add`, enforces
//! Rust's `isize::MAX` slice-length ceiling, and allocates via `Vec::try_reserve_exact` so
//! malformed or untrusted dimensions return [`RustCvError`] instead of panicking or aborting.

mod scratch;
mod types;
mod view;

#[cfg(test)]
mod tests;

use std::fmt;

use crate::core::aligned::{AlignedBuf, AlignedMat};
use crate::core::f16::F16;
use crate::error::{Result, RustCvError};

pub use scratch::ScratchBuf;
pub use types::{ColorRange, ColorSpace, ElementType, TensorLayout};
pub use view::{MatView, MatViewMut};

/// Validate matrix dimensions, channel count, layout, and byte-size arithmetic.
///
/// In addition to preventing `usize` multiplication overflow, we explicitly reject any
/// total byte size exceeding `isize::MAX` because Rust's `Vec` / slice invariants forbid
/// single allocations larger than `isize::MAX` bytes (which would otherwise panic inside
/// `RawVec` with `capacity overflow` on 64-bit targets for e.g. `i32::MAX * i32::MAX * 4`).
pub(crate) fn validate_mat_params_with_layout(
    rows: i32,
    cols: i32,
    channels: u8,
    elem_type: ElementType,
    layout: TensorLayout,
) -> Result<(usize, usize)> {
    if rows < 0 || cols < 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "negative dimensions are not allowed: {}x{}",
            cols, rows
        )));
    }
    if !matches!(channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: channels,
        });
    }
    let (step, total_bytes) = match layout {
        TensorLayout::Hwc => {
            let pixel_bytes = (channels as usize)
                .checked_mul(elem_type.byte_size())
                .ok_or_else(|| {
                    RustCvError::InvalidDimensions("pixel byte size overflow".to_string())
                })?;
            let step = (cols as usize)
                .checked_mul(pixel_bytes)
                .ok_or_else(|| RustCvError::InvalidDimensions("row stride overflow".to_string()))?;
            let total = (rows as usize).checked_mul(step).ok_or_else(|| {
                RustCvError::InvalidDimensions("matrix byte size overflow".to_string())
            })?;
            (step, total)
        }
        TensorLayout::Chw => {
            let step = (cols as usize)
                .checked_mul(elem_type.byte_size())
                .ok_or_else(|| RustCvError::InvalidDimensions("row stride overflow".to_string()))?;
            let plane = (rows as usize).checked_mul(step).ok_or_else(|| {
                RustCvError::InvalidDimensions("plane byte size overflow".to_string())
            })?;
            let total = (channels as usize).checked_mul(plane).ok_or_else(|| {
                RustCvError::InvalidDimensions("matrix byte size overflow".to_string())
            })?;
            (step, total)
        }
    };
    if total_bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "matrix byte size {} exceeds address space limit",
            total_bytes
        )));
    }
    Ok((step, total_bytes))
}

/// Validate matrix dimensions, channel count, layout, and row-stride alignment.
pub(crate) fn validate_mat_params_aligned(
    rows: i32,
    cols: i32,
    channels: u8,
    elem_type: ElementType,
    layout: TensorLayout,
    row_align: usize,
) -> Result<(usize, usize)> {
    if !row_align.is_power_of_two() || row_align > isize::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "row alignment must be a power of two <= isize::MAX, got {row_align}"
        )));
    }
    let (packed_row, _) = validate_mat_params_with_layout(rows, cols, channels, elem_type, layout)?;
    let step = if packed_row == 0 {
        0
    } else {
        packed_row
            .checked_next_multiple_of(row_align)
            .ok_or_else(|| {
                RustCvError::InvalidDimensions("aligned row stride overflow".to_string())
            })?
    };
    let total_bytes = match layout {
        TensorLayout::Hwc => (rows as usize).checked_mul(step).ok_or_else(|| {
            RustCvError::InvalidDimensions("aligned matrix byte size overflow".to_string())
        })?,
        TensorLayout::Chw => (rows as usize)
            .checked_mul(step)
            .and_then(|plane| plane.checked_mul(channels as usize))
            .ok_or_else(|| {
                RustCvError::InvalidDimensions(
                    "aligned planar matrix byte size overflow".to_string(),
                )
            })?,
    };
    if total_bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "aligned matrix byte size {} exceeds address space limit",
            total_bytes
        )));
    }
    Ok((step, total_bytes))
}

/// OpenCV-compatible owned image matrix with stride, multi-type, layout, and colorimetry support.
#[derive(Clone)]
pub struct Mat {
    /// Raw backing byte buffer in [`Self::layout`] order (`Hwc` or `Chw`).
    pub data: Vec<u8>,
    /// Image height in pixels (number of rows).
    pub rows: i32,
    /// Image width in pixels (number of columns).
    pub cols: i32,
    /// Bytes per row (stride). For tightly packed `Hwc`, `step == cols * channels * elem_type.byte_size()`;
    /// for tightly packed `Chw`, `step == cols * elem_type.byte_size()`.
    pub step: usize,
    /// Number of channels (`1`, `3`, or `4`; `0` for an empty matrix).
    pub channels: u8,
    /// Primitive scalar type stored for each channel element (`U8`, `U16`, `I16`, `F16`, or `F32`).
    pub elem_type: ElementType,
    /// Color space associated with the pixel values.
    pub color_space: ColorSpace,
    /// Quantization dynamic range associated with the pixel values.
    pub color_range: ColorRange,
    /// Channel memory layout (`Hwc` interleaved or `Chw` planar).
    pub layout: TensorLayout,
}

impl Default for Mat {
    fn default() -> Self {
        Self::empty()
    }
}

impl Mat {
    /// Fallible constructor creating a zero-initialized `U8` matrix with overflow & bounds checks.
    pub fn try_new(rows: i32, cols: i32, channels: u8) -> Result<Self> {
        Self::try_new_with_type(rows, cols, channels, ElementType::U8)
    }

    /// Fallible constructor creating a zero-initialized typed matrix (`U8`, `U16`, `I16`, `F16`, or `F32`).
    pub fn try_new_with_type(
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
    ) -> Result<Self> {
        Self::try_new_with_layout(rows, cols, channels, elem_type, TensorLayout::Hwc)
    }

    /// Fallible constructor creating a zero-initialized planar (`CHW`) matrix (`[C, H, W]`).
    pub fn try_new_chw(rows: i32, cols: i32, channels: u8, elem_type: ElementType) -> Result<Self> {
        Self::try_new_with_layout(rows, cols, channels, elem_type, TensorLayout::Chw)
    }

    /// Fallible constructor creating a zero-initialized matrix with explicit [`TensorLayout`].
    pub fn try_new_with_layout(
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<Self> {
        let (step, size) =
            validate_mat_params_with_layout(rows, cols, channels, elem_type, layout)?;
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to allocate {} bytes for {}x{} Mat",
                size, cols, rows
            ))
        })?;
        data.resize(size, 0);
        Ok(Self {
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            layout,
        })
    }

    /// Fallible constructor creating a zero-initialized matrix whose row stride (`step`) is
    /// rounded up to a multiple of `row_align` bytes (must be a power of two, e.g. `64`).
    ///
    /// # Alignment Contract (Row-Stride Only)
    ///
    /// Because [`Mat::data`] is backed by `Vec<u8>`, the global allocator only receives a 1-byte
    /// alignment `Layout`. This constructor therefore guarantees **row-stride (`step`) alignment
    /// only** (`step % row_align == 0`), **not** base-pointer alignment (`data.as_ptr()`).
    /// Callers requiring guaranteed base-pointer alignment (e.g., [`crate::SIMD_ALIGN`],
    /// [`crate::PAGE_ALIGN`], or `elem_type.byte_size()` on 1-byte-exact allocators such as
    /// `lol_alloc` on `wasm32`) should use [`AlignedMat`], [`crate::AlignedMatPool`], or
    /// [`AlignedBuf`].
    pub fn try_new_aligned(
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        row_align: usize,
    ) -> Result<Self> {
        let (step, size) =
            validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to allocate {} bytes for {}x{} aligned Mat",
                size, cols, rows
            ))
        })?;
        data.resize(size, 0);
        Ok(Self {
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            layout,
        })
    }

    /// Create a zero-initialized `U8` matrix.
    ///
    /// Returns [`Mat::empty()`] instead of panicking if dimensions are negative,
    /// channels are unsupported, or byte size overflows. Prefer [`Mat::try_new`]
    /// when you want explicit [`RustCvError`] reporting.
    pub fn new(rows: i32, cols: i32, channels: u8) -> Self {
        Self::try_new(rows, cols, channels).unwrap_or_else(|_| Self::empty())
    }

    /// Create a zero-initialized typed matrix (`U8`, `U16`, `I16`, `F16`, or `F32`).
    ///
    /// Returns [`Mat::empty()`] on invalid dimensions or overflow.
    pub fn new_with_type(rows: i32, cols: i32, channels: u8, elem_type: ElementType) -> Self {
        Self::try_new_with_type(rows, cols, channels, elem_type).unwrap_or_else(|_| Self::empty())
    }

    /// Construct a `Mat` from an existing byte buffer, validating stride and buffer length.
    pub fn from_raw_parts(
        data: Vec<u8>,
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
    ) -> Result<Self> {
        Self::from_raw_parts_with_layout(
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            TensorLayout::Hwc,
        )
    }

    /// Construct a `Mat` from an existing byte buffer with explicit [`TensorLayout`].
    pub fn from_raw_parts_with_layout(
        data: Vec<u8>,
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<Self> {
        let (packed_row, _) =
            validate_mat_params_with_layout(rows, cols, channels, elem_type, layout)?;
        if rows > 0 && cols > 0 {
            if step < packed_row {
                return Err(RustCvError::InvalidDimensions(format!(
                    "step ({}) is smaller than packed row bytes ({})",
                    step, packed_row
                )));
            }
            let min_bytes = match layout {
                TensorLayout::Hwc => ((rows as usize) - 1)
                    .checked_mul(step)
                    .and_then(|v| v.checked_add(packed_row))
                    .ok_or_else(|| {
                        RustCvError::InvalidDimensions("strided buffer size overflow".to_string())
                    })?,
                TensorLayout::Chw => (rows as usize)
                    .checked_mul(step)
                    .and_then(|plane| plane.checked_mul(channels as usize))
                    .ok_or_else(|| {
                        RustCvError::InvalidDimensions(
                            "strided planar buffer size overflow".to_string(),
                        )
                    })?,
            };
            if data.len() < min_bytes {
                return Err(RustCvError::InvalidDimensions(format!(
                    "buffer too small: got {} bytes, need at least {}",
                    data.len(),
                    min_bytes
                )));
            }
        }
        Ok(Self {
            data,
            rows,
            cols,
            step,
            channels,
            elem_type,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            layout,
        })
    }

    /// Create an empty `Mat` (commonly used as a reusable output buffer).
    pub fn empty() -> Self {
        Self {
            data: Vec::new(),
            rows: 0,
            cols: 0,
            step: 0,
            channels: 0,
            elem_type: ElementType::U8,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            layout: TensorLayout::Hwc,
        }
    }

    /// Reconfigure and resize this `Mat` in-place to tightly packed `Hwc` dimensions,
    /// reusing the existing `Vec<u8>` allocation whenever capacity suffices.
    ///
    /// Resets [`Self::color_space`], [`Self::color_range`], and [`Self::layout`] to their defaults
    /// (`ColorSpace::Srgb`, `ColorRange::Full`, `TensorLayout::Hwc`) so reused destination matrices
    /// never carry stale metadata across unrelated operations.
    pub fn ensure_size(
        &mut self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
    ) -> Result<()> {
        self.ensure_size_with_layout(rows, cols, channels, elem_type, TensorLayout::Hwc)
    }

    /// Reconfigure and resize this `Mat` in-place with an explicit [`TensorLayout`],
    /// reusing the existing `Vec<u8>` allocation whenever capacity suffices.
    pub fn ensure_size_with_layout(
        &mut self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<()> {
        self.ensure_size_aligned(rows, cols, channels, elem_type, layout, 1)
    }

    /// Reconfigure and resize this `Mat` in-place with an explicit [`TensorLayout`] and
    /// power-of-two `row_align` stride alignment, reusing existing capacity whenever possible.
    ///
    /// # Alignment Contract (Row-Stride Only)
    ///
    /// Because [`Mat::data`] is backed by `Vec<u8>`, this method guarantees **row-stride (`step`)
    /// alignment only**, **not** base-pointer alignment (`data.as_ptr()`). Callers requiring
    /// guaranteed base-pointer alignment should use [`AlignedMat::try_resize_aligned`] or
    /// [`crate::AlignedMatPool`].
    pub fn ensure_size_aligned(
        &mut self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        row_align: usize,
    ) -> Result<()> {
        let (step, size) =
            validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;
        if size > self.data.capacity() {
            let additional = size - self.data.len();
            self.data.try_reserve_exact(additional).map_err(|_| {
                RustCvError::MemoryLimitExceeded(format!(
                    "failed to allocate {} bytes for {}x{} Mat",
                    size, cols, rows
                ))
            })?;
        }
        if self.data.len() != size {
            self.data.resize(size, 0);
        }
        self.rows = rows;
        self.cols = cols;
        self.step = step;
        self.channels = channels;
        self.elem_type = elem_type;
        self.color_space = ColorSpace::default();
        self.color_range = ColorRange::default();
        self.layout = layout;
        Ok(())
    }

    /// Returns `true` if [`Self::data`]'s base pointer is aligned to `align` bytes.
    ///
    /// Returns `false` if `align` is zero, not a power of two, or exceeds `isize::MAX`.
    pub fn has_pointer_alignment(&self, align: usize) -> bool {
        if !align.is_power_of_two() || align > isize::MAX as usize {
            return false;
        }
        (self.data.as_ptr() as usize).is_multiple_of(align)
    }

    /// Copy this [`Mat`] into an [`AlignedMat`] whose base pointer is aligned to at least
    /// `base_align.max(self.elem_type.byte_size())` and whose row stride (`step`) is rounded up
    /// to `row_align` bytes.
    pub fn to_aligned_mat(&self, base_align: usize, row_align: usize) -> Result<AlignedMat> {
        AlignedMat::from_mat(self, base_align, row_align)
    }

    /// Construct a [`Mat`] by copying bytes from an [`AlignedBuf`], validating dimensions, stride,
    /// and buffer length.
    ///
    /// Note that the resulting [`Mat`] stores its copy in a standard `Vec<u8>` (1-byte allocator
    /// `Layout`). To retain guaranteed base-pointer alignment without copying, use
    /// [`AlignedMat::from_buf`] instead.
    pub fn from_aligned_buf(
        buf: &AlignedBuf,
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<Self> {
        let (packed_row, _) =
            validate_mat_params_with_layout(rows, cols, channels, elem_type, layout)?;
        if rows > 0 && cols > 0 {
            if step < packed_row {
                return Err(RustCvError::InvalidDimensions(format!(
                    "step ({step}) is smaller than packed row bytes ({packed_row})"
                )));
            }
            let min_bytes = match layout {
                TensorLayout::Hwc => ((rows as usize) - 1)
                    .checked_mul(step)
                    .and_then(|v| v.checked_add(packed_row))
                    .ok_or_else(|| {
                        RustCvError::InvalidDimensions("strided buffer size overflow".to_string())
                    })?,
                TensorLayout::Chw => (rows as usize)
                    .checked_mul(step)
                    .and_then(|plane| plane.checked_mul(channels as usize))
                    .ok_or_else(|| {
                        RustCvError::InvalidDimensions(
                            "strided planar buffer size overflow".to_string(),
                        )
                    })?,
            };
            if buf.len() < min_bytes {
                return Err(RustCvError::InvalidDimensions(format!(
                    "AlignedBuf too small: got {} bytes, need at least {min_bytes}",
                    buf.len()
                )));
            }
        }
        let mut data = Vec::new();
        data.try_reserve_exact(buf.len()).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to allocate {} bytes for Mat::from_aligned_buf",
                buf.len()
            ))
        })?;
        data.extend_from_slice(buf.as_slice());
        Self::from_raw_parts_with_layout(data, rows, cols, step, channels, elem_type, layout)
    }

    /// Bytes occupied by one channel plane (`rows * step`) for [`TensorLayout::Chw`] matrices,
    /// or `0` for empty or [`TensorLayout::Hwc`] matrices.
    pub fn plane_bytes(&self) -> usize {
        if self.layout != TensorLayout::Chw || self.is_empty() {
            return 0;
        }
        (self.rows as usize).saturating_mul(self.step)
    }

    /// Fallible read-only access to the contiguous byte plane of `channel` in a `CHW` matrix.
    pub fn try_plane_bytes(&self, channel: u8) -> Result<&[u8]> {
        let (start, end) = self.plane_byte_range(channel)?;
        self.data.get(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {} byte range {}..{} exceeds buffer length {}",
                channel,
                start,
                end,
                self.data.len()
            ))
        })
    }

    /// Fallible mutable access to the contiguous byte plane of `channel` in a `CHW` matrix.
    pub fn try_plane_bytes_mut(&mut self, channel: u8) -> Result<&mut [u8]> {
        let (start, end) = self.plane_byte_range(channel)?;
        let len = self.data.len();
        self.data.get_mut(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {} byte range {}..{} exceeds buffer length {}",
                channel, start, end, len
            ))
        })
    }

    /// Fallible read-only access to active bytes of `row` in `channel` of a `CHW` matrix.
    pub fn try_plane_row_bytes(&self, channel: u8, row: i32) -> Result<&[u8]> {
        let (start, end) = self.plane_row_byte_range(channel, row)?;
        self.data.get(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {} row {} byte range {}..{} exceeds buffer length {}",
                channel,
                row,
                start,
                end,
                self.data.len()
            ))
        })
    }

    /// Fallible mutable access to active bytes of `row` in `channel` of a `CHW` matrix.
    pub fn try_plane_row_bytes_mut(&mut self, channel: u8, row: i32) -> Result<&mut [u8]> {
        let (start, end) = self.plane_row_byte_range(channel, row)?;
        let len = self.data.len();
        self.data.get_mut(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {} row {} byte range {}..{} exceeds buffer length {}",
                channel, row, start, end, len
            ))
        })
    }

    /// Validate that this matrix uses [`TensorLayout::Hwc`].
    pub fn validate_hwc(&self, op: &str) -> Result<()> {
        if self.layout != TensorLayout::Hwc {
            return Err(RustCvError::UnsupportedFormat(format!(
                "{op} requires TensorLayout::Hwc, got {:?}",
                self.layout
            )));
        }
        Ok(())
    }

    /// Returns `true` if the matrix has no pixels.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() || self.rows <= 0 || self.cols <= 0 || self.channels == 0
    }

    /// Bytes per pixel (`channels * elem_type.byte_size()`).
    pub fn pixel_bytes(&self) -> usize {
        (self.channels as usize).saturating_mul(self.elem_type.byte_size())
    }

    /// Active (non-padded) bytes per row: `cols * channels * elem_size` for `Hwc`,
    /// or `cols * elem_size` for planar `Chw`.
    pub fn row_byte_width(&self) -> usize {
        if self.cols <= 0 {
            return 0;
        }
        match self.layout {
            TensorLayout::Hwc => (self.cols as usize).saturating_mul(self.pixel_bytes()),
            TensorLayout::Chw => (self.cols as usize).saturating_mul(self.elem_type.byte_size()),
        }
    }

    /// Returns `true` if rows are tightly packed without trailing stride padding.
    pub fn is_continuous(&self) -> bool {
        self.step == self.row_byte_width()
    }

    /// Fallible read-only access to the active bytes of `row` (excluding trailing stride padding).
    pub fn try_row_bytes(&self, row: i32) -> Result<&[u8]> {
        let (start, end) = self.row_byte_range(row)?;
        self.data.get(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "row {} byte range {}..{} exceeds buffer length {}",
                row,
                start,
                end,
                self.data.len()
            ))
        })
    }

    /// Fallible mutable access to the active bytes of `row` (excluding trailing stride padding).
    pub fn try_row_bytes_mut(&mut self, row: i32) -> Result<&mut [u8]> {
        let (start, end) = self.row_byte_range(row)?;
        let len = self.data.len();
        self.data.get_mut(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "row {} byte range {}..{} exceeds buffer length {}",
                row, start, end, len
            ))
        })
    }

    /// Zero-panic read-only access to the active bytes of `row` (returns `&[]` if out of bounds).
    pub fn row_bytes(&self, row: i32) -> &[u8] {
        self.try_row_bytes(row).unwrap_or(&[])
    }

    /// Zero-panic mutable access to the active bytes of `row` (returns `&mut []` if out of bounds).
    pub fn row_bytes_mut(&mut self, row: i32) -> &mut [u8] {
        self.try_row_bytes_mut(row).unwrap_or(&mut [])
    }

    /// Bounds-checked BGR pixel read for `U8` 3- or 4-channel images.
    pub fn at_bgr(&self, row: i32, col: i32) -> Option<[u8; 3]> {
        if self.elem_type != ElementType::U8 || self.channels < 3 {
            return None;
        }
        if col < 0 || col >= self.cols {
            return None;
        }
        let r = self.try_row_bytes(row).ok()?;
        let off = (col as usize).checked_mul(self.channels as usize)?;
        let px = r.get(off..off.checked_add(3)?)?;
        Some([px[0], px[1], px[2]])
    }

    /// Bounds-checked mutable BGR pixel slice (`[B, G, R]`) for `U8` 3- or 4-channel images.
    pub fn at_bgr_mut(&mut self, row: i32, col: i32) -> Option<&mut [u8]> {
        if self.elem_type != ElementType::U8 || self.channels < 3 {
            return None;
        }
        if col < 0 || col >= self.cols {
            return None;
        }
        let channels = self.channels as usize;
        let off = (col as usize).checked_mul(channels)?;
        let end = off.checked_add(3)?;
        let r = self.try_row_bytes_mut(row).ok()?;
        r.get_mut(off..end)
    }

    /// Bounds-checked `u16` pixel read for single-channel `U16` images (native endian).
    pub fn at_u16(&self, row: i32, col: i32) -> Option<u16> {
        if self.elem_type != ElementType::U16 || self.channels != 1 {
            return None;
        }
        if col < 0 || col >= self.cols {
            return None;
        }
        let r = self.try_row_bytes(row).ok()?;
        let off = (col as usize).checked_mul(2)?;
        let bytes = r.get(off..off.checked_add(2)?)?;
        Some(u16::from_ne_bytes([bytes[0], bytes[1]]))
    }

    /// Bounds-checked `i16` pixel read for single-channel `I16` images (native endian).
    pub fn at_i16(&self, row: i32, col: i32) -> Option<i16> {
        if self.elem_type != ElementType::I16 || self.channels != 1 {
            return None;
        }
        if col < 0 || col >= self.cols {
            return None;
        }
        let r = self.try_row_bytes(row).ok()?;
        let off = (col as usize).checked_mul(2)?;
        let bytes = r.get(off..off.checked_add(2)?)?;
        Some(i16::from_ne_bytes([bytes[0], bytes[1]]))
    }

    /// Bounds-checked `i16` pixel write for single-channel `I16` images (native endian).
    ///
    /// Returns `true` if the pixel was written, or `false` if out of bounds or mismatched type.
    pub fn set_i16(&mut self, row: i32, col: i32, value: i16) -> bool {
        if self.elem_type != ElementType::I16 || self.channels != 1 {
            return false;
        }
        if col < 0 || col >= self.cols {
            return false;
        }
        let Some(off) = (col as usize).checked_mul(2) else {
            return false;
        };
        let Some(end) = off.checked_add(2) else {
            return false;
        };
        let Ok(r) = self.try_row_bytes_mut(row) else {
            return false;
        };
        let Some(dst) = r.get_mut(off..end) else {
            return false;
        };
        dst.copy_from_slice(&value.to_ne_bytes());
        true
    }

    /// Bounds-checked [`F16`] pixel read for single-channel `F16` images (native endian).
    pub fn at_f16(&self, row: i32, col: i32) -> Option<F16> {
        if self.elem_type != ElementType::F16 || self.channels != 1 {
            return None;
        }
        if col < 0 || col >= self.cols {
            return None;
        }
        let r = self.try_row_bytes(row).ok()?;
        let off = (col as usize).checked_mul(2)?;
        let bytes = r.get(off..off.checked_add(2)?)?;
        Some(F16::from_ne_bytes([bytes[0], bytes[1]]))
    }

    /// Bounds-checked [`F16`] pixel write for single-channel `F16` images (native endian).
    ///
    /// Returns `true` if the pixel was written, or `false` if out of bounds or mismatched type.
    pub fn set_f16(&mut self, row: i32, col: i32, value: F16) -> bool {
        if self.elem_type != ElementType::F16 || self.channels != 1 {
            return false;
        }
        if col < 0 || col >= self.cols {
            return false;
        }
        let Some(off) = (col as usize).checked_mul(2) else {
            return false;
        };
        let Some(end) = off.checked_add(2) else {
            return false;
        };
        let Ok(r) = self.try_row_bytes_mut(row) else {
            return false;
        };
        let Some(dst) = r.get_mut(off..end) else {
            return false;
        };
        dst.copy_from_slice(&value.to_ne_bytes());
        true
    }

    /// Bounds-checked `f32` pixel read for single-channel `F32` images (native endian).
    pub fn at_f32(&self, row: i32, col: i32) -> Option<f32> {
        if self.elem_type != ElementType::F32 || self.channels != 1 {
            return None;
        }
        if col < 0 || col >= self.cols {
            return None;
        }
        let r = self.try_row_bytes(row).ok()?;
        let off = (col as usize).checked_mul(4)?;
        let bytes = r.get(off..off.checked_add(4)?)?;
        Some(f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Clone into a tightly packed `Mat` (stripping any trailing row padding while preserving [`Self::layout`]).
    pub fn clone_packed(&self) -> Self {
        if self.is_empty() || self.step < self.row_byte_width() {
            return Self::empty();
        }
        let Ok(mut out) = Self::try_new_with_layout(
            self.rows,
            self.cols,
            self.channels,
            self.elem_type,
            self.layout,
        ) else {
            return Self::empty();
        };
        out.color_space = self.color_space;
        out.color_range = self.color_range;

        let row_w = self.row_byte_width();
        let out_len = out.data.len();
        if self.is_continuous() && self.data.len() >= out_len {
            out.data.copy_from_slice(&self.data[..out_len]);
        } else {
            match self.layout {
                TensorLayout::Hwc => {
                    for r in 0..self.rows {
                        let src = self.row_bytes(r);
                        let dst = out.row_bytes_mut(r);
                        let n = src.len().min(dst.len()).min(row_w);
                        dst[..n].copy_from_slice(&src[..n]);
                    }
                }
                TensorLayout::Chw => {
                    for c in 0..self.channels {
                        for r in 0..self.rows {
                            if let (Ok(src), Ok(dst)) = (
                                self.try_plane_row_bytes(c, r),
                                out.try_plane_row_bytes_mut(c, r),
                            ) {
                                let n = src.len().min(dst.len()).min(row_w);
                                dst[..n].copy_from_slice(&src[..n]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn plane_byte_range(&self, channel: u8) -> Result<(usize, usize)> {
        if self.layout != TensorLayout::Chw {
            return Err(RustCvError::UnsupportedFormat(format!(
                "planar access requires TensorLayout::Chw, got {:?}",
                self.layout
            )));
        }
        if channel >= self.channels {
            return Err(RustCvError::UnsupportedChannels {
                expected: format!("0..{}", self.channels),
                actual: channel,
            });
        }
        if self.rows < 0 || self.cols < 0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "invalid matrix dimensions: {}x{}",
                self.cols, self.rows
            )));
        }
        if self.rows == 0 || self.cols == 0 {
            return Ok((0, 0));
        }
        let width_bytes = (self.cols as usize)
            .checked_mul(self.elem_type.byte_size())
            .ok_or_else(|| RustCvError::InvalidDimensions("row width overflow".to_string()))?;
        if self.rows > 0 && self.cols > 0 && self.step < width_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "step ({}) is smaller than packed plane row bytes ({})",
                self.step, width_bytes
            )));
        }
        let plane = (self.rows as usize)
            .checked_mul(self.step)
            .ok_or_else(|| RustCvError::InvalidDimensions("plane offset overflow".to_string()))?;
        let start = (channel as usize)
            .checked_mul(plane)
            .ok_or_else(|| RustCvError::InvalidDimensions("plane start overflow".to_string()))?;
        let end = start
            .checked_add(plane)
            .ok_or_else(|| RustCvError::InvalidDimensions("plane end overflow".to_string()))?;
        Ok((start, end))
    }

    fn plane_row_byte_range(&self, channel: u8, row: i32) -> Result<(usize, usize)> {
        let (plane_start, _) = self.plane_byte_range(channel)?;
        if row < 0 || row >= self.rows {
            return Err(RustCvError::InvalidDimensions(format!(
                "row {} out of bounds for height {}",
                row, self.rows
            )));
        }
        if self.cols == 0 {
            return Ok((0, 0));
        }
        let row_off = (row as usize)
            .checked_mul(self.step)
            .ok_or_else(|| RustCvError::InvalidDimensions("row offset overflow".to_string()))?;
        let start = plane_start.checked_add(row_off).ok_or_else(|| {
            RustCvError::InvalidDimensions("plane row start overflow".to_string())
        })?;
        let width_bytes = (self.cols as usize)
            .checked_mul(self.elem_type.byte_size())
            .ok_or_else(|| RustCvError::InvalidDimensions("row width overflow".to_string()))?;
        if self.rows > 0 && self.cols > 0 && self.step < width_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "step ({}) is smaller than packed plane row bytes ({})",
                self.step, width_bytes
            )));
        }
        let end = start
            .checked_add(width_bytes)
            .ok_or_else(|| RustCvError::InvalidDimensions("row end overflow".to_string()))?;
        Ok((start, end))
    }

    fn row_byte_range(&self, row: i32) -> Result<(usize, usize)> {
        if self.layout != TensorLayout::Hwc {
            return Err(RustCvError::UnsupportedFormat(
                "row_bytes requires TensorLayout::Hwc; use try_plane_row_bytes for CHW matrices"
                    .to_string(),
            ));
        }
        if row < 0 || row >= self.rows || self.cols < 0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "row {} out of bounds for height {}",
                row, self.rows
            )));
        }
        if self.cols == 0 {
            return Ok((0, 0));
        }
        let start = (row as usize)
            .checked_mul(self.step)
            .ok_or_else(|| RustCvError::InvalidDimensions("row offset overflow".to_string()))?;
        let width_bytes = (self.cols as usize)
            .checked_mul(self.pixel_bytes())
            .ok_or_else(|| RustCvError::InvalidDimensions("row width overflow".to_string()))?;
        if self.rows > 0 && self.cols > 0 && self.step < width_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "step ({}) is smaller than packed row bytes ({})",
                self.step, width_bytes
            )));
        }
        let end = start
            .checked_add(width_bytes)
            .ok_or_else(|| RustCvError::InvalidDimensions("row end overflow".to_string()))?;
        Ok((start, end))
    }
}

impl fmt::Debug for Mat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mat")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("channels", &self.channels)
            .field("elem_type", &self.elem_type)
            .field("step", &self.step)
            .field("color_space", &self.color_space)
            .field("color_range", &self.color_range)
            .field("layout", &self.layout)
            .finish()
    }
}
