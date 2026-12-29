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

use std::fmt;

use crate::core::aligned::{AlignedBuf, AlignedMat};
use crate::core::f16::F16;
use crate::core::types::Rect;
use crate::error::{Result, RustCvError};

/// Primitive element type stored inside a [`Mat`].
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

/// Memory layout of channel data inside a [`Mat`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TensorLayout {
    /// Row-major, channel-interleaved (`[H, W, C]`), standard OpenCV image layout.
    #[default]
    Hwc,
    /// Planar channel-first (`[C, H, W]`), standard AI/DL inference tensor layout.
    Chw,
}

/// Reusable scratch buffer for zero-allocation `*_into` image processing operators.
///
/// Operators that require temporary workspace (e.g., separable convolution intermediate rows
/// or temporary plane buffers) borrow `&mut ScratchBuf` so steady-state frame loops perform
/// zero heap allocations after warmup.
#[derive(Debug, Default, Clone)]
pub struct ScratchBuf {
    buf: Vec<u8>,
}

impl ScratchBuf {
    /// Create an empty scratch buffer with zero initial capacity.
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Create a scratch buffer pre-allocated with at least `bytes` bytes of capacity.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
        }
    }

    /// Fallibly ensure at least `len` bytes exist and return a mutable slice of length `len`.
    ///
    /// Does not reallocate once `capacity() >= len`. The contents of the returned slice are
    /// **unspecified** (may contain stale bytes from previous uses); callers that require
    /// zero-initialized workspace must use [`Self::try_as_zeroed_slice`].
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::MemoryLimitExceeded`] if `len` exceeds `isize::MAX` or the
    /// backing allocation fails.
    pub fn try_as_mut_slice(&mut self, len: usize) -> Result<&mut [u8]> {
        if len > isize::MAX as usize {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "scratch buffer size {} exceeds address space limit",
                len
            )));
        }
        if len > self.buf.capacity() {
            let additional = len - self.buf.len();
            self.buf.try_reserve_exact(additional).map_err(|_| {
                RustCvError::MemoryLimitExceeded(format!(
                    "failed to allocate {} bytes for ScratchBuf",
                    len
                ))
            })?;
        }
        if self.buf.len() < len {
            self.buf.resize(len, 0);
        }
        Ok(&mut self.buf[..len])
    }

    /// Fallibly ensure at least `len` bytes exist, zero them, and return a mutable slice.
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::MemoryLimitExceeded`] if allocation fails.
    pub fn try_as_zeroed_slice(&mut self, len: usize) -> Result<&mut [u8]> {
        let slice = self.try_as_mut_slice(len)?;
        slice.fill(0);
        Ok(slice)
    }

    /// Ensure at least `len` bytes exist and return a mutable slice of length `len`.
    ///
    /// Does not reallocate once `capacity() >= len`. The contents of the returned slice are
    /// **unspecified** (may contain stale bytes from prior uses); use [`Self::as_zeroed_slice`]
    /// if zeroed memory is required, or [`Self::try_as_mut_slice`] for fallible OOM handling.
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        if self.buf.len() < len {
            self.buf.resize(len, 0);
        }
        &mut self.buf[..len]
    }

    /// Ensure at least `len` bytes exist, zero them, and return a mutable slice of length `len`.
    pub fn as_zeroed_slice(&mut self, len: usize) -> &mut [u8] {
        let slice = self.as_mut_slice(len);
        slice.fill(0);
        slice
    }

    /// Return the current allocated capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Clear logical length to zero while preserving allocated capacity for reuse.
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_negative_dimensions_and_overflow_without_panicking() {
        assert!(Mat::try_new(-1, 10, 3).is_err());
        assert!(Mat::try_new(10, -5, 3).is_err());
        assert!(Mat::try_new(10, 10, 2).is_err());
        assert!(Mat::try_new(i32::MAX, i32::MAX, 4).is_err());

        // Legacy `new()` returns empty instead of panicking
        let bad = Mat::new(-4, 10, 3);
        assert!(bad.is_empty());
        assert!(bad.row_bytes(0).is_empty());
        assert!(bad.row_bytes(-1).is_empty());
    }

    #[test]
    fn supports_multi_type_and_pixel_accessors() {
        let mut m = Mat::try_new(4, 5, 3).unwrap();
        if let Some(px) = m.at_bgr_mut(2, 3) {
            px.copy_from_slice(&[10, 20, 30]);
        }
        assert_eq!(m.at_bgr(2, 3), Some([10, 20, 30]));
        assert_eq!(m.at_bgr(4, 0), None);
        assert_eq!(m.at_bgr(0, -1), None);

        let mut depth = Mat::try_new_with_type(2, 2, 1, ElementType::U16).unwrap();
        depth.row_bytes_mut(1)[2..4].copy_from_slice(&1500u16.to_ne_bytes());
        assert_eq!(depth.at_u16(1, 1), Some(1500));

        let mut grad = Mat::try_new_with_type(2, 3, 1, ElementType::I16).unwrap();
        assert_eq!(grad.step, 6);
        assert!(grad.set_i16(1, 2, -1024));
        assert_eq!(grad.at_i16(1, 2), Some(-1024));
        assert_eq!(grad.at_i16(2, 0), None);
        assert!(!grad.set_i16(0, 3, 42));

        let mut fp16 = Mat::try_new_with_type(2, 2, 1, ElementType::F16).unwrap();
        assert_eq!(fp16.step, 4);
        let half_val = F16::from_f32(-3.5);
        assert!(fp16.set_f16(0, 1, half_val));
        assert_eq!(fp16.at_f16(0, 1), Some(half_val));
        assert_eq!(fp16.at_f16(0, 1).unwrap().to_f32(), -3.5);
        assert_eq!(fp16.at_i16(0, 1), None);

        let mut tensor = Mat::try_new_with_type(2, 2, 1, ElementType::F32).unwrap();
        tensor.row_bytes_mut(0)[0..4].copy_from_slice(&0.75f32.to_ne_bytes());
        assert_eq!(tensor.at_f32(0, 0), Some(0.75));
    }

    #[test]
    fn zero_copy_roi_and_clone_packed() {
        // 4x4 BGR24 with 4 bytes of padding per row (step = 16)
        let mut mat = Mat::from_raw_parts(vec![0u8; 4 * 16], 4, 4, 16, 3, ElementType::U8).unwrap();
        for y in 0..4 {
            for x in 0..4 {
                if let Some(px) = mat.at_bgr_mut(y, x) {
                    px[0] = x as u8;
                    px[1] = y as u8;
                    px[2] = 99;
                }
            }
        }

        // Mutable ROI at (1, 1, 2, 2) modifies parent Mat directly (zero-copy)
        {
            let mut roi = mat.roi_mut(Rect::new(1, 1, 2, 2)).unwrap();
            assert_eq!(roi.rows(), 2);
            assert_eq!(roi.cols(), 2);
            assert_eq!(roi.row_bytes(0), &[1, 1, 99, 2, 1, 99]);
            roi.row_bytes_mut(1)[0..3].copy_from_slice(&[7, 8, 9]);
        }
        assert_eq!(mat.at_bgr(2, 1), Some([7, 8, 9]));

        let view = mat.roi(Rect::new(1, 1, 2, 2)).unwrap();
        let owned = view.to_mat();
        assert!(owned.is_continuous());
        assert_eq!(owned.at_bgr(1, 0), Some([7, 8, 9]));

        let packed = mat.clone_packed();
        assert!(packed.is_continuous());
        assert_eq!(packed.step, 12);
        assert_eq!(packed.at_bgr(2, 1), Some([7, 8, 9]));

        // Out-of-bounds ROI rejected cleanly
        assert!(mat.roi(Rect::new(3, 3, 2, 2)).is_err());
        assert!(mat.roi(Rect::new(-1, 0, 2, 2)).is_err());
        assert!(mat.roi(Rect::new(0, 0, 0, 2)).is_err());

        // `MatView` & `MatViewMut` getters, `as_view()`, and OOB row_bytes never panic
        assert!(view.row_bytes(-1).is_empty());
        assert!(view.row_bytes(view.rows()).is_empty());
        assert_eq!(view.elem_type(), ElementType::U8);
        assert_eq!(view.color_space(), ColorSpace::Srgb);
        assert_eq!(view.color_range(), ColorRange::Full);
        assert!(!view.is_empty());

        let mut roi_mut = mat.roi_mut(Rect::new(0, 0, 2, 2)).unwrap();
        assert!(roi_mut.row_bytes(-1).is_empty());
        assert!(roi_mut.row_bytes(roi_mut.rows()).is_empty());
        assert!(roi_mut.row_bytes_mut(-1).is_empty());
        assert!(roi_mut.row_bytes_mut(roi_mut.rows()).is_empty());
        assert_eq!(roi_mut.as_view().row_bytes(0), roi_mut.row_bytes(0));
    }

    #[test]
    fn scratch_buf_reuses_capacity_and_zeroes_on_demand() {
        let mut scratch = ScratchBuf::new();
        assert_eq!(scratch.capacity(), 0);

        let s = scratch.as_mut_slice(128);
        assert_eq!(s.len(), 128);
        s.fill(0xAB);
        let ptr = s.as_ptr();
        let cap = scratch.capacity();
        assert!(cap >= 128);

        // Smaller slice reuses allocation without reallocating
        let smaller = scratch.as_zeroed_slice(64);
        assert_eq!(smaller.as_ptr(), ptr);
        assert!(smaller.iter().all(|&b| b == 0));

        // `clear()` preserves capacity
        scratch.clear();
        assert_eq!(scratch.capacity(), cap);

        let pre = ScratchBuf::with_capacity(256);
        assert!(pre.capacity() >= 256);
    }

    #[test]
    fn from_raw_parts_and_ensure_size_validate_invariants() {
        // `step < packed_row` rejected
        assert!(matches!(
            Mat::from_raw_parts(vec![0u8; 32], 2, 4, 8, 3, ElementType::U8),
            Err(RustCvError::InvalidDimensions(_))
        ));
        // Buffer shorter than `(rows - 1) * step + packed_row` rejected
        assert!(matches!(
            Mat::from_raw_parts(vec![0u8; 20], 2, 4, 16, 3, ElementType::U8),
            Err(RustCvError::InvalidDimensions(_))
        ));
        // Exact minimal strided buffer (`(2 - 1) * 16 + 12 = 28` bytes, no trailing pad on last row) succeeds
        let exact_last_row =
            Mat::from_raw_parts(vec![0u8; 28], 2, 4, 16, 3, ElementType::U8).unwrap();
        assert_eq!(exact_last_row.row_bytes(1).len(), 12);

        // `ensure_size` reuses allocation and preserves previous state on validation error
        let mut m = Mat::try_new(4, 4, 3).unwrap();
        let ptr = m.data.as_ptr();
        m.ensure_size(2, 4, 3, ElementType::U8).unwrap();
        assert_eq!(m.data.as_ptr(), ptr);
        assert_eq!((m.rows, m.cols, m.step), (2, 4, 12));

        assert!(m.ensure_size(-1, 4, 3, ElementType::U8).is_err());
        assert_eq!((m.rows, m.cols), (2, 4));
    }

    #[test]
    fn scratch_buf_try_methods_reuse_zero_and_reject_overflow() {
        let mut scratch = ScratchBuf::new();

        let s = scratch.try_as_mut_slice(128).unwrap();
        assert_eq!(s.len(), 128);
        s.fill(0xCD);
        let ptr = s.as_ptr();
        let cap = scratch.capacity();
        assert!(cap >= 128);

        let zeroed = scratch.try_as_zeroed_slice(64).unwrap();
        assert_eq!(zeroed.as_ptr(), ptr);
        assert_eq!(zeroed.len(), 64);
        assert!(zeroed.iter().all(|&b| b == 0));

        assert!(matches!(
            scratch.try_as_mut_slice(usize::MAX),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert!(matches!(
            scratch.try_as_zeroed_slice(usize::MAX),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert!(matches!(
            scratch.try_as_mut_slice((isize::MAX as usize) + 1),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert_eq!(scratch.capacity(), cap);
    }

    #[test]
    fn roi_and_roi_mut_reject_base_offset_plus_span_overflow() {
        // Choose `step` so `base_offset` (`1 * step`) and `span` (`1 * step + 1`) each fit
        // individually in `usize`, while `base_offset + span` overflows `usize`.
        let step = (usize::MAX / 2) + 1;
        let mut mat = Mat {
            data: vec![0u8; 16],
            rows: 4,
            cols: 4,
            step,
            channels: 1,
            elem_type: ElementType::U8,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            layout: TensorLayout::Hwc,
        };
        let rect = Rect::new(0, 1, 1, 2);

        assert!(matches!(mat.roi(rect), Err(RustCvError::InvalidRoi(_))));
        assert!(matches!(mat.roi_mut(rect), Err(RustCvError::InvalidRoi(_))));
    }

    #[test]
    fn ensure_size_resets_colorimetry_on_success_and_preserves_on_error() {
        let mut m = Mat::try_new(4, 4, 3).unwrap();
        m.color_space = ColorSpace::Bt601;
        m.color_range = ColorRange::Limited;

        // Failed validation must leave existing colorimetry intact.
        assert!(m.ensure_size(-1, 4, 3, ElementType::U8).is_err());
        assert_eq!(m.color_space, ColorSpace::Bt601);
        assert_eq!(m.color_range, ColorRange::Limited);

        // Successful resize resets colorimetry to defaults so reused mats do not carry stale tags.
        m.ensure_size(2, 4, 3, ElementType::U8).unwrap();
        assert_eq!(m.color_space, ColorSpace::Srgb);
        assert_eq!(m.color_range, ColorRange::Full);
    }

    #[test]
    fn tensor_layout_chw_allocation_planes_strided_clone_and_hwc_guards() {
        let mut chw = Mat::try_new_chw(4, 6, 3, ElementType::F32).unwrap();
        assert_eq!(chw.layout, TensorLayout::Chw);
        assert_eq!(chw.step, 6 * 4);
        assert_eq!(chw.row_byte_width(), 6 * 4);
        assert_eq!(chw.plane_bytes(), 4 * 6 * 4);
        assert_eq!(chw.data.len(), 3 * 4 * 6 * 4);
        assert!(chw.is_continuous());

        // Write distinct markers into each channel plane via `try_plane_row_bytes_mut`.
        for c in 0..3u8 {
            for r in 0..4i32 {
                let row = chw.try_plane_row_bytes_mut(c, r).unwrap();
                assert_eq!(row.len(), 6 * 4);
                let val = (c as f32) * 100.0 + (r as f32);
                row[0..4].copy_from_slice(&val.to_ne_bytes());
            }
        }
        assert_eq!(chw.try_plane_bytes(0).unwrap().len(), 4 * 6 * 4);
        assert_eq!(
            chw.try_plane_bytes(2).unwrap()[0..4],
            200.0f32.to_ne_bytes()
        );
        assert!(matches!(
            chw.try_plane_bytes(3),
            Err(RustCvError::UnsupportedChannels { .. })
        ));

        // HWC-only operations must reject CHW matrices cleanly instead of misinterpreting planes.
        assert!(matches!(
            chw.try_row_bytes(0),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            chw.roi(Rect::new(0, 0, 2, 2)),
            Err(RustCvError::InvalidRoi(_))
        ));
        assert!(matches!(
            chw.validate_hwc("test"),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        // Strided CHW matrix + `clone_packed()` preserves layout and strips trailing row padding.
        let strided_step = 8usize; // 4 cols * 1 byte U8 + 4 bytes padding per row
        let mut raw = vec![0xAAu8; 3 * 2 * strided_step];
        for c in 0..3usize {
            for r in 0..2usize {
                let base = (c * 2 + r) * strided_step;
                raw[base..base + 4].copy_from_slice(&[c as u8, r as u8, 10, 20]);
            }
        }
        let strided = Mat::from_raw_parts_with_layout(
            raw,
            2,
            4,
            strided_step,
            3,
            ElementType::U8,
            TensorLayout::Chw,
        )
        .unwrap();
        assert!(!strided.is_continuous());
        let packed = strided.clone_packed();
        assert_eq!(packed.layout, TensorLayout::Chw);
        assert!(packed.is_continuous());
        assert_eq!(packed.step, 4);
        assert_eq!(packed.try_plane_row_bytes(2, 1).unwrap(), &[2, 1, 10, 20]);

        // `ensure_size_with_layout` reuses existing capacity without reallocation, and `ensure_size`
        // resets layout back to Hwc.
        let ptr = chw.data.as_ptr();
        chw.ensure_size_with_layout(2, 4, 3, ElementType::F16, TensorLayout::Chw)
            .unwrap();
        assert_eq!(chw.data.as_ptr(), ptr);
        assert_eq!(chw.layout, TensorLayout::Chw);
        assert_eq!(chw.step, 8);

        chw.ensure_size(2, 4, 3, ElementType::U8).unwrap();
        assert_eq!(chw.layout, TensorLayout::Hwc);
        assert_eq!(chw.step, 12);
        assert!(chw.validate_hwc("test").is_ok());

        // `try_plane_bytes` rejects HWC matrices.
        assert!(matches!(
            chw.try_plane_bytes(0),
            Err(RustCvError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn try_new_aligned_and_ensure_size_aligned_round_step_to_power_of_two() {
        // 10 cols * 3 ch * 1 byte = 30 -> aligned to 64 bytes
        let m = Mat::try_new_aligned(4, 10, 3, ElementType::U8, TensorLayout::Hwc, 64).unwrap();
        assert_eq!(m.step, 64);
        assert_eq!(m.data.len(), 4 * 64);
        assert!(!m.is_continuous());
        assert_eq!(m.row_bytes(3).len(), 30);

        // CHW aligned: 10 cols * 4 bytes (F32) = 40 -> aligned to 64 bytes
        let mut chw =
            Mat::try_new_aligned(3, 10, 3, ElementType::F32, TensorLayout::Chw, 64).unwrap();
        assert_eq!(chw.step, 64);
        assert_eq!(chw.plane_bytes(), 3 * 64);
        assert_eq!(chw.data.len(), 3 * 3 * 64);

        // Non-power-of-two or > isize::MAX alignment rejected cleanly without mutating existing matrix.
        assert!(matches!(
            chw.ensure_size_aligned(2, 4, 3, ElementType::U8, TensorLayout::Hwc, 48),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            Mat::try_new_aligned(
                0,
                1,
                1,
                ElementType::U8,
                TensorLayout::Hwc,
                1usize << (usize::BITS - 1)
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert_eq!(chw.layout, TensorLayout::Chw);
        assert_eq!(chw.step, 64);

        // Empty zero-col CHW matrix reports `plane_bytes() == 0`.
        let empty_chw = Mat::from_raw_parts_with_layout(
            Vec::new(),
            4,
            0,
            64,
            3,
            ElementType::U8,
            TensorLayout::Chw,
        )
        .unwrap();
        assert!(empty_chw.is_empty());
        assert_eq!(empty_chw.plane_bytes(), 0);

        // Reusing existing capacity with `ensure_size_aligned` does not reallocate.
        let ptr = chw.data.as_ptr();
        chw.ensure_size_aligned(2, 5, 3, ElementType::U8, TensorLayout::Hwc, 64)
            .unwrap();
        assert_eq!(chw.data.as_ptr(), ptr);
        assert_eq!(chw.step, 64);
        assert_eq!(chw.layout, TensorLayout::Hwc);
    }
}
