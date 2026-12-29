//! Power-of-two aligned heap byte buffer ([`AlignedBuf`]) for SIMD and DMA workloads.
//!
//! ## Design Rationale
//!
//! Rust's standard `Vec<u8>` only guarantees 1-byte base-pointer alignment. While row-stride
//! padding (`Mat::try_new_aligned`) aligns *relative* offsets between scanlines, aligned SIMD
//! loads/stores (`vld*`, AVX2/AVX-512 aligned ops, cache-line prefetching) and hardware DMA /
//! GPU staging engines also require a guaranteed **base-pointer alignment** (`64 B` or `4096 B`).
//!
//! [`AlignedBuf`] provides a minimal, zero-dependency owned byte buffer with:
//! - **Power-of-two alignment enforcement** (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`, or any
//!   valid allocator power of two up to `isize::MAX`).
//! - **Strict provenance zero-capacity representation**: empty buffers store an aligned dangling
//!   pointer created via `std::ptr::without_provenance_mut(align)` rather than allocating on the
//!   heap, preserving Rust slice validity requirements (`NonNull` + aligned) at zero cost.
//! - **Strong exception safety on growth**: [`AlignedBuf::try_resize`] allocates the new buffer
//!   before copying or deallocating the old buffer, leaving `self` intact if allocation fails.
//! - **Steady-state zero-allocation reuse**: shrinking and growing within `capacity()` never
//!   reallocates and zeroes any newly exposed tail bytes deterministically.

use std::alloc::{alloc, alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use crate::core::mat::{
    validate_mat_params_aligned, validate_mat_params_with_layout, ColorRange, ColorSpace,
    ElementType, Mat, MatView, MatViewMut, TensorLayout,
};
use crate::error::{Result, RustCvError};

/// Standard 64-byte alignment matching x86 AVX2/AVX-512, ARM64 NEON, and CPU cache lines.
pub const SIMD_ALIGN: usize = 64;

/// Standard 4 KiB page alignment suitable for hardware DMA / GPU staging buffers.
pub const PAGE_ALIGN: usize = 4096;

/// Owned byte buffer whose base pointer is guaranteed to be aligned to a caller-chosen
/// power-of-two boundary (e.g., [`SIMD_ALIGN`] = 64 bytes or [`PAGE_ALIGN`] = 4096 bytes).
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
    align: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation of plain `u8` bytes, matching `Vec<u8>`.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only allow reading immutable `&[u8]` slices with no interior mutability.
unsafe impl Sync for AlignedBuf {}

pub(crate) fn validate_alignment(align: usize) -> Result<()> {
    if !align.is_power_of_two() || align > isize::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "alignment must be a power of two <= isize::MAX, got {align}"
        )));
    }
    Layout::from_size_align(1, align).map_err(|_| {
        RustCvError::InvalidDimensions(format!("alignment {align} exceeds allocator maximum"))
    })?;
    Ok(())
}

fn dangling_aligned(align: usize) -> NonNull<u8> {
    // `align` is guaranteed non-zero and a power of two by `validate_alignment`.
    // Using `without_provenance_mut` preserves strict provenance for zero-capacity slices.
    NonNull::new(std::ptr::without_provenance_mut(align))
        .expect("power-of-two alignment is always non-zero")
}

fn alloc_aligned_zeroed(cap: usize, align: usize) -> Result<NonNull<u8>> {
    let layout = Layout::from_size_align(cap, align).map_err(|_| {
        RustCvError::MemoryLimitExceeded(format!(
            "aligned buffer size {cap} with align {align} exceeds address space limit"
        ))
    })?;
    if cap == 0 {
        return Ok(dangling_aligned(align));
    }
    // SAFETY: `layout.size() == cap > 0` and `layout.align() == align` is a valid power of two.
    let raw = unsafe { alloc_zeroed(layout) };
    NonNull::new(raw).ok_or_else(|| {
        RustCvError::MemoryLimitExceeded(format!(
            "failed to allocate {cap} bytes aligned to {align} bytes"
        ))
    })
}

impl AlignedBuf {
    /// Create an empty buffer configured with power-of-two `align` bytes.
    pub fn new(align: usize) -> Result<Self> {
        validate_alignment(align)?;
        Ok(Self {
            ptr: dangling_aligned(align),
            len: 0,
            cap: 0,
            align,
        })
    }

    /// Allocate an empty buffer with at least `cap` bytes of `align`-aligned capacity.
    pub fn with_capacity(cap: usize, align: usize) -> Result<Self> {
        validate_alignment(align)?;
        let ptr = alloc_aligned_zeroed(cap, align)?;
        Ok(Self {
            ptr,
            len: 0,
            cap,
            align,
        })
    }

    /// Allocate a zero-initialized buffer of `len` bytes aligned to `align`.
    pub fn zeroed(len: usize, align: usize) -> Result<Self> {
        let mut buf = Self::with_capacity(len, align)?;
        buf.len = len;
        Ok(buf)
    }

    /// Allocate a zero-initialized buffer aligned to [`SIMD_ALIGN`] (64 bytes).
    pub fn simd_zeroed(len: usize) -> Result<Self> {
        Self::zeroed(len, SIMD_ALIGN)
    }

    /// Return the active length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the allocated capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Return the guaranteed base-pointer alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Raw pointer to the aligned buffer start.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Mutable raw pointer to the aligned buffer start.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Borrow the active bytes as a slice.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, aligned to `self.align >= 1`, and points to `self.len`
        // initialized bytes (or `self.len == 0` with an aligned dangling pointer).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mutably borrow the active bytes as a slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.len` initialized bytes
        // starting at `self.ptr` (or `self.len == 0` with an aligned dangling pointer).
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Fallibly resize the buffer to `new_len` bytes, zero-initializing any newly exposed bytes
    /// and reusing existing capacity without reallocation whenever `new_len <= capacity()`.
    pub fn try_resize(&mut self, new_len: usize) -> Result<()> {
        // Fast path: reuse existing allocation when `new_len` fits inside `self.cap`.
        // When growing within capacity, zero-fill `[self.len..new_len]` so callers never observe
        // stale bytes left over from a prior larger logical length.
        if new_len <= self.cap {
            if new_len > self.len {
                // SAFETY: `self.len < new_len <= self.cap`, so `[self.len..new_len]` lies
                // strictly within our owned allocation of `self.cap` bytes.
                unsafe {
                    std::ptr::write_bytes(self.ptr.as_ptr().add(self.len), 0, new_len - self.len);
                }
            }
            self.len = new_len;
            return Ok(());
        }

        // Allocate the new buffer before touching `self` to preserve strong exception safety.
        let new_ptr = alloc_aligned_zeroed(new_len, self.align)?;
        if self.len > 0 {
            // SAFETY: Both `self.ptr` (old) and `new_ptr` (fresh allocation) are valid,
            // non-overlapping allocations of at least `self.len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len);
            }
        }
        let old_ptr = self.ptr;
        let old_cap = self.cap;
        self.ptr = new_ptr;
        self.cap = new_len;
        self.len = new_len;
        if old_cap > 0 {
            let old_layout = Layout::from_size_align(old_cap, self.align)
                .expect("existing allocation layout is always valid");
            // SAFETY: `old_ptr` was allocated by the global allocator with `old_layout`.
            unsafe { dealloc(old_ptr.as_ptr(), old_layout) };
        }
        Ok(())
    }

    /// Reset logical length to `0` while keeping allocated capacity for reuse.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        if self.len == 0 {
            return Self {
                ptr: dangling_aligned(self.align),
                len: 0,
                cap: 0,
                align: self.align,
            };
        }
        let layout = Layout::from_size_align(self.len, self.align)
            .expect("cloned length and alignment are already valid");
        // SAFETY: `layout.size() == self.len > 0` and `self.align` is a valid power of two.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        // SAFETY: `self.ptr` has `self.len` initialized bytes and `ptr` is a fresh non-overlapping
        // allocation of `self.len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), ptr.as_ptr(), self.len);
        }
        Self {
            ptr,
            len: self.len,
            cap: self.len,
            align: self.align,
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Layout::from_size_align(self.cap, self.align)
                .expect("existing allocation layout is always valid");
            // SAFETY: `self.ptr` was allocated by the global allocator with `layout` and is never
            // accessed after `Drop`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("align", &self.align)
            .finish()
    }
}

/// First-class stride- and base-pointer-aligned image matrix backed by [`AlignedBuf`].
///
/// Unlike [`Mat`] (whose `Vec<u8>` only requests 1-byte base alignment from the global allocator),
/// `AlignedMat` guarantees **both**:
/// 1. **Base-pointer alignment**: `as_ptr() as usize % alignment() == 0`, where
///    `alignment() >= elem_type.byte_size()` (enforced even on 1-byte-exact allocators such as
///    `lol_alloc` on `wasm32`), and
/// 2. **Row-stride alignment**: `step() % row_align == 0`, so every scanline (and every `CHW` plane
///    row) starts at an aligned address when `row_align <= alignment()`.
#[derive(Clone)]
pub struct AlignedMat {
    buf: AlignedBuf,
    rows: i32,
    cols: i32,
    step: usize,
    channels: u8,
    elem_type: ElementType,
    color_space: ColorSpace,
    color_range: ColorRange,
    layout: TensorLayout,
}

impl AlignedMat {
    /// Allocate a zero-initialized [`AlignedMat`] with guaranteed base-pointer alignment
    /// `base_align.max(elem_type.byte_size())` and row-stride (`step`) alignment `row_align`.
    ///
    /// Both `base_align` and `row_align` must be powers of two `<= isize::MAX`.
    pub fn try_new_aligned(
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        base_align: usize,
        row_align: usize,
    ) -> Result<Self> {
        validate_alignment(base_align)?;
        let (step, total_bytes) =
            validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;
        let effective_align = base_align.max(elem_type.byte_size());
        let buf = AlignedBuf::zeroed(total_bytes, effective_align)?;
        Ok(Self {
            buf,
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

    /// Allocate a zero-initialized [`AlignedMat`] with [`SIMD_ALIGN`] (64-byte) base-pointer and
    /// row-stride alignment.
    pub fn try_new_simd(
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<Self> {
        Self::try_new_aligned(
            rows, cols, channels, elem_type, layout, SIMD_ALIGN, SIMD_ALIGN,
        )
    }

    /// Allocate a zero-initialized `Hwc` [`AlignedMat`] whose base pointer is aligned to at least
    /// `elem_type.byte_size()`.
    pub fn try_new_with_type(
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
    ) -> Result<Self> {
        Self::try_new_aligned(
            rows,
            cols,
            channels,
            elem_type,
            TensorLayout::Hwc,
            elem_type.byte_size(),
            1,
        )
    }

    /// Adopt an existing [`AlignedBuf`] without copying, validating geometry, stride, buffer
    /// length, and element alignment (`buf.alignment() >= elem_type.byte_size()` and
    /// `buf.as_ptr()` aligned to `elem_type.byte_size()`).
    pub fn from_buf(
        buf: AlignedBuf,
        rows: i32,
        cols: i32,
        step: usize,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
    ) -> Result<Self> {
        let min_align = elem_type.byte_size();
        if buf.alignment() < min_align || !(buf.as_ptr() as usize).is_multiple_of(min_align) {
            return Err(RustCvError::InvalidDimensions(format!(
                "AlignedBuf alignment ({}, ptr=0x{:x}) is insufficient for {:?} ({min_align} bytes)",
                buf.alignment(),
                buf.as_ptr() as usize,
                elem_type
            )));
        }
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
        Ok(Self {
            buf,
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

    /// Create an empty `0x0` [`AlignedMat`] backed by an empty [`AlignedBuf`] configured for
    /// power-of-two `align` bytes.
    pub fn empty(align: usize) -> Result<Self> {
        let buf = AlignedBuf::new(align)?;
        Ok(Self {
            buf,
            rows: 0,
            cols: 0,
            step: 0,
            channels: 0,
            elem_type: ElementType::U8,
            color_space: ColorSpace::Srgb,
            color_range: ColorRange::Full,
            layout: TensorLayout::Hwc,
        })
    }

    /// Reconfigure and resize this [`AlignedMat`] in-place with row-stride alignment `row_align`,
    /// reusing existing [`AlignedBuf`] capacity without heap reallocation whenever possible.
    ///
    /// Preserves strong exception safety: rejects `self.alignment() < elem_type.byte_size()`,
    /// invalid dimensions/alignments, or allocation failures before mutating `self`. On success,
    /// resets [`Self::color_space`] and [`Self::color_range`] to their defaults.
    pub fn try_resize_aligned(
        &mut self,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: ElementType,
        layout: TensorLayout,
        row_align: usize,
    ) -> Result<()> {
        if self.buf.alignment() < elem_type.byte_size() {
            return Err(RustCvError::InvalidDimensions(format!(
                "AlignedMat base alignment ({}) is smaller than required alignment ({}) for {:?}",
                self.buf.alignment(),
                elem_type.byte_size(),
                elem_type
            )));
        }
        let (step, size) =
            validate_mat_params_aligned(rows, cols, channels, elem_type, layout, row_align)?;
        self.buf.try_resize(size)?;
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

    /// Image height in pixels (number of rows).
    pub fn rows(&self) -> i32 {
        self.rows
    }

    /// Image width in pixels (number of columns).
    pub fn cols(&self) -> i32 {
        self.cols
    }

    /// Bytes per row (stride).
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of channels (`1`, `3`, or `4`; `0` for an empty matrix).
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// Primitive scalar element type.
    pub fn elem_type(&self) -> ElementType {
        self.elem_type
    }

    /// Channel memory layout (`Hwc` or `Chw`).
    pub fn layout(&self) -> TensorLayout {
        self.layout
    }

    /// Color space metadata associated with pixel values.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Update the color space metadata tag.
    pub fn set_color_space(&mut self, color_space: ColorSpace) {
        self.color_space = color_space;
    }

    /// Dynamic range metadata associated with pixel values.
    pub fn color_range(&self) -> ColorRange {
        self.color_range
    }

    /// Update the color dynamic range metadata tag.
    pub fn set_color_range(&mut self, color_range: ColorRange) {
        self.color_range = color_range;
    }

    /// Guaranteed base-pointer alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.buf.alignment()
    }

    /// Returns `true` if the matrix contains no pixels.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty() || self.rows <= 0 || self.cols <= 0 || self.channels == 0
    }

    /// Bytes per pixel (`channels * elem_type.byte_size()`).
    pub fn pixel_bytes(&self) -> usize {
        (self.channels as usize).saturating_mul(self.elem_type.byte_size())
    }

    /// Active (non-padded) bytes per row: `cols * channels * elem_size` for `Hwc`, or
    /// `cols * elem_size` for planar `Chw`.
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

    /// Bytes occupied by one channel plane (`rows * step`) for [`TensorLayout::Chw`] matrices,
    /// or `0` for empty or [`TensorLayout::Hwc`] matrices.
    pub fn plane_bytes(&self) -> usize {
        if self.layout != TensorLayout::Chw || self.is_empty() {
            return 0;
        }
        (self.rows as usize).saturating_mul(self.step)
    }

    /// Borrow the underlying [`AlignedBuf`].
    pub fn as_buf(&self) -> &AlignedBuf {
        &self.buf
    }

    /// Consume `self` and return the underlying [`AlignedBuf`].
    pub fn into_buf(self) -> AlignedBuf {
        self.buf
    }

    /// Raw pointer to the aligned buffer start.
    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    /// Mutable raw pointer to the aligned buffer start.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }

    /// Borrow the active buffer bytes as a slice (including any row padding).
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }

    /// Mutably borrow the active buffer bytes as a slice (including any row padding).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }

    /// Fallible read-only access to the active bytes of `row` in an `Hwc` matrix.
    pub fn try_row_bytes(&self, row: i32) -> Result<&[u8]> {
        let (start, end) = self.row_byte_range(row)?;
        self.buf.as_slice().get(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "row {row} byte range {start}..{end} exceeds buffer length {}",
                self.buf.len()
            ))
        })
    }

    /// Fallible mutable access to the active bytes of `row` in an `Hwc` matrix.
    pub fn try_row_bytes_mut(&mut self, row: i32) -> Result<&mut [u8]> {
        let (start, end) = self.row_byte_range(row)?;
        let len = self.buf.len();
        self.buf.as_mut_slice().get_mut(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "row {row} byte range {start}..{end} exceeds buffer length {len}"
            ))
        })
    }

    /// Fallible read-only access to the contiguous byte plane of `channel` in a `Chw` matrix.
    pub fn try_plane_bytes(&self, channel: u8) -> Result<&[u8]> {
        let (start, end) = self.plane_byte_range(channel)?;
        self.buf.as_slice().get(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {channel} byte range {start}..{end} exceeds buffer length {}",
                self.buf.len()
            ))
        })
    }

    /// Fallible mutable access to the contiguous byte plane of `channel` in a `Chw` matrix.
    pub fn try_plane_bytes_mut(&mut self, channel: u8) -> Result<&mut [u8]> {
        let (start, end) = self.plane_byte_range(channel)?;
        let len = self.buf.len();
        self.buf.as_mut_slice().get_mut(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {channel} byte range {start}..{end} exceeds buffer length {len}"
            ))
        })
    }

    /// Fallible read-only access to active bytes of `row` in `channel` of a `Chw` matrix.
    pub fn try_plane_row_bytes(&self, channel: u8, row: i32) -> Result<&[u8]> {
        let (start, end) = self.plane_row_byte_range(channel, row)?;
        self.buf.as_slice().get(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {channel} row {row} byte range {start}..{end} exceeds buffer length {}",
                self.buf.len()
            ))
        })
    }

    /// Fallible mutable access to active bytes of `row` in `channel` of a `Chw` matrix.
    pub fn try_plane_row_bytes_mut(&mut self, channel: u8, row: i32) -> Result<&mut [u8]> {
        let (start, end) = self.plane_row_byte_range(channel, row)?;
        let len = self.buf.len();
        self.buf.as_mut_slice().get_mut(start..end).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "plane {channel} row {row} byte range {start}..{end} exceeds buffer length {len}"
            ))
        })
    }

    /// Borrow an [`TensorLayout::Hwc`] [`AlignedMat`] as a zero-copy read-only [`MatView`],
    /// preserving [`Self::color_space`] and [`Self::color_range`].
    pub fn as_view(&self) -> Result<MatView<'_>> {
        if self.layout != TensorLayout::Hwc {
            return Err(RustCvError::UnsupportedFormat(format!(
                "MatView requires TensorLayout::Hwc, got {:?}",
                self.layout
            )));
        }
        if self.is_empty() {
            return Err(RustCvError::InvalidDimensions(
                "cannot create MatView from empty AlignedMat".to_string(),
            ));
        }
        let span = self.hwc_view_span()?;
        let slice = self.buf.as_slice().get(..span).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "AlignedMat buffer length {} is smaller than required span {span}",
                self.buf.len()
            ))
        })?;
        Ok(MatView::from_validated_slice_with_color(
            slice,
            self.rows,
            self.cols,
            self.step,
            self.channels,
            self.elem_type,
            self.color_space,
            self.color_range,
        ))
    }

    /// Borrow an [`TensorLayout::Hwc`] [`AlignedMat`] as a zero-copy mutable [`MatViewMut`],
    /// preserving [`Self::color_space`] and [`Self::color_range`].
    pub fn as_view_mut(&mut self) -> Result<MatViewMut<'_>> {
        if self.layout != TensorLayout::Hwc {
            return Err(RustCvError::UnsupportedFormat(format!(
                "MatViewMut requires TensorLayout::Hwc, got {:?}",
                self.layout
            )));
        }
        if self.is_empty() {
            return Err(RustCvError::InvalidDimensions(
                "cannot create MatViewMut from empty AlignedMat".to_string(),
            ));
        }
        let span = self.hwc_view_span()?;
        let rows = self.rows;
        let cols = self.cols;
        let step = self.step;
        let channels = self.channels;
        let elem_type = self.elem_type;
        let color_space = self.color_space;
        let color_range = self.color_range;
        let len = self.buf.len();
        let slice = self.buf.as_mut_slice().get_mut(..span).ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "AlignedMat buffer length {len} is smaller than required span {span}"
            ))
        })?;
        Ok(MatViewMut::from_validated_slice_with_color(
            slice,
            rows,
            cols,
            step,
            channels,
            elem_type,
            color_space,
            color_range,
        ))
    }

    /// Copy active pixels and metadata into a tightly packed standard [`Mat`].
    pub fn to_mat(&self) -> Result<Mat> {
        if self.rows == 0 && self.cols == 0 && self.channels == 0 {
            let mut out = Mat::empty();
            out.elem_type = self.elem_type;
            out.color_space = self.color_space;
            out.color_range = self.color_range;
            out.layout = self.layout;
            return Ok(out);
        }
        let mut out = Mat::try_new_with_layout(
            self.rows,
            self.cols,
            self.channels,
            self.elem_type,
            self.layout,
        )?;
        out.color_space = self.color_space;
        out.color_range = self.color_range;
        if self.rows > 0 && self.cols > 0 {
            let row_w = self.row_byte_width();
            match self.layout {
                TensorLayout::Hwc => {
                    for r in 0..self.rows {
                        let src = self.try_row_bytes(r)?;
                        let dst = out.try_row_bytes_mut(r)?;
                        dst[..row_w].copy_from_slice(&src[..row_w]);
                    }
                }
                TensorLayout::Chw => {
                    for c in 0..self.channels {
                        for r in 0..self.rows {
                            let src = self.try_plane_row_bytes(c, r)?;
                            let dst = out.try_plane_row_bytes_mut(c, r)?;
                            dst[..row_w].copy_from_slice(&src[..row_w]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Promote a [`Mat`] into an [`AlignedMat`] with guaranteed base-pointer alignment
    /// `base_align.max(mat.elem_type.byte_size())` and row-stride alignment `row_align`.
    pub fn from_mat(mat: &Mat, base_align: usize, row_align: usize) -> Result<Self> {
        validate_alignment(base_align)?;
        validate_alignment(row_align)?;
        if mat.rows == 0 && mat.cols == 0 && mat.channels == 0 {
            let effective_align = base_align.max(mat.elem_type.byte_size());
            let mut out = Self::empty(effective_align)?;
            out.elem_type = mat.elem_type;
            out.color_space = mat.color_space;
            out.color_range = mat.color_range;
            out.layout = mat.layout;
            return Ok(out);
        }
        let (packed_row, _) = validate_mat_params_with_layout(
            mat.rows,
            mat.cols,
            mat.channels,
            mat.elem_type,
            mat.layout,
        )?;
        if mat.rows > 0 && mat.cols > 0 {
            if mat.step < packed_row {
                return Err(RustCvError::InvalidDimensions(format!(
                    "source Mat step ({}) is smaller than packed row bytes ({packed_row})",
                    mat.step
                )));
            }
            let min_bytes = match mat.layout {
                TensorLayout::Hwc => ((mat.rows as usize) - 1)
                    .checked_mul(mat.step)
                    .and_then(|v| v.checked_add(packed_row)),
                TensorLayout::Chw => {
                    let plane = (mat.rows as usize).checked_mul(mat.step);
                    plane
                        .and_then(|p| (usize::from(mat.channels) - 1).checked_mul(p))
                        .and_then(|base| {
                            ((mat.rows as usize) - 1)
                                .checked_mul(mat.step)
                                .and_then(|r| base.checked_add(r))
                        })
                        .and_then(|v| v.checked_add(packed_row))
                }
            }
            .ok_or_else(|| {
                RustCvError::InvalidDimensions("source Mat byte size overflow".to_string())
            })?;
            if mat.data.len() < min_bytes {
                return Err(RustCvError::InvalidDimensions(format!(
                    "source Mat buffer too small: got {} bytes, need at least {min_bytes}",
                    mat.data.len()
                )));
            }
        }
        let mut out = Self::try_new_aligned(
            mat.rows,
            mat.cols,
            mat.channels,
            mat.elem_type,
            mat.layout,
            base_align,
            row_align,
        )?;
        out.color_space = mat.color_space;
        out.color_range = mat.color_range;
        if mat.rows > 0 && mat.cols > 0 {
            let row_w = mat.row_byte_width();
            match mat.layout {
                TensorLayout::Hwc => {
                    for r in 0..mat.rows {
                        let src = mat.try_row_bytes(r)?;
                        let dst = out.try_row_bytes_mut(r)?;
                        dst[..row_w].copy_from_slice(&src[..row_w]);
                    }
                }
                TensorLayout::Chw => {
                    for c in 0..mat.channels {
                        for r in 0..mat.rows {
                            let src = mat.try_plane_row_bytes(c, r)?;
                            let dst = out.try_plane_row_bytes_mut(c, r)?;
                            dst[..row_w].copy_from_slice(&src[..row_w]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn hwc_view_span(&self) -> Result<usize> {
        let width_bytes = (self.cols as usize)
            .checked_mul(self.pixel_bytes())
            .ok_or_else(|| RustCvError::InvalidDimensions("row width overflow".to_string()))?;
        if self.step < width_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "step ({}) is smaller than packed row bytes ({width_bytes})",
                self.step
            )));
        }
        ((self.rows as usize) - 1)
            .checked_mul(self.step)
            .and_then(|v| v.checked_add(width_bytes))
            .ok_or_else(|| RustCvError::InvalidDimensions("view span overflow".to_string()))
    }

    fn row_byte_range(&self, row: i32) -> Result<(usize, usize)> {
        if self.layout != TensorLayout::Hwc {
            return Err(RustCvError::UnsupportedFormat(
                "try_row_bytes requires TensorLayout::Hwc; use try_plane_row_bytes for CHW matrices"
                    .to_string(),
            ));
        }
        if row < 0 || row >= self.rows || self.cols < 0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "row {row} out of bounds for height {}",
                self.rows
            )));
        }
        let start = (row as usize)
            .checked_mul(self.step)
            .ok_or_else(|| RustCvError::InvalidDimensions("row offset overflow".to_string()))?;
        let width_bytes = (self.cols as usize)
            .checked_mul(self.pixel_bytes())
            .ok_or_else(|| RustCvError::InvalidDimensions("row width overflow".to_string()))?;
        if self.rows > 0 && self.cols > 0 && self.step < width_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "step ({}) is smaller than packed row bytes ({width_bytes})",
                self.step
            )));
        }
        let end = start
            .checked_add(width_bytes)
            .ok_or_else(|| RustCvError::InvalidDimensions("row end overflow".to_string()))?;
        Ok((start, end))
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
        let width_bytes = (self.cols as usize)
            .checked_mul(self.elem_type.byte_size())
            .ok_or_else(|| RustCvError::InvalidDimensions("row width overflow".to_string()))?;
        if self.rows > 0 && self.cols > 0 && self.step < width_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "step ({}) is smaller than packed plane row bytes ({width_bytes})",
                self.step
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
                "row {row} out of bounds for height {}",
                self.rows
            )));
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
                "step ({}) is smaller than packed plane row bytes ({width_bytes})",
                self.step
            )));
        }
        let end = start
            .checked_add(width_bytes)
            .ok_or_else(|| RustCvError::InvalidDimensions("row end overflow".to_string()))?;
        Ok((start, end))
    }
}

impl fmt::Debug for AlignedMat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedMat")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("channels", &self.channels)
            .field("elem_type", &self.elem_type)
            .field("step", &self.step)
            .field("alignment", &self.buf.alignment())
            .field("color_space", &self.color_space)
            .field("color_range", &self.color_range)
            .field("layout", &self.layout)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RustCvError;

    #[test]
    fn aligned_buf_enforces_power_of_two_alignment_and_zero_init() {
        assert!(matches!(
            AlignedBuf::new(0),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            AlignedBuf::new(48),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            AlignedBuf::new(1usize << (usize::BITS - 1)),
            Err(RustCvError::InvalidDimensions(_))
        ));

        let empty = AlignedBuf::new(SIMD_ALIGN).unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.capacity(), 0);
        assert_eq!(empty.alignment(), SIMD_ALIGN);
        assert_eq!(empty.as_ptr().addr() % SIMD_ALIGN, 0);
        assert!(empty.as_slice().is_empty());

        let simd = AlignedBuf::simd_zeroed(1024).unwrap();
        assert_eq!(simd.len(), 1024);
        assert_eq!(simd.as_ptr().addr() % SIMD_ALIGN, 0);
        assert!(simd.iter().all(|&b| b == 0));

        let page = AlignedBuf::zeroed(128, PAGE_ALIGN).unwrap();
        assert_eq!(page.as_ptr().addr() % PAGE_ALIGN, 0);
        assert_eq!(page.len(), 128);
    }

    #[test]
    fn aligned_buf_resize_reuses_capacity_clones_and_rejects_overflow() {
        let mut buf = AlignedBuf::simd_zeroed(256).unwrap();
        buf.as_mut_slice()[..4].copy_from_slice(&[1, 2, 3, 4]);
        let ptr = buf.as_ptr();

        // Shrinking and growing within capacity performs zero reallocation and zeroes exposed tail.
        buf.try_resize(64).unwrap();
        assert_eq!(buf.as_ptr(), ptr);
        assert_eq!(&buf[..4], &[1, 2, 3, 4]);

        buf.try_resize(128).unwrap();
        assert_eq!(buf.as_ptr(), ptr);
        assert!(buf[64..128].iter().all(|&b| b == 0));

        // Growing past capacity preserves prefix and alignment.
        buf.try_resize(1024).unwrap();
        assert_eq!(buf.as_ptr().addr() % SIMD_ALIGN, 0);
        assert_eq!(&buf[..4], &[1, 2, 3, 4]);
        assert!(buf[128..1024].iter().all(|&b| b == 0));

        // Clone preserves data and alignment.
        let cloned = buf.clone();
        assert_eq!(cloned.as_ptr().addr() % SIMD_ALIGN, 0);
        assert_eq!(cloned.as_slice(), buf.as_slice());

        // Extreme size fails cleanly without corrupting existing buffer.
        assert!(matches!(
            buf.try_resize(usize::MAX),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));
        assert_eq!(buf.len(), 1024);
        assert_eq!(&buf[..4], &[1, 2, 3, 4]);
    }
}
