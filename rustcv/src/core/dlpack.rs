//! Pure-Rust, zero-dependency CPU **DLPack v1.0** C ABI bridge.
//!
//! Enables zero-copy tensor exchange between RustCV [`Mat`] buffers and AI/ML runtimes that
//! consume or produce the standard DLPack C ABI (PyTorch, ONNX Runtime, JAX, CuPy, TVM,
//! Candle/Burn FFI, and future `v0.7` GPU/NPU backends) without adding any external crates.
//!
//! ## Export Paths
//!
//! - [`Mat::as_dlpack_view`] -> [`DlPackView`]: Stack-only, **zero heap allocations**, zero-copy
//!   borrowed view exposing a read-only [`DLTensor`] (`[H, W, C]`, `[C, H, W]`, `[1, H, W, C]`,
//!   or `[1, C, H, W]`). Ideal for synchronous Rust/FFI inference calls.
//! - [`Mat::into_dlpack`] -> [`DlPackTensor`]: Owned classic [`DLManagedTensor`] with a sound
//!   Rust `deleter` callback for C FFI / Python `__dlpack__` ownership transfer.
//! - [`Mat::into_dlpack_versioned`] -> [`DlPackTensorVersioned`]: Owned DLPack v1.0
//!   [`DLManagedTensorVersioned`] carrying [`DLPackVersion::V1_0`] and bitmask flags.
//!
//! ## Import Paths
//!
//! - [`DlPackTensor::from_raw`] / [`DlPackTensorVersioned::from_raw`]: Validates CPU device
//!   (`kDLCPU = 1`), dtype, shape, alignment, `byte_offset`, and non-negative element strides
//!   before adopting ownership (invoking `deleter` automatically on validation failure so FFI
//!   callers never leak memory).
//! - [`DlPackTensor::as_mat_view`] / [`mat_view_from_dl_tensor`]: Zero-copy [`MatView`] borrow
//!   directly over compatible CPU DLPack buffers.
//! - [`DlPackTensor::to_mat`] / [`mat_from_dl_tensor`]: Safe owned [`Mat`] import supporting
//!   arbitrary valid non-negative strides across 2D, 3D, and 4D (`batch = 1`) tensors.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::{self, NonNull};
use std::slice;

use crate::core::aligned::{AlignedBuf, AlignedMat};
use crate::core::mat::{ElementType, Mat, MatView, TensorLayout};
use crate::error::{Result, RustCvError};

/// DLPack v1.0 ABI version descriptor (`dlpack.h`: `DLPackVersion`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLPackVersion {
    /// ABI major version (`1` for DLPack v1.0).
    pub major: u32,
    /// ABI minor version (`0` for DLPack v1.0).
    pub minor: u32,
}

impl DLPackVersion {
    /// Official DLPack v1.0 version constant (`major = 1, minor = 0`).
    pub const V1_0: Self = Self { major: 1, minor: 0 };
}

/// Bitmask flag indicating the underlying tensor memory is read-only (`DLManagedTensorVersioned`).
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;

/// Bitmask flag indicating the tensor data was copied from its source (`DLManagedTensorVersioned`).
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

/// Bitmask flag indicating sub-byte element types are padded (`DLManagedTensorVersioned`).
pub const DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED: u64 = 1 << 2;

/// FFI-safe DLPack device type identifier (`dlpack.h`: `DLDeviceType`).
///
/// Uses a transparent `i32` wrapper rather than a Rust `enum` so arbitrary foreign C integers
/// can be inspected safely without risking enum-discriminant undefined behavior.
///
/// RustCV `v0.5` executes on [`Self::CPU`] (`kDLCPU = 1`); GPU/accelerator constants are
/// reserved for the `v0.7` GPU/NPU bridge.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DLDeviceType(pub i32);

impl DLDeviceType {
    /// Host CPU memory (`kDLCPU = 1`).
    pub const CPU: Self = Self(1);
    /// NVIDIA CUDA GPU device memory (`kDLCUDA = 2`, reserved for `v0.7`).
    pub const CUDA: Self = Self(2);
    /// Pinned CUDA host memory (`kDLCUDAHost = 3`, reserved for `v0.7`).
    pub const CUDA_HOST: Self = Self(3);
    /// OpenCL device memory (`kDLOpenCL = 4`, reserved for `v0.7`).
    pub const OPENCL: Self = Self(4);
    /// Vulkan GPU memory (`kDLVulkan = 7`, reserved for `v0.7`).
    pub const VULKAN: Self = Self(7);
    /// Apple Metal GPU memory (`kDLMetal = 8`, reserved for `v0.7`).
    pub const METAL: Self = Self(8);
    /// Verilog simulator VPI memory (`kDLVPI = 9`).
    pub const VPI: Self = Self(9);
    /// AMD ROCm GPU memory (`kDLROCM = 10`, reserved for `v0.7`).
    pub const ROCM: Self = Self(10);
    /// Pinned ROCm host memory (`kDLROCMHost = 11`, reserved for `v0.7`).
    pub const ROCM_HOST: Self = Self(11);
    /// Extension device (`kDLExtDev = 12`).
    pub const EXT_DEV: Self = Self(12);
    /// CUDA unified managed memory (`kDLCUDAManaged = 13`, reserved for `v0.7`).
    pub const CUDA_MANAGED: Self = Self(13);
    /// Intel oneAPI device memory (`kDLOneAPI = 14`, reserved for `v0.7`).
    pub const ONEAPI: Self = Self(14);
    /// WebGPU device memory (`kDLWebGPU = 15`, reserved for `v0.7`).
    pub const WEBGPU: Self = Self(15);
    /// Qualcomm Hexagon DSP/NPU memory (`kDLHexagon = 16`, reserved for `v0.7`).
    pub const HEXAGON: Self = Self(16);
    /// Microsoft MAIA accelerator memory (`kDLMAIA = 17`, reserved for `v0.7`).
    pub const MAIA: Self = Self(17);
}

/// DLPack device descriptor (`dlpack.h`: `DLDevice`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DLDevice {
    /// Device kind (e.g., [`DLDeviceType::CPU`]).
    pub device_type: DLDeviceType,
    /// Zero-based device index (`0` for host CPU).
    pub device_id: i32,
}

impl DLDevice {
    /// Standard host CPU device (`kDLCPU`, `device_id = 0`).
    pub const fn cpu() -> Self {
        Self {
            device_type: DLDeviceType::CPU,
            device_id: 0,
        }
    }
}

/// FFI-safe DLPack scalar data-type category code (`dlpack.h`: `DLDataTypeCode`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DLDataTypeCode(pub u8);

impl DLDataTypeCode {
    /// Signed integer (`kDLInt = 0`).
    pub const INT: Self = Self(0);
    /// Unsigned integer (`kDLUInt = 1`).
    pub const UINT: Self = Self(1);
    /// IEEE-754 floating-point (`kDLFloat = 2`).
    pub const FLOAT: Self = Self(2);
    /// Opaque handle (`kDLOpaqueHandle = 3`).
    pub const OPAQUE_HANDLE: Self = Self(3);
    /// Brain floating-point 16 (`kDLBfloat = 4`).
    pub const BFLOAT: Self = Self(4);
    /// Complex number (`kDLComplex = 5`).
    pub const COMPLEX: Self = Self(5);
    /// Boolean (`kDLBool = 6`).
    pub const BOOL: Self = Self(6);
}

/// DLPack scalar data type descriptor (`dlpack.h`: `DLDataType`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DLDataType {
    /// Type category code ([`DLDataTypeCode`]).
    pub code: u8,
    /// Bit width per scalar lane (e.g., `8`, `16`, `32`).
    pub bits: u8,
    /// Number of SIMD lanes (`1` for standard scalar tensors).
    pub lanes: u16,
}

impl DLDataType {
    /// Convert a RustCV [`ElementType`] into its exact DLPack [`DLDataType`].
    pub const fn from_element_type(elem_type: ElementType) -> Self {
        match elem_type {
            ElementType::U8 => Self {
                code: DLDataTypeCode::UINT.0,
                bits: 8,
                lanes: 1,
            },
            ElementType::U16 => Self {
                code: DLDataTypeCode::UINT.0,
                bits: 16,
                lanes: 1,
            },
            ElementType::I16 => Self {
                code: DLDataTypeCode::INT.0,
                bits: 16,
                lanes: 1,
            },
            ElementType::F16 => Self {
                code: DLDataTypeCode::FLOAT.0,
                bits: 16,
                lanes: 1,
            },
            ElementType::F32 => Self {
                code: DLDataTypeCode::FLOAT.0,
                bits: 32,
                lanes: 1,
            },
        }
    }

    /// Map a DLPack [`DLDataType`] back to a RustCV [`ElementType`].
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::UnsupportedFormat`] if `lanes != 1` or the `(code, bits)` pair is
    /// not one of RustCV's supported element types (`U8`, `U16`, `I16`, `F16`, `F32`).
    pub fn to_element_type(self) -> Result<ElementType> {
        if self.lanes != 1 {
            return Err(RustCvError::UnsupportedFormat(format!(
                "DLPack vectorized lanes ({}) are not supported (expected lanes=1)",
                self.lanes
            )));
        }
        match (self.code, self.bits) {
            (1, 8) => Ok(ElementType::U8),
            (1, 16) => Ok(ElementType::U16),
            (0, 16) => Ok(ElementType::I16),
            (2, 16) => Ok(ElementType::F16),
            (2, 32) => Ok(ElementType::F32),
            _ => Err(RustCvError::UnsupportedFormat(format!(
                "unsupported DLPack dtype (code={}, bits={}, lanes={})",
                self.code, self.bits, self.lanes
            ))),
        }
    }
}

/// Plain non-owning DLPack tensor descriptor (`dlpack.h`: `DLTensor`).
///
/// Strides are expressed in **elements** (not bytes). A `NULL` `strides` pointer indicates a
/// compact row-major C-contiguous tensor.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLTensor {
    /// Base pointer to tensor memory (actual start is `data + byte_offset`).
    pub data: *mut c_void,
    /// Target device descriptor (`kDLCPU = 1` for host CPU).
    pub device: DLDevice,
    /// Number of dimensions (`shape` and optional `strides` each hold `ndim` elements).
    pub ndim: i32,
    /// Scalar element type descriptor.
    pub dtype: DLDataType,
    /// Pointer to `ndim` dimension extents (`i64`).
    pub shape: *mut i64,
    /// Optional pointer to `ndim` element strides (`i64`), or `NULL` for compact row-major.
    pub strides: *mut i64,
    /// Offset in **bytes** from `data` to the first tensor element.
    pub byte_offset: u64,
}

/// Classic owning DLPack managed tensor (`dlpack.h`: `DLManagedTensor`).
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensor {
    /// Embedded tensor descriptor.
    pub dl_tensor: DLTensor,
    /// Opaque producer-owned context freed inside [`Self::deleter`].
    pub manager_ctx: *mut c_void,
    /// Producer destructor callback invoked exactly once when the consumer is done.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// DLPack v1.0 versioned managed tensor (`dlpack.h`: `DLManagedTensorVersioned`).
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensorVersioned {
    /// DLPack ABI version ([`DLPackVersion::V1_0`]).
    pub version: DLPackVersion,
    /// Opaque producer-owned context freed inside [`Self::deleter`].
    pub manager_ctx: *mut c_void,
    /// Producer destructor callback invoked exactly once when the consumer is done.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    /// Bitmask of `DLPACK_FLAG_BITMASK_*` flags.
    pub flags: u64,
    /// Embedded tensor descriptor.
    pub dl_tensor: DLTensor,
}

/// Backing buffer ownership for RustCV-exported DLPack tensors.
enum OwnedDlPackStorage {
    Vec(Vec<u8>),
    Aligned(AlignedBuf),
}

impl OwnedDlPackStorage {
    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Vec(v) => v.as_mut_ptr(),
            Self::Aligned(b) => b.as_mut_ptr(),
        }
    }
}

/// Heap context pinned behind `manager_ctx` for RustCV-exported DLPack tensors.
struct OwnedMatDlPackCtx {
    storage: OwnedDlPackStorage,
    shape: [i64; 4],
    strides: [i64; 4],
}

unsafe extern "C" fn mat_dlpack_deleter(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` was allocated via `Box::into_raw` in `Mat::into_dlpack` and `deleter` is
    // invoked at most once per DLPack contract.
    let managed = unsafe { Box::from_raw(ptr) };
    if !managed.manager_ctx.is_null() {
        // SAFETY: `manager_ctx` was created via `Box::into_raw(Box::new(OwnedMatDlPackCtx { .. }))`.
        let ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<OwnedMatDlPackCtx>()) };
        drop(ctx);
    }
    drop(managed);
}

unsafe extern "C" fn mat_dlpack_versioned_deleter(ptr: *mut DLManagedTensorVersioned) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` was allocated via `Box::into_raw` in `Mat::into_dlpack_versioned` and
    // `deleter` is invoked at most once per DLPack v1.0 contract.
    let managed = unsafe { Box::from_raw(ptr) };
    if !managed.manager_ctx.is_null() {
        // SAFETY: `manager_ctx` was created via `Box::into_raw(Box::new(OwnedMatDlPackCtx { .. }))`.
        let ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<OwnedMatDlPackCtx>()) };
        drop(ctx);
    }
    drop(managed);
}

struct ExportSpec {
    ndim: i32,
    dtype: DLDataType,
    shape: [i64; 4],
    strides: [i64; 4],
}

#[allow(clippy::too_many_arguments)]
fn validate_buffer_for_dlpack_export(
    data_ptr: *const u8,
    data_len: usize,
    rows: i32,
    cols: i32,
    step: usize,
    channels: u8,
    elem_type: ElementType,
    layout: TensorLayout,
    batched: bool,
) -> Result<ExportSpec> {
    if data_len == 0 || rows <= 0 || cols <= 0 || channels == 0 {
        return Err(RustCvError::InvalidDimensions(
            "DLPack export requires a non-empty matrix".to_string(),
        ));
    }
    if !matches!(channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: channels,
        });
    }
    let elem_size = elem_type.byte_size();
    let packed_row = match layout {
        TensorLayout::Hwc => (cols as usize)
            .checked_mul(usize::from(channels))
            .and_then(|v| v.checked_mul(elem_size)),
        TensorLayout::Chw => (cols as usize).checked_mul(elem_size),
    }
    .ok_or_else(|| {
        RustCvError::InvalidDimensions("DLPack export: row byte width overflow".to_string())
    })?;
    if step < packed_row {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLPack export: Mat step ({step}) is smaller than packed row width ({packed_row})"
        )));
    }
    if !step.is_multiple_of(elem_size) {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLPack export: Mat byte step ({step}) is not a multiple of element size ({elem_size})"
        )));
    }
    let ptr_addr = data_ptr as usize;
    if !ptr_addr.is_multiple_of(elem_size) {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLPack export: Mat data pointer (0x{ptr_addr:x}) is not aligned to {elem_size} bytes"
        )));
    }

    let rows_u = rows as usize;
    let ch_u = usize::from(channels);
    let required_bytes = match layout {
        TensorLayout::Hwc => (rows_u - 1)
            .checked_mul(step)
            .and_then(|v| v.checked_add(packed_row)),
        TensorLayout::Chw => {
            let plane = rows_u.checked_mul(step);
            plane
                .and_then(|p| (ch_u - 1).checked_mul(p))
                .and_then(|base| {
                    (rows_u - 1)
                        .checked_mul(step)
                        .and_then(|r| base.checked_add(r))
                })
                .and_then(|v| v.checked_add(packed_row))
        }
    }
    .ok_or_else(|| {
        RustCvError::InvalidDimensions("DLPack export: matrix footprint overflow".to_string())
    })?;
    if data_len < required_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLPack export: Mat buffer too small (got {data_len} bytes, need at least {required_bytes})"
        )));
    }

    let row_elem_stride = i64::try_from(step / elem_size).map_err(|_| {
        RustCvError::InvalidDimensions("DLPack export: row stride exceeds i64::MAX".to_string())
    })?;
    let h = i64::from(rows);
    let w = i64::from(cols);
    let c = i64::from(channels);
    let plane_elem_stride = h.checked_mul(row_elem_stride).ok_or_else(|| {
        RustCvError::InvalidDimensions("DLPack export: plane stride overflow".to_string())
    })?;

    let (ndim, shape, strides) = match (layout, batched) {
        (TensorLayout::Hwc, false) => (3, [h, w, c, 0], [row_elem_stride, c, 1, 0]),
        (TensorLayout::Hwc, true) => (4, [1, h, w, c], [plane_elem_stride, row_elem_stride, c, 1]),
        (TensorLayout::Chw, false) => (3, [c, h, w, 0], [plane_elem_stride, row_elem_stride, 1, 0]),
        (TensorLayout::Chw, true) => {
            let batch_stride = c.checked_mul(plane_elem_stride).ok_or_else(|| {
                RustCvError::InvalidDimensions("DLPack export: batch stride overflow".to_string())
            })?;
            (
                4,
                [1, c, h, w],
                [batch_stride, plane_elem_stride, row_elem_stride, 1],
            )
        }
    };

    Ok(ExportSpec {
        ndim,
        dtype: DLDataType::from_element_type(elem_type),
        shape,
        strides,
    })
}

fn validate_mat_for_dlpack_export(mat: &Mat, batched: bool) -> Result<ExportSpec> {
    validate_buffer_for_dlpack_export(
        mat.data.as_ptr(),
        mat.data.len(),
        mat.rows,
        mat.cols,
        mat.step,
        mat.channels,
        mat.elem_type,
        mat.layout,
        batched,
    )
}

fn validate_aligned_mat_for_dlpack_export(mat: &AlignedMat, batched: bool) -> Result<ExportSpec> {
    validate_buffer_for_dlpack_export(
        mat.as_ptr(),
        mat.as_slice().len(),
        mat.rows(),
        mat.cols(),
        mat.step(),
        mat.channels(),
        mat.elem_type(),
        mat.layout(),
        batched,
    )
}

fn build_owned_dlpack(storage: OwnedDlPackStorage, spec: ExportSpec) -> DlPackTensor {
    let ctx_ptr = Box::into_raw(Box::new(OwnedMatDlPackCtx {
        storage,
        shape: spec.shape,
        strides: spec.strides,
    }));
    // SAFETY: `ctx_ptr` was just allocated by `Box::into_raw`, is never moved, and raw
    // field pointers remain valid until `mat_dlpack_deleter` frees `ctx_ptr`.
    let (data_ptr, shape_ptr, strides_ptr) = unsafe {
        let data_ptr = (*ctx_ptr).storage.as_mut_ptr().cast::<c_void>();
        let shape_ptr = ptr::addr_of_mut!((*ctx_ptr).shape).cast::<i64>();
        let strides_ptr = ptr::addr_of_mut!((*ctx_ptr).strides).cast::<i64>();
        (data_ptr, shape_ptr, strides_ptr)
    };
    let managed = Box::into_raw(Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr,
            device: DLDevice::cpu(),
            ndim: spec.ndim,
            dtype: spec.dtype,
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx: ctx_ptr.cast::<c_void>(),
        deleter: Some(mat_dlpack_deleter),
    }));
    DlPackTensor {
        // SAFETY: `Box::into_raw` always returns a non-null pointer.
        ptr: unsafe { NonNull::new_unchecked(managed) },
    }
}

fn build_owned_dlpack_versioned(
    storage: OwnedDlPackStorage,
    spec: ExportSpec,
) -> DlPackTensorVersioned {
    let ctx_ptr = Box::into_raw(Box::new(OwnedMatDlPackCtx {
        storage,
        shape: spec.shape,
        strides: spec.strides,
    }));
    // SAFETY: `ctx_ptr` is uniquely owned and pinned on the heap until `deleter` runs.
    let (data_ptr, shape_ptr, strides_ptr) = unsafe {
        let data_ptr = (*ctx_ptr).storage.as_mut_ptr().cast::<c_void>();
        let shape_ptr = ptr::addr_of_mut!((*ctx_ptr).shape).cast::<i64>();
        let strides_ptr = ptr::addr_of_mut!((*ctx_ptr).strides).cast::<i64>();
        (data_ptr, shape_ptr, strides_ptr)
    };
    let managed = Box::into_raw(Box::new(DLManagedTensorVersioned {
        version: DLPackVersion::V1_0,
        manager_ctx: ctx_ptr.cast::<c_void>(),
        deleter: Some(mat_dlpack_versioned_deleter),
        flags: 0,
        dl_tensor: DLTensor {
            data: data_ptr,
            device: DLDevice::cpu(),
            ndim: spec.ndim,
            dtype: spec.dtype,
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
    }));
    DlPackTensorVersioned {
        // SAFETY: `Box::into_raw` always returns a non-null pointer.
        ptr: unsafe { NonNull::new_unchecked(managed) },
    }
}

/// Stack-only, zero-allocation borrowed DLPack view over a [`Mat`] or [`AlignedMat`].
///
/// Call [`Self::as_dl_tensor`] to obtain a read-only [`DLTensor`] pointing directly into the
/// borrowed pixel buffer with zero heap allocations and zero copies.
#[derive(Debug)]
pub struct DlPackView<'a> {
    data: *const u8,
    ndim: i32,
    dtype: DLDataType,
    shape: [i64; 4],
    strides: [i64; 4],
    _marker: PhantomData<&'a [u8]>,
}

impl<'a> DlPackView<'a> {
    /// Dimension extents of this view (`[H, W, C]`, `[C, H, W]`, `[1, H, W, C]`, or `[1, C, H, W]`).
    pub fn shape(&self) -> &[i64] {
        &self.shape[..self.ndim as usize]
    }

    /// Element strides of this view (in number of elements, not bytes).
    pub fn strides(&self) -> &[i64] {
        &self.strides[..self.ndim as usize]
    }

    /// DLPack scalar data type descriptor.
    pub const fn dtype(&self) -> DLDataType {
        self.dtype
    }

    /// Build a read-only [`DLTensor`] pointing into `self`'s inline `shape`/`strides` arrays and
    /// the borrowed [`Mat`] pixel buffer.
    ///
    /// # Lifetime Caution
    ///
    /// Because [`DLTensor`] is a plain `#[repr(C)]` FFI struct holding raw pointers, Rust cannot
    /// tie its lifetime to `&self`. Callers **must** keep `self` alive and unmoved for the entire
    /// duration that any FFI consumer reads the returned `DLTensor`'s `data`, `shape`, or
    /// `strides` pointers, and **must not** write through `data` (the borrowed [`Mat`] is
    /// immutable).
    pub fn as_dl_tensor(&self) -> DLTensor {
        DLTensor {
            data: self.data as *mut c_void,
            device: DLDevice::cpu(),
            ndim: self.ndim,
            dtype: self.dtype,
            shape: self.shape.as_ptr() as *mut i64,
            strides: self.strides.as_ptr() as *mut i64,
            byte_offset: 0,
        }
    }
}

/// Safe RAII owner of a classic [`DLManagedTensor`].
///
/// Automatically invokes the tensor's `deleter` on [`Drop`] unless ownership is transferred out
/// to an FFI consumer via [`Self::into_raw`].
pub struct DlPackTensor {
    ptr: NonNull<DLManagedTensor>,
}

// SAFETY: `Mat::into_dlpack` produces uniquely owned CPU memory (`Vec<u8>`) with a thread-safe
// Rust allocator deleter; `DlPackTensor::from_raw` documents the same thread-safety precondition.
unsafe impl Send for DlPackTensor {}

impl std::fmt::Debug for DlPackTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DlPackTensor")
            .field("ndim", &self.as_dl_tensor().ndim)
            .field("device", &self.as_dl_tensor().device)
            .field("dtype", &self.as_dl_tensor().dtype)
            .finish()
    }
}

impl Drop for DlPackTensor {
    fn drop(&mut self) {
        let raw = self.ptr.as_ptr();
        // SAFETY: `self` uniquely owns `raw` and invokes `deleter` at most once.
        let deleter = unsafe { (*raw).deleter };
        if let Some(del) = deleter {
            // SAFETY: DLPack contract guarantees `del(raw)` frees `raw` and `manager_ctx`.
            unsafe { del(raw) };
        }
    }
}

impl DlPackTensor {
    /// Adopt ownership of a raw CPU [`DLManagedTensor`] after validating its invariants.
    ///
    /// If `ptr` is non-null and validation fails (for example, non-CPU device, unsupported dtype,
    /// negative shape/stride, or overflow), this function invokes `(*ptr).deleter(ptr)` before
    /// returning `Err` so FFI callers never leak foreign tensors.
    ///
    /// # Safety
    ///
    /// If `ptr` is non-null, it must point to a valid, uniquely owned [`DLManagedTensor`] whose
    /// `shape`, optional `strides`, and backing CPU data range described by `dl_tensor` remain
    /// readable and immutable for the lifetime of `DlPackTensor`, and whose `deleter` (if `Some`)
    /// is safe to invoke on drop (including from another thread if `DlPackTensor` is sent).
    pub unsafe fn from_raw(ptr: *mut DLManagedTensor) -> Result<Self> {
        let Some(nn) = NonNull::new(ptr) else {
            return Err(RustCvError::InvalidDimensions(
                "DLManagedTensor pointer must not be null".to_string(),
            ));
        };
        // SAFETY: Caller guarantees `ptr` points to a valid `DLManagedTensor`.
        let res = unsafe { validate_cpu_dl_tensor(&(*nn.as_ptr()).dl_tensor) };
        if let Err(err) = res {
            // SAFETY: Take ownership on error and free via `deleter` to prevent FFI leaks.
            let deleter = unsafe { (*nn.as_ptr()).deleter };
            if let Some(del) = deleter {
                unsafe { del(nn.as_ptr()) };
            }
            return Err(err);
        }
        Ok(Self { ptr: nn })
    }

    /// Release RAII ownership and return the raw [`DLManagedTensor`] pointer to a C/FFI consumer.
    ///
    /// The consumer becomes responsible for invoking `(*ptr).deleter(ptr)` exactly once.
    pub fn into_raw(self) -> *mut DLManagedTensor {
        let me = ManuallyDrop::new(self);
        me.ptr.as_ptr()
    }

    /// Borrow the underlying [`DLTensor`] descriptor.
    pub fn as_dl_tensor(&self) -> &DLTensor {
        // SAFETY: `self.ptr` is non-null and uniquely owned for the lifetime of `&self`.
        unsafe { &(*self.ptr.as_ptr()).dl_tensor }
    }

    /// Return the tensor shape slice (`ndim` elements).
    pub fn shape(&self) -> &[i64] {
        let t = self.as_dl_tensor();
        // SAFETY: Validated at construction (`ndim >= 2`, non-null `shape`).
        unsafe { slice::from_raw_parts(t.shape, t.ndim as usize) }
    }

    /// Return the explicit element strides slice, or `None` if compact row-major (`strides == NULL`).
    pub fn strides(&self) -> Option<&[i64]> {
        let t = self.as_dl_tensor();
        if t.strides.is_null() {
            None
        } else {
            // SAFETY: Validated at construction (`ndim >= 2`, non-null `strides`).
            Some(unsafe { slice::from_raw_parts(t.strides, t.ndim as usize) })
        }
    }

    /// Return the validated RustCV [`ElementType`] of this tensor.
    pub fn elem_type(&self) -> Result<ElementType> {
        self.as_dl_tensor().dtype.to_element_type()
    }

    /// Zero-copy [`MatView`] borrow over a compatible HWC (or 1-channel) CPU DLPack tensor.
    pub fn as_mat_view(&self, layout: TensorLayout) -> Result<MatView<'_>> {
        // SAFETY: `self` owns and validated the underlying CPU `DLTensor`.
        unsafe { mat_view_from_dl_tensor(self.as_dl_tensor(), layout) }
    }

    /// Import this CPU DLPack tensor into an owned [`Mat`] with the requested `layout`.
    ///
    /// Broadcast (zero-stride) tensors are capped at `512 MiB` by default to prevent
    /// allocation amplification; use [`Self::to_mat_with_max_bytes`] to supply an explicit
    /// dense byte ceiling.
    pub fn to_mat(&self, layout: TensorLayout) -> Result<Mat> {
        // SAFETY: `self` owns and validated the underlying CPU `DLTensor`.
        unsafe { mat_from_dl_tensor(self.as_dl_tensor(), layout) }
    }

    /// Import this CPU DLPack tensor into an owned [`Mat`] while enforcing an explicit
    /// `max_bytes` ceiling on the materialized dense buffer size.
    pub fn to_mat_with_max_bytes(&self, layout: TensorLayout, max_bytes: usize) -> Result<Mat> {
        // SAFETY: `self` owns and validated the underlying CPU `DLTensor`.
        unsafe { mat_from_dl_tensor_with_max_bytes(self.as_dl_tensor(), layout, max_bytes) }
    }
}

/// Safe RAII owner of a DLPack v1.0 [`DLManagedTensorVersioned`].
pub struct DlPackTensorVersioned {
    ptr: NonNull<DLManagedTensorVersioned>,
}

// SAFETY: Same unique CPU ownership and thread-safe deleter contract as `DlPackTensor`.
unsafe impl Send for DlPackTensorVersioned {}

impl std::fmt::Debug for DlPackTensorVersioned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DlPackTensorVersioned")
            .field("version", &self.version())
            .field("flags", &self.flags())
            .field("ndim", &self.as_dl_tensor().ndim)
            .field("device", &self.as_dl_tensor().device)
            .field("dtype", &self.as_dl_tensor().dtype)
            .finish()
    }
}

impl Drop for DlPackTensorVersioned {
    fn drop(&mut self) {
        let raw = self.ptr.as_ptr();
        // SAFETY: `self` uniquely owns `raw` and invokes `deleter` at most once.
        let deleter = unsafe { (*raw).deleter };
        if let Some(del) = deleter {
            // SAFETY: DLPack v1.0 contract guarantees `del(raw)` frees `raw` and `manager_ctx`.
            unsafe { del(raw) };
        }
    }
}

impl DlPackTensorVersioned {
    /// Adopt ownership of a raw CPU DLPack v1.0 [`DLManagedTensorVersioned`].
    ///
    /// Rejects non-v1 (`version.major != 1`), non-CPU, or malformed tensors, invoking `deleter`
    /// cleanly on error so FFI callers never leak memory.
    ///
    /// # Safety
    ///
    /// Same ownership, lifetime, and `deleter` preconditions as [`DlPackTensor::from_raw`].
    pub unsafe fn from_raw(ptr: *mut DLManagedTensorVersioned) -> Result<Self> {
        let Some(nn) = NonNull::new(ptr) else {
            return Err(RustCvError::InvalidDimensions(
                "DLManagedTensorVersioned pointer must not be null".to_string(),
            ));
        };
        // SAFETY: Caller guarantees `ptr` points to a valid `DLManagedTensorVersioned`.
        let version = unsafe { (*nn.as_ptr()).version };
        let res = if version.major != 1 {
            Err(RustCvError::UnsupportedFormat(format!(
                "unsupported DLPack version {}.{} (expected major version 1)",
                version.major, version.minor
            )))
        } else {
            // SAFETY: `dl_tensor` field of valid `DLManagedTensorVersioned`.
            unsafe { validate_cpu_dl_tensor(&(*nn.as_ptr()).dl_tensor) }
        };
        if let Err(err) = res {
            // SAFETY: Free rejected tensor via its `deleter` so FFI callers never leak.
            let deleter = unsafe { (*nn.as_ptr()).deleter };
            if let Some(del) = deleter {
                unsafe { del(nn.as_ptr()) };
            }
            return Err(err);
        }
        Ok(Self { ptr: nn })
    }

    /// Release RAII ownership and return the raw [`DLManagedTensorVersioned`] pointer.
    pub fn into_raw(self) -> *mut DLManagedTensorVersioned {
        let me = ManuallyDrop::new(self);
        me.ptr.as_ptr()
    }

    /// Return the DLPack ABI version carried by this tensor.
    pub fn version(&self) -> DLPackVersion {
        // SAFETY: `self.ptr` is non-null and owned for the lifetime of `&self`.
        unsafe { (*self.ptr.as_ptr()).version }
    }

    /// Return the DLPack v1.0 `flags` bitmask (`DLPACK_FLAG_BITMASK_*`).
    pub fn flags(&self) -> u64 {
        // SAFETY: `self.ptr` is non-null and owned for the lifetime of `&self`.
        unsafe { (*self.ptr.as_ptr()).flags }
    }

    /// Borrow the underlying [`DLTensor`] descriptor.
    pub fn as_dl_tensor(&self) -> &DLTensor {
        // SAFETY: `self.ptr` is non-null and owned for the lifetime of `&self`.
        unsafe { &(*self.ptr.as_ptr()).dl_tensor }
    }

    /// Return the tensor shape slice (`ndim` elements).
    pub fn shape(&self) -> &[i64] {
        let t = self.as_dl_tensor();
        // SAFETY: Validated at construction.
        unsafe { slice::from_raw_parts(t.shape, t.ndim as usize) }
    }

    /// Return the explicit element strides slice, or `None` if compact row-major (`strides == NULL`).
    pub fn strides(&self) -> Option<&[i64]> {
        let t = self.as_dl_tensor();
        if t.strides.is_null() {
            None
        } else {
            // SAFETY: Validated at construction.
            Some(unsafe { slice::from_raw_parts(t.strides, t.ndim as usize) })
        }
    }

    /// Return the validated RustCV [`ElementType`] of this versioned tensor.
    pub fn elem_type(&self) -> Result<ElementType> {
        self.as_dl_tensor().dtype.to_element_type()
    }

    /// Zero-copy [`MatView`] borrow over a compatible HWC (or 1-channel) CPU DLPack tensor.
    pub fn as_mat_view(&self, layout: TensorLayout) -> Result<MatView<'_>> {
        // SAFETY: `self` owns and validated the underlying CPU `DLTensor`.
        unsafe { mat_view_from_dl_tensor(self.as_dl_tensor(), layout) }
    }

    /// Import this CPU DLPack v1.0 tensor into an owned [`Mat`].
    ///
    /// Broadcast (zero-stride) tensors are capped at `512 MiB` by default to prevent
    /// allocation amplification; use [`Self::to_mat_with_max_bytes`] to supply an explicit
    /// dense byte ceiling.
    pub fn to_mat(&self, layout: TensorLayout) -> Result<Mat> {
        // SAFETY: `self` owns and validated the underlying CPU `DLTensor`.
        unsafe { mat_from_dl_tensor(self.as_dl_tensor(), layout) }
    }

    /// Import this CPU DLPack v1.0 tensor into an owned [`Mat`] while enforcing an explicit
    /// `max_bytes` ceiling on the materialized dense buffer size.
    pub fn to_mat_with_max_bytes(&self, layout: TensorLayout, max_bytes: usize) -> Result<Mat> {
        // SAFETY: `self` owns and validated the underlying CPU `DLTensor`.
        unsafe { mat_from_dl_tensor_with_max_bytes(self.as_dl_tensor(), layout, max_bytes) }
    }
}

struct ValidatedDlTensor {
    elem_type: ElementType,
    ndim: usize,
    shape: [usize; 4],
    strides: [usize; 4],
    base_ptr: *const u8,
    span_bytes: usize,
}

/// Validate a foreign CPU [`DLTensor`] descriptor prior to reading memory.
///
/// # Safety
///
/// `tensor.shape` (and `tensor.strides` when non-null) must point to at least `tensor.ndim`
/// readable `i64` values if `tensor.ndim` is in `2..=4`.
unsafe fn validate_cpu_dl_tensor_detail(tensor: &DLTensor) -> Result<ValidatedDlTensor> {
    if tensor.device.device_type != DLDeviceType::CPU {
        return Err(RustCvError::UnsupportedFormat(format!(
            "DLPack import only supports CPU tensors (kDLCPU=1), got device_type={}",
            tensor.device.device_type.0
        )));
    }
    let elem_type = tensor.dtype.to_element_type()?;
    let elem_size = elem_type.byte_size();

    if !(2..=4).contains(&tensor.ndim) {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLPack vision tensor import requires ndim in 2..=4, got {}",
            tensor.ndim
        )));
    }
    let ndim = tensor.ndim as usize;
    if tensor.shape.is_null() || !tensor.shape.is_aligned() {
        return Err(RustCvError::InvalidDimensions(
            "DLTensor shape pointer must be non-null and aligned".to_string(),
        ));
    }
    if !tensor.strides.is_null() && !tensor.strides.is_aligned() {
        return Err(RustCvError::InvalidDimensions(
            "DLTensor strides pointer must be aligned when non-null".to_string(),
        ));
    }
    if tensor.data.is_null() {
        return Err(RustCvError::InvalidDimensions(
            "DLTensor data pointer must not be null".to_string(),
        ));
    }

    // SAFETY: Caller guarantees `tensor.shape` has `ndim` readable `i64` entries.
    let raw_shape = unsafe { slice::from_raw_parts(tensor.shape, ndim) };
    let mut shape = [1usize; 4];
    for (i, &dim) in raw_shape.iter().enumerate() {
        if dim <= 0 || dim > i64::from(i32::MAX) {
            return Err(RustCvError::InvalidDimensions(format!(
                "DLTensor shape[{i}] must be in 1..=i32::MAX, got {dim}"
            )));
        }
        shape[i] = dim as usize;
    }

    let mut strides = [0usize; 4];
    if tensor.strides.is_null() {
        let mut acc = 1usize;
        for i in (0..ndim).rev() {
            strides[i] = acc;
            acc = acc.checked_mul(shape[i]).ok_or_else(|| {
                RustCvError::InvalidDimensions("DLTensor compact stride overflow".to_string())
            })?;
        }
    } else {
        // SAFETY: Caller guarantees `tensor.strides` has `ndim` readable `i64` entries.
        let raw_strides = unsafe { slice::from_raw_parts(tensor.strides, ndim) };
        for (i, &st) in raw_strides.iter().enumerate() {
            if st < 0 {
                return Err(RustCvError::InvalidDimensions(format!(
                    "DLTensor negative stride ({st}) at axis {i} is not supported"
                )));
            }
            strides[i] = usize::try_from(st).map_err(|_| {
                RustCvError::InvalidDimensions(format!(
                    "DLTensor stride[{i}] ({st}) overflows usize"
                ))
            })?;
        }
    }

    // Compute maximum element index reachable by any valid coordinate in `shape`.
    let mut max_elem_offset = 0usize;
    for i in 0..ndim {
        let axis_span = (shape[i] - 1).checked_mul(strides[i]).ok_or_else(|| {
            RustCvError::InvalidDimensions("DLTensor stride span overflow".to_string())
        })?;
        max_elem_offset = max_elem_offset.checked_add(axis_span).ok_or_else(|| {
            RustCvError::InvalidDimensions("DLTensor total element span overflow".to_string())
        })?;
    }
    let span_elems = max_elem_offset.checked_add(1).ok_or_else(|| {
        RustCvError::InvalidDimensions("DLTensor element count overflow".to_string())
    })?;
    let span_bytes = span_elems.checked_mul(elem_size).ok_or_else(|| {
        RustCvError::MemoryLimitExceeded("DLTensor byte footprint overflow".to_string())
    })?;
    if span_bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "DLTensor byte span {span_bytes} exceeds isize::MAX"
        )));
    }

    let byte_offset = usize::try_from(tensor.byte_offset).map_err(|_| {
        RustCvError::InvalidDimensions(format!(
            "DLTensor byte_offset ({}) overflows usize",
            tensor.byte_offset
        ))
    })?;
    if byte_offset > isize::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLTensor byte_offset ({byte_offset}) exceeds isize::MAX"
        )));
    }
    if byte_offset
        .checked_add(span_bytes)
        .is_none_or(|total| total > isize::MAX as usize)
    {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "DLTensor byte_offset ({byte_offset}) + byte span ({span_bytes}) exceeds isize::MAX"
        )));
    }
    let base_addr = (tensor.data as usize)
        .checked_add(byte_offset)
        .ok_or_else(|| {
            RustCvError::InvalidDimensions("DLTensor data + byte_offset overflow".to_string())
        })?;
    if !base_addr.is_multiple_of(elem_size) {
        return Err(RustCvError::InvalidDimensions(format!(
            "DLTensor base address (0x{base_addr:x}) is not aligned to {elem_size} bytes"
        )));
    }
    if base_addr.checked_add(span_bytes).is_none() {
        return Err(RustCvError::InvalidDimensions(
            "DLTensor address range wraps pointer space".to_string(),
        ));
    }

    // SAFETY: `byte_offset <= isize::MAX` and `data + byte_offset` stays within the caller's
    // valid CPU allocation per the safety contract of `from_raw` / `mat_*_from_dl_tensor`.
    let base_ptr = unsafe { (tensor.data as *const u8).add(byte_offset) };

    Ok(ValidatedDlTensor {
        elem_type,
        ndim,
        shape,
        strides,
        base_ptr,
        span_bytes,
    })
}

/// Validate that a foreign [`DLTensor`] is a well-formed 2D–4D CPU tensor supported by RustCV.
///
/// # Safety
///
/// `tensor.shape` (and `tensor.strides` when non-null) must be valid for `tensor.ndim` reads.
pub unsafe fn validate_cpu_dl_tensor(tensor: &DLTensor) -> Result<()> {
    // SAFETY: Preconditions match `validate_cpu_dl_tensor_detail`.
    unsafe { validate_cpu_dl_tensor_detail(tensor) }.map(|_| ())
}

struct ImageAxes {
    rows: usize,
    cols: usize,
    channels: u8,
    row_stride: usize,
    col_stride: usize,
    ch_stride: usize,
}

fn interpret_image_axes(v: &ValidatedDlTensor, layout: TensorLayout) -> Result<ImageAxes> {
    let (rows, cols, ch_usize, row_stride, col_stride, ch_stride) = match (v.ndim, layout) {
        (2, _) => (v.shape[0], v.shape[1], 1, v.strides[0], v.strides[1], 0),
        (3, TensorLayout::Hwc) => (
            v.shape[0],
            v.shape[1],
            v.shape[2],
            v.strides[0],
            v.strides[1],
            v.strides[2],
        ),
        (3, TensorLayout::Chw) => (
            v.shape[1],
            v.shape[2],
            v.shape[0],
            v.strides[1],
            v.strides[2],
            v.strides[0],
        ),
        (4, TensorLayout::Hwc) => {
            if v.shape[0] != 1 {
                return Err(RustCvError::InvalidDimensions(format!(
                    "4D DLPack import requires batch size 1, got {}",
                    v.shape[0]
                )));
            }
            (
                v.shape[1],
                v.shape[2],
                v.shape[3],
                v.strides[1],
                v.strides[2],
                v.strides[3],
            )
        }
        (4, TensorLayout::Chw) => {
            if v.shape[0] != 1 {
                return Err(RustCvError::InvalidDimensions(format!(
                    "4D DLPack import requires batch size 1, got {}",
                    v.shape[0]
                )));
            }
            (
                v.shape[2],
                v.shape[3],
                v.shape[1],
                v.strides[2],
                v.strides[3],
                v.strides[1],
            )
        }
        _ => unreachable!("ndim validated in 2..=4"),
    };

    if !matches!(ch_usize, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: u8::try_from(ch_usize).unwrap_or(u8::MAX),
        });
    }

    Ok(ImageAxes {
        rows,
        cols,
        channels: ch_usize as u8,
        row_stride,
        col_stride,
        ch_stride,
    })
}

/// Borrow a CPU [`DLTensor`] as a zero-copy [`MatView`] without copying pixel memory.
///
/// Succeeds for 2D `[H, W]`, HWC `[H, W, C]` / `[1, H, W, C]`, or 1-channel CHW
/// `[1, H, W]` / `[1, 1, H, W]` tensors whose inner pixel/channel strides are tightly packed
/// (`col_stride == channels`, `ch_stride == 1` when `channels > 1`) and `row_stride >= cols * channels`.
/// For multi-channel `CHW` or arbitrarily strided tensors, use [`mat_from_dl_tensor`].
///
/// # Safety
///
/// The memory pointed to by `tensor.data + tensor.byte_offset` spanning the tensor's extent must
/// remain valid, initialized, and immutable for the lifetime `'a`.
pub unsafe fn mat_view_from_dl_tensor<'a>(
    tensor: &'a DLTensor,
    layout: TensorLayout,
) -> Result<MatView<'a>> {
    // SAFETY: Caller upholds `DLTensor` descriptor and backing-memory lifetime `'a`.
    let v = unsafe { validate_cpu_dl_tensor_detail(tensor) }?;
    let axes = interpret_image_axes(&v, layout)?;

    if layout == TensorLayout::Chw && axes.channels > 1 {
        return Err(RustCvError::UnsupportedFormat(
            "MatView only represents HWC interleaved or 1-channel tensors; use to_mat(TensorLayout::Chw) for multi-channel CHW DLPack tensors"
                .to_string(),
        ));
    }

    let ch = usize::from(axes.channels);
    if axes.cols > 1 && axes.col_stride != ch {
        return Err(RustCvError::UnsupportedFormat(format!(
            "zero-copy MatView requires packed pixel col stride ({ch}), got {}",
            axes.col_stride
        )));
    }
    if ch > 1 && axes.ch_stride != 1 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "zero-copy MatView requires contiguous channel stride (1), got {}",
            axes.ch_stride
        )));
    }
    let min_row_elems = axes.cols.checked_mul(ch).ok_or_else(|| {
        RustCvError::InvalidDimensions("DLPack row element width overflow".to_string())
    })?;
    if axes.rows > 1 && axes.row_stride < min_row_elems {
        return Err(RustCvError::UnsupportedFormat(format!(
            "zero-copy MatView requires non-overlapping row stride >= {min_row_elems}, got {}",
            axes.row_stride
        )));
    }

    let elem_size = v.elem_type.byte_size();
    let effective_row_elems = if axes.rows > 1 {
        axes.row_stride
    } else {
        min_row_elems
    };
    let step = effective_row_elems
        .checked_mul(elem_size)
        .ok_or_else(|| RustCvError::InvalidDimensions("DLPack byte step overflow".to_string()))?;

    // SAFETY: `v.base_ptr` and `v.span_bytes <= isize::MAX` were validated above and backed by
    // caller's lifetime `'a`.
    let bytes = unsafe { slice::from_raw_parts(v.base_ptr, v.span_bytes) };
    Ok(MatView::from_validated_slice(
        bytes,
        axes.rows as i32,
        axes.cols as i32,
        step,
        axes.channels,
        v.elem_type,
    ))
}

/// Default dense byte ceiling applied when materializing a broadcast (zero-stride)
/// `DLTensor` through [`mat_from_dl_tensor`] without an explicit `max_bytes` limit.
const DEFAULT_MAX_BROADCAST_MATERIALIZE_BYTES: usize = 512 * 1024 * 1024;

/// Import a validated CPU [`DLTensor`] into an owned tightly packed [`Mat`] with `layout`.
///
/// Supports arbitrary valid non-negative strides across 2D `[H, W]`, 3D `[H, W, C]` / `[C, H, W]`,
/// and 4D `[1, H, W, C]` / `[1, C, H, W]` tensors.
///
/// When any axis with length `> 1` has stride `0` (broadcast expansion), dense output is
/// capped at `512 MiB` to prevent allocation amplification from tiny backing buffers. Use
/// [`mat_from_dl_tensor_with_max_bytes`] to enforce a custom ceiling for any tensor.
///
/// # Safety
///
/// `tensor.shape`, optional `tensor.strides`, and the CPU memory range spanned by `tensor` must
/// be valid and readable for the duration of this call.
pub unsafe fn mat_from_dl_tensor(tensor: &DLTensor, layout: TensorLayout) -> Result<Mat> {
    // SAFETY: Caller upholds `DLTensor` descriptor and backing-memory readability.
    unsafe { mat_from_dl_tensor_inner(tensor, layout, None) }
}

/// Import a validated CPU [`DLTensor`] into an owned tightly packed [`Mat`] with `layout`,
/// rejecting any tensor whose materialized dense byte size exceeds `max_bytes`.
///
/// # Safety
///
/// `tensor.shape`, optional `tensor.strides`, and the CPU memory range spanned by `tensor` must
/// be valid and readable for the duration of this call.
pub unsafe fn mat_from_dl_tensor_with_max_bytes(
    tensor: &DLTensor,
    layout: TensorLayout,
    max_bytes: usize,
) -> Result<Mat> {
    // SAFETY: Caller upholds `DLTensor` descriptor and backing-memory readability.
    unsafe { mat_from_dl_tensor_inner(tensor, layout, Some(max_bytes)) }
}

unsafe fn mat_from_dl_tensor_inner(
    tensor: &DLTensor,
    layout: TensorLayout,
    explicit_max_bytes: Option<usize>,
) -> Result<Mat> {
    // SAFETY: Caller upholds `DLTensor` descriptor and backing-memory readability.
    let v = unsafe { validate_cpu_dl_tensor_detail(tensor) }?;
    let axes = interpret_image_axes(&v, layout)?;
    let elem_size = v.elem_type.byte_size();
    let ch = usize::from(axes.channels);

    let dense_bytes = axes
        .rows
        .checked_mul(axes.cols)
        .and_then(|px| px.checked_mul(ch))
        .and_then(|elems| elems.checked_mul(elem_size))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded(format!(
                "DLPack tensor {}x{}x{} ({:?}) dense byte size overflow",
                axes.cols, axes.rows, axes.channels, v.elem_type
            ))
        })?;

    let has_broadcast_stride = (axes.rows > 1 && axes.row_stride == 0)
        || (axes.cols > 1 && axes.col_stride == 0)
        || (ch > 1 && axes.ch_stride == 0);

    let effective_limit = match explicit_max_bytes {
        Some(limit) => Some(limit),
        None if has_broadcast_stride => Some(DEFAULT_MAX_BROADCAST_MATERIALIZE_BYTES),
        None => None,
    };
    if let Some(limit) = effective_limit {
        if dense_bytes > limit {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "DLPack tensor {}x{}x{} ({dense_bytes} bytes) exceeds materialization limit ({limit} bytes)",
                axes.cols, axes.rows, axes.channels
            )));
        }
    }

    let mut out = Mat::try_new_with_layout(
        axes.rows as i32,
        axes.cols as i32,
        axes.channels,
        v.elem_type,
        layout,
    )?;

    // SAFETY: `v.base_ptr` and `v.span_bytes <= isize::MAX` validated above.
    let src_bytes = unsafe { slice::from_raw_parts(v.base_ptr, v.span_bytes) };

    match layout {
        TensorLayout::Hwc => {
            let contiguous_row =
                (axes.cols <= 1 || axes.col_stride == ch) && (ch <= 1 || axes.ch_stride == 1);
            let row_byte_w = axes.cols * ch * elem_size;
            for r in 0..axes.rows {
                let dst_row = out.row_bytes_mut(r as i32);
                if contiguous_row {
                    let src_off = r * axes.row_stride * elem_size;
                    dst_row[..row_byte_w]
                        .copy_from_slice(&src_bytes[src_off..src_off + row_byte_w]);
                } else {
                    for x in 0..axes.cols {
                        for c in 0..ch {
                            let src_elem =
                                r * axes.row_stride + x * axes.col_stride + c * axes.ch_stride;
                            let src_off = src_elem * elem_size;
                            let dst_off = (x * ch + c) * elem_size;
                            dst_row[dst_off..dst_off + elem_size]
                                .copy_from_slice(&src_bytes[src_off..src_off + elem_size]);
                        }
                    }
                }
            }
        }
        TensorLayout::Chw => {
            let contiguous_plane_row = axes.cols <= 1 || axes.col_stride == 1;
            let row_byte_w = axes.cols * elem_size;
            for c in 0..ch {
                for r in 0..axes.rows {
                    let dst_row = out.try_plane_row_bytes_mut(c as u8, r as i32)?;
                    if contiguous_plane_row {
                        let src_off = (c * axes.ch_stride + r * axes.row_stride) * elem_size;
                        dst_row[..row_byte_w]
                            .copy_from_slice(&src_bytes[src_off..src_off + row_byte_w]);
                    } else {
                        for x in 0..axes.cols {
                            let src_elem =
                                c * axes.ch_stride + r * axes.row_stride + x * axes.col_stride;
                            let src_off = src_elem * elem_size;
                            let dst_off = x * elem_size;
                            dst_row[dst_off..dst_off + elem_size]
                                .copy_from_slice(&src_bytes[src_off..src_off + elem_size]);
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

impl Mat {
    /// Borrow this [`Mat`] as a zero-copy, zero-allocation CPU DLPack view ([`DlPackView`]).
    ///
    /// - `batched == false`: `[H, W, C]` (`TensorLayout::Hwc`) or `[C, H, W]` (`TensorLayout::Chw`).
    /// - `batched == true`: `[1, H, W, C]` (`TensorLayout::Hwc`) or `[1, C, H, W]` (`TensorLayout::Chw`).
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::InvalidDimensions`] if `self` is empty, truncated, its byte `step`
    /// is not a multiple of `elem_type.byte_size()`, or its buffer pointer is misaligned for
    /// `elem_type`.
    pub fn as_dlpack_view(&self, batched: bool) -> Result<DlPackView<'_>> {
        let spec = validate_mat_for_dlpack_export(self, batched)?;
        Ok(DlPackView {
            data: self.data.as_ptr(),
            ndim: spec.ndim,
            dtype: spec.dtype,
            shape: spec.shape,
            strides: spec.strides,
            _marker: PhantomData,
        })
    }

    /// Consume this [`Mat`] and export it as a zero-copy owned [`DlPackTensor`] (`DLManagedTensor`)
    /// with a sound Rust `deleter` callback.
    ///
    /// - `batched == false`: `[H, W, C]` (`Hwc`) or `[C, H, W]` (`Chw`).
    /// - `batched == true`: `[1, H, W, C]` (`Hwc`) or `[1, C, H, W]` (`Chw`).
    pub fn into_dlpack(self, batched: bool) -> Result<DlPackTensor> {
        let spec = validate_mat_for_dlpack_export(&self, batched)?;
        Ok(build_owned_dlpack(OwnedDlPackStorage::Vec(self.data), spec))
    }

    /// Consume this [`Mat`] and export it as a zero-copy owned DLPack v1.0
    /// [`DlPackTensorVersioned`] (`DLManagedTensorVersioned` with [`DLPackVersion::V1_0`]).
    pub fn into_dlpack_versioned(self, batched: bool) -> Result<DlPackTensorVersioned> {
        let spec = validate_mat_for_dlpack_export(&self, batched)?;
        Ok(build_owned_dlpack_versioned(
            OwnedDlPackStorage::Vec(self.data),
            spec,
        ))
    }
}

impl AlignedMat {
    /// Borrow this [`AlignedMat`] as a zero-copy, zero-allocation 3D CPU DLPack view
    /// (`[H, W, C]` for `Hwc` or `[C, H, W]` for `Chw`).
    pub fn as_dlpack_view(&self) -> Result<DlPackView<'_>> {
        let spec = validate_aligned_mat_for_dlpack_export(self, false)?;
        Ok(DlPackView {
            data: self.as_ptr(),
            ndim: spec.ndim,
            dtype: spec.dtype,
            shape: spec.shape,
            strides: spec.strides,
            _marker: PhantomData,
        })
    }

    /// Borrow this [`AlignedMat`] as a zero-copy, zero-allocation 4D batched CPU DLPack view
    /// (`[1, H, W, C]` for `Hwc` or `[1, C, H, W]` for `Chw`).
    pub fn as_dlpack_view_4d(&self) -> Result<DlPackView<'_>> {
        let spec = validate_aligned_mat_for_dlpack_export(self, true)?;
        Ok(DlPackView {
            data: self.as_ptr(),
            ndim: spec.ndim,
            dtype: spec.dtype,
            shape: spec.shape,
            strides: spec.strides,
            _marker: PhantomData,
        })
    }

    /// Consume this [`AlignedMat`] and export it as a zero-copy owned [`DlPackTensor`]
    /// (`DLManagedTensor`), preserving the backing [`AlignedBuf`] alignment and deleter.
    pub fn into_dlpack(self) -> Result<DlPackTensor> {
        let spec = validate_aligned_mat_for_dlpack_export(&self, false)?;
        Ok(build_owned_dlpack(
            OwnedDlPackStorage::Aligned(self.into_buf()),
            spec,
        ))
    }

    /// Consume this [`AlignedMat`] and export it as a zero-copy owned DLPack v1.0
    /// [`DlPackTensorVersioned`] (`DLManagedTensorVersioned` with [`DLPackVersion::V1_0`]),
    /// preserving the backing [`AlignedBuf`] alignment and deleter.
    pub fn into_dlpack_versioned(self) -> Result<DlPackTensorVersioned> {
        let spec = validate_aligned_mat_for_dlpack_export(&self, false)?;
        Ok(build_owned_dlpack_versioned(
            OwnedDlPackStorage::Aligned(self.into_buf()),
            spec,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::core::aligned::SIMD_ALIGN;
    use crate::core::f16::F16;

    #[test]
    fn dlpack_abi_types_match_c_spec_constants_and_element_roundtrip() {
        assert_eq!(DLPackVersion::V1_0, DLPackVersion { major: 1, minor: 0 });
        assert_eq!(DLDeviceType::CPU.0, 1);
        assert_eq!(DLDeviceType::CUDA.0, 2);
        assert_eq!(DLDeviceType::VULKAN.0, 7);
        assert_eq!(DLDeviceType::METAL.0, 8);
        assert_eq!(DLDeviceType::ROCM.0, 10);
        assert_eq!(DLDeviceType::WEBGPU.0, 15);
        assert_eq!(std::mem::size_of::<DLDevice>(), 8);
        assert_eq!(std::mem::size_of::<DLDataType>(), 4);

        for elem in [
            ElementType::U8,
            ElementType::U16,
            ElementType::I16,
            ElementType::F16,
            ElementType::F32,
        ] {
            let dt = DLDataType::from_element_type(elem);
            assert_eq!(dt.to_element_type().unwrap(), elem);
        }

        // Unsupported lanes / BFloat16 rejected cleanly
        assert!(DLDataType {
            code: DLDataTypeCode::FLOAT.0,
            bits: 32,
            lanes: 4,
        }
        .to_element_type()
        .is_err());
        assert!(DLDataType {
            code: DLDataTypeCode::BFLOAT.0,
            bits: 16,
            lanes: 1,
        }
        .to_element_type()
        .is_err());
    }

    #[test]
    fn mat_dlpack_export_and_import_roundtrip_hwc_chw_batched_strided_and_all_types() {
        // 1. Strided 64B-aligned CHW F32 -> [1, 3, 5, 7] (exact YOLOv8/ORT shape)
        let mut chw_f32 =
            Mat::try_new_aligned(5, 7, 3, ElementType::F32, TensorLayout::Chw, SIMD_ALIGN).unwrap();
        assert_eq!(chw_f32.step, 64); // 7 * 4 = 28 -> padded to 64B = 16 f32 elements/row
        for c in 0..3u8 {
            for r in 0..5i32 {
                let row = chw_f32.try_plane_row_bytes_mut(c, r).unwrap();
                for x in 0..7usize {
                    let val = (f32::from(c) * 100.0) + (r as f32 * 10.0) + (x as f32);
                    row[x * 4..(x + 1) * 4].copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
        let orig_ptr = chw_f32.data.as_ptr();
        let f32_aligned = (orig_ptr as usize).is_multiple_of(core::mem::align_of::<f32>());

        // Borrowed zero-copy view (Vec<u8> may legitimately be 1-byte aligned under Miri).
        if cfg!(not(miri)) || f32_aligned {
            let view = chw_f32.as_dlpack_view(true).unwrap();
            assert_eq!(view.shape(), &[1, 3, 5, 7]);
            assert_eq!(view.strides(), &[3 * 5 * 16, 5 * 16, 16, 1]);
            let dl_t = view.as_dl_tensor();
            assert_eq!(dl_t.data as *const u8, orig_ptr);
            assert_eq!(dl_t.device, DLDevice::cpu());
        } else {
            assert!(matches!(
                chw_f32.as_dlpack_view(true),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        // Owned classic DLManagedTensor (zero-copy pointer preserved!)
        let chw_f32_clone = chw_f32.clone();
        if cfg!(not(miri))
            || (chw_f32_clone.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
        {
            let owned = chw_f32_clone.into_dlpack(true).unwrap();
            assert_eq!(owned.shape(), &[1, 3, 5, 7]);
            assert_eq!(owned.strides(), Some(&[240i64, 80, 16, 1][..]));
            // Raw FFI roundtrip via into_raw -> from_raw
            let raw = owned.into_raw();
            let adopted = unsafe { DlPackTensor::from_raw(raw) }.unwrap();
            let imported = adopted.to_mat(TensorLayout::Chw).unwrap();
            assert_eq!(imported.rows, 5);
            assert_eq!(imported.cols, 7);
            assert_eq!(imported.channels, 3);
            assert_eq!(imported.elem_type, ElementType::F32);
            assert_eq!(imported.layout, TensorLayout::Chw);
            for c in 0..3u8 {
                for r in 0..5i32 {
                    assert_eq!(
                        imported.try_plane_row_bytes(c, r).unwrap(),
                        chw_f32.try_plane_row_bytes(c, r).unwrap()
                    );
                }
            }
        } else {
            assert!(matches!(
                chw_f32_clone.into_dlpack(true),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        // Owned DLPack v1.0 versioned tensor (3D CHW F16)
        let mut chw_f16 = Mat::try_new_chw(4, 6, 3, ElementType::F16).unwrap();
        for c in 0..3u8 {
            for r in 0..4i32 {
                let row = chw_f16.try_plane_row_bytes_mut(c, r).unwrap();
                for x in 0..6usize {
                    let v = F16::from_f32((c as f32) + (r as f32) * 0.25 + (x as f32) * 0.125);
                    row[x * 2..(x + 1) * 2].copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
        let chw_f16_clone = chw_f16.clone();
        if cfg!(not(miri))
            || (chw_f16_clone.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<F16>())
        {
            let ver = chw_f16_clone.into_dlpack_versioned(false).unwrap();
            assert_eq!(ver.version(), DLPackVersion::V1_0);
            assert_eq!(ver.flags(), 0);
            assert_eq!(ver.shape(), &[3, 4, 6]);
            let ver_raw = ver.into_raw();
            let ver_adopted = unsafe { DlPackTensorVersioned::from_raw(ver_raw) }.unwrap();
            assert_eq!(ver_adopted.elem_type().unwrap(), ElementType::F16);
            let ver_mat = ver_adopted.to_mat(TensorLayout::Chw).unwrap();
            assert_eq!(ver_mat.data, chw_f16.data);
        } else {
            assert!(matches!(
                chw_f16_clone.into_dlpack_versioned(false),
                Err(RustCvError::InvalidDimensions(_))
            ));
        }

        // 2. Strided HWC U8 -> [H, W, C] zero-copy MatView roundtrip
        let mut hwc =
            Mat::try_new_aligned(6, 5, 3, ElementType::U8, TensorLayout::Hwc, 16).unwrap();
        assert_eq!(hwc.step, 16); // 5*3 = 15 -> padded to 16
        for r in 0..6i32 {
            let row = hwc.row_bytes_mut(r);
            for (i, b) in row.iter_mut().enumerate() {
                *b = ((r as usize * 17 + i * 3) & 0xFF) as u8;
            }
        }
        let hwc_dl = hwc.clone().into_dlpack(false).unwrap();
        assert_eq!(hwc_dl.shape(), &[6, 5, 3]);
        assert_eq!(hwc_dl.strides(), Some(&[16i64, 3, 1][..]));
        let mv = hwc_dl.as_mat_view(TensorLayout::Hwc).unwrap();
        assert_eq!(mv.rows(), 6);
        assert_eq!(mv.cols(), 5);
        assert_eq!(mv.step(), 16);
        assert_eq!(
            mv.row_bytes(0).as_ptr(),
            hwc_dl.as_dl_tensor().data as *const u8
        );
        for r in 0..6i32 {
            assert_eq!(mv.row_bytes(r), hwc.row_bytes(r));
        }

        // 3. I16 & U16 HWC batched [1, H, W, C] roundtrip
        for elem in [ElementType::I16, ElementType::U16] {
            let mut m = Mat::try_new_with_type(3, 4, 1, elem).unwrap();
            for (i, chunk) in m.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *chunk = ((i as i16) * -7).to_ne_bytes();
            }
            let m_clone = m.clone();
            if cfg!(not(miri))
                || (m_clone.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<u16>())
            {
                let dl = m_clone.into_dlpack(true).unwrap();
                assert_eq!(dl.shape(), &[1, 3, 4, 1]);
                let back = dl.to_mat(TensorLayout::Hwc).unwrap();
                assert_eq!(back.data, m.data);
            } else {
                assert!(matches!(
                    m_clone.into_dlpack(true),
                    Err(RustCvError::InvalidDimensions(_))
                ));
            }
        }
    }

    #[test]
    fn foreign_dlpack_byte_offset_null_strides_deleter_and_error_guards() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);

        struct ForeignCtx {
            buf: Vec<u16>,
            shape: [i64; 2],
        }
        unsafe extern "C" fn foreign_deleter(ptr: *mut DLManagedTensor) {
            DROPS.fetch_add(1, Ordering::SeqCst);
            let managed = unsafe { Box::from_raw(ptr) };
            let _ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<ForeignCtx>()) };
        }

        // 1. Valid 2D compact (`strides = NULL`) U16 tensor with non-zero `byte_offset = 4`
        let ctx_ptr = Box::into_raw(Box::new(ForeignCtx {
            buf: vec![999, 888, 10, 20, 30, 40, 50, 60],
            shape: [2, 3],
        }));
        let raw = Box::into_raw(Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: unsafe { (*ctx_ptr).buf.as_mut_ptr().cast::<c_void>() },
                device: DLDevice::cpu(),
                ndim: 2,
                dtype: DLDataType::from_element_type(ElementType::U16),
                shape: unsafe { ptr::addr_of_mut!((*ctx_ptr).shape).cast::<i64>() },
                strides: ptr::null_mut(),
                byte_offset: 4, // skips first 2 u16 values (999, 888)
            },
            manager_ctx: ctx_ptr.cast::<c_void>(),
            deleter: Some(foreign_deleter),
        }));

        let before = DROPS.load(Ordering::SeqCst);
        {
            let adopted = unsafe { DlPackTensor::from_raw(raw) }.unwrap();
            assert_eq!(adopted.strides(), None);
            let view = adopted.as_mat_view(TensorLayout::Hwc).unwrap();
            assert_eq!(view.rows(), 2);
            assert_eq!(view.cols(), 3);
            assert_eq!(view.channels(), 1);
            let mat = adopted.to_mat(TensorLayout::Hwc).unwrap();
            assert_eq!(mat.at_u16(0, 0), Some(10));
            assert_eq!(mat.at_u16(1, 2), Some(60));
        }
        assert_eq!(DROPS.load(Ordering::SeqCst), before + 1);

        // 2. Non-CPU GPU tensor (`kDLCUDA`) rejected AND deleter called automatically (no leak!)
        let gpu_ctx = Box::into_raw(Box::new(ForeignCtx {
            buf: vec![1, 2, 3, 4],
            shape: [2, 2],
        }));
        let gpu_raw = Box::into_raw(Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: unsafe { (*gpu_ctx).buf.as_mut_ptr().cast::<c_void>() },
                device: DLDevice {
                    device_type: DLDeviceType::CUDA,
                    device_id: 0,
                },
                ndim: 2,
                dtype: DLDataType::from_element_type(ElementType::U16),
                shape: unsafe { ptr::addr_of_mut!((*gpu_ctx).shape).cast::<i64>() },
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: gpu_ctx.cast::<c_void>(),
            deleter: Some(foreign_deleter),
        }));
        let before_gpu = DROPS.load(Ordering::SeqCst);
        let gpu_res = unsafe { DlPackTensor::from_raw(gpu_raw) };
        assert!(matches!(gpu_res, Err(RustCvError::UnsupportedFormat(_))));
        assert_eq!(DROPS.load(Ordering::SeqCst), before_gpu + 1);

        // 3. Odd byte step on F32 Mat rejected cleanly on export
        let bad_step_mat = Mat {
            data: vec![0u8; 64],
            rows: 2,
            cols: 2,
            step: 9, // not divisible by 4!
            channels: 1,
            elem_type: ElementType::F32,
            color_space: crate::core::mat::ColorSpace::Srgb,
            color_range: crate::core::mat::ColorRange::Full,
            layout: TensorLayout::Hwc,
        };
        assert!(matches!(
            bad_step_mat.as_dlpack_view(false),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // 4. Null pointer & empty Mat rejected
        assert!(unsafe { DlPackTensor::from_raw(ptr::null_mut()) }.is_err());
        assert!(unsafe { DlPackTensorVersioned::from_raw(ptr::null_mut()) }.is_err());
        assert!(Mat::empty().into_dlpack(false).is_err());
    }

    #[test]
    fn broadcast_stride_materialization_enforces_default_and_explicit_byte_caps() {
        let mut backing = [0xABu8; 1];

        // 1. 1-byte [100_000, 100_000, 1] zero-stride broadcast tensor (~10 GB) rejected by default cap.
        let mut huge_shape = [100_000i64, 100_000, 1];
        let mut zero_strides = [0i64, 0, 0];
        let huge_tensor = DLTensor {
            data: backing.as_mut_ptr().cast::<c_void>(),
            device: DLDevice {
                device_type: DLDeviceType::CPU,
                device_id: 0,
            },
            ndim: 3,
            dtype: DLDataType::from_element_type(ElementType::U8),
            shape: huge_shape.as_mut_ptr(),
            strides: zero_strides.as_mut_ptr(),
            byte_offset: 0,
        };
        // SAFETY: `backing`, `huge_shape`, and `zero_strides` are valid for the duration of the call.
        let default_err = unsafe { mat_from_dl_tensor(&huge_tensor, TensorLayout::Hwc) };
        assert!(
            matches!(default_err, Err(RustCvError::MemoryLimitExceeded(_))),
            "expected MemoryLimitExceeded for 10 GB broadcast tensor, got {default_err:?}"
        );

        // 2. Explicit `max_bytes` rejects a 10_000 x 10_000 broadcast tensor (100 MB) under a 1 MiB cap.
        let mut med_shape = [10_000i64, 10_000, 1];
        let med_tensor = DLTensor {
            data: backing.as_mut_ptr().cast::<c_void>(),
            device: DLDevice {
                device_type: DLDeviceType::CPU,
                device_id: 0,
            },
            ndim: 3,
            dtype: DLDataType::from_element_type(ElementType::U8),
            shape: med_shape.as_mut_ptr(),
            strides: zero_strides.as_mut_ptr(),
            byte_offset: 0,
        };
        // SAFETY: `backing`, `med_shape`, and `zero_strides` are valid for the duration of the call.
        let explicit_err = unsafe {
            mat_from_dl_tensor_with_max_bytes(&med_tensor, TensorLayout::Hwc, 1024 * 1024)
        };
        assert!(
            matches!(explicit_err, Err(RustCvError::MemoryLimitExceeded(_))),
            "expected MemoryLimitExceeded under 1 MiB cap, got {explicit_err:?}"
        );

        // 3. Small broadcast tensor within cap succeeds and fills all pixels with 0xAB.
        let mut small_shape = [4i64, 4, 1];
        let small_tensor = DLTensor {
            data: backing.as_mut_ptr().cast::<c_void>(),
            device: DLDevice {
                device_type: DLDeviceType::CPU,
                device_id: 0,
            },
            ndim: 3,
            dtype: DLDataType::from_element_type(ElementType::U8),
            shape: small_shape.as_mut_ptr(),
            strides: zero_strides.as_mut_ptr(),
            byte_offset: 0,
        };
        // SAFETY: `backing`, `small_shape`, and `zero_strides` are valid for the duration of the call.
        let mat =
            unsafe { mat_from_dl_tensor_with_max_bytes(&small_tensor, TensorLayout::Hwc, 64) }
                .expect("small broadcast within cap must succeed");
        assert_eq!((mat.rows, mat.cols, mat.channels), (4, 4, 1));
        assert!(mat.data.iter().all(|&b| b == 0xAB));
    }
}
