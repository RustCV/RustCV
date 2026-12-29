//! Core matrix data structures, basic geometry/color primitives, and timing utilities.

pub mod aligned;
pub mod dlpack;
pub mod f16;
pub mod mat;
#[cfg(feature = "ndarray")]
pub mod ndarray_interop;
pub mod parallel;
pub mod pool;
#[cfg(not(target_arch = "wasm32"))]
pub mod tick_meter;
pub mod types;

pub use crate::simd::simd_backend;
pub use aligned::{AlignedBuf, AlignedMat, PAGE_ALIGN, SIMD_ALIGN};
pub use dlpack::{
    DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLManagedTensor, DLManagedTensorVersioned,
    DLPackVersion, DLTensor, DlPackTensor, DlPackTensorVersioned, DlPackView,
    DLPACK_FLAG_BITMASK_IS_COPIED, DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED,
    DLPACK_FLAG_BITMASK_READ_ONLY,
};
pub use f16::F16;
pub use mat::{
    ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf, TensorLayout,
};
#[cfg(feature = "ndarray")]
pub use ndarray_interop::MatElement;
pub use parallel::{
    parallel_config, parallel_enabled, set_parallel_config, ParallelConfig, ParallelPool,
    DEFAULT_MIN_PARALLEL_PIXELS, DEFAULT_MIN_ROWS_PER_CHUNK,
};
pub use pool::{AlignedMatPool, MatPool, PooledAlignedMat, PooledMat};
#[cfg(not(target_arch = "wasm32"))]
pub use tick_meter::TickMeter;
pub use types::{Point, Rect, Scalar};
