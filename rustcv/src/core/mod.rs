//! Core matrix data structures, basic geometry/color primitives, and timing utilities.

pub mod aligned;
pub mod f16;
pub mod mat;
pub mod pool;
#[cfg(not(target_arch = "wasm32"))]
pub mod tick_meter;
pub mod types;

pub use crate::simd::simd_backend;
pub use aligned::{AlignedBuf, PAGE_ALIGN, SIMD_ALIGN};
pub use f16::F16;
pub use mat::{
    ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf, TensorLayout,
};
pub use pool::{MatPool, PooledMat};
#[cfg(not(target_arch = "wasm32"))]
pub use tick_meter::TickMeter;
pub use types::{Point, Rect, Scalar};
