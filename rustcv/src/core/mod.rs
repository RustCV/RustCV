//! Core matrix data structures, basic geometry/color primitives, and timing utilities.

pub mod f16;
pub mod mat;
#[cfg(not(target_arch = "wasm32"))]
pub mod tick_meter;
pub mod types;

pub use f16::F16;
pub use mat::{
    ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf, TensorLayout,
};
#[cfg(not(target_arch = "wasm32"))]
pub use tick_meter::TickMeter;
pub use types::{Point, Rect, Scalar};
