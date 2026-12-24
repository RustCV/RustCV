//! Core matrix data structures, basic geometry/color primitives, and timing utilities.

pub mod mat;
#[cfg(not(target_arch = "wasm32"))]
pub mod tick_meter;
pub mod types;

pub use mat::{ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf};
#[cfg(not(target_arch = "wasm32"))]
pub use tick_meter::TickMeter;
pub use types::{Point, Rect, Scalar};
