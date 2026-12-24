pub mod core;
pub mod error;
#[cfg(all(feature = "highgui", not(target_arch = "wasm32")))]
pub mod highgui;
#[cfg(feature = "imgcodecs")]
pub mod imgcodecs;
pub mod imgproc;
#[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
pub mod videoio;

// Re-export core types and structured error API.
pub use core::mat::{ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf};
pub use core::types::{Point, Rect, Scalar};
pub use error::{Result, RustCvError};
#[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
pub use rustcv_camera::{Camera, CameraConfig, Frame, OwnedFrame, PixelFormat};

/// Convenience prelude (`use rustcv::prelude::*;`).
pub mod prelude {
    pub use crate::core::mat::{
        ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf,
    };
    #[cfg(not(target_arch = "wasm32"))]
    pub use crate::core::tick_meter::TickMeter;
    pub use crate::core::types::{Point, Rect, Scalar};
    pub use crate::error::{Result, RustCvError};
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    pub use crate::videoio::VideoCapture;
}
