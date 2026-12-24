pub mod core;
#[cfg(not(target_arch = "wasm32"))]
pub mod highgui;
pub mod imgcodecs;
pub mod imgproc;
#[cfg(not(target_arch = "wasm32"))]
pub mod videoio;

// Re-export 核心类型，方便 prelude 使用
pub use core::mat::Mat;
#[cfg(not(target_arch = "wasm32"))]
pub use rustcv_camera::{Camera, CameraConfig, Frame, OwnedFrame, PixelFormat};

/// 预置模块，用户可以通过 `use rustcv::prelude::*;` 导入常用项
pub mod prelude {
    pub use crate::core::mat::Mat;
    pub use crate::core::tick_meter::TickMeter; // 高精度计时器
    #[cfg(not(target_arch = "wasm32"))]
    pub use crate::videoio::VideoCapture;
}
