//! `rustcv-camera` — Cross-platform synchronous camera capture with zero-copy frame access
//! and a pluggable [`CameraBackend`] Hardware Abstraction Layer (HAL).
//!
//! # Two API styles
//!
//! ## Rust-idiomatic (zero-copy)
//!
//! ```no_run
//! use rustcv_camera::Camera;
//!
//! let mut cam = Camera::open(0).unwrap();
//! while let Ok(frame) = cam.next_frame() {
//!     // frame.data() is zero-copy: points directly to kernel/backend buffer
//!     println!("{}x{} {} bytes", frame.width(), frame.height(), frame.data().len());
//! }
//! ```
//!
//! ## OpenCV-compatible (auto-decode)
//!
//! ```no_run
//! use rustcv_camera::{VideoCapture, Mat};
//!
//! let mut cap = VideoCapture::open(0).unwrap();
//! let mut frame = Mat::new();
//! while cap.read(&mut frame).unwrap() {
//!     println!("{}x{}", frame.cols(), frame.rows());
//! }
//! ```

#![warn(missing_docs)]

// ─── Modules ────────────────────────────────────────────────────────────────

pub mod backend;
mod camera;
mod config;
pub mod decode;
mod error;
mod frame;
pub mod hal;
mod mat;
mod negotiate;
mod pixel_format;
pub(crate) mod simd;
mod videocapture;

// ─── Public re-exports ──────────────────────────────────────────────────────

#[cfg(all(target_os = "linux", feature = "libcamera"))]
pub use backend::libcamera::LibcameraBackend;
#[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
pub use backend::uvc::UvcBackend;
pub use backend::PlatformBackend;
pub use camera::Camera;
pub use config::{CameraConfig, FrameDecodeLimits, ResolvedConfig};
pub use error::{CameraError, Result};
pub use frame::{Frame, OwnedFrame};
pub use hal::{
    CameraBackend, CameraControls, CameraMode, CancelHandle, CancelWakerGuard, ClockDomain,
    ColorRange, ColorSpace, DeviceInfo, FrameMetadata, FrameSlot, PermissionStatus, RawFrame,
    StreamStats,
};
pub use mat::Mat;
pub use pixel_format::{fcc, PixelFormat};
pub use simd::simd_backend;
pub use videocapture::VideoCapture;
