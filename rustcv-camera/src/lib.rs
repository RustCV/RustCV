//! `rustcv-camera` — Cross-platform camera capture with zero-copy frame access.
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
//!     // frame.data() is zero-copy: points directly to kernel mmap buffer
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
//!     // frame is decoded BGR, ready for processing
//!     println!("{}x{}", frame.cols(), frame.rows());
//! }
//! ```

// ─── Modules ────────────────────────────────────────────────────────────────

pub(crate) mod backend;
mod camera;
mod config;
pub mod decode;
mod error;
mod frame;
mod mat;
mod negotiate;
mod pixel_format;
mod videocapture;

// ─── Public re-exports ──────────────────────────────────────────────────────

pub use camera::Camera;
pub use config::{CameraConfig, ResolvedConfig};
pub use error::{CameraError, Result};
pub use frame::{Frame, OwnedFrame};
pub use mat::Mat;
pub use pixel_format::PixelFormat;
pub use videocapture::VideoCapture;
