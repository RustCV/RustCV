//! Structured error types for `rustcv`.

use thiserror::Error;

/// Unified error type returned by all fallible operations in `rustcv`.
#[derive(Debug, Error)]
pub enum RustCvError {
    /// Underlying camera capture or hardware decoding error.
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    #[error("camera error: {0}")]
    Camera(#[from] rustcv_camera::CameraError),

    /// Invalid matrix dimensions (negative, zero where forbidden, or arithmetic overflow).
    #[error("invalid dimensions: {0}")]
    InvalidDimensions(String),

    /// Invalid or out-of-bounds region of interest (ROI).
    #[error("invalid ROI: {0}")]
    InvalidRoi(String),

    /// Unsupported pixel/element format or color conversion.
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),

    /// Unsupported channel count for an operation.
    #[error("unsupported channels: expected {expected}, got {actual}")]
    UnsupportedChannels { expected: String, actual: u8 },

    /// Requested allocation or decoded image exceeds configured safety limits.
    #[error("memory or dimension limit exceeded: {0}")]
    MemoryLimitExceeded(String),

    /// Error encoding or decoding an image file or memory buffer.
    #[error("image codec error: {0}")]
    ImageCodec(String),

    /// Error creating, updating, or polling a HighGUI window.
    #[error("window error: {0}")]
    Window(String),

    /// Underlying I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias using [`RustCvError`].
pub type Result<T> = std::result::Result<T, RustCvError>;
