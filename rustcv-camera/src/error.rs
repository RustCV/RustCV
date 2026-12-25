/// Error types for the rustcv-camera crate.
///
/// Uses `thiserror` for ergonomic error definitions.
/// Library crates should use `thiserror` (not `anyhow`) so callers can match on specific errors.
use std::io;

/// All possible errors returned by this crate.
#[derive(Debug, thiserror::Error)]
pub enum CameraError {
    /// The specified camera device was not found.
    #[error("device not found: {0}")]
    DeviceNotFound(String),

    /// The device is already in use by another process.
    #[error("device busy")]
    DeviceBusy,

    /// The requested pixel format is not supported by the device.
    #[error("format not supported")]
    FormatNotSupported,

    /// The requested resolution is not supported by the device.
    #[error("resolution not supported: {0}x{1}")]
    ResolutionNotSupported(u32, u32),

    /// Attempted to capture frames without starting the stream first.
    #[error("stream not started")]
    StreamNotStarted,

    /// Failed to allocate kernel mmap buffers.
    #[error("buffer allocation failed")]
    BufferAllocationFailed,

    /// Error during pixel format decoding (MJPEG, YUYV, etc.).
    #[error("decode error: {0}")]
    DecodeError(String),

    /// Underlying OS I/O error.
    ///
    /// The `#[from]` attribute auto-implements `From<io::Error>`,
    /// so the `?` operator converts `io::Error` automatically.
    #[error("io error: {0}")]
    Io(#[from] io::Error),
}

/// A type alias for `Result<T, CameraError>`.
///
/// Every fallible function in this crate returns this type,
/// avoiding repetitive `Result<T, CameraError>` signatures.
pub type Result<T> = std::result::Result<T, CameraError>;
