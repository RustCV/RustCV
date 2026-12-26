//! Structured error types for `rustcv-camera`.

use std::io;

/// All possible errors returned by `rustcv-camera`.
#[derive(Debug, thiserror::Error)]
pub enum CameraError {
    /// The specified camera device was not found.
    #[error("device not found: {0}")]
    DeviceNotFound(String),

    /// The device is already in use by another process.
    #[error("device busy")]
    DeviceBusy,

    /// Camera access was denied by OS privacy settings or filesystem permissions.
    #[error("permission denied: {0}")]
    PermissionDenied(String),

    /// The requested pixel format is not supported by the device.
    #[error("format not supported")]
    FormatNotSupported,

    /// The requested resolution is not supported by the device.
    #[error("resolution not supported: {0}x{1}")]
    ResolutionNotSupported(u32, u32),

    /// Attempted to capture frames without starting the stream first (or after stop).
    #[error("stream not started")]
    StreamNotStarted,

    /// The frame source reached a clean end-of-stream (for example a finite simulated or file source).
    #[error("end of stream")]
    EndOfStream,

    /// Failed to allocate kernel mmap or staging buffers.
    #[error("buffer allocation failed")]
    BufferAllocationFailed,

    /// Waiting for the next frame exceeded the configured timeout duration.
    #[error("frame capture timed out")]
    Timeout,

    /// The camera device was disconnected or encountered a fatal stream error.
    #[error("device disconnected: {0}")]
    Disconnected(String),

    /// A blocking capture call was aborted via [`crate::hal::CancelHandle`].
    #[error("capture cancelled")]
    Cancelled,

    /// The requested hardware control is not supported by this device or backend.
    #[error("control not supported: {0}")]
    ControlNotSupported(String),

    /// Error during pixel format decoding (MJPEG, YUYV, NV12, limits, etc.).
    #[error("decode error: {0}")]
    DecodeError(String),

    /// Underlying OS I/O error.
    #[error("io error: {0}")]
    Io(#[from] io::Error),
}

/// Convenience result alias for `rustcv-camera`.
pub type Result<T> = std::result::Result<T, CameraError>;
