//! OpenCV-compatible [`VideoCapture`] wrapper backed by [`Camera`].

use crate::backend::PlatformBackend;
use crate::camera::Camera;
use crate::config::CameraConfig;
use crate::error::Result;
use crate::hal::{
    CameraBackend, CameraControls, CancelHandle, DeviceInfo, PermissionStatus, StreamStats,
};
use crate::mat::Mat;

/// OpenCV-style synchronous video capture backed by any [`CameraBackend`].
///
/// Wraps [`Camera`] with automatic format decoding. Each call to [`read()`](Self::read)
/// captures one frame and decodes it to BGR24, reusing `mat`'s allocation across calls.
pub struct VideoCapture<B: CameraBackend = PlatformBackend> {
    /// The underlying camera device.
    camera: Camera<B>,
}

impl VideoCapture<PlatformBackend> {
    /// Enumerate all capture-capable cameras attached to the host system.
    pub fn list_devices() -> Result<Vec<DeviceInfo>> {
        Camera::list_devices()
    }

    /// Query the OS camera privacy permission status without prompting.
    pub fn permission_status() -> PermissionStatus {
        Camera::permission_status()
    }

    /// Request camera privacy permission from the OS if undetermined.
    pub fn request_permission() -> PermissionStatus {
        Camera::request_permission()
    }

    /// Open a native camera by device index with default settings (`640x480 @ 30fps`).
    pub fn open(index: u32) -> Result<Self> {
        let camera = Camera::open(index)?;
        Ok(Self { camera })
    }

    /// Open a native camera with custom configuration.
    pub fn open_with(index: u32, config: CameraConfig) -> Result<Self> {
        let camera = Camera::open_with(index, config)?;
        Ok(Self { camera })
    }

    /// Open a native camera by stable platform ID ([`DeviceInfo::id`]).
    pub fn open_by_id(id: &str, config: CameraConfig) -> Result<Self> {
        let camera = Camera::open_by_id(id, config)?;
        Ok(Self { camera })
    }
}

impl<B: CameraBackend> VideoCapture<B> {
    /// Construct a [`VideoCapture`] from any [`CameraBackend`] implementation.
    pub fn from_backend(backend: B, device: &str, config: CameraConfig) -> Result<Self> {
        let camera = Camera::from_backend(backend, device, config)?;
        Ok(Self { camera })
    }

    /// Read the next frame, decoded as BGR24, into the provided [`Mat`].
    ///
    /// On transient capture or decode errors (such as [`CameraError::Timeout`](crate::CameraError::Timeout)
    /// or [`CameraError::DecodeError`](crate::CameraError::DecodeError)), `mat` preserves its
    /// previous valid frame contents, metadata, and backing buffer capacity.
    pub fn read(&mut self, mat: &mut Mat) -> Result<bool> {
        self.camera.read_decoded(mat)
    }

    /// Stop the active capture stream immediately so [`is_opened()`](Self::is_opened) becomes `false`.
    ///
    /// Calling `release()` when already stopped is an idempotent no-op. Active streams are also
    /// stopped automatically on [`Drop`].
    pub fn release(&mut self) {
        let _ = self.camera.stop();
    }

    /// Check if the camera stream is currently active.
    pub fn is_opened(&self) -> bool {
        self.camera.is_streaming()
    }

    /// Get the negotiated image width in pixels.
    pub fn width(&self) -> u32 {
        self.camera.width()
    }

    /// Get the negotiated image height in pixels.
    pub fn height(&self) -> u32 {
        self.camera.height()
    }

    /// Dynamically change the capture resolution with automatic rollback on failure.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        self.camera.set_resolution(width, height)
    }

    /// Return a cloneable [`CancelHandle`] if supported by the backend.
    pub fn cancel_handle(&self) -> Option<CancelHandle> {
        self.camera.cancel_handle()
    }

    /// Access synchronous hardware camera controls if supported by the backend.
    pub fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        self.camera.controls()
    }

    /// Return cumulative capture statistics for this stream.
    pub fn stats(&self) -> StreamStats {
        self.camera.stats()
    }

    /// Access the underlying [`Camera`] for advanced zero-copy operations.
    pub fn camera(&self) -> &Camera<B> {
        &self.camera
    }

    /// Mutably access the underlying [`Camera`].
    pub fn camera_mut(&mut self) -> &mut Camera<B> {
        &mut self.camera
    }
}
