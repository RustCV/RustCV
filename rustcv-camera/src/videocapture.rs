/// OpenCV-compatible camera API.
///
/// [`VideoCapture`] provides the familiar `cap.read(&mut frame)` pattern
/// that OpenCV users expect. Internally it wraps a [`Camera`] and
/// automatically decodes each frame to BGR.
///
/// # Examples
///
/// ```no_run
/// use rustcv_camera::{VideoCapture, Mat};
///
/// let mut cap = VideoCapture::open(0).unwrap();
/// let mut frame = Mat::new();
///
/// while cap.read(&mut frame).unwrap() {
///     println!("{}x{}", frame.cols(), frame.rows());
/// }
/// ```
use crate::camera::Camera;
use crate::config::CameraConfig;
use crate::error::Result;
use crate::mat::Mat;

/// OpenCV-style video capture.
///
/// Wraps [`Camera`] with automatic format decoding.
/// Each call to [`read()`](Self::read) captures one frame and decodes it to BGR.
pub struct VideoCapture {
    /// The underlying camera device.
    camera: Camera,
}

impl VideoCapture {
    /// Open a camera by device index with default settings.
    ///
    /// Default: 640x480, 30fps, auto format.
    pub fn open(index: u32) -> Result<Self> {
        let camera = Camera::open(index)?;
        Ok(Self { camera })
    }

    /// Open a camera with custom configuration.
    pub fn open_with(index: u32, config: CameraConfig) -> Result<Self> {
        let camera = Camera::open_with(index, config)?;
        Ok(Self { camera })
    }

    /// Read the next frame, decoded as BGR, into the provided [`Mat`].
    ///
    /// The `Mat` is reused across calls — its internal buffer is only
    /// reallocated if the resolution changes. This makes the hot loop
    /// allocation-free after the first frame.
    ///
    /// Returns `true` if a frame was successfully captured.
    pub fn read(&mut self, mat: &mut Mat) -> Result<bool> {
        self.camera.read_decoded(mat)
    }

    /// Check if the camera is successfully opened.
    pub fn is_opened(&self) -> bool {
        true // If construction succeeded, it's opened.
    }

    /// Get the image width.
    pub fn width(&self) -> u32 {
        self.camera.width()
    }

    /// Get the image height.
    pub fn height(&self) -> u32 {
        self.camera.height()
    }

    /// Dynamically change the capture resolution (hot-reloading).
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        self.camera.set_resolution(width, height)
    }

    /// Access the underlying [`Camera`] for advanced operations.
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Mutably access the underlying [`Camera`] for advanced operations.
    pub fn camera_mut(&mut self) -> &mut Camera {
        &mut self.camera
    }
}
