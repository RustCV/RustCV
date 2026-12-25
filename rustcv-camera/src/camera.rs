/// Rust-idiomatic camera API with zero-copy frame access.
///
/// This is the primary API for users who want maximum performance
/// and fine-grained control over frame lifecycle.
///
/// # Examples
///
/// ```no_run
/// use rustcv_camera::Camera;
///
/// let mut cam = Camera::open(0).unwrap();
/// for _ in 0..100 {
///     let frame = cam.next_frame().unwrap();
///     println!("{}x{} {:?} {} bytes",
///         frame.width(), frame.height(),
///         frame.pixel_format(), frame.data().len());
/// }
/// ```
use crate::backend;
use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::Result;
use crate::frame::Frame;
use crate::mat::Mat;

/// A camera capture device with zero-copy frame access.
///
/// `Camera` wraps a platform-specific backend and provides:
/// - [`next_frame()`](Self::next_frame): zero-copy frame borrowing mmap buffers
/// - [`read_decoded()`](Self::read_decoded): decode into a reusable Mat
/// - RAII buffer management (buffers auto-returned on frame drop)
pub struct Camera {
    /// Device index used to open this camera (retained for hot-reloading).
    index: u32,

    /// Last requested configuration (retained for hot-reloading).
    requested_config: CameraConfig,

    /// Platform-specific backend (V4L2 on Linux, AVFoundation on macOS, MSMF on Windows).
    backend: backend::PlatformBackend,

    /// The actual configuration negotiated with the driver.
    config: ResolvedConfig,

    /// Reusable TurboJPEG decompressor (avoids per-frame allocation).
    #[cfg(feature = "turbojpeg")]
    decompressor: Option<turbojpeg::Decompressor>,
}

impl Camera {
    /// Open a camera by device index (0 = first camera).
    ///
    /// Uses default configuration: 640x480, 30fps, auto format selection.
    pub fn open(index: u32) -> Result<Self> {
        Self::open_with(index, CameraConfig::new().resolution(640, 480).fps(30))
    }

    /// Open a camera with custom configuration.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use rustcv_camera::{Camera, CameraConfig, PixelFormat};
    ///
    /// let cam = Camera::open_with(0,
    ///     CameraConfig::new()
    ///         .resolution(1280, 720)
    ///         .fps(60)
    ///         .pixel_format(PixelFormat::Yuyv)
    ///         .buffer_count(8)
    /// ).unwrap();
    /// ```
    pub fn open_with(index: u32, config: CameraConfig) -> Result<Self> {
        let device_path = Self::device_path_for(index);

        let mut backend = backend::PlatformBackend::new();
        let resolved = backend.open(&device_path, &config)?;
        backend.start()?;

        Ok(Self {
            index,
            requested_config: config,
            backend,
            config: resolved,
            #[cfg(feature = "turbojpeg")]
            decompressor: None,
        })
    }

    fn device_path_for(index: u32) -> String {
        #[cfg(target_os = "linux")]
        {
            format!("/dev/video{}", index)
        }
        #[cfg(not(target_os = "linux"))]
        {
            format!("{}", index)
        }
    }

    /// Dynamically change the capture resolution (hot-reloading).
    ///
    /// Stops and releases the current backend handle, then re-opens the camera
    /// with the new resolution while preserving the existing FPS, format, and
    /// buffer count settings.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        let _ = self.backend.stop();
        // Replace with an empty backend first so the old OS handle is dropped
        // and released before re-opening the device.
        self.backend = backend::PlatformBackend::new();

        let new_config = self.requested_config.clone().resolution(width, height);
        let device_path = Self::device_path_for(self.index);

        let mut new_backend = backend::PlatformBackend::new();
        let resolved = new_backend.open(&device_path, &new_config)?;
        new_backend.start()?;

        self.backend = new_backend;
        self.requested_config = new_config;
        self.config = resolved;
        Ok(())
    }

    /// Capture the next frame (zero-copy).
    ///
    /// The returned [`Frame`] borrows directly from the kernel's mmap buffer.
    /// No data is copied. The frame must be dropped before calling
    /// `next_frame()` again (enforced by the borrow checker).
    ///
    /// # Blocking
    ///
    /// This call blocks until the next frame is ready from the camera.
    /// At 30fps this is ~33ms; at 120fps this is ~8.3ms.
    pub fn next_frame(&mut self) -> Result<Frame<'_>> {
        let raw = self.backend.dequeue()?;
        Ok(Frame::new(
            raw.data,
            raw.width,
            raw.height,
            raw.stride,
            raw.pixel_format,
            raw.sequence,
            raw.timestamp_us,
        ))
    }

    /// Capture and decode the next frame into a reusable [`Mat`].
    ///
    /// This combines `next_frame()` + decode in a single call.
    /// The `Mat` is reused across calls to avoid per-frame allocation.
    pub fn read_decoded(&mut self, mat: &mut Mat) -> Result<bool> {
        let raw = self.backend.dequeue()?;
        let frame = Frame::new(
            raw.data,
            raw.width,
            raw.height,
            raw.stride,
            raw.pixel_format,
            raw.sequence,
            raw.timestamp_us,
        );

        #[cfg(feature = "turbojpeg")]
        {
            if frame.pixel_format() == crate::pixel_format::PixelFormat::Mjpeg
                && self.decompressor.is_none()
            {
                self.decompressor = Some(turbojpeg::Decompressor::new().map_err(|e| {
                    crate::error::CameraError::DecodeError(format!("turbojpeg init: {}", e))
                })?);
            }
            crate::decode::decode_frame(&frame, mat, self.decompressor.as_mut())?;
        }

        #[cfg(not(feature = "turbojpeg"))]
        {
            crate::decode::decode_frame(&frame, mat, None)?;
        }

        Ok(true)
    }

    /// Get the resolved (actual) configuration.
    pub fn config(&self) -> &ResolvedConfig {
        &self.config
    }

    /// Get the current image width.
    pub fn width(&self) -> u32 {
        self.config.width
    }

    /// Get the current image height.
    pub fn height(&self) -> u32 {
        self.config.height
    }

    /// Get the current pixel format.
    pub fn pixel_format(&self) -> crate::pixel_format::PixelFormat {
        self.config.pixel_format
    }
}
