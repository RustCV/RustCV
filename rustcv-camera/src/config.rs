//! Camera configuration builder, frame decoding limits, and resolved negotiation result.

use std::time::Duration;

use crate::pixel_format::PixelFormat;

/// Resource limits for decoding camera frames into BGR24.
///
/// macOS also checks requested and native capture dimensions. Each BGRA32 buffer gets
/// `(max_output_bytes / 3) * 4` bytes, with up to 63 extra bytes/row for source alignment.
/// vImage scratch gets the same budget plus 64 KiB. Multiple buffers can coexist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameDecodeLimits {
    /// Maximum allowed decoded width in pixels (default: `16_384`).
    pub max_width: u32,
    /// Maximum allowed decoded height in pixels (default: `16_384`).
    pub max_height: u32,
    /// Decoded BGR24 byte ceiling (default: `256 MiB`).
    ///
    /// Both `zune-jpeg` and `turbojpeg` enforce progressive/multi-scan working-set limits
    /// pre-decode. See [`FrameDecodeLimits`] for macOS native buffer budgets.
    pub max_output_bytes: usize,
}

impl Default for FrameDecodeLimits {
    fn default() -> Self {
        Self {
            max_width: 16_384,
            max_height: 16_384,
            max_output_bytes: 256 * 1024 * 1024,
        }
    }
}

impl FrameDecodeLimits {
    /// Return a copy with updated maximum decoded dimensions.
    pub const fn with_max_dimensions(mut self, max_width: u32, max_height: u32) -> Self {
        self.max_width = max_width;
        self.max_height = max_height;
        self
    }

    /// Return a copy with updated maximum decoded output bytes.
    pub const fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }
}

/// Frame rate selection mode inside [`CameraConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpsPreference {
    /// Request a specific target FPS (e.g., 30 or 60).
    Exact(u32),
    /// Select the highest hardware FPS supported at the negotiated resolution.
    Max,
}

/// Configuration for opening a camera device.
///
/// # Examples
///
/// ```no_run
/// use std::time::Duration;
/// use rustcv_camera::CameraConfig;
///
/// let config = CameraConfig::new()
///     .resolution(640, 480)
///     .fps(30)
///     .timeout(Duration::from_secs(2));
///
/// // Or request the highest hardware FPS supported at 640x480:
/// let fast = CameraConfig::new()
///     .resolution(640, 480)
///     .max_fps();
/// ```
#[derive(Debug, Clone)]
pub struct CameraConfig {
    /// Requested width in pixels. `None` lets the backend choose a default.
    pub(crate) width: Option<u32>,

    /// Requested height in pixels. `None` lets the backend choose a default.
    pub(crate) height: Option<u32>,

    /// Requested frame rate preference. `None` selects the safe 30fps default.
    pub(crate) fps: Option<FpsPreference>,

    /// Requested pixel format. `None` auto-selects via the cross-platform negotiation policy.
    pub(crate) pixel_format: Option<PixelFormat>,

    /// Number of kernel mmap buffers to allocate (default: 5).
    pub(crate) buffer_count: u32,

    /// Optional per-frame dequeue timeout (`None` = block until frame or cancellation).
    pub(crate) timeout: Option<Duration>,

    /// Resource ceiling enforced during frame decoding.
    pub(crate) decode_limits: FrameDecodeLimits,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl CameraConfig {
    /// Create a new configuration with sensible defaults.
    pub fn new() -> Self {
        Self {
            width: None,
            height: None,
            fps: None,
            pixel_format: None,
            buffer_count: 5,
            timeout: None,
            decode_limits: FrameDecodeLimits::default(),
        }
    }

    /// Set the desired resolution.
    pub fn resolution(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Set the desired frame rate.
    pub fn fps(mut self, fps: u32) -> Self {
        self.fps = Some(FpsPreference::Exact(fps));
        self
    }

    /// Request the highest hardware frame rate supported at the negotiated resolution.
    pub fn max_fps(mut self) -> Self {
        self.fps = Some(FpsPreference::Max);
        self
    }

    /// Set the desired pixel format.
    pub fn pixel_format(mut self, format: PixelFormat) -> Self {
        self.pixel_format = Some(format);
        self
    }

    /// Set the number of mmap buffers to allocate.
    pub fn buffer_count(mut self, count: u32) -> Self {
        self.buffer_count = count;
        self
    }

    /// Set a per-frame capture timeout.
    ///
    /// When set, blocking `next_frame()` / `read_decoded()` calls return
    /// [`crate::CameraError::Timeout`] if no frame arrives within `duration`.
    pub fn timeout(mut self, duration: Duration) -> Self {
        self.timeout = Some(duration);
        self
    }

    /// Configure frame limits for [`crate::Camera::read_decoded`] and macOS capture buffers.
    pub fn decode_limits(mut self, limits: FrameDecodeLimits) -> Self {
        self.decode_limits = limits;
        self
    }

    /// Returns the requested width in pixels, if set.
    pub const fn requested_width(&self) -> Option<u32> {
        self.width
    }

    /// Returns the requested height in pixels, if set.
    pub const fn requested_height(&self) -> Option<u32> {
        self.height
    }

    /// Returns `true` if [`max_fps()`](Self::max_fps) was selected.
    pub const fn is_max_fps(&self) -> bool {
        matches!(self.fps, Some(FpsPreference::Max))
    }

    /// Returns the explicit target FPS if [`fps()`](Self::fps) was set.
    pub const fn target_fps(&self) -> Option<u32> {
        match self.fps {
            Some(FpsPreference::Exact(v)) => Some(v),
            _ => None,
        }
    }

    /// Returns the explicitly requested pixel format, if any.
    pub const fn requested_pixel_format(&self) -> Option<PixelFormat> {
        self.pixel_format
    }

    /// Returns the requested mmap buffer count.
    pub const fn requested_buffer_count(&self) -> u32 {
        self.buffer_count
    }

    /// Returns the configured per-frame dequeue timeout, if set.
    pub const fn timeout_duration(&self) -> Option<Duration> {
        self.timeout
    }

    /// Returns the configured frame decode limits.
    pub const fn decode_limits_config(&self) -> FrameDecodeLimits {
        self.decode_limits
    }
}

/// The actual configuration negotiated with the device driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedConfig {
    /// Actual width the driver applied.
    pub width: u32,

    /// Actual height the driver applied.
    pub height: u32,

    /// Actual frame rate the driver applied.
    pub fps: u32,

    /// Actual pixel format the driver applied.
    pub pixel_format: PixelFormat,

    /// Actual number of buffers allocated.
    pub buffer_count: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fps_preference_and_timeout_builder_semantics() {
        let default_cfg = CameraConfig::new();
        assert!(!default_cfg.is_max_fps());
        assert_eq!(default_cfg.target_fps(), None);
        assert_eq!(default_cfg.timeout_duration(), None);

        let exact_cfg = CameraConfig::new()
            .resolution(1280, 720)
            .fps(60)
            .timeout(Duration::from_millis(500));
        assert!(!exact_cfg.is_max_fps());
        assert_eq!(exact_cfg.target_fps(), Some(60));
        assert_eq!(exact_cfg.requested_width(), Some(1280));
        assert_eq!(exact_cfg.requested_height(), Some(720));
        assert_eq!(
            exact_cfg.timeout_duration(),
            Some(Duration::from_millis(500))
        );

        let max_cfg = CameraConfig::new().fps(30).max_fps();
        assert!(max_cfg.is_max_fps());
        assert_eq!(max_cfg.target_fps(), None);

        let overridden = CameraConfig::new().max_fps().fps(24);
        assert!(!overridden.is_max_fps());
        assert_eq!(overridden.target_fps(), Some(24));
    }
}
