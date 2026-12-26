/// Camera configuration builder.
///
/// Uses the Builder pattern for ergonomic, chainable configuration.
/// All fields are optional — the backend will negotiate sensible defaults.
use crate::pixel_format::PixelFormat;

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
/// use rustcv_camera::CameraConfig;
///
/// let config = CameraConfig::new()
///     .resolution(640, 480)
///     .fps(30);
///
/// // Or request the highest hardware FPS supported at 640x480:
/// let fast = CameraConfig::new()
///     .resolution(640, 480)
///     .max_fps();
/// ```
#[derive(Debug, Clone)]
pub struct CameraConfig {
    /// Requested width in pixels. `None` = let the driver choose.
    pub(crate) width: Option<u32>,

    /// Requested height in pixels. `None` = let the driver choose.
    pub(crate) height: Option<u32>,

    /// Requested frame rate preference. `None` = safe default (30fps).
    pub(crate) fps: Option<FpsPreference>,

    /// Requested pixel format. `None` = auto-select using the unified cross-platform
    /// lexicographic negotiation policy:
    ///
    /// 1. Closest resolution match
    /// 2. Closest achievable FPS (or highest FPS when [`max_fps()`](Self::max_fps) is set)
    /// 3. Format preference tie-breaker (uncompressed `YUYV`/`NV12` when `turbojpeg` is
    ///    disabled or at `>= 60fps`; `MJPEG` below `60fps` when `turbojpeg` is enabled)
    ///
    /// When explicitly set, only that exact format is accepted (returns
    /// [`CameraError::FormatNotSupported`](crate::CameraError::FormatNotSupported) if
    /// unavailable; on macOS AVFoundation, only [`PixelFormat::Bgra32`] is delivered).
    pub(crate) pixel_format: Option<PixelFormat>,

    /// Number of kernel mmap buffers to allocate.
    ///
    /// More buffers = more tolerance for processing jitter,
    /// but uses more kernel memory.
    /// Default is 5, which provides ~166ms of buffer at 30fps.
    pub(crate) buffer_count: u32,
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
    ///
    /// Note that higher frame rates shorten maximum exposure time in low light
    /// and consume more USB bandwidth on multi-camera setups; [`Camera::open`](crate::Camera::open)
    /// therefore keeps a safe 30fps default unless `max_fps()` is explicitly selected.
    pub fn max_fps(mut self) -> Self {
        self.fps = Some(FpsPreference::Max);
        self
    }

    /// Returns `true` if [`max_fps()`](Self::max_fps) was selected.
    pub(crate) fn is_max_fps(&self) -> bool {
        matches!(self.fps, Some(FpsPreference::Max))
    }

    /// Returns the explicit target FPS if [`fps()`](Self::fps) was set.
    pub(crate) fn target_fps(&self) -> Option<u32> {
        match self.fps {
            Some(FpsPreference::Exact(v)) => Some(v),
            _ => None,
        }
    }

    /// Set the desired pixel format.
    ///
    /// If not set, the backend auto-selects the format that best achieves the requested
    /// resolution and frame rate, using decoding/bandwidth preference only as a tie-breaker.
    /// If explicitly set to a format the backend cannot deliver, opening returns
    /// [`CameraError::FormatNotSupported`](crate::CameraError::FormatNotSupported).
    pub fn pixel_format(mut self, format: PixelFormat) -> Self {
        self.pixel_format = Some(format);
        self
    }

    /// Set the number of mmap buffers to allocate.
    ///
    /// Recommended values by target fps:
    /// - 30 fps: 5 buffers (default)
    /// - 60 fps: 8 buffers
    /// - 120 fps: 12 buffers
    pub fn buffer_count(mut self, count: u32) -> Self {
        self.buffer_count = count;
        self
    }
}

/// The actual configuration negotiated with the device driver.
///
/// The driver may adjust the requested values to the closest supported ones.
/// This struct holds what was actually applied.
#[derive(Debug, Clone)]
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
    fn fps_preference_builder_semantics() {
        let default_cfg = CameraConfig::new();
        assert!(!default_cfg.is_max_fps());
        assert_eq!(default_cfg.target_fps(), None);

        let exact_cfg = CameraConfig::new().fps(60);
        assert!(!exact_cfg.is_max_fps());
        assert_eq!(exact_cfg.target_fps(), Some(60));

        let max_cfg = CameraConfig::new().fps(30).max_fps();
        assert!(max_cfg.is_max_fps());
        assert_eq!(max_cfg.target_fps(), None);

        let overridden = CameraConfig::new().max_fps().fps(24);
        assert!(!overridden.is_max_fps());
        assert_eq!(overridden.target_fps(), Some(24));
    }
}
