//! Device discovery metadata, supported capture modes, and camera permission status types.

use crate::pixel_format::PixelFormat;

/// A native capture mode advertised by a camera device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraMode {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Minimum supported frame rate in frames per second (`0` if unspecified by driver).
    pub min_fps: u32,
    /// Maximum supported frame rate in frames per second (`0` if unspecified by driver).
    pub max_fps: u32,
    /// Native pixel format delivered by the driver in this mode.
    pub pixel_format: PixelFormat,
}

/// Hardware device descriptor returned by [`crate::Camera::list_devices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Zero-based index usable with [`crate::Camera::open`].
    pub index: u32,
    /// Human-readable device name reported by the operating system.
    pub name: String,
    /// Stable platform-specific device identifier usable with [`crate::Camera::open_by_id`]
    /// (e.g., `/dev/video0` or udev path on Linux, `uniqueID` on macOS, symbolic link on Windows).
    pub id: String,
    /// Physical bus topology identifier (such as USB port path `usb-0000:00:14.0-2` on Linux),
    /// when reported by the OS. Useful for distinguishing identical multi-camera models.
    pub bus_info: Option<String>,
    /// Native capture modes advertised by the device (may be empty if the OS restricts
    /// mode enumeration prior to granting permission or opening the device).
    pub supported_modes: Vec<CameraMode>,
}

/// Operating-system camera privacy permission state.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionStatus {
    /// The application is authorized to access camera hardware.
    Granted,
    /// Camera access was explicitly denied by the user or OS privacy policy.
    Denied,
    /// The user has not yet been prompted to grant camera access.
    NotDetermined,
    /// Camera access is restricted by system/enterprise policy and cannot be granted by the user.
    Restricted,
}
