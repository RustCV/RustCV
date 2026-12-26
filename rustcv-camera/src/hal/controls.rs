//! Synchronous hardware camera control interface (`CameraControls`).
//!
//! Backends that do not support a particular control return
//! [`CameraError::ControlNotSupported`] cleanly instead of silently ignoring requests.

use crate::error::{CameraError, Result};

/// Synchronous hardware camera controls (exposure, gain, focus, white balance).
///
/// Accessed via [`crate::Camera::controls`] or [`crate::hal::CameraBackend::controls`].
pub trait CameraControls {
    /// Enable or disable automatic exposure (AE).
    fn set_auto_exposure(&mut self, _enabled: bool) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "auto_exposure is not supported by this backend".to_string(),
        ))
    }

    /// Query whether automatic exposure is currently enabled.
    fn auto_exposure(&self) -> Result<bool> {
        Err(CameraError::ControlNotSupported(
            "auto_exposure query is not supported by this backend".to_string(),
        ))
    }

    /// Set manual sensor exposure time in microseconds.
    ///
    /// Implementations should switch exposure to manual mode when required by the OS driver.
    fn set_exposure_us(&mut self, _exposure_us: u32) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "exposure_us is not supported by this backend".to_string(),
        ))
    }

    /// Query the current exposure time in microseconds.
    fn exposure_us(&self) -> Result<u32> {
        Err(CameraError::ControlNotSupported(
            "exposure_us query is not supported by this backend".to_string(),
        ))
    }

    /// Set sensor gain in normalized range `[0.0, 1.0]` (mapped to the hardware's native
    /// `[min, max]` gain range by the backend).
    fn set_gain(&mut self, _gain: f32) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "gain is not supported by this backend".to_string(),
        ))
    }

    /// Query the current normalized gain in `[0.0, 1.0]`.
    fn gain(&self) -> Result<f32> {
        Err(CameraError::ControlNotSupported(
            "gain query is not supported by this backend".to_string(),
        ))
    }

    /// Enable or disable automatic focus (AF).
    fn set_auto_focus(&mut self, _enabled: bool) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "auto_focus is not supported by this backend".to_string(),
        ))
    }

    /// Set manual focus position in normalized range `[0.0, 1.0]` (0.0 = near/min, 1.0 = infinity/max).
    fn set_focus(&mut self, _focus: f32) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "focus is not supported by this backend".to_string(),
        ))
    }

    /// Enable or disable automatic white balance (AWB).
    fn set_auto_white_balance(&mut self, _enabled: bool) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "auto_white_balance is not supported by this backend".to_string(),
        ))
    }

    /// Set manual white balance color temperature in Kelvin (e.g., `2800`–`6500` K).
    fn set_white_balance_kelvin(&mut self, _kelvin: u32) -> Result<()> {
        Err(CameraError::ControlNotSupported(
            "white_balance_kelvin is not supported by this backend".to_string(),
        ))
    }
}
