//! Fallback stub backend for target operating systems without a native camera capture driver.
//!
//! Used automatically as [`crate::PlatformBackend`] when compiling for targets other than
//! Linux, macOS, or Windows (for example FreeBSD, Android, iOS, or `wasm32-unknown-unknown`)
//! so crates depending on `rustcv-camera` compile cleanly and report explicit runtime errors
//! when native capture is attempted.

use std::io;

use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::hal::{
    CameraBackend, CameraControls, CancelHandle, DeviceInfo, PermissionStatus, RawFrame,
};

/// Stub [`CameraBackend`] compiled on target operating systems without native camera support.
///
/// Every capture operation fails cleanly with a descriptive error rather than failing to compile:
/// - [`CameraBackend::open`] returns [`CameraError::Io`] with [`io::ErrorKind::Unsupported`]
///   identifying the target OS and requested device.
/// - [`CameraBackend::start`] and [`CameraBackend::dequeue`] return
///   [`CameraError::StreamNotStarted`].
/// - [`CameraBackend::stop`] is an idempotent no-op returning `Ok(())`.
/// - [`CameraBackend::cancel_handle`] and [`CameraBackend::controls`] return `None`.
#[derive(Debug, Default)]
pub struct UnsupportedBackend;

impl UnsupportedBackend {
    /// Create a new [`UnsupportedBackend`] stub instance.
    pub fn new() -> Self {
        Self
    }
}

impl CameraBackend for UnsupportedBackend {
    fn open(&mut self, device: &str, _config: &CameraConfig) -> Result<ResolvedConfig> {
        Err(CameraError::Io(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "native camera capture is not supported on target OS '{}' (device '{device}')",
                std::env::consts::OS
            ),
        )))
    }

    fn start(&mut self) -> Result<()> {
        Err(CameraError::StreamNotStarted)
    }

    fn stop(&mut self) -> Result<()> {
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        Err(CameraError::StreamNotStarted)
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        None
    }

    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        None
    }
}

/// Enumerate capture-capable cameras on unsupported targets (always returns an empty list).
pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
    Ok(Vec::new())
}

/// Query camera permission status on unsupported targets (always [`PermissionStatus::Restricted`]).
pub(crate) fn permission_status() -> PermissionStatus {
    PermissionStatus::Restricted
}

/// Request camera permission on unsupported targets (always [`PermissionStatus::Restricted`]).
pub(crate) fn request_permission() -> PermissionStatus {
    PermissionStatus::Restricted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Camera;

    #[test]
    fn new_and_default_construct_stub_backend() {
        let a = UnsupportedBackend::new();
        let b = UnsupportedBackend;
        assert_eq!(format!("{a:?}"), "UnsupportedBackend");
        assert_eq!(format!("{b:?}"), "UnsupportedBackend");
    }

    #[test]
    fn trait_methods_return_expected_unsupported_errors_and_noops() {
        let mut backend = UnsupportedBackend::new();

        let open_err = backend
            .open("0", &CameraConfig::new())
            .expect_err("open on UnsupportedBackend must fail");
        match &open_err {
            CameraError::Io(err) => {
                assert_eq!(err.kind(), io::ErrorKind::Unsupported);
                let msg = err.to_string();
                assert!(msg.contains(std::env::consts::OS), "unexpected msg: {msg}");
                assert!(msg.contains("device '0'"), "unexpected msg: {msg}");
            }
            other => panic!("expected CameraError::Io(Unsupported), got {other:?}"),
        }

        assert!(matches!(
            backend.start(),
            Err(CameraError::StreamNotStarted)
        ));
        assert!(backend.stop().is_ok());
        assert!(matches!(
            backend.dequeue(),
            Err(CameraError::StreamNotStarted)
        ));
        assert!(backend.cancel_handle().is_none());
        assert!(backend.controls().is_none());
    }

    #[test]
    fn camera_from_backend_propagates_open_error() {
        let err = match Camera::from_backend(
            UnsupportedBackend::new(),
            "stub-dev",
            CameraConfig::new(),
        ) {
            Ok(_) => panic!("Camera::from_backend(UnsupportedBackend, ...) must fail"),
            Err(err) => err,
        };
        match err {
            CameraError::Io(io_err) => {
                assert_eq!(io_err.kind(), io::ErrorKind::Unsupported);
                assert!(io_err.to_string().contains("stub-dev"));
            }
            other => panic!("expected CameraError::Io(Unsupported), got {other:?}"),
        }
    }

    #[test]
    fn discovery_and_permission_hooks_return_empty_and_restricted() {
        let devices = list_devices().expect("list_devices must succeed with empty vec");
        assert!(devices.is_empty());
        assert_eq!(permission_status(), PermissionStatus::Restricted);
        assert_eq!(request_permission(), PermissionStatus::Restricted);
    }
}
