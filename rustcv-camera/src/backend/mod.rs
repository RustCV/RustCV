//! Compile-time platform backend selection.
//!
//! Each target OS provides a native synchronous capture backend implementing
//! [`crate::hal::CameraBackend`]:
//! - **Linux**: Direct V4L2 `ioctl` + zero-copy `mmap` (`poll` timeout + `eventfd` cancellation)
//! - **macOS**: AVFoundation Objective-C bridge (`vImage` SIMD scaling + `pthread_cond_timedwait`)
//! - **Windows**: Pure-synchronous Media Foundation (MSMF) with `FrameSlot` timeout/disconnect handling

use crate::error::Result;
use crate::hal::{DeviceInfo, PermissionStatus};

// ─── Platform backends ───────────────────────────────────────────────────────

#[cfg(target_os = "linux")]
mod linux;

#[cfg(target_os = "macos")]
mod macos;

#[cfg(target_os = "windows")]
mod windows;

#[cfg(any(target_os = "android", test))]
mod android;

#[cfg(any(
    not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    )),
    test
))]
mod unsupported;

#[cfg(any(feature = "uvc", test))]
pub mod uvc;

#[cfg(any(all(target_os = "linux", feature = "libcamera"), test))]
pub mod libcamera;

#[cfg(any(target_os = "linux", target_os = "windows", test))]
mod control_helpers;

#[cfg(any(target_os = "linux", test))]
mod linux_helpers;

#[cfg(any(target_os = "windows", test))]
mod windows_buffer;

#[cfg(any(target_os = "windows", test))]
mod windows_com;

#[cfg(any(target_os = "windows", test))]
mod windows_sync;

#[cfg(test)]
#[path = "control_helpers_tests.rs"]
mod control_helpers_tests;

// ─── PlatformBackend type alias ──────────────────────────────────────────────

/// Default native OS camera backend for the current compilation target.
#[cfg(target_os = "linux")]
pub use linux::V4l2Backend as PlatformBackend;

/// Default native OS camera backend for the current compilation target.
#[cfg(target_os = "macos")]
pub use macos::AvfBackend as PlatformBackend;

/// Default native OS camera backend for the current compilation target.
#[cfg(target_os = "windows")]
pub use windows::MsmfBackend as PlatformBackend;

/// Default native OS camera backend for the current compilation target.
#[cfg(target_os = "android")]
pub use android::AndroidNdkBackend as PlatformBackend;

/// Fallback stub camera backend for targets without native camera capture support.
#[cfg(not(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
)))]
pub use unsupported::UnsupportedBackend as PlatformBackend;

// ─── Platform discovery & permission hooks ───────────────────────────────────

/// Enumerate all capture-capable cameras visible on the host OS.
pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
    #[cfg(target_os = "linux")]
    {
        linux::list_devices()
    }
    #[cfg(target_os = "macos")]
    {
        macos::list_devices()
    }
    #[cfg(target_os = "windows")]
    {
        windows::list_devices()
    }
    #[cfg(target_os = "android")]
    {
        android::list_devices()
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    )))]
    {
        unsupported::list_devices()
    }
}

/// Query OS camera privacy permission status without blocking or prompting the user.
pub(crate) fn permission_status() -> PermissionStatus {
    #[cfg(target_os = "linux")]
    {
        linux::permission_status()
    }
    #[cfg(target_os = "macos")]
    {
        macos::permission_status()
    }
    #[cfg(target_os = "windows")]
    {
        windows::permission_status()
    }
    #[cfg(target_os = "android")]
    {
        android::permission_status()
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    )))]
    {
        unsupported::permission_status()
    }
}

/// Request camera permission from the OS if undetermined and return the resulting status.
pub(crate) fn request_permission() -> PermissionStatus {
    #[cfg(target_os = "linux")]
    {
        linux::permission_status()
    }
    #[cfg(target_os = "macos")]
    {
        macos::request_permission()
    }
    #[cfg(target_os = "windows")]
    {
        windows::permission_status()
    }
    #[cfg(target_os = "android")]
    {
        android::permission_status()
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    )))]
    {
        unsupported::request_permission()
    }
}
