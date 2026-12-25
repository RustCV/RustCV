/// Backend selection via compile-time `cfg`.
///
/// Each platform has its own capture backend:
/// - Linux:   V4L2 (direct ioctl, zero-copy mmap)
/// - macOS:   AVFoundation (ObjC bridge, BGRA32 via callback)
/// - Windows: Media Foundation (stub — not yet implemented)
use crate::pixel_format::PixelFormat;

// ─── Shared types ────────────────────────────────────────────────────────────

/// Raw frame data returned by a platform backend's `dequeue()`.
///
/// The lifetime `'a` is tied to the backend that produced it.
/// For V4L2 this borrows directly from the mmap buffer; for AVFoundation
/// it borrows from `AvfBackend::frame_buf`.
pub(crate) struct RawFrame<'a> {
    /// Buffer index — used by V4L2 to re-queue the mmap buffer.
    /// Always 0 on AVFoundation (buffers managed internally).
    #[allow(dead_code)]
    pub index: usize,

    /// Pixel data slice. Format is indicated by `pixel_format`.
    pub data: &'a [u8],

    pub width: u32,
    pub height: u32,
    /// Bytes per row (stride). `0` means tightly packed (no row padding).
    pub stride: usize,
    pub pixel_format: PixelFormat,

    /// Monotonically increasing frame counter.
    /// V4L2: kernel sequence number (gaps indicate dropped frames).
    /// AVFoundation: simple counter incremented by the delegate.
    pub sequence: u64,

    /// Capture timestamp in microseconds.
    pub timestamp_us: u64,
}

// ─── Platform backends ───────────────────────────────────────────────────────

#[cfg(target_os = "linux")]
pub(crate) mod linux;

#[cfg(target_os = "macos")]
pub(crate) mod macos;

#[cfg(target_os = "windows")]
pub(crate) mod windows;

// ─── PlatformBackend type alias ──────────────────────────────────────────────

#[cfg(target_os = "linux")]
pub(crate) use linux::V4l2Backend as PlatformBackend;

#[cfg(target_os = "macos")]
pub(crate) use macos::AvfBackend as PlatformBackend;

#[cfg(target_os = "windows")]
pub(crate) use windows::MsmfBackend as PlatformBackend;
