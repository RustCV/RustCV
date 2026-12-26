/// macOS AVFoundation camera backend.
///
/// Wraps the thin Objective-C bridge (`bridge.m`) via FFI.
///
/// ## Architecture
///
/// AVFoundation is push-based (callback-driven), while our `Backend` API is
/// pull-based (`dequeue()` blocks until a frame is ready).  The bridge resolves
/// this mismatch with a `pthread_mutex + pthread_cond` pair:
///
/// - The AVFoundation capture thread calls the ObjC delegate, which copies the
///   BGRA32 pixel data into an internal buffer and signals the condvar.
/// - `dequeue()` waits on the condvar, then copies data into `self.frame_buf`
///   (a `Vec<u8>` owned by `AvfBackend`).
/// - The returned `RawFrame<'_>` borrows from `self.frame_buf`, tying its
///   lifetime to `&mut self` — the same safety contract as the V4L2 backend.
use std::os::raw::{c_int, c_uint};

use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::pixel_format::PixelFormat;

use super::RawFrame;

// ─── FFI declarations ────────────────────────────────────────────────────────

mod sys {
    use std::os::raw::{c_int, c_uint};

    /// Opaque handle to the ObjC camera session.
    #[repr(C)]
    pub struct AvfCameraOpaque {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn avf_camera_open(
            index: c_uint,
            width: c_uint,
            height: c_uint,
            fps: c_uint,
            actual_width: *mut c_uint,
            actual_height: *mut c_uint,
            actual_fps: *mut c_uint,
            out_cam: *mut *mut AvfCameraOpaque,
        ) -> c_int;

        pub fn avf_camera_start(cam: *mut AvfCameraOpaque);

        pub fn avf_camera_stop(cam: *mut AvfCameraOpaque);

        pub fn avf_camera_dequeue_blocking(
            cam: *mut AvfCameraOpaque,
            buf: *mut u8,
            buf_cap: c_uint,
            out_len: *mut c_uint,
            out_width: *mut c_uint,
            out_height: *mut c_uint,
            out_seq: *mut u64,
            out_ts_us: *mut u64,
        ) -> c_int;

        pub fn avf_camera_free(cam: *mut AvfCameraOpaque);
    }
}

const AVF_OK: c_int = 0;
const AVF_ERR_PERMISSION: c_int = -1;
const AVF_ERR_DEVICE_NOT_FOUND: c_int = -2;
const AVF_ERR_STOPPED: c_int = -4;

// ─── AvfBackend ──────────────────────────────────────────────────────────────

/// macOS AVFoundation camera backend.
pub(crate) struct AvfBackend {
    /// Opaque handle to the ObjC session.  `null` before `open()`.
    cam: *mut sys::AvfCameraOpaque,

    /// Owned buffer for the current frame's BGRA32 pixel data.
    /// Borrowed by the `RawFrame<'_>` returned from `dequeue()`.
    frame_buf: Vec<u8>,
}

/// # Safety
/// `cam` is an opaque C pointer accessed only from one thread at a time.
unsafe impl Send for AvfBackend {}

impl AvfBackend {
    /// Create a new (uninitialized) AVFoundation backend.
    pub fn new() -> Self {
        Self {
            cam: std::ptr::null_mut(),
            frame_buf: Vec::new(),
        }
    }

    /// Open the camera device at `index` (embedded in the `device` string).
    pub fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        // AVFoundation delivers CoreVideo-converted packed BGRA32 frames to Rust.
        // Strictly honor explicit `pixel_format` requests by rejecting other formats.
        if let Some(pf) = config.pixel_format {
            if pf != PixelFormat::Bgra32 {
                return Err(CameraError::FormatNotSupported);
            }
        }

        // On macOS the "device path" is just the numeric index as a string.
        let index: c_uint = device.parse().unwrap_or(0);
        let width = config.width.unwrap_or(640) as c_uint;
        let height = config.height.unwrap_or(480) as c_uint;
        let fps: c_uint = if config.is_max_fps() {
            0
        } else {
            config.target_fps().unwrap_or(30).max(1) as c_uint
        };

        let mut actual_w: c_uint = width;
        let mut actual_h: c_uint = height;
        let mut actual_fps: c_uint = if fps == 0 { 30 } else { fps };
        let mut cam_ptr: *mut sys::AvfCameraOpaque = std::ptr::null_mut();

        let ret = unsafe {
            sys::avf_camera_open(
                index,
                width,
                height,
                fps,
                &mut actual_w,
                &mut actual_h,
                &mut actual_fps,
                &mut cam_ptr,
            )
        };

        match ret {
            AVF_OK => {}
            AVF_ERR_PERMISSION => {
                return Err(CameraError::DeviceNotFound(
                    "camera access denied — allow camera in System Settings > Privacy".to_string(),
                ));
            }
            AVF_ERR_DEVICE_NOT_FOUND => {
                return Err(CameraError::DeviceNotFound(format!(
                    "no camera at index {}",
                    index
                )));
            }
            code => {
                return Err(CameraError::DeviceNotFound(format!(
                    "AVFoundation session error (code {})",
                    code
                )));
            }
        }

        self.cam = cam_ptr;

        // Pre-allocate the frame buffer for the requested resolution (BGRA32).
        // The bridge (bridge.m) guarantees frames are delivered at exactly
        // (actual_w × actual_h) via vImage scaling, so no headroom is needed.
        self.frame_buf.resize((actual_w * actual_h * 4) as usize, 0);

        Ok(ResolvedConfig {
            width: actual_w,
            height: actual_h,
            fps: actual_fps,
            pixel_format: PixelFormat::Bgra32,
            buffer_count: 1, // AVFoundation manages its own internal ring
        })
    }

    /// Start the capture session.
    pub fn start(&mut self) -> Result<()> {
        unsafe { sys::avf_camera_start(self.cam) };
        Ok(())
    }

    /// Stop the capture session.
    pub fn stop(&mut self) -> Result<()> {
        if !self.cam.is_null() {
            unsafe { sys::avf_camera_stop(self.cam) };
        }
        Ok(())
    }

    /// Dequeue the next frame (blocking).
    ///
    /// Blocks until AVFoundation delivers a frame, then copies BGRA32 pixel data
    /// into `self.frame_buf`. Returns a `RawFrame<'_>` borrowing that buffer.
    pub fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        let buf_cap = self.frame_buf.len() as c_uint;
        let mut out_len: c_uint = 0;
        let mut out_w: c_uint = 0;
        let mut out_h: c_uint = 0;
        let mut out_seq: u64 = 0;
        let mut out_ts: u64 = 0;

        let ret = unsafe {
            sys::avf_camera_dequeue_blocking(
                self.cam,
                self.frame_buf.as_mut_ptr(),
                buf_cap,
                &mut out_len,
                &mut out_w,
                &mut out_h,
                &mut out_seq,
                &mut out_ts,
            )
        };

        if ret == AVF_ERR_STOPPED {
            return Err(CameraError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "camera session stopped",
            )));
        }
        if ret != AVF_OK {
            return Err(CameraError::Io(std::io::Error::other(format!(
                "dequeue error (code {})",
                ret
            ))));
        }

        // If the camera reported dimensions larger than our buffer, grow it for
        // the next frame.  This frame's data is already truncated but avoids UB.
        let expected = (out_w * out_h * 4) as usize;
        if self.frame_buf.len() < expected {
            self.frame_buf.resize(expected, 0);
        }

        Ok(RawFrame {
            index: 0, // AVFoundation manages buffers internally
            data: &self.frame_buf[..out_len as usize],
            width: out_w,
            height: out_h,
            stride: (out_w * 4) as usize, // bridge.m always delivers packed BGRA32
            pixel_format: PixelFormat::Bgra32,
            sequence: out_seq,
            timestamp_us: out_ts,
        })
    }
}

impl Drop for AvfBackend {
    fn drop(&mut self) {
        if !self.cam.is_null() {
            let _ = self.stop();
            unsafe { sys::avf_camera_free(self.cam) };
            self.cam = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_non_bgra32_pixel_format_is_rejected_without_opening_hardware() {
        let mut backend = AvfBackend::new();
        for unsupported in [PixelFormat::Yuyv, PixelFormat::Mjpeg, PixelFormat::Nv12] {
            let cfg = CameraConfig::new()
                .resolution(640, 480)
                .fps(30)
                .pixel_format(unsupported);
            let err = backend.open("0", &cfg).unwrap_err();
            assert!(
                matches!(err, CameraError::FormatNotSupported),
                "expected FormatNotSupported for {unsupported:?}, got {err:?}"
            );
        }
    }
}
