/// V4L2 backend — direct ioctl implementation for Linux.
///
/// This backend talks to the kernel V4L2 driver via raw ioctls,
/// without any intermediate crate (no `v4l` crate dependency).
///
/// Key design decisions from performance testing:
///
/// 1. **Direct DQBUF without poll/select** — saves one syscall per frame.
/// 2. **Return only `bytesused` bytes** — MJPEG is ~88KB vs 614KB full buffer.
/// 3. **Disable `exposure_dynamic_framerate`** after every open — prevents
///    the camera from dropping to 10fps in low light.
use std::os::fd::RawFd;

mod sys;
use sys as v4l2_sys;

use super::RawFrame;
use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::pixel_format::PixelFormat;

// ─── MmapBuffer ─────────────────────────────────────────────────────────────

/// A single memory-mapped kernel buffer.
///
/// Wraps a raw pointer returned by `mmap()`.
/// Implements `Drop` to ensure `munmap()` is called — preventing resource leaks.
struct MmapBuffer {
    /// Pointer to the mapped memory region.
    ptr: *mut u8,

    /// Total size of this buffer in bytes.
    length: usize,
}

/// # Safety
/// mmap buffers are backed by kernel memory with well-defined access semantics.
/// Only one thread (the capture thread) accesses these buffers at a time.
unsafe impl Send for MmapBuffer {}

impl Drop for MmapBuffer {
    fn drop(&mut self) {
        v4l2_sys::munmap_buffer(self.ptr, self.length);
    }
}

// ─── V4l2Backend ────────────────────────────────────────────────────────────

/// V4L2 capture backend using direct ioctl calls and mmap buffers.
pub(crate) struct V4l2Backend {
    /// File descriptor for the opened /dev/videoN device.
    fd: RawFd,

    /// Memory-mapped buffers. Index matches V4L2 buffer index.
    buffers: Vec<MmapBuffer>,

    /// Index of the currently dequeued buffer (held by user via Frame<'a>).
    /// `None` if no buffer is currently held.
    pending_queue: Option<usize>,

    /// Negotiated image width in pixels.
    width: u32,

    /// Negotiated image height in pixels.
    height: u32,

    /// Bytes per line reported by V4L2 (`fmt.pix.bytesperline`).
    bytes_per_line: usize,

    /// Negotiated pixel format.
    pixel_format: PixelFormat,

    /// Whether streaming is currently active.
    streaming: bool,
}

impl V4l2Backend {
    /// Create a new (uninitialized) V4L2 backend.
    pub fn new() -> Self {
        Self {
            fd: -1,
            buffers: Vec::new(),
            pending_queue: None,
            width: 0,
            height: 0,
            bytes_per_line: 0,
            pixel_format: PixelFormat::Mjpeg,
            streaming: false,
        }
    }

    /// Open a device, negotiate format, allocate mmap buffers.
    pub fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        // 1. Open device file descriptor.
        let fd = v4l2_sys::open_device(device)?;
        self.fd = fd;

        // 2. Check device capabilities.
        let caps = v4l2_sys::query_capabilities(fd)?;
        let cap_flags = caps.capabilities;
        if cap_flags & v4l2_sys_mit::V4L2_CAP_VIDEO_CAPTURE == 0 {
            return Err(CameraError::DeviceNotFound(format!(
                "{} does not support video capture",
                device
            )));
        }

        // 3. Negotiate format (resolution + pixel format + target/max fps).
        let mut resolved = self.negotiate_format(config)?;

        // 4. Set frame rate and read back the driver's applied frame interval.
        if let Ok(applied_parm) = v4l2_sys::set_fps(fd, resolved.fps) {
            let tpf = unsafe { applied_parm.parm.capture.timeperframe };
            if let Some(fps) = tpf.denominator.checked_div(tpf.numerator) {
                if fps > 0 {
                    resolved.fps = fps;
                }
            }
        }

        // 5. Disable exposure_dynamic_framerate.
        //
        // Many laptop cameras default this to ON, causing the firmware to reduce FPS
        // in low light. We learned this the hard way during RustCV debugging:
        // the camera would drop from 30fps to 10fps without any software-side cause.
        let _ = v4l2_sys::set_control(fd, v4l2_sys::V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0);

        // 6. Allocate mmap buffers.
        self.allocate_buffers(config.buffer_count)?;

        Ok(resolved)
    }

    /// Start video streaming.
    pub fn start(&mut self) -> Result<()> {
        if self.streaming {
            return Ok(());
        }

        // Queue all buffers before starting the stream.
        for i in 0..self.buffers.len() {
            v4l2_sys::queue_buffer(self.fd, i as u32)?;
        }

        v4l2_sys::stream_on(self.fd)?;
        self.streaming = true;
        Ok(())
    }

    /// Stop video streaming.
    pub fn stop(&mut self) -> Result<()> {
        if !self.streaming {
            return Ok(());
        }
        v4l2_sys::stream_off(self.fd)?;
        self.streaming = false;
        self.pending_queue = None;
        Ok(())
    }

    /// Dequeue a frame from the driver (blocking).
    ///
    /// This is the **hot path** — called once per frame.
    /// No heap allocations, no poll(), single ioctl syscall.
    pub fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        if !self.streaming {
            return Err(CameraError::StreamNotStarted);
        }

        // If the previous frame's buffer hasn't been returned, queue it now.
        // This happens automatically when the user calls next_frame() again.
        if let Some(prev_idx) = self.pending_queue.take() {
            v4l2_sys::queue_buffer(self.fd, prev_idx as u32)?;
        }

        // Blocking DQBUF — the kernel wakes us when a frame is ready.
        let v4l2_buf = v4l2_sys::dequeue_buffer(self.fd)?;

        let index = v4l2_buf.index as usize;
        let bytesused = v4l2_buf.bytesused as usize;

        // Record this buffer as pending-queue (will be returned on next dequeue).
        self.pending_queue = Some(index);

        // Create a slice of only the valid data portion.
        // For MJPEG: bytesused ≈ 88KB, buffer length ≈ 614KB.
        let data = unsafe {
            let buf = &self.buffers[index];
            std::slice::from_raw_parts(buf.ptr, bytesused)
        };

        Ok(RawFrame {
            index,
            data,
            width: self.width,
            height: self.height,
            stride: self.bytes_per_line,
            pixel_format: self.pixel_format,
            sequence: v4l2_buf.sequence as u64,
            timestamp_us: v4l2_buf.timestamp.tv_sec as u64 * 1_000_000
                + v4l2_buf.timestamp.tv_usec as u64,
        })
    }

    /// Explicitly re-queue a buffer (return it to the driver).
    ///
    /// Normally called automatically by [`dequeue`] for the previous buffer.
    /// This is exposed for the Pipeline mode which manages buffers differently.
    #[allow(dead_code)]
    pub fn queue(&mut self, index: usize) -> Result<()> {
        v4l2_sys::queue_buffer(self.fd, index as u32)?;
        Ok(())
    }

    /// Get the negotiated configuration.
    #[allow(dead_code)]
    pub fn width(&self) -> u32 {
        self.width
    }
    #[allow(dead_code)]
    pub fn height(&self) -> u32 {
        self.height
    }
    #[allow(dead_code)]
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
}

// ─── Private implementation ─────────────────────────────────────────────────

impl V4l2Backend {
    /// Query the highest supported FPS for `(fourcc, width, height)` via
    /// `VIDIOC_ENUM_FRAMEINTERVALS`.
    fn max_fps_for_mode(fd: RawFd, fourcc: u32, width: u32, height: u32) -> Option<u32> {
        let mut max_fps: Option<u32> = None;
        let mut idx = 0u32;
        while let Ok(ival) = v4l2_sys::enum_frame_intervals(fd, fourcc, width, height, idx) {
            let fps = match ival.type_ {
                // V4L2_FRMIVAL_TYPE_DISCRETE = 1
                1 => {
                    let d = unsafe { ival.__bindgen_anon_1.discrete };
                    d.denominator.checked_div(d.numerator)
                }
                // V4L2_FRMIVAL_TYPE_CONTINUOUS = 2, V4L2_FRMIVAL_TYPE_STEPWISE = 3
                2 | 3 => {
                    let min = unsafe { ival.__bindgen_anon_1.stepwise.min };
                    min.denominator.checked_div(min.numerator)
                }
                _ => None,
            };
            if let Some(f) = fps {
                max_fps = Some(max_fps.map_or(f, |cur| cur.max(f)));
            }
            idx += 1;
        }
        max_fps
    }

    /// Negotiate the best format based on user config and device capabilities.
    ///
    /// Strategy:
    /// 1. If user specified pixel_format → use it (error if unsupported).
    /// 2. If user specified resolution → find formats supporting it.
    /// 3. If `max_fps()` is requested → maximize FPS within the closest resolution.
    /// 4. Auto-select format: prefer YUYV/NV12 at >=60fps or without turbojpeg; MJPEG otherwise.
    fn negotiate_format(&mut self, config: &CameraConfig) -> Result<ResolvedConfig> {
        let fd = self.fd;

        // Collect all supported formats, resolutions, and (when max_fps is requested) max FPS.
        let max_fps_mode = config.is_max_fps();
        let mut supported = Vec::new();
        let mut fmt_idx = 0;
        while let Ok(desc) = v4l2_sys::enum_formats(fd, fmt_idx) {
            let pf = PixelFormat::from_fourcc(desc.pixelformat);
            // Enumerate frame sizes for this format.
            let mut size_idx = 0;
            while let Ok(size) = v4l2_sys::enum_frame_sizes(fd, desc.pixelformat, size_idx) {
                // V4L2_FRMSIZE_TYPE_DISCRETE = 1
                if size.type_ == 1 {
                    let discrete = unsafe { &size.__bindgen_anon_1.discrete };
                    let mode_max_fps = if max_fps_mode {
                        Self::max_fps_for_mode(
                            fd,
                            desc.pixelformat,
                            discrete.width,
                            discrete.height,
                        )
                    } else {
                        None
                    };
                    supported.push((pf, discrete.width, discrete.height, mode_max_fps));
                }
                size_idx += 1;
            }
            fmt_idx += 1;
        }

        if supported.is_empty() {
            return Err(CameraError::FormatNotSupported);
        }

        // Select the best match.
        let target_w = config.width.unwrap_or(640);
        let target_h = config.height.unwrap_or(480);
        let requested_fps = config.target_fps().unwrap_or(30);

        let selected = if let Some(pf) = config.pixel_format {
            // User specified format — find matching resolution (preferring higher FPS in max_fps mode).
            supported
                .iter()
                .filter(|(f, _, _, _)| *f == pf)
                .min_by_key(|(_, w, h, mf)| {
                    let dw = (*w as i64 - target_w as i64).abs();
                    let dh = (*h as i64 - target_h as i64).abs();
                    let fps_pen = if max_fps_mode {
                        10_000 - mf.unwrap_or(0).min(10_000) as i64
                    } else {
                        0
                    };
                    (dw + dh) * 100_000 + fps_pen
                })
                .copied()
                .ok_or(CameraError::FormatNotSupported)?
        } else {
            // Auto-select: score each candidate.
            *supported
                .iter()
                .min_by_key(|(f, w, h, mf)| {
                    let dw = (*w as i64 - target_w as i64).abs();
                    let dh = (*h as i64 - target_h as i64).abs();
                    let resolution_score = dw + dh;

                    let effective_fps = if max_fps_mode {
                        mf.unwrap_or(requested_fps)
                    } else {
                        requested_fps
                    };
                    let fps_penalty = if max_fps_mode {
                        (10_000 - effective_fps.min(10_000) as i64) * 100
                    } else {
                        0
                    };

                    // Format preference penalty.
                    // Without turbojpeg, prefer uncompressed formats (YUYV/NV12)
                    // since pure-Rust JPEG decode has higher CPU cost.
                    let prefer_uncompressed = effective_fps >= 60 || !cfg!(feature = "turbojpeg");
                    let format_penalty: i64 = if prefer_uncompressed {
                        match f {
                            PixelFormat::Yuyv | PixelFormat::Nv12 => 0,
                            PixelFormat::Mjpeg => 50,
                            _ => 200,
                        }
                    } else {
                        match f {
                            PixelFormat::Mjpeg => 0,
                            PixelFormat::Yuyv | PixelFormat::Nv12 => 50,
                            _ => 200,
                        }
                    };

                    if max_fps_mode {
                        resolution_score * 10_000_000 + fps_penalty + format_penalty
                    } else {
                        resolution_score + format_penalty
                    }
                })
                .ok_or(CameraError::FormatNotSupported)?
        };

        let (pf, w, h, mode_max_fps) = selected;

        // Apply the selected format via VIDIOC_S_FMT.
        let applied = v4l2_sys::set_format(fd, w, h, pf.to_fourcc())?;
        let actual_pix = unsafe { &applied.fmt.pix };
        self.width = actual_pix.width;
        self.height = actual_pix.height;
        self.bytes_per_line = actual_pix.bytesperline as usize;
        self.pixel_format = PixelFormat::from_fourcc(actual_pix.pixelformat);

        let target_fps = if max_fps_mode {
            mode_max_fps
                .or_else(|| {
                    Self::max_fps_for_mode(
                        fd,
                        self.pixel_format.to_fourcc(),
                        self.width,
                        self.height,
                    )
                })
                .unwrap_or(30)
        } else {
            requested_fps
        };

        Ok(ResolvedConfig {
            width: self.width,
            height: self.height,
            fps: target_fps,
            pixel_format: self.pixel_format,
            buffer_count: config.buffer_count,
        })
    }

    /// Allocate mmap buffers from the kernel.
    ///
    /// Steps:
    /// 1. VIDIOC_REQBUFS — ask kernel for N buffers
    /// 2. For each buffer: VIDIOC_QUERYBUF → mmap()
    fn allocate_buffers(&mut self, count: u32) -> Result<()> {
        let req = v4l2_sys::request_buffers(self.fd, count)?;
        let actual_count = req.count;

        if actual_count < 2 {
            return Err(CameraError::BufferAllocationFailed);
        }

        let mut buffers = Vec::with_capacity(actual_count as usize);

        for i in 0..actual_count {
            let buf = v4l2_sys::query_buffer(self.fd, i)?;
            let length = buf.length as usize;
            let offset = unsafe { buf.m.offset };

            let ptr = v4l2_sys::mmap_buffer(self.fd, length, offset)?;

            buffers.push(MmapBuffer { ptr, length });
        }

        self.buffers = buffers;
        Ok(())
    }
}

impl Drop for V4l2Backend {
    fn drop(&mut self) {
        // Stop streaming if active.
        if self.streaming {
            let _ = self.stop();
        }

        // Release mmap buffers (Drop on each MmapBuffer calls munmap).
        self.buffers.clear();

        // Tell the kernel to release buffer resources.
        if self.fd >= 0 {
            let _ = v4l2_sys::request_buffers(self.fd, 0);
            v4l2_sys::close_device(self.fd);
        }
    }
}
