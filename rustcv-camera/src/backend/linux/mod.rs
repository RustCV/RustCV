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
use crate::negotiate::{
    clamp_stepwise_dim, select_best_mode, FpsCapability, FrameRate, ModeCandidate, DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
};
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

        // 3. Negotiate format (resolution + pixel format + achievable/max fps).
        let (mut resolved, negotiated_rate) = self.negotiate_format(config)?;

        // 4. Apply frame interval and read back the driver's actual applied interval
        //    (falling back to VIDIOC_G_PARM if VIDIOC_S_PARM is unsupported).
        let parm_result = if let Some(rate) = negotiated_rate {
            let (sec_num, sec_den) = rate.to_v4l2_interval();
            v4l2_sys::set_frame_interval(fd, sec_num, sec_den)
        } else {
            v4l2_sys::set_fps(fd, resolved.fps)
        };
        let applied_parm = parm_result.or_else(|_| v4l2_sys::get_fps_parm(fd));
        if let Ok(parm) = applied_parm {
            let tpf = unsafe { parm.parm.capture.timeperframe };
            if let Some(rate) = FrameRate::from_v4l2_interval(tpf.numerator, tpf.denominator) {
                resolved.fps = rate.rounded_fps();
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
    /// Enumerate supported frame intervals for `(fourcc, width, height)` via
    /// `VIDIOC_ENUM_FRAMEINTERVALS`.
    ///
    /// Returns [`FpsCapability::Unknown`] when the driver does not implement interval
    /// enumeration (e.g., virtual devices such as `v4l2loopback`).
    fn enumerate_fps_for_mode(fd: RawFd, fourcc: u32, width: u32, height: u32) -> FpsCapability {
        let mut discrete_rates = Vec::new();
        let mut idx = 0u32;
        while let Ok(ival) = v4l2_sys::enum_frame_intervals(fd, fourcc, width, height, idx) {
            match ival.type_ {
                // V4L2_FRMIVAL_TYPE_DISCRETE = 1
                1 => {
                    let d = unsafe { ival.__bindgen_anon_1.discrete };
                    if let Some(rate) = FrameRate::from_v4l2_interval(d.numerator, d.denominator) {
                        discrete_rates.push(rate);
                    }
                }
                // V4L2_FRMIVAL_TYPE_CONTINUOUS = 2, V4L2_FRMIVAL_TYPE_STEPWISE = 3
                2 | 3 => {
                    let sw = unsafe { ival.__bindgen_anon_1.stepwise };
                    // Shorter interval (`min`) yields the highest FPS; longer interval (`max`)
                    // yields the lowest FPS.
                    let max_fps =
                        FrameRate::from_v4l2_interval(sw.min.numerator, sw.min.denominator)
                            .map(FrameRate::milli_fps);
                    let min_fps =
                        FrameRate::from_v4l2_interval(sw.max.numerator, sw.max.denominator)
                            .map(FrameRate::milli_fps);
                    if let (Some(min_milli_fps), Some(max_milli_fps)) = (min_fps, max_fps) {
                        return FpsCapability::Range {
                            min_milli_fps,
                            max_milli_fps,
                        };
                    }
                    if let Some(max_milli_fps) = max_fps {
                        return FpsCapability::Range {
                            min_milli_fps: max_milli_fps,
                            max_milli_fps,
                        };
                    }
                    return FpsCapability::Unknown;
                }
                _ => {}
            }
            idx += 1;
        }
        if discrete_rates.is_empty() {
            FpsCapability::Unknown
        } else {
            FpsCapability::Discrete(discrete_rates)
        }
    }

    /// Negotiate the best format based on user config and device capabilities.
    ///
    /// Uses the unified cross-platform lexicographic policy in [`crate::negotiate`]:
    /// explicit pixel format -> closest resolution -> closest achievable (or max) FPS
    /// -> format preference tie-breaker -> driver read-back.
    fn negotiate_format(
        &mut self,
        config: &CameraConfig,
    ) -> Result<(ResolvedConfig, Option<FrameRate>)> {
        let fd = self.fd;
        let target_w = config.width.unwrap_or(DEFAULT_WIDTH);
        let target_h = config.height.unwrap_or(DEFAULT_HEIGHT);

        let mut candidates = Vec::new();
        let mut fmt_idx = 0;
        while let Ok(desc) = v4l2_sys::enum_formats(fd, fmt_idx) {
            let pf = PixelFormat::from_fourcc(desc.pixelformat);
            fmt_idx += 1;

            // Avoid enumerating sizes/intervals for formats that will be filtered out.
            if let Some(req_pf) = config.pixel_format {
                if pf != req_pf {
                    continue;
                }
            } else if matches!(pf, PixelFormat::Other(_)) {
                continue;
            }

            let mut size_idx = 0;
            while let Ok(size) = v4l2_sys::enum_frame_sizes(fd, desc.pixelformat, size_idx) {
                match size.type_ {
                    // V4L2_FRMSIZE_TYPE_DISCRETE = 1
                    1 => {
                        let discrete = unsafe { &size.__bindgen_anon_1.discrete };
                        if discrete.width > 0 && discrete.height > 0 {
                            let fps_caps = Self::enumerate_fps_for_mode(
                                fd,
                                desc.pixelformat,
                                discrete.width,
                                discrete.height,
                            );
                            candidates.push(ModeCandidate {
                                index: candidates.len(),
                                pixel_format: pf,
                                width: discrete.width,
                                height: discrete.height,
                                fps_caps,
                            });
                        }
                    }
                    // V4L2_FRMSIZE_TYPE_CONTINUOUS = 2, V4L2_FRMSIZE_TYPE_STEPWISE = 3
                    2 | 3 => {
                        let sw = unsafe { &size.__bindgen_anon_1.stepwise };
                        let w =
                            clamp_stepwise_dim(target_w, sw.min_width, sw.max_width, sw.step_width);
                        let h = clamp_stepwise_dim(
                            target_h,
                            sw.min_height,
                            sw.max_height,
                            sw.step_height,
                        );
                        if w > 0 && h > 0 {
                            let fps_caps = Self::enumerate_fps_for_mode(fd, desc.pixelformat, w, h);
                            candidates.push(ModeCandidate {
                                index: candidates.len(),
                                pixel_format: pf,
                                width: w,
                                height: h,
                                fps_caps,
                            });
                        }
                        break;
                    }
                    _ => {}
                }
                size_idx += 1;
            }
        }

        let selected = select_best_mode(&candidates, config, cfg!(feature = "turbojpeg"))?;

        // Apply the selected format via VIDIOC_S_FMT and read back driver-adjusted values.
        let applied = v4l2_sys::set_format(
            fd,
            selected.width,
            selected.height,
            selected.pixel_format.to_fourcc(),
        )?;
        let actual_pix = unsafe { &applied.fmt.pix };
        self.width = actual_pix.width;
        self.height = actual_pix.height;
        self.bytes_per_line = actual_pix.bytesperline as usize;
        self.pixel_format = PixelFormat::from_fourcc(actual_pix.pixelformat);

        // Only reuse the exact discrete interval if the driver kept the selected mode intact.
        let exact_rate = if self.width == selected.width
            && self.height == selected.height
            && self.pixel_format == selected.pixel_format
        {
            selected.exact_rate
        } else {
            None
        };

        Ok((
            ResolvedConfig {
                width: self.width,
                height: self.height,
                fps: selected.target_fps,
                pixel_format: self.pixel_format,
                buffer_count: config.buffer_count,
            },
            exact_rate,
        ))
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
