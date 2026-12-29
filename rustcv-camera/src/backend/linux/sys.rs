//! Low-level Linux V4L2 `ioctl`, `poll`, `eventfd`, and `mmap` wrappers.
//!
//! All `ioctl` syscalls automatically retry on `EINTR`, devices are opened with `O_CLOEXEC`,
//! and every `unsafe` block documents its safety invariants.

use std::io;
use std::mem;
use std::os::fd::RawFd;
use std::time::{Duration, Instant};

use v4l2_sys_mit::*;

// ─── V4L2 ioctl command numbers ─────────────────────────────────────────────

const VIDIOC_QUERYCAP: libc::Ioctl = libc::_IOR::<v4l2_capability>(b'V' as u32, 0);
const VIDIOC_ENUM_FMT: libc::Ioctl = libc::_IOWR::<v4l2_fmtdesc>(b'V' as u32, 2);
const VIDIOC_S_FMT: libc::Ioctl = libc::_IOWR::<v4l2_format>(b'V' as u32, 5);
const VIDIOC_REQBUFS: libc::Ioctl = libc::_IOWR::<v4l2_requestbuffers>(b'V' as u32, 8);
const VIDIOC_QUERYBUF: libc::Ioctl = libc::_IOWR::<v4l2_buffer>(b'V' as u32, 9);
const VIDIOC_QBUF: libc::Ioctl = libc::_IOWR::<v4l2_buffer>(b'V' as u32, 15);
const VIDIOC_DQBUF: libc::Ioctl = libc::_IOWR::<v4l2_buffer>(b'V' as u32, 17);
const VIDIOC_STREAMON: libc::Ioctl = libc::_IOW::<u32>(b'V' as u32, 18);
const VIDIOC_STREAMOFF: libc::Ioctl = libc::_IOW::<u32>(b'V' as u32, 19);
const VIDIOC_G_PARM: libc::Ioctl = libc::_IOWR::<v4l2_streamparm>(b'V' as u32, 21);
const VIDIOC_S_PARM: libc::Ioctl = libc::_IOWR::<v4l2_streamparm>(b'V' as u32, 22);
const VIDIOC_G_CTRL: libc::Ioctl = libc::_IOWR::<v4l2_control>(b'V' as u32, 27);
const VIDIOC_S_CTRL: libc::Ioctl = libc::_IOWR::<v4l2_control>(b'V' as u32, 28);
const VIDIOC_QUERYCTRL: libc::Ioctl = libc::_IOWR::<v4l2_queryctrl>(b'V' as u32, 36);
const VIDIOC_ENUM_FRAMESIZES: libc::Ioctl = libc::_IOWR::<v4l2_frmsizeenum>(b'V' as u32, 74);
const VIDIOC_ENUM_FRAMEINTERVALS: libc::Ioctl = libc::_IOWR::<v4l2_frmivalenum>(b'V' as u32, 75);

const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const V4L2_MEMORY_MMAP: u32 = 1;
const V4L2_FIELD_NONE: u32 = 1;

// ─── V4L2 standard control IDs (Linux UAPI <linux/v4l2-controls.h>) ─────────

/// User-class auto white balance control (`V4L2_CID_AUTO_WHITE_BALANCE`).
pub const V4L2_CID_AUTO_WHITE_BALANCE: u32 = 0x0098_090c;
/// User-class manual gain control (`V4L2_CID_GAIN`).
pub const V4L2_CID_GAIN: u32 = 0x0098_0913;
/// User-class manual white balance color temperature in Kelvin (`V4L2_CID_WHITE_BALANCE_TEMPERATURE`).
pub const V4L2_CID_WHITE_BALANCE_TEMPERATURE: u32 = 0x0098_091a;
/// Camera-class auto exposure mode (`V4L2_CID_EXPOSURE_AUTO`).
pub const V4L2_CID_EXPOSURE_AUTO: u32 = 0x009a_0901;
/// Camera-class manual exposure in 100-microsecond units (`V4L2_CID_EXPOSURE_ABSOLUTE`).
pub const V4L2_CID_EXPOSURE_ABSOLUTE: u32 = 0x009a_0902;
/// Camera-class dynamic framerate priority (`V4L2_CID_EXPOSURE_AUTO_PRIORITY`).
pub const V4L2_CID_EXPOSURE_AUTO_PRIORITY: u32 = 0x009a_0903;
/// Camera-class manual focus position (`V4L2_CID_FOCUS_ABSOLUTE`).
pub const V4L2_CID_FOCUS_ABSOLUTE: u32 = 0x009a_090a;
/// Camera-class continuous auto-focus toggle (`V4L2_CID_FOCUS_AUTO`).
pub const V4L2_CID_FOCUS_AUTO: u32 = 0x009a_090c;

/// `V4L2_EXPOSURE_AUTO` menu value (fallback for drivers without aperture-priority mode).
pub const V4L2_EXPOSURE_AUTO: i32 = 0;
/// `V4L2_EXPOSURE_MANUAL` menu value.
pub const V4L2_EXPOSURE_MANUAL: i32 = 1;
/// `V4L2_EXPOSURE_APERTURE_PRIORITY` (auto exposure) menu value.
pub const V4L2_EXPOSURE_APERTURE_PRIORITY: i32 = 3;

/// Buffer flag indicating a driver/hardware capture error on this frame (`V4L2_BUF_FLAG_ERROR`).
pub const V4L2_BUF_FLAG_ERROR: u32 = 0x0000_0040;
/// Bitmask extracting timestamp type from `v4l2_buffer.flags` (`V4L2_BUF_FLAG_TIMESTAMP_MASK`).
pub const V4L2_BUF_FLAG_TIMESTAMP_MASK: u32 = 0x0000_e000;
/// Timestamp type indicating `CLOCK_MONOTONIC` (`V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC`).
pub const V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC: u32 = 0x0000_2000;

// ─── ioctl helper ───────────────────────────────────────────────────────────

/// Invoke a V4L2 `ioctl` with automatic `EINTR` retry.
///
/// # Safety
/// `arg` must point to a valid, properly aligned structure matching `request`'s kernel ABI.
unsafe fn v4l2_ioctl(fd: RawFd, request: libc::Ioctl, arg: *mut libc::c_void) -> io::Result<()> {
    loop {
        // SAFETY: Caller guarantees `arg` matches `request` ABI and `fd` is a valid V4L2 descriptor.
        let ret = unsafe { libc::ioctl(fd, request, arg) };
        if ret != -1 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

// ─── Device capability ──────────────────────────────────────────────────────

/// Query device capabilities (`VIDIOC_QUERYCAP`).
pub fn query_capabilities(fd: RawFd) -> io::Result<v4l2_capability> {
    // SAFETY: `v4l2_capability` is a plain C struct where all-zero bytes are valid.
    let mut caps: v4l2_capability = unsafe { mem::zeroed() };
    // SAFETY: `caps` pointer matches `VIDIOC_QUERYCAP`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_QUERYCAP,
            (&mut caps as *mut v4l2_capability).cast(),
        )?;
    }
    Ok(caps)
}

// ─── Format enumeration ─────────────────────────────────────────────────────

/// Enumerate supported pixel formats (`VIDIOC_ENUM_FMT`).
pub fn enum_formats(fd: RawFd, index: u32) -> io::Result<v4l2_fmtdesc> {
    // SAFETY: `v4l2_fmtdesc` is a POD C struct valid when zero-initialized.
    let mut desc: v4l2_fmtdesc = unsafe { mem::zeroed() };
    desc.index = index;
    desc.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    // SAFETY: `desc` pointer matches `VIDIOC_ENUM_FMT`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_ENUM_FMT, (&mut desc as *mut v4l2_fmtdesc).cast())?;
    }
    Ok(desc)
}

/// Enumerate supported frame sizes for a pixel format (`VIDIOC_ENUM_FRAMESIZES`).
pub fn enum_frame_sizes(fd: RawFd, pixel_format: u32, index: u32) -> io::Result<v4l2_frmsizeenum> {
    // SAFETY: `v4l2_frmsizeenum` is a POD C struct valid when zero-initialized.
    let mut size: v4l2_frmsizeenum = unsafe { mem::zeroed() };
    size.index = index;
    size.pixel_format = pixel_format;
    // SAFETY: `size` pointer matches `VIDIOC_ENUM_FRAMESIZES`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_ENUM_FRAMESIZES,
            (&mut size as *mut v4l2_frmsizeenum).cast(),
        )?;
    }
    Ok(size)
}

/// Enumerate supported frame intervals for a format and size (`VIDIOC_ENUM_FRAMEINTERVALS`).
pub fn enum_frame_intervals(
    fd: RawFd,
    pixel_format: u32,
    width: u32,
    height: u32,
    index: u32,
) -> io::Result<v4l2_frmivalenum> {
    // SAFETY: `v4l2_frmivalenum` is a POD C struct valid when zero-initialized.
    let mut interval: v4l2_frmivalenum = unsafe { mem::zeroed() };
    interval.index = index;
    interval.pixel_format = pixel_format;
    interval.width = width;
    interval.height = height;
    // SAFETY: `interval` pointer matches `VIDIOC_ENUM_FRAMEINTERVALS`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_ENUM_FRAMEINTERVALS,
            (&mut interval as *mut v4l2_frmivalenum).cast(),
        )?;
    }
    Ok(interval)
}

// ─── Format set ─────────────────────────────────────────────────────────────

/// Apply a video capture format (`VIDIOC_S_FMT`) and return the driver-adjusted format.
pub fn set_format(fd: RawFd, width: u32, height: u32, fourcc: u32) -> io::Result<v4l2_format> {
    // SAFETY: `v4l2_format` is a POD C struct valid when zero-initialized.
    let mut fmt: v4l2_format = unsafe { mem::zeroed() };
    fmt.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;

    // SAFETY: `fmt.type_` is `V4L2_BUF_TYPE_VIDEO_CAPTURE`, selecting the `pix` union arm.
    let pix = unsafe { &mut fmt.fmt.pix };
    pix.width = width;
    pix.height = height;
    pix.pixelformat = fourcc;
    pix.field = V4L2_FIELD_NONE;

    // SAFETY: `fmt` pointer matches `VIDIOC_S_FMT`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_S_FMT, (&mut fmt as *mut v4l2_format).cast())?;
    }
    Ok(fmt)
}

// ─── Frame rate ─────────────────────────────────────────────────────────────

/// Query current stream parameters / frame interval (`VIDIOC_G_PARM`).
pub fn get_fps_parm(fd: RawFd) -> io::Result<v4l2_streamparm> {
    // SAFETY: `v4l2_streamparm` is a POD C struct valid when zero-initialized.
    let mut parm: v4l2_streamparm = unsafe { mem::zeroed() };
    parm.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    // SAFETY: `parm` pointer matches `VIDIOC_G_PARM`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_G_PARM,
            (&mut parm as *mut v4l2_streamparm).cast(),
        )?;
    }
    Ok(parm)
}

/// Apply an exact frame interval (`VIDIOC_S_PARM`).
pub fn set_frame_interval(
    fd: RawFd,
    numerator: u32,
    denominator: u32,
) -> io::Result<v4l2_streamparm> {
    // SAFETY: `v4l2_streamparm` is a POD C struct valid when zero-initialized.
    let mut parm: v4l2_streamparm = unsafe { mem::zeroed() };
    parm.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;

    // SAFETY: `parm.type_` selects the `capture` union variant.
    let capture = unsafe { &mut parm.parm.capture };
    capture.timeperframe.numerator = numerator;
    capture.timeperframe.denominator = denominator;

    // SAFETY: `parm` pointer matches `VIDIOC_S_PARM`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_S_PARM,
            (&mut parm as *mut v4l2_streamparm).cast(),
        )?;
    }
    Ok(parm)
}

/// Apply an integer frame rate (`1 / fps` seconds) via `VIDIOC_S_PARM`.
pub fn set_fps(fd: RawFd, fps: u32) -> io::Result<v4l2_streamparm> {
    set_frame_interval(fd, 1, fps.max(1))
}

// ─── Controls ───────────────────────────────────────────────────────────────

/// Query control metadata including `[minimum, maximum]` bounds (`VIDIOC_QUERYCTRL`).
pub fn query_control(fd: RawFd, id: u32) -> io::Result<v4l2_queryctrl> {
    // SAFETY: `v4l2_queryctrl` is a POD C struct valid when zero-initialized.
    let mut qc: v4l2_queryctrl = unsafe { mem::zeroed() };
    qc.id = id;
    // SAFETY: `qc` pointer matches `VIDIOC_QUERYCTRL`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_QUERYCTRL,
            (&mut qc as *mut v4l2_queryctrl).cast(),
        )?;
    }
    Ok(qc)
}

/// Read a V4L2 control value (`VIDIOC_G_CTRL`).
pub fn get_control(fd: RawFd, id: u32) -> io::Result<i32> {
    // SAFETY: `v4l2_control` is a POD C struct valid when zero-initialized.
    let mut ctrl: v4l2_control = unsafe { mem::zeroed() };
    ctrl.id = id;
    // SAFETY: `ctrl` pointer matches `VIDIOC_G_CTRL`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_G_CTRL, (&mut ctrl as *mut v4l2_control).cast())?;
    }
    Ok(ctrl.value)
}

/// Set a V4L2 control value (`VIDIOC_S_CTRL`).
pub fn set_control(fd: RawFd, id: u32, value: i32) -> io::Result<()> {
    // SAFETY: `v4l2_control` is a POD C struct valid when zero-initialized.
    let mut ctrl: v4l2_control = unsafe { mem::zeroed() };
    ctrl.id = id;
    ctrl.value = value;
    // SAFETY: `ctrl` pointer matches `VIDIOC_S_CTRL`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_S_CTRL, (&mut ctrl as *mut v4l2_control).cast())?;
    }
    Ok(())
}

// ─── Buffer management ──────────────────────────────────────────────────────

/// Request kernel `mmap` buffers (`VIDIOC_REQBUFS`).
pub fn request_buffers(fd: RawFd, count: u32) -> io::Result<v4l2_requestbuffers> {
    // SAFETY: `v4l2_requestbuffers` is a POD C struct valid when zero-initialized.
    let mut req: v4l2_requestbuffers = unsafe { mem::zeroed() };
    req.count = count;
    req.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    // SAFETY: `req` pointer matches `VIDIOC_REQBUFS`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_REQBUFS,
            (&mut req as *mut v4l2_requestbuffers).cast(),
        )?;
    }
    Ok(req)
}

/// Query a single buffer's kernel offset and byte length (`VIDIOC_QUERYBUF`).
pub fn query_buffer(fd: RawFd, index: u32) -> io::Result<v4l2_buffer> {
    // SAFETY: `v4l2_buffer` is a POD C struct valid when zero-initialized.
    let mut buf: v4l2_buffer = unsafe { mem::zeroed() };
    buf.index = index;
    buf.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    // SAFETY: `buf` pointer matches `VIDIOC_QUERYBUF`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_QUERYBUF, (&mut buf as *mut v4l2_buffer).cast())?;
    }
    Ok(buf)
}

/// Enqueue a buffer back to the kernel driver (`VIDIOC_QBUF`).
pub fn queue_buffer(fd: RawFd, index: u32) -> io::Result<()> {
    // SAFETY: `v4l2_buffer` is a POD C struct valid when zero-initialized.
    let mut buf: v4l2_buffer = unsafe { mem::zeroed() };
    buf.index = index;
    buf.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    // SAFETY: `buf` pointer matches `VIDIOC_QBUF`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_QBUF, (&mut buf as *mut v4l2_buffer).cast())?;
    }
    Ok(())
}

/// Dequeue a filled buffer from the kernel driver (`VIDIOC_DQBUF`).
pub fn dequeue_buffer(fd: RawFd) -> io::Result<v4l2_buffer> {
    // SAFETY: `v4l2_buffer` is a POD C struct valid when zero-initialized.
    let mut buf: v4l2_buffer = unsafe { mem::zeroed() };
    buf.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    // SAFETY: `buf` pointer matches `VIDIOC_DQBUF`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_DQBUF, (&mut buf as *mut v4l2_buffer).cast())?;
    }
    Ok(buf)
}

// ─── Stream control ─────────────────────────────────────────────────────────

/// Start video streaming (`VIDIOC_STREAMON`).
pub fn stream_on(fd: RawFd) -> io::Result<()> {
    let mut buf_type: u32 = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    // SAFETY: `buf_type` is a valid `u32` pointer matching `VIDIOC_STREAMON`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_STREAMON, (&mut buf_type as *mut u32).cast())?;
    }
    Ok(())
}

/// Stop video streaming (`VIDIOC_STREAMOFF`).
pub fn stream_off(fd: RawFd) -> io::Result<()> {
    let mut buf_type: u32 = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    // SAFETY: `buf_type` is a valid `u32` pointer matching `VIDIOC_STREAMOFF`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_STREAMOFF, (&mut buf_type as *mut u32).cast())?;
    }
    Ok(())
}

// ─── Polling & eventfd cancellation ─────────────────────────────────────────

/// Outcome of waiting for either a readable V4L2 frame or a cancellation wakeup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollOutcome {
    /// Device file descriptor is readable; `VIDIOC_DQBUF` will succeed immediately.
    Ready,
    /// Timeout expired before any frame became ready.
    Timeout,
    /// Cancellation eventfd was signaled by [`crate::hal::CancelHandle`].
    Cancelled,
    /// Device hung up or reported a fatal poll error (`POLLERR | POLLHUP | POLLNVAL`).
    Disconnected,
}

/// Create a non-blocking, close-on-exec `eventfd` for waking `poll()`.
pub fn create_eventfd() -> io::Result<RawFd> {
    // SAFETY: `eventfd` is a standard Linux syscall with no pointer arguments.
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if fd == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(fd)
    }
}

/// Write `1u64` to an `eventfd` to wake any thread blocked in `poll()`.
pub fn signal_eventfd(efd: RawFd) {
    if efd < 0 {
        return;
    }
    let val: u64 = 1;
    // SAFETY: `val` is a valid 8-byte aligned integer as required by `eventfd(2)`.
    let _ = unsafe { libc::write(efd, (&val as *const u64).cast(), mem::size_of::<u64>()) };
}

/// Drain any pending counter value from an `eventfd`.
pub fn drain_eventfd(efd: RawFd) {
    if efd < 0 {
        return;
    }
    let mut val: u64 = 0;
    // SAFETY: `val` is a valid 8-byte writable buffer as required by `eventfd(2)`.
    let _ = unsafe { libc::read(efd, (&mut val as *mut u64).cast(), mem::size_of::<u64>()) };
}

/// Poll `dev_fd` for readability alongside optional `cancel_efd` up to `timeout`.
pub fn poll_readable(
    dev_fd: RawFd,
    cancel_efd: RawFd,
    timeout: Option<Duration>,
) -> io::Result<PollOutcome> {
    let deadline = timeout.and_then(|d| Instant::now().checked_add(d));

    loop {
        let timeout_ms: libc::c_int = match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    return Ok(PollOutcome::Timeout);
                }
                let rem_ms = dl.saturating_duration_since(now).as_millis();
                libc::c_int::try_from(rem_ms.max(1)).unwrap_or(libc::c_int::MAX)
            }
            None => -1,
        };

        let mut fds = [
            libc::pollfd {
                fd: dev_fd,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: cancel_efd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let nfds: libc::nfds_t = if cancel_efd >= 0 { 2 } else { 1 };

        // SAFETY: `fds` has length 2 >= `nfds`, and all descriptors are valid or ignored (`< 0`).
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, timeout_ms) };
        if rc == 0 {
            return Ok(PollOutcome::Timeout);
        }
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }

        if nfds == 2 && (fds[1].revents & libc::POLLIN) != 0 {
            drain_eventfd(cancel_efd);
            return Ok(PollOutcome::Cancelled);
        }
        if (fds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
            && (fds[0].revents & libc::POLLIN) == 0
        {
            return Ok(PollOutcome::Disconnected);
        }
        if (fds[0].revents & libc::POLLIN) != 0 {
            return Ok(PollOutcome::Ready);
        }
    }
}

// ─── Device open/close ──────────────────────────────────────────────────────

/// Open a V4L2 device node (e.g., `/dev/video0`) with `O_RDWR | O_CLOEXEC`.
pub fn open_device(path: &str) -> io::Result<RawFd> {
    let c_path =
        std::ffi::CString::new(path).map_err(|_| io::Error::other("invalid device path"))?;
    // SAFETY: `c_path` is a valid NUL-terminated string.
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
    if fd == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(fd)
    }
}

/// Close a file descriptor cleanly.
pub fn close_fd(fd: RawFd) {
    if fd >= 0 {
        // SAFETY: Caller relinquishes ownership of `fd`.
        unsafe {
            libc::close(fd);
        }
    }
}

// ─── mmap ───────────────────────────────────────────────────────────────────

/// Memory-map a V4L2 buffer into user space (`PROT_READ | PROT_WRITE`, `MAP_SHARED`).
pub fn mmap_buffer(fd: RawFd, length: usize, offset: u32) -> io::Result<*mut u8> {
    // SAFETY: `fd`, `length`, and `offset` come directly from `VIDIOC_QUERYBUF`.
    // On 32-bit targets with 32-bit `off_t` (glibc/uclibc/bionic), use `mmap64` with a
    // zero-extended 64-bit offset so V4L2 offsets `>= 0x8000_0000` are never sign-extended.
    #[cfg(all(
        target_pointer_width = "32",
        not(any(target_env = "musl", target_env = "ohos", target_os = "emscripten"))
    ))]
    let ptr = unsafe {
        libc::mmap64(
            std::ptr::null_mut(),
            length,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            i64::from(offset) as libc::off64_t,
        )
    };
    #[cfg(not(all(
        target_pointer_width = "32",
        not(any(target_env = "musl", target_env = "ohos", target_os = "emscripten"))
    )))]
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            length,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            i64::from(offset) as libc::off_t,
        )
    };
    if ptr == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(ptr as *mut u8)
    }
}

/// Unmap a previously `mmap`'d V4L2 buffer.
pub fn munmap_buffer(ptr: *mut u8, length: usize) {
    if !ptr.is_null() && length > 0 {
        // SAFETY: `ptr` and `length` match the prior `mmap_buffer` call and are unmapped once.
        unsafe {
            libc::munmap(ptr.cast::<libc::c_void>(), length);
        }
    }
}
