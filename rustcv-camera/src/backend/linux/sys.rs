//! Low-level Linux V4L2 `ioctl`, `poll`, `eventfd`, and `mmap` wrappers.
//!
//! All `ioctl` syscalls automatically retry on `EINTR`, devices are opened with `O_CLOEXEC`,
//! and every `unsafe` block documents its safety invariants.

use std::fs::File;
use std::io::{self, Read, Write};
use std::mem;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::time::Duration;

use v4l2_sys_mit::*;

use crate::backend::linux_helpers::{poll_readable_with, LinuxPollOutcome, PollProbeResult};
use crate::hal::CancelHandle;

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

/// V4L2 single-planar video capture buffer type (`V4L2_BUF_TYPE_VIDEO_CAPTURE`).
pub const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
/// V4L2 multi-planar video capture buffer type (`V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE`).
pub const V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE: u32 = 9;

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
pub fn enum_formats(fd: RawFd, buf_type: u32, index: u32) -> io::Result<v4l2_fmtdesc> {
    // SAFETY: `v4l2_fmtdesc` is a POD C struct valid when zero-initialized.
    let mut desc: v4l2_fmtdesc = unsafe { mem::zeroed() };
    desc.index = index;
    desc.type_ = buf_type;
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

/// Driver-applied video format normalized across single-planar and single-plane MPLANE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedFormat {
    pub width: u32,
    pub height: u32,
    pub bytes_per_line: usize,
    pub pixelformat: u32,
    pub colorspace: u32,
    pub quantization: u32,
}

fn check_buffer_type(expected: u32, actual: u32) -> io::Result<()> {
    if actual != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("V4L2 driver returned buffer type {actual}, expected {expected}"),
        ));
    }
    Ok(())
}

/// Apply a video capture format (`VIDIOC_S_FMT`) and return the driver-adjusted format.
pub fn set_format(
    fd: RawFd,
    buf_type: u32,
    width: u32,
    height: u32,
    fourcc: u32,
) -> io::Result<AppliedFormat> {
    if buf_type != V4L2_BUF_TYPE_VIDEO_CAPTURE && buf_type != V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported V4L2 buffer type: {buf_type}"),
        ));
    }

    // SAFETY: `v4l2_format` is a POD C struct valid when zero-initialized.
    let mut fmt: v4l2_format = unsafe { mem::zeroed() };
    fmt.type_ = buf_type;

    if buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        // SAFETY: `fmt.type_` is `V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE`, selecting `pix_mp`.
        let pix_mp = unsafe { &mut fmt.fmt.pix_mp };
        pix_mp.width = width;
        pix_mp.height = height;
        pix_mp.pixelformat = fourcc;
        pix_mp.field = V4L2_FIELD_NONE;
        pix_mp.num_planes = 1;
    } else {
        // SAFETY: `fmt.type_` is `V4L2_BUF_TYPE_VIDEO_CAPTURE`, selecting `pix`.
        let pix = unsafe { &mut fmt.fmt.pix };
        pix.width = width;
        pix.height = height;
        pix.pixelformat = fourcc;
        pix.field = V4L2_FIELD_NONE;
    }

    // SAFETY: `fmt` pointer matches `VIDIOC_S_FMT`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_S_FMT, (&mut fmt as *mut v4l2_format).cast())?;
    }

    check_buffer_type(buf_type, fmt.type_)?;
    if fmt.type_ == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        // SAFETY: `fmt.type_` is `V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE`, selecting `pix_mp`.
        let pix_mp = unsafe { &fmt.fmt.pix_mp };
        if pix_mp.num_planes != 1 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "multi-planar V4L2 format with {} planes is not supported (expected 1)",
                    pix_mp.num_planes
                ),
            ));
        }
        Ok(AppliedFormat {
            width: pix_mp.width,
            height: pix_mp.height,
            bytes_per_line: pix_mp.plane_fmt[0].bytesperline as usize,
            pixelformat: pix_mp.pixelformat,
            colorspace: pix_mp.colorspace,
            quantization: u32::from(pix_mp.quantization),
        })
    } else {
        // SAFETY: `fmt.type_` is `V4L2_BUF_TYPE_VIDEO_CAPTURE`, selecting `pix`.
        let pix = unsafe { &fmt.fmt.pix };
        Ok(AppliedFormat {
            width: pix.width,
            height: pix.height,
            bytes_per_line: pix.bytesperline as usize,
            pixelformat: pix.pixelformat,
            colorspace: pix.colorspace,
            quantization: pix.quantization,
        })
    }
}

// ─── Frame rate ─────────────────────────────────────────────────────────────

/// Query current stream parameters / frame interval (`VIDIOC_G_PARM`).
pub fn get_fps_parm(fd: RawFd, buf_type: u32) -> io::Result<v4l2_streamparm> {
    // SAFETY: `v4l2_streamparm` is a POD C struct valid when zero-initialized.
    let mut parm: v4l2_streamparm = unsafe { mem::zeroed() };
    parm.type_ = buf_type;
    // SAFETY: `parm` pointer matches `VIDIOC_G_PARM`.
    unsafe {
        v4l2_ioctl(
            fd,
            VIDIOC_G_PARM,
            (&mut parm as *mut v4l2_streamparm).cast(),
        )?;
    }
    check_buffer_type(buf_type, parm.type_)?;
    Ok(parm)
}

/// Apply an exact frame interval (`VIDIOC_S_PARM`).
pub fn set_frame_interval(
    fd: RawFd,
    buf_type: u32,
    numerator: u32,
    denominator: u32,
) -> io::Result<v4l2_streamparm> {
    // SAFETY: `v4l2_streamparm` is a POD C struct valid when zero-initialized.
    let mut parm: v4l2_streamparm = unsafe { mem::zeroed() };
    parm.type_ = buf_type;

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
    check_buffer_type(buf_type, parm.type_)?;
    Ok(parm)
}

/// Apply an integer frame rate (`1 / fps` seconds) via `VIDIOC_S_PARM`.
pub fn set_fps(fd: RawFd, buf_type: u32, fps: u32) -> io::Result<v4l2_streamparm> {
    set_frame_interval(fd, buf_type, 1, fps.max(1))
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

/// Normalized buffer metadata returned by `VIDIOC_DQBUF` for both single-planar
/// and single-plane MPLANE captures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DequeuedBuffer {
    pub index: u32,
    pub bytesused: u32,
    pub data_offset: u32,
    pub flags: u32,
    pub sequence: u32,
    pub tv_sec: i64,
    pub tv_usec: i64,
}

/// Request kernel `mmap` buffers (`VIDIOC_REQBUFS`).
pub fn request_buffers(fd: RawFd, buf_type: u32, count: u32) -> io::Result<v4l2_requestbuffers> {
    // SAFETY: `v4l2_requestbuffers` is a POD C struct valid when zero-initialized.
    let mut req: v4l2_requestbuffers = unsafe { mem::zeroed() };
    req.count = count;
    req.type_ = buf_type;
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

/// Query a single buffer's `(length, mmap_offset)` via `VIDIOC_QUERYBUF`.
pub fn query_buffer_mmap(fd: RawFd, buf_type: u32, index: u32) -> io::Result<(usize, u32)> {
    // SAFETY: `v4l2_plane` and `v4l2_buffer` are POD C structs valid when zero-initialized.
    let mut planes: [v4l2_plane; 1] = unsafe { mem::zeroed() };
    // SAFETY: See above.
    let mut buf: v4l2_buffer = unsafe { mem::zeroed() };
    buf.index = index;
    buf.type_ = buf_type;
    buf.memory = V4L2_MEMORY_MMAP;

    if buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        buf.m.planes = planes.as_mut_ptr();
        buf.length = 1;
    }

    // SAFETY: `buf` pointer matches `VIDIOC_QUERYBUF`, and `planes` outlives the ioctl.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_QUERYBUF, (&mut buf as *mut v4l2_buffer).cast())?;
    }

    check_buffer_type(buf_type, buf.type_)?;
    if buf.memory != V4L2_MEMORY_MMAP || buf.index != index {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "V4L2 QUERYBUF returned a different memory type or buffer index",
        ));
    }
    if buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        if buf.length != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("V4L2 QUERYBUF returned {} planes, expected 1", buf.length),
            ));
        }
        let length = planes[0].length as usize;
        // SAFETY: `buf.memory == V4L2_MEMORY_MMAP`, selecting `planes[0].m.mem_offset`.
        let offset = unsafe { planes[0].m.mem_offset };
        Ok((length, offset))
    } else {
        let length = buf.length as usize;
        // SAFETY: `buf.memory == V4L2_MEMORY_MMAP`, selecting `buf.m.offset`.
        let offset = unsafe { buf.m.offset };
        Ok((length, offset))
    }
}

/// Enqueue a buffer back to the kernel driver (`VIDIOC_QBUF`).
pub fn queue_buffer(fd: RawFd, buf_type: u32, index: u32) -> io::Result<()> {
    // SAFETY: `v4l2_plane` and `v4l2_buffer` are POD C structs valid when zero-initialized.
    let mut planes: [v4l2_plane; 1] = unsafe { mem::zeroed() };
    // SAFETY: See above.
    let mut buf: v4l2_buffer = unsafe { mem::zeroed() };
    buf.index = index;
    buf.type_ = buf_type;
    buf.memory = V4L2_MEMORY_MMAP;

    if buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        buf.m.planes = planes.as_mut_ptr();
        buf.length = 1;
    }

    // SAFETY: `buf` pointer matches `VIDIOC_QBUF`, and `planes` outlives the ioctl.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_QBUF, (&mut buf as *mut v4l2_buffer).cast())?;
    }
    Ok(())
}

/// Dequeue a filled buffer from the kernel driver (`VIDIOC_DQBUF`).
pub fn dequeue_buffer_info(fd: RawFd, buf_type: u32) -> io::Result<DequeuedBuffer> {
    // SAFETY: `v4l2_plane` and `v4l2_buffer` are POD C structs valid when zero-initialized.
    let mut planes: [v4l2_plane; 1] = unsafe { mem::zeroed() };
    // SAFETY: See above.
    let mut buf: v4l2_buffer = unsafe { mem::zeroed() };
    buf.type_ = buf_type;
    buf.memory = V4L2_MEMORY_MMAP;

    if buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE {
        buf.m.planes = planes.as_mut_ptr();
        buf.length = 1;
    }

    // SAFETY: `buf` pointer matches `VIDIOC_DQBUF`, and `planes` outlives the ioctl.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_DQBUF, (&mut buf as *mut v4l2_buffer).cast())?;
    }

    Ok(normalize_dequeued_buffer(buf_type, &buf, &planes[0]))
}

fn normalize_dequeued_buffer(
    buf_type: u32,
    buf: &v4l2_buffer,
    plane: &v4l2_plane,
) -> DequeuedBuffer {
    // DQBUF transferred ownership even if the plane count is wrong. Report an empty
    // payload so the normal corrupt-frame path returns this index to the driver.
    let (bytesused, data_offset) = match buf_type {
        V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE if buf.length != 1 => (0, 0),
        V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE => (plane.bytesused, plane.data_offset),
        _ => (buf.bytesused, 0),
    };

    #[allow(clippy::useless_conversion)]
    let tv_sec = i64::from(buf.timestamp.tv_sec);
    #[allow(clippy::useless_conversion)]
    let tv_usec = i64::from(buf.timestamp.tv_usec);

    DequeuedBuffer {
        index: buf.index,
        bytesused,
        data_offset,
        flags: buf.flags,
        sequence: buf.sequence,
        tv_sec,
        tv_usec,
    }
}

// ─── Stream control ─────────────────────────────────────────────────────────

/// Start video streaming (`VIDIOC_STREAMON`).
pub fn stream_on(fd: RawFd, buf_type: u32) -> io::Result<()> {
    let mut bt: u32 = buf_type;
    // SAFETY: `bt` is a valid `u32` pointer matching `VIDIOC_STREAMON`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_STREAMON, (&mut bt as *mut u32).cast())?;
    }
    Ok(())
}

/// Stop video streaming (`VIDIOC_STREAMOFF`).
pub fn stream_off(fd: RawFd, buf_type: u32) -> io::Result<()> {
    let mut bt: u32 = buf_type;
    // SAFETY: `bt` is a valid `u32` pointer matching `VIDIOC_STREAMOFF`.
    unsafe {
        v4l2_ioctl(fd, VIDIOC_STREAMOFF, (&mut bt as *mut u32).cast())?;
    }
    Ok(())
}

// ─── Polling & eventfd cancellation ─────────────────────────────────────────

/// Create a non-blocking, close-on-exec `eventfd` for waking `poll()`.
pub fn create_eventfd() -> io::Result<File> {
    // SAFETY: `eventfd` is a standard Linux syscall with no pointer arguments.
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if fd == -1 {
        Err(io::Error::last_os_error())
    } else {
        // SAFETY: eventfd returned a fresh descriptor, now owned by File.
        Ok(unsafe { File::from_raw_fd(fd) })
    }
}

/// Write `1u64` to an `eventfd` to wake any thread blocked in `poll()`.
pub fn signal_eventfd(mut efd: &File) {
    // write_all retries EINTR. A saturated counter is already readable.
    let _ = efd.write_all(&1u64.to_ne_bytes());
}

/// Drain any pending counter value from an `eventfd`.
pub fn drain_eventfd(mut efd: &File) -> io::Result<()> {
    // read_exact retries EINTR. One read drains the entire non-semaphore counter.
    match efd.read_exact(&mut [0; 8]) {
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(()),
        result => result,
    }
}

/// Poll the capture device and cancellation eventfd under a shared timeout.
pub fn poll_readable(
    dev_fd: RawFd,
    cancel_efd: &File,
    cancel: &CancelHandle,
    timeout: Option<Duration>,
) -> io::Result<LinuxPollOutcome> {
    poll_readable_with(
        true,
        timeout,
        libc::EINTR,
        |timeout_ms| {
            let mut fds = [
                libc::pollfd {
                    fd: dev_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: cancel_efd.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            // SAFETY: both pollfd entries remain valid for the call.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, timeout_ms) };
            if rc == 0 {
                return Ok(None);
            }
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }

            let err_mask = libc::POLLERR | libc::POLLHUP | libc::POLLNVAL;
            Ok(Some(PollProbeResult {
                dev_ready: (fds[0].revents & libc::POLLIN) != 0,
                dev_error: (fds[0].revents & err_mask) != 0,
                cancel_ready: (fds[1].revents & libc::POLLIN) != 0,
                cancel_error: (fds[1].revents & err_mask) != 0,
            }))
        },
        || {
            drain_eventfd(cancel_efd)?;
            Ok(cancel.is_cancelled())
        },
    )
}

// ─── Device open/close ──────────────────────────────────────────────────────

/// Open a V4L2 device node (e.g., `/dev/video0`) with `O_RDWR | O_NONBLOCK | O_CLOEXEC`,
/// retrying `EINTR` and verifying the opened descriptor is a character device (`S_IFCHR`).
///
/// Using `O_NONBLOCK` prevents both `open()` (on FIFOs/blocking nodes) and `VIDIOC_DQBUF`
/// (after spurious `poll()` wakeups or `POLLIN | POLLERR`) from blocking indefinitely inside
/// the kernel and bypassing `CameraConfig::timeout` / `CancelHandle`.
pub fn open_device(path: &str) -> io::Result<RawFd> {
    let c_path =
        std::ffi::CString::new(path).map_err(|_| io::Error::other("invalid device path"))?;
    let fd = crate::backend::linux_helpers::open_device_with_eintr(libc::EINTR, || {
        // SAFETY: `c_path` is a valid NUL-terminated string.
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd == -1 {
            Err(io::Error::last_os_error())
        } else {
            Ok(fd)
        }
    })?;

    // SAFETY: `stat` is a POD C struct valid when zero-initialized; `fd` is a valid open descriptor.
    let mut stat: libc::stat = unsafe { mem::zeroed() };
    let fstat_rc = unsafe { libc::fstat(fd, &mut stat) };
    if fstat_rc != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is an owned open descriptor.
        unsafe {
            libc::close(fd);
        }
        return Err(err);
    }
    if (stat.st_mode & libc::S_IFMT) != libc::S_IFCHR {
        // SAFETY: `fd` is an owned open descriptor.
        unsafe {
            libc::close(fd);
        }
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("V4L2 device path '{path}' is not a character device"),
        ));
    }
    Ok(fd)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_mplane_count_preserves_index_for_requeue() {
        // SAFETY: these V4L2 structures accept all-zero initialization.
        let (mut buf, mut plane): (v4l2_buffer, v4l2_plane) = unsafe { mem::zeroed() };
        buf.index = 3;
        plane.bytesused = 512;
        plane.data_offset = 16;
        for count in [0, 1, 2] {
            buf.length = count;
            let frame = normalize_dequeued_buffer(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, &buf, &plane);
            assert_eq!(frame.index, 3);
            let payload = if count == 1 { (512, 16) } else { (0, 0) };
            assert_eq!((frame.bytesused, frame.data_offset), payload);
        }
    }
}
