//! Platform-agnostic V4L2 buffer re-queue helpers for the Linux backend.
//!
//! Kept outside `#[cfg(target_os = "linux")]` with zero `libc` dependency so the
//! state machine and ring-buffer recovery tests run on every host platform via
//! `cargo test -p rustcv-camera`.

use std::io;
use std::time::{Duration, Instant};

use crate::error::{CameraError, Result};
use crate::pixel_format::PixelFormat;

/// V4L2 single-planar video capture capability flag (`V4L2_CAP_VIDEO_CAPTURE`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const V4L2_CAP_VIDEO_CAPTURE: u32 = 0x0000_0001;
/// V4L2 multi-planar video capture capability flag (`V4L2_CAP_VIDEO_CAPTURE_MPLANE`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const V4L2_CAP_VIDEO_CAPTURE_MPLANE: u32 = 0x0000_1000;
/// Streaming I/O is required for the mmap capture queue.
pub(crate) const V4L2_CAP_STREAMING: u32 = 0x0400_0000;
/// V4L2 per-device capabilities override flag (`V4L2_CAP_DEVICE_CAPS`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;
/// V4L2 single-planar video capture buffer type (`V4L2_BUF_TYPE_VIDEO_CAPTURE`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
/// V4L2 multi-planar video capture buffer type (`V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE: u32 = 9;

/// Upper bound on `VIDIOC_ENUM_FMT` iterations per device node to prevent hangs/OOM on
/// non-conformant or virtual V4L2 drivers that never return `EINVAL`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const MAX_V4L2_ENUM_FORMATS: u32 = 256;

/// Upper bound on `VIDIOC_ENUM_FRAMESIZES` iterations per pixel format.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const MAX_V4L2_ENUM_FRAME_SIZES: u32 = 1024;

/// Upper bound on `VIDIOC_ENUM_FRAMEINTERVALS` iterations per `(format, width, height)`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const MAX_V4L2_ENUM_FRAME_INTERVALS: u32 = 256;

/// Iterate a V4L2 `VIDIOC_ENUM_*` ioctl from index `0` with a hard iteration cap and
/// checked `u32` increment so buggy or virtual drivers can never cause infinite loops,
/// debug overflow panics, or unbounded `Vec` OOM growth.
///
/// Stops on the first `Err` from `query_fn`, on `ControlFlow::Break(())` from `visit_fn`,
/// when `max_items` have been queried, or if `idx.checked_add(1)` would overflow `u32`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn bounded_v4l2_enum<T, FQuery, FVisit>(
    max_items: u32,
    mut query_fn: FQuery,
    mut visit_fn: FVisit,
) where
    FQuery: FnMut(u32) -> io::Result<T>,
    FVisit: FnMut(T) -> std::ops::ControlFlow<()>,
{
    let mut idx = 0u32;
    while idx < max_items {
        let Ok(item) = query_fn(idx) else {
            break;
        };
        if visit_fn(item).is_break() {
            break;
        }
        let Some(next) = idx.checked_add(1) else {
            break;
        };
        idx = next;
    }
}

/// Re-queue a previously dequeued V4L2 buffer index back to the driver before the
/// next `poll()` / `VIDIOC_DQBUF`.
///
/// - If `*pending_queue` is `None`, returns `Ok(())` without calling `queue_fn`.
/// - If `queue_fn` succeeds, clears `*pending_queue` to `None`.
/// - If `queue_fn` fails with `enodev_errno`, calls `on_disconnect`, clears
///   `*pending_queue` to `None`, and returns [`CameraError::Disconnected`].
/// - On any other (transient) `queue_fn` failure, `*pending_queue` and the stream
///   are left untouched so the next `dequeue()` retries re-queueing without leaking
///   the buffer slot.
pub(crate) fn requeue_pending_buffer<F>(
    pending_queue: &mut Option<usize>,
    on_disconnect: impl FnOnce(),
    enodev_errno: i32,
    queue_fn: F,
) -> Result<()>
where
    F: FnOnce(u32) -> io::Result<()>,
{
    let Some(prev_idx) = *pending_queue else {
        return Ok(());
    };

    let idx = u32::try_from(prev_idx).map_err(|_| {
        CameraError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("V4L2 buffer index out of range: {prev_idx}"),
        ))
    })?;

    match queue_fn(idx) {
        Ok(()) => {
            *pending_queue = None;
            Ok(())
        }
        Err(e) if e.raw_os_error() == Some(enodev_errno) => {
            on_disconnect();
            *pending_queue = None;
            Err(CameraError::Disconnected(
                "V4L2 device disconnected".to_string(),
            ))
        }
        Err(e) => Err(CameraError::Io(e)),
    }
}

/// Linux architecture family for `_IOC` bit-field layout.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IoctlArch {
    /// `asm-generic/ioctl.h` layout (x86, x86_64, ARM, AArch64, RISC-V, etc.):
    /// `dir(2)@30 | size(14)@16 | type(8)@8 | nr(8)@0`.
    Generic,
    /// PowerPC, MIPS, and SPARC `<asm/ioctl.h>` layout:
    /// `dir(3)@29 | size(13)@16 | type(8)@8 | nr(8)@0` (`NONE=1, READ=2, WRITE=4`).
    PowerPcMipsSparc,
}

/// Direction flags encoded into a Linux `_IOC` command number.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IocDir {
    None,
    Write,
    Read,
    ReadWrite,
}

/// Pure-Rust model of Linux `_IOC` encoding across generic and PowerPC/MIPS/SPARC ABIs.
///
/// Returns `None` if `size` exceeds the architecture's `_IOC_SIZEBITS` limit (`0x3FFF` on
/// [`IoctlArch::Generic`], `0x1FFF` on [`IoctlArch::PowerPcMipsSparc`]) instead of silently
/// truncating.
#[allow(dead_code)]
pub(crate) const fn encode_ioc(
    arch: IoctlArch,
    dir: IocDir,
    typ: u8,
    nr: u8,
    size: usize,
) -> Option<u32> {
    let (max_size, dir_shift, dir_bits): (usize, u32, u32) = match arch {
        IoctlArch::Generic => (
            0x3FFF,
            30,
            match dir {
                IocDir::None => 0,
                IocDir::Write => 1,
                IocDir::Read => 2,
                IocDir::ReadWrite => 3,
            },
        ),
        IoctlArch::PowerPcMipsSparc => (
            0x1FFF,
            29,
            match dir {
                IocDir::None => 1,
                IocDir::Read => 2,
                IocDir::Write => 4,
                IocDir::ReadWrite => 6,
            },
        ),
    };

    if size > max_size {
        return None;
    }

    Some((dir_bits << dir_shift) | ((size as u32) << 16) | ((typ as u32) << 8) | (nr as u32))
}

/// Zero-extend an unsigned 32-bit V4L2 `m.offset` into a signed 64-bit file offset (`off64_t`),
/// preventing sign-extension of offsets `>= 0x8000_0000` on 32-bit targets.
#[allow(dead_code)]
pub(crate) const fn mmap_offset_to_off64(offset: u32) -> i64 {
    offset as i64
}

/// Platform-agnostic outcome of waiting on a V4L2 device descriptor and optional cancellation fd.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinuxPollOutcome {
    Ready,
    Timeout,
    Cancelled,
    Disconnected,
}

/// Bitmask summary returned by a single `poll(2)` probe over `dev_fd` and optional `cancel_efd`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PollProbeResult {
    pub dev_ready: bool,
    pub dev_error: bool,
    pub cancel_ready: bool,
    pub cancel_error: bool,
}

/// Platform-agnostic V4L2 poll loop supporting non-blocking `Duration::ZERO` probes,
/// `EINTR` retries, cancellation priority, and `cancel_efd` error detection.
/// `drain_cancel_fn` drains the wakeup and returns the current cancellation flag.
#[allow(dead_code)]
pub(crate) fn poll_readable_with<P, D>(
    has_cancel: bool,
    timeout: Option<Duration>,
    eintr_errno: i32,
    mut poll_fn: P,
    mut drain_cancel_fn: D,
) -> io::Result<LinuxPollOutcome>
where
    P: FnMut(i32) -> io::Result<Option<PollProbeResult>>,
    D: FnMut() -> io::Result<bool>,
{
    let timer = timeout.map(|limit| (Instant::now(), limit));
    let mut probed_once = false;

    loop {
        let timeout_ms = match timer {
            Some((start, limit)) => {
                let remaining = limit.saturating_sub(start.elapsed());
                if remaining.is_zero() && probed_once {
                    return Ok(LinuxPollOutcome::Timeout);
                }
                // Round up fractional milliseconds and split waits longer than poll(2) allows.
                let ms = remaining.as_nanos().div_ceil(1_000_000);
                i32::try_from(ms).unwrap_or(i32::MAX)
            }
            None => -1,
        };

        probed_once = true;
        let res = match poll_fn(timeout_ms) {
            Ok(Some(res)) => res,
            Ok(None) if timeout_ms == i32::MAX => continue,
            Ok(None) => return Ok(LinuxPollOutcome::Timeout),
            Err(e) if e.raw_os_error() == Some(eintr_errno) => continue,
            Err(e) => return Err(e),
        };

        // An earlier cancel() can finish writing its wakeup after reset().
        if has_cancel && res.cancel_ready && drain_cancel_fn()? {
            return Ok(LinuxPollOutcome::Cancelled);
        }
        if has_cancel && res.cancel_error {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "V4L2 cancellation eventfd closed or invalid",
            ));
        }
        if res.dev_error && !res.dev_ready {
            return Ok(LinuxPollOutcome::Disconnected);
        }
        if res.dev_ready {
            return Ok(LinuxPollOutcome::Ready);
        }
    }
}

/// Poll a non-blocking (`O_NONBLOCK`) V4L2 descriptor and invoke `dqbuf_fn`, retrying
/// transient `WouldBlock` (`EAGAIN`) errors against a single shared deadline while honoring
/// `is_cancelled` between `poll()` and `VIDIOC_DQBUF`.
///
/// Guarantees that spurious `poll()` wakeups, `POLLIN | POLLERR` states, or cancellation
/// racing with `VIDIOC_DQBUF` can never block indefinitely inside the kernel.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn dequeue_with_poll_and_eagain<T, FIsCancelled, FPoll, FDqbuf>(
    timeout: Option<Duration>,
    enodev_errno: i32,
    on_disconnect: impl FnOnce(),
    mut is_cancelled: FIsCancelled,
    mut poll_fn: FPoll,
    mut dqbuf_fn: FDqbuf,
) -> Result<T>
where
    FIsCancelled: FnMut() -> bool,
    FPoll: FnMut(Option<Duration>) -> io::Result<LinuxPollOutcome>,
    FDqbuf: FnMut() -> io::Result<T>,
{
    let timer = timeout.map(|limit| (Instant::now(), limit));
    let mut attempted_once = false;

    loop {
        if is_cancelled() {
            return Err(CameraError::Cancelled);
        }

        let remaining = timer.map(|(start, limit)| limit.saturating_sub(start.elapsed()));
        if attempted_once && remaining == Some(Duration::ZERO) {
            return Err(CameraError::Timeout);
        }
        attempted_once = true;

        match poll_fn(remaining)? {
            LinuxPollOutcome::Ready => {}
            LinuxPollOutcome::Timeout => return Err(CameraError::Timeout),
            LinuxPollOutcome::Cancelled => return Err(CameraError::Cancelled),
            LinuxPollOutcome::Disconnected => {
                on_disconnect();
                return Err(CameraError::Disconnected(
                    "V4L2 device hung up or disconnected".to_string(),
                ));
            }
        }

        if is_cancelled() {
            return Err(CameraError::Cancelled);
        }

        match dqbuf_fn() {
            Ok(buf) => return Ok(buf),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
            Err(e) if e.raw_os_error() == Some(enodev_errno) => {
                on_disconnect();
                return Err(CameraError::Disconnected(
                    "V4L2 device disconnected".to_string(),
                ));
            }
            Err(e) => return Err(CameraError::Io(e)),
        }
    }
}

/// Resolve the effective V4L2 capability bitmask, honoring `V4L2_CAP_DEVICE_CAPS`
/// when set by the driver.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const fn effective_cap_flags(capabilities: u32, device_caps: u32) -> u32 {
    if (capabilities & V4L2_CAP_DEVICE_CAPS) != 0 {
        device_caps
    } else {
        capabilities
    }
}

/// Determine the V4L2 capture buffer type (`VIDEO_CAPTURE` vs `VIDEO_CAPTURE_MPLANE`)
/// for a device's capability flags, returning `None` for non-capture nodes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const fn capture_buf_type_for_caps(capabilities: u32, device_caps: u32) -> Option<u32> {
    let flags = effective_cap_flags(capabilities, device_caps);
    if flags & V4L2_CAP_STREAMING == 0 {
        None
    } else if (flags & V4L2_CAP_VIDEO_CAPTURE) != 0 {
        Some(V4L2_BUF_TYPE_VIDEO_CAPTURE)
    } else if (flags & V4L2_CAP_VIDEO_CAPTURE_MPLANE) != 0 {
        Some(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
    } else {
        None
    }
}

/// Synthesize representative discrete `(width, height)` candidate modes for a V4L2
/// `CONTINUOUS` or `STEPWISE` frame-size descriptor.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn synthesize_stepwise_resolutions(
    min_w: u32,
    max_w: u32,
    step_w: u32,
    min_h: u32,
    max_h: u32,
    step_h: u32,
) -> Vec<(u32, u32)> {
    const STANDARD_RESOLUTIONS: [(u32, u32); 7] = [
        (320, 240),
        (640, 480),
        (800, 600),
        (1280, 720),
        (1920, 1080),
        (2560, 1440),
        (3840, 2160),
    ];

    if min_w == 0 || min_h == 0 || min_w > max_w || min_h > max_h {
        return Vec::new();
    }

    let sw = step_w.max(1);
    let sh = step_h.max(1);
    let snap = |val: u32, min: u32, max: u32, step: u32| -> u32 {
        let clamped = val.clamp(min, max);
        min + ((clamped - min) / step) * step
    };

    let mut out = Vec::with_capacity(STANDARD_RESOLUTIONS.len() + 2);
    let mut push_unique = |pair: (u32, u32)| {
        if !out.contains(&pair) {
            out.push(pair);
        }
    };

    push_unique((min_w, min_h));
    for (w, h) in STANDARD_RESOLUTIONS {
        if (min_w..=max_w).contains(&w) && (min_h..=max_h).contains(&h) {
            push_unique((snap(w, min_w, max_w, sw), snap(h, min_h, max_h, sh)));
        }
    }
    push_unique((snap(max_w, min_w, max_w, sw), snap(max_h, min_h, max_h, sh)));

    out
}

/// Retry a V4L2 `open(2)` operation when interrupted by `eintr_errno`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn open_device_with_eintr<F>(eintr_errno: i32, mut open_fn: F) -> io::Result<i32>
where
    F: FnMut() -> io::Result<i32>,
{
    loop {
        match open_fn() {
            Ok(fd) => return Ok(fd),
            Err(e) if e.raw_os_error() == Some(eintr_errno) => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Open a V4L2 file descriptor and validate its capture capabilities before exposing the FD,
/// closing it via `close_fn` on capability query failure or non-capture nodes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn open_and_query_caps_with<O, Q, C>(
    open_fn: O,
    query_caps_fn: Q,
    close_fn: C,
) -> Result<(i32, u32)>
where
    O: FnOnce() -> Result<i32>,
    Q: FnOnce(i32) -> Result<Option<u32>>,
    C: FnOnce(i32),
{
    let fd = open_fn()?;
    match query_caps_fn(fd) {
        Ok(Some(buf_type)) => Ok((fd, buf_type)),
        Ok(None) => {
            close_fn(fd);
            Err(CameraError::DeviceNotFound(
                "device does not support streaming video capture".to_string(),
            ))
        }
        Err(e) => {
            close_fn(fd);
            Err(e)
        }
    }
}

/// Verify that a driver-applied pixel format did not silently override an explicitly
/// requested format.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn validate_applied_pixel_format(
    requested: Option<PixelFormat>,
    applied: PixelFormat,
) -> Result<()> {
    if let Some(req) = requested {
        if req != applied {
            return Err(CameraError::FormatNotSupported);
        }
    }
    Ok(())
}

/// Parse a canonical non-negative V4L2 device index (`"0"`, `"1"`, `"12"`, ...).
///
/// Rejects empty strings, leading `+`/`-`, leading zeros (`"00"`, `"01"`), path
/// separators, and values exceeding `u32::MAX`.
pub(crate) fn parse_canonical_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    s.parse::<u32>().ok()
}

/// Resolve a caller-provided Linux V4L2 device identifier into a device path without
/// allowing relative path traversal (`"0/../tty0"`, `"0/../../etc/passwd"`).
///
/// - Absolute paths (`"/dev/video0"`, `"/dev/v4l/by-id/..."`) are passed through
///   (excluding interior NULs) and validated as character devices via `fstat(S_IFCHR)`
///   in `open_device()`.
/// - Non-absolute identifiers must be canonical ASCII `u32` indices (`"0"`, `"2"`, ...),
///   mapping strictly to `"/dev/video{index}"`.
pub(crate) fn resolve_v4l2_device_path(device: &str) -> Result<String> {
    if device.contains('\0') {
        return Err(CameraError::DeviceNotFound(format!(
            "invalid V4L2 device identifier containing NUL byte: {device:?}"
        )));
    }
    if device.starts_with('/') {
        return Ok(device.to_owned());
    }
    let Some(idx) = parse_canonical_u32(device) else {
        return Err(CameraError::DeviceNotFound(format!(
            "invalid V4L2 device identifier '{device}': expected an absolute path or numeric index"
        )));
    };
    Ok(format!("/dev/video{idx}"))
}

#[cfg(test)]
#[path = "linux_helpers_tests.rs"]
mod tests;
