//! Platform-agnostic V4L2 buffer re-queue helpers for the Linux backend.
//!
//! Kept outside `#[cfg(target_os = "linux")]` with zero `libc` dependency so the
//! state machine and ring-buffer recovery tests run on every host platform via
//! `cargo test -p rustcv-camera`.

use std::io;

use crate::error::{CameraError, Result};

/// Re-queue a previously dequeued V4L2 buffer index back to the driver before the
/// next `poll()` / `VIDIOC_DQBUF`.
///
/// - If `*pending_queue` is `None`, returns `Ok(())` without calling `queue_fn`.
/// - If `queue_fn` succeeds, clears `*pending_queue` to `None`.
/// - If `queue_fn` fails with `enodev_errno`, sets `*streaming = false`, clears
///   `*pending_queue` to `None`, and returns [`CameraError::Disconnected`].
/// - On any other (transient) `queue_fn` failure, `*pending_queue` and `*streaming`
///   are left untouched so the next `dequeue()` retries re-queueing without leaking
///   the buffer slot.
pub(crate) fn requeue_pending_buffer<F>(
    pending_queue: &mut Option<usize>,
    streaming: &mut bool,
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
            *streaming = false;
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

#[cfg(test)]
#[path = "linux_helpers_tests.rs"]
mod tests;
