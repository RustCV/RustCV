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

#[cfg(test)]
#[path = "linux_helpers_tests.rs"]
mod tests;
