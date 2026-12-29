//! Reusable push-to-pull [`FrameSlot`] with Always-Latest overwrite semantics, timeout support,
//! error propagation, and [`CancelHandle`] integration.
//!
//! Callback-driven backends (such as Windows MSMF, macOS AVFoundation, or external vendor SDKs)
//! push arriving frames into a [`FrameSlot`] from an OS capture thread, while synchronous callers
//! pull the freshest frame in [`crate::hal::CameraBackend::dequeue`].

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{CameraError, Result};
use crate::hal::CancelHandle;

/// Internal protected state inside [`FrameSlot`].
struct SlotInner<T> {
    latest: Option<T>,
    dropped: u64,
    closed: bool,
    terminal_error: Option<String>,
}

/// Thread-safe single-slot Always-Latest frame handoff queue with cancellation and timeouts.
pub struct FrameSlot<T> {
    state: Arc<Mutex<SlotInner<T>>>,
    cvar: Arc<Condvar>,
    cancel: CancelHandle,
}

impl<T> Clone for FrameSlot<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            cvar: Arc::clone(&self.cvar),
            cancel: self.cancel.clone(),
        }
    }
}

impl<T: Send + 'static> Default for FrameSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + 'static> FrameSlot<T> {
    /// Create a new [`FrameSlot`] with its own [`CancelHandle`].
    pub fn new() -> Self {
        Self::with_cancel_handle(CancelHandle::new())
    }

    /// Create a new [`FrameSlot`] wired to an existing [`CancelHandle`].
    pub fn with_cancel_handle(cancel: CancelHandle) -> Self {
        let state = Arc::new(Mutex::new(SlotInner {
            latest: None,
            dropped: 0,
            closed: false,
            terminal_error: None,
        }));
        let cvar = Arc::new(Condvar::new());

        let alive_state = Arc::downgrade(&state);
        let alive_cvar = Arc::downgrade(&cvar);
        let weak_state = Arc::downgrade(&state);
        let weak_cvar = Arc::downgrade(&cvar);
        cancel.register_prunable_waker(
            move || alive_state.strong_count() > 0 && alive_cvar.strong_count() > 0,
            move || {
                let (Some(st), Some(cv)) = (weak_state.upgrade(), weak_cvar.upgrade()) else {
                    return;
                };
                // Acquire `state` before `notify_all()` so a consumer checking `is_cancelled()`
                // inside `take_timeout` can never miss a cancellation wakeup before entering `wait`.
                let _guard = match st.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                cv.notify_all();
            },
        );

        Self {
            state,
            cvar,
            cancel,
        }
    }
}

impl<T> FrameSlot<T> {
    /// Return a cloneable [`CancelHandle`] that unblocks any thread waiting in [`Self::take_timeout`].
    pub fn cancel_handle(&self) -> CancelHandle {
        self.cancel.clone()
    }

    /// Push a newly captured item under the **Always-Latest** policy.
    ///
    /// If a previously pushed item has not yet been consumed, it is overwritten and returned
    /// (allowing the caller to recycle its backing buffer) while incrementing [`Self::dropped_count`].
    pub fn push_latest(&self, item: T) -> Option<T> {
        self.push_latest_with(item, |_, _| {})
    }

    /// Push a newly captured item under the **Always-Latest** policy, invoking `on_overwrite`
    /// atomically under the slot lock if an unconsumed item is displaced.
    ///
    /// `on_overwrite(old, new)` receives mutable references to the displaced item and the incoming
    /// item before the consumer is notified, while the displaced item is returned (and dropped, if
    /// ignored by the caller) outside the mutex.
    pub fn push_latest_with<F>(&self, mut item: T, on_overwrite: F) -> Option<T>
    where
        F: FnOnce(&mut T, &mut T),
    {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if guard.closed {
            drop(guard);
            return Some(item);
        }
        let mut replaced = guard.latest.take();
        if let Some(ref mut old) = replaced {
            on_overwrite(old, &mut item);
            guard.dropped = guard.dropped.saturating_add(1);
        }
        guard.latest = Some(item);
        self.cvar.notify_one();
        drop(guard);
        replaced
    }

    /// Signal a fatal backend error (such as USB disconnect) and wake all waiting consumers.
    pub fn set_disconnected(&self, reason: impl Into<String>) {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.terminal_error = Some(reason.into());
        guard.closed = true;
        self.cvar.notify_all();
    }

    /// Close the slot cleanly (e.g., on [`crate::hal::CameraBackend::stop`]) and wake all waiters.
    pub fn close(&self) {
        let old = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.closed = true;
            let old = guard.latest.take();
            self.cvar.notify_all();
            old
        };
        drop(old);
    }

    /// Re-open the slot and clear any previous cancellation or error state.
    pub fn reset(&self) {
        self.cancel.reset();
        let old = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let old = guard.latest.take();
            guard.dropped = 0;
            guard.closed = false;
            guard.terminal_error = None;
            old
        };
        drop(old);
    }

    /// Total number of frames overwritten by [`Self::push_latest`] before consumption.
    pub fn dropped_count(&self) -> u64 {
        match self.state.lock() {
            Ok(g) => g.dropped,
            Err(p) => p.into_inner().dropped,
        }
    }

    /// Wait up to `timeout` (`None` = wait indefinitely) for the next available item.
    ///
    /// # Errors
    /// - [`CameraError::Cancelled`] if [`CancelHandle::cancel`] was signaled.
    /// - [`CameraError::Disconnected`] if [`Self::set_disconnected`] was signaled.
    /// - [`CameraError::StreamNotStarted`] if [`Self::close`] was called.
    /// - [`CameraError::Timeout`] if `timeout` elapsed before a frame arrived.
    pub fn take_timeout(&self, timeout: Option<Duration>) -> Result<T> {
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        loop {
            if self.cancel.is_cancelled() {
                return Err(CameraError::Cancelled);
            }
            if let Some(item) = guard.latest.take() {
                return Ok(item);
            }
            if let Some(ref reason) = guard.terminal_error {
                return Err(CameraError::Disconnected(reason.clone()));
            }
            if guard.closed {
                return Err(CameraError::StreamNotStarted);
            }

            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    return Err(CameraError::Timeout);
                }
                let remaining = dl.saturating_duration_since(now);
                let (next_guard, wait_res) = match self.cvar.wait_timeout(guard, remaining) {
                    Ok(pair) => pair,
                    Err(p) => p.into_inner(),
                };
                guard = next_guard;
                if wait_res.timed_out()
                    && guard.latest.is_none()
                    && !self.cancel.is_cancelled()
                    && !guard.closed
                {
                    return Err(CameraError::Timeout);
                }
            } else {
                guard = match self.cvar.wait(guard) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn always_latest_overwrites_and_counts_drops() {
        let slot = FrameSlot::new();
        assert_eq!(slot.push_latest(10u32), None);
        assert_eq!(slot.push_latest(20u32), Some(10));
        assert_eq!(slot.dropped_count(), 1);
        assert_eq!(
            slot.take_timeout(Some(Duration::from_millis(50))).unwrap(),
            20
        );
    }

    #[test]
    fn take_timeout_expires_cleanly() {
        let slot: FrameSlot<u32> = FrameSlot::new();
        let err = slot
            .take_timeout(Some(Duration::from_millis(15)))
            .unwrap_err();
        assert!(matches!(err, CameraError::Timeout));
    }

    #[test]
    fn cancel_handle_unblocks_waiting_consumer() {
        let slot: FrameSlot<u32> = FrameSlot::new();
        let cancel = slot.cancel_handle();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            cancel.cancel();
        });

        let err = slot.take_timeout(Some(Duration::from_secs(5))).unwrap_err();
        assert!(matches!(err, CameraError::Cancelled));
        handle.join().unwrap();
    }

    #[test]
    fn disconnect_error_unblocks_waiting_consumer() {
        let slot: FrameSlot<u32> = FrameSlot::new();
        let producer = slot.clone();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            producer.set_disconnected("USB cable unplugged");
        });

        let err = slot.take_timeout(Some(Duration::from_secs(5))).unwrap_err();
        assert!(matches!(err, CameraError::Disconnected(_)));
        handle.join().unwrap();
    }

    #[test]
    fn cancel_handle_never_misses_wakeup_under_concurrent_stress() {
        for _ in 0..200 {
            let slot: FrameSlot<u32> = FrameSlot::new();
            let cancel = slot.cancel_handle();
            let handle = thread::spawn(move || {
                thread::yield_now();
                cancel.cancel();
            });
            let err = slot.take_timeout(None).unwrap_err();
            assert!(matches!(err, CameraError::Cancelled));
            handle.join().unwrap();
        }
    }

    #[test]
    fn take_timeout_handles_duration_max_without_panicking() {
        let slot: FrameSlot<u32> = FrameSlot::new();
        let cancel = slot.cancel_handle();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            cancel.cancel();
        });
        let err = slot.take_timeout(Some(Duration::MAX)).unwrap_err();
        assert!(matches!(err, CameraError::Cancelled));
        handle.join().unwrap();
    }
}
