//! Platform-agnostic lifecycle synchronization for Windows Media Foundation (MSMF)
//! asynchronous `IMFSourceReaderCallback` callbacks, `Flush()`, `IMFMediaSource::Shutdown()`,
//! and `MFShutdown()`.
//!
//! Kept outside `#[cfg(target_os = "windows")]` so the concurrency state machine and stress
//! tests can run on every host platform via `cargo test -p rustcv-camera`.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

const CALLBACK_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Ref-counted session token ensuring `MFShutdown()` (or its cleanup callback) runs only
/// after both `MsmfBackend` and every `MsmfCallback` / `MsmfStreamSync` referencing it have
/// been dropped.
pub(crate) struct MfSessionToken {
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl MfSessionToken {
    /// Create a new token that invokes `on_drop` when the last `Arc<MfSessionToken>` drops.
    pub(crate) fn new(on_drop: impl FnOnce() + Send + Sync + 'static) -> Self {
        Self {
            on_drop: Some(Box::new(on_drop)),
        }
    }
}

impl Drop for MfSessionToken {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.take() {
            on_drop();
        }
    }
}

struct StreamLifecycleState<R> {
    is_running: bool,
    stopping: bool,
    active_callbacks: usize,
    reader: Weak<R>,
}

/// RAII guard tracking an in-flight MSMF callback invocation.
#[must_use = "dropping CallbackGuard immediately marks the callback inactive"]
pub(crate) struct CallbackGuard<'a, R> {
    sync: &'a MsmfStreamSync<R>,
}

impl<R> Drop for CallbackGuard<'_, R> {
    fn drop(&mut self) {
        let mut state = self
            .sync
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.active_callbacks = state.active_callbacks.saturating_sub(1);
        if state.active_callbacks == 0 {
            self.sync.idle_cvar.notify_all();
        }
    }
}

/// Synchronizes `IMFSourceReaderCallback` work-queue threads against `stop()`,
/// `Flush()`, `IMFMediaSource::Shutdown()`, and `MFShutdown()`.
pub(crate) struct MsmfStreamSync<R> {
    state: Mutex<StreamLifecycleState<R>>,
    idle_cvar: Condvar,
    flushed: (Mutex<bool>, Condvar),
    _mf_token: Option<Arc<MfSessionToken>>,
}

impl<R> MsmfStreamSync<R> {
    /// Create a new synchronization state bound optionally to an [`MfSessionToken`].
    pub(crate) fn new(mf_token: Option<Arc<MfSessionToken>>) -> Self {
        Self {
            state: Mutex::new(StreamLifecycleState {
                is_running: false,
                stopping: false,
                active_callbacks: 0,
                reader: Weak::new(),
            }),
            idle_cvar: Condvar::new(),
            flushed: (Mutex::new(false), Condvar::new()),
            _mf_token: mf_token,
        }
    }

    /// Store a weak reference to the active reader for `ReadSample` re-issuance.
    pub(crate) fn set_reader(&self, reader: &Arc<R>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reader = Arc::downgrade(reader);
    }

    /// Clear the weak reader reference so callbacks can no longer upgrade it.
    #[allow(dead_code)]
    pub(crate) fn clear_reader(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reader = Weak::new();
    }

    /// Transition the stream into the running state before issuing the initial `ReadSample`.
    pub(crate) fn begin_start(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.is_running = true;
        state.stopping = false;
    }

    /// Roll back `begin_start` when the initial `ReadSample` fails.
    pub(crate) fn abort_start(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.is_running = false;
        state.stopping = false;
    }

    /// Enter an `OnReadSample` callback if the stream is actively running and not stopping.
    pub(crate) fn enter_read_sample(&self) -> Option<CallbackGuard<'_, R>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.is_running || state.stopping {
            return None;
        }
        state.active_callbacks += 1;
        Some(CallbackGuard { sync: self })
    }

    /// Enter an unconditional callback (`OnFlush` / `OnEvent`) so shutdown waits for it to exit.
    pub(crate) fn enter_any_callback(&self) -> CallbackGuard<'_, R> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.active_callbacks += 1;
        CallbackGuard { sync: self }
    }

    /// Upgrade the reader for `ReadSample` re-issuance only if the stream is still running
    /// and not currently stopping.
    pub(crate) fn can_reissue_read_sample(&self) -> Option<Arc<R>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.is_running || state.stopping {
            return None;
        }
        state.reader.upgrade()
    }

    /// Atomically transition from running to stopped on stream error so `set_disconnected`
    /// fires at most once and never during `stop_with_flush` / `prepare_shutdown`.
    pub(crate) fn mark_error_if_running(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.is_running && !state.stopping {
            state.is_running = false;
            true
        } else {
            false
        }
    }

    /// Stop the stream, drain in-flight callbacks, run `flush_fn` outside locks, await
    /// `notify_flush` up to `flush_timeout`, and ensure no callback remains active before
    /// clearing `stopping`.
    pub(crate) fn stop_with_flush(&self, flush_timeout: Duration, flush_fn: impl FnOnce() -> bool) {
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.is_running = false;
            state.stopping = true;
            let _state = self.wait_for_idle(state);
        }

        {
            let (lock, _) = &self.flushed;
            let mut done = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *done = false;
        }

        let flush_started = flush_fn();

        if flush_started {
            let (lock, cvar) = &self.flushed;
            let done = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = cvar.wait_timeout_while(done, flush_timeout, |flushed| !*flushed);
        }

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state = self.wait_for_idle(state);
        state.stopping = false;
    }

    /// Signal completion of an asynchronous `OnFlush` callback.
    pub(crate) fn notify_flush(&self) {
        let (lock, cvar) = &self.flushed;
        let mut done = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *done = true;
        cvar.notify_all();
    }

    /// Clear the weak reader reference, reject future `OnReadSample` callbacks, and wait
    /// (bounded) for all in-flight callbacks to exit before dropping `IMFSourceReader` and
    /// shutting down `IMFMediaSource`.
    pub(crate) fn prepare_shutdown(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reader = Weak::new();
        state.is_running = false;
        state.stopping = true;
        let _state = self.wait_for_idle(state);
    }

    /// Return the current number of active callbacks (for diagnostics and tests).
    #[allow(dead_code)]
    pub(crate) fn active_callbacks(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_callbacks
    }

    fn wait_for_idle<'a>(
        &self,
        mut state: MutexGuard<'a, StreamLifecycleState<R>>,
    ) -> MutexGuard<'a, StreamLifecycleState<R>> {
        let deadline = Instant::now() + CALLBACK_DRAIN_TIMEOUT;
        while state.active_callbacks > 0 {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next_state, wait_res) = self
                .idle_cvar
                .wait_timeout_while(state, remaining, |s| s.active_callbacks > 0)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next_state;
            if wait_res.timed_out() {
                break;
            }
        }
        state
    }
}

#[cfg(test)]
#[allow(clippy::manual_is_multiple_of)]
#[path = "windows_sync_tests.rs"]
mod tests;
