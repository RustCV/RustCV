//! Platform-agnostic lifecycle synchronization for Windows Media Foundation (MSMF)
//! asynchronous `IMFSourceReaderCallback` callbacks, `Flush()`, `IMFMediaSource::Shutdown()`,
//! and `MFShutdown()`.
//!
//! Kept outside `#[cfg(target_os = "windows")]` so the concurrency state machine and stress
//! tests can run on every host platform via `cargo test -p rustcv-camera`.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use crate::error::Result;
use crate::hal::{CancelHandle, ClockDomain, ColorRange, ColorSpace, FrameSlot};
use crate::pixel_format::PixelFormat;

const CALLBACK_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Snapshot of the active Media Foundation stream media type captured atomically alongside
/// the sample that triggered `MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) struct MediaTypeSnapshot {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub default_stride: i32,
    pub pixel_format: PixelFormat,
    pub color_space: ColorSpace,
    pub color_range: ColorRange,
}

/// Sample wrapper pushed through [`MsmfSampleQueue`] carrying its exact matching
/// [`MediaTypeSnapshot`] (if a format change occurred on or before this sample).
#[derive(Debug)]
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) struct SampleEnvelope<S> {
    pub sample: S,
    pub sequence: u64,
    pub timestamp_100ns: i64,
    pub host_arrival_us: u64,
    pub media_type: Option<MediaTypeSnapshot>,
}

/// Always-Latest MSMF sample handoff queue that preserves `MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED`
/// snapshots across sample-less notifications and overwritten samples without TOCTOU races.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) struct MsmfSampleQueue<S> {
    slot: FrameSlot<SampleEnvelope<S>>,
    pending_media_type: Mutex<Option<MediaTypeSnapshot>>,
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
impl<S: Send + 'static> Default for MsmfSampleQueue<S> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
impl<S: Send + 'static> MsmfSampleQueue<S> {
    /// Create a new [`MsmfSampleQueue`] with its own [`CancelHandle`].
    pub(crate) fn new() -> Self {
        Self::with_cancel_handle(CancelHandle::new())
    }

    /// Create a new [`MsmfSampleQueue`] wired to an existing [`CancelHandle`].
    pub(crate) fn with_cancel_handle(cancel: CancelHandle) -> Self {
        Self {
            slot: FrameSlot::with_cancel_handle(cancel),
            pending_media_type: Mutex::new(None),
        }
    }
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
impl<S> MsmfSampleQueue<S> {
    /// Enqueue a captured sample together with an optional newly observed [`MediaTypeSnapshot`].
    ///
    /// - If `new_mt` is `Some(mt)`, any older `pending_media_type` is discarded and `mt` is attached
    ///   to the new envelope.
    /// - If `new_mt` is `None`, any `pending_media_type` from a prior sample-less notification is
    ///   taken and attached to the new envelope.
    /// - If an unconsumed sample is displaced in the underlying [`FrameSlot`] and the newer sample
    ///   carries `media_type == None`, the displaced sample's `media_type` is coalesced onto the
    ///   newer envelope atomically under the slot lock.
    pub(crate) fn push_sample(
        &self,
        sample: S,
        sequence: u64,
        timestamp_100ns: i64,
        host_arrival_us: u64,
        new_mt: Option<MediaTypeSnapshot>,
    ) -> Option<SampleEnvelope<S>> {
        let mut pending = self
            .pending_media_type
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let media_type = match new_mt {
            Some(mt) => {
                *pending = None;
                Some(mt)
            }
            None => pending.take(),
        };
        let envelope = SampleEnvelope {
            sample,
            sequence,
            timestamp_100ns,
            host_arrival_us,
            media_type,
        };
        let displaced = self.slot.push_latest_with(envelope, |old, new| {
            if new.media_type.is_none() {
                new.media_type = old.media_type.take();
            }
        });
        drop(pending);
        displaced
    }

    /// Record a [`MediaTypeSnapshot`] from a sample-less `CURRENTMEDIATYPECHANGED` callback so
    /// the next arriving sample inherits it.
    pub(crate) fn record_pending_media_type(&self, mt: MediaTypeSnapshot) {
        let mut pending = self
            .pending_media_type
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *pending = Some(mt);
    }

    /// Clear any unconsumed pending media type and reset the underlying [`FrameSlot`].
    pub(crate) fn reset(&self) {
        let mut pending = self
            .pending_media_type
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *pending = None;
        drop(pending);
        self.slot.reset();
    }

    /// Close the queue cleanly (e.g., on `stop()`) and wake all waiters.
    pub(crate) fn close(&self) {
        self.slot.close();
    }

    /// Signal a fatal stream error and wake all waiters.
    pub(crate) fn set_disconnected(&self, reason: impl Into<String>) {
        self.slot.set_disconnected(reason);
    }

    /// Wait up to `timeout` for the next [`SampleEnvelope`].
    pub(crate) fn take_timeout(&self, timeout: Option<Duration>) -> Result<SampleEnvelope<S>> {
        self.slot.take_timeout(timeout)
    }
}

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
    #[allow(dead_code)]
    pub(crate) fn begin_start(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.is_running = true;
        state.stopping = false;
    }

    /// Atomically transition the stream from idle into the running state before issuing
    /// the initial `ReadSample`. Returns `false` if the stream is already running or stopping.
    #[allow(dead_code)]
    pub(crate) fn try_begin_start(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.is_running || state.stopping {
            return false;
        }
        state.is_running = true;
        true
    }

    /// Return whether the stream is currently marked running.
    #[allow(dead_code)]
    pub(crate) fn is_running(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_running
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

/// Normalize a stream-relative MSMF timestamp (in microseconds) onto the host monotonic
/// epoch using the first positive sample timestamp as the anchor.
///
/// Zero stream timestamps (`raw_stream_us == 0`) are not anchored because some drivers
/// emit `0` on initial frames before switching to system uptime; instead they fall back to
/// `(host_arrival_us, ClockDomain::Unknown)`.
#[allow(dead_code)]
pub(crate) fn normalize_stream_timestamp(
    ts_anchor: &mut Option<(u64, u64)>,
    raw_stream_us: u64,
    host_arrival_us: u64,
) -> (u64, ClockDomain) {
    if raw_stream_us > 0 {
        let (anchor_stream, anchor_host) =
            *ts_anchor.get_or_insert((raw_stream_us, host_arrival_us));
        (
            anchor_host.saturating_add(raw_stream_us.saturating_sub(anchor_stream)),
            ClockDomain::StreamRelative,
        )
    } else {
        (host_arrival_us, ClockDomain::Unknown)
    }
}

#[cfg(test)]
#[allow(clippy::manual_is_multiple_of)]
#[path = "windows_sync_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "windows_sample_tests.rs"]
mod sample_tests;
