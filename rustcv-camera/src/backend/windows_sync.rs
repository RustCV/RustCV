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
    /// Set by `stop_with_flush` when callback draining timed out with `active_callbacks > 0`.
    /// `CallbackGuard::drop` clears `stopping` once `active_callbacks` reaches `0`, unless
    /// `prepare_shutdown` has since permanently closed the stream.
    clear_stopping_when_idle: bool,
    /// Monotonic run generation incremented on every start, stop, and shutdown transition
    /// so stale `OnReadSample` callbacks from a prior run can never push samples, overwrite
    /// media-type snapshots, or re-issue `ReadSample` into a newer run.
    generation: u64,
    active_callbacks: usize,
    reader: Weak<R>,
}

/// RAII guard tracking an in-flight MSMF callback invocation.
#[must_use = "dropping CallbackGuard immediately marks the callback inactive"]
pub(crate) struct CallbackGuard<'a, R> {
    sync: &'a MsmfStreamSync<R>,
    generation: u64,
}

impl<R> CallbackGuard<'_, R> {
    /// Stream run generation captured when this callback entered.
    #[allow(dead_code)]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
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
            if state.clear_stopping_when_idle {
                state.stopping = false;
                state.clear_stopping_when_idle = false;
            }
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
                clear_stopping_when_idle: false,
                generation: 0,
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
        state.clear_stopping_when_idle = false;
        state.generation = state.generation.wrapping_add(1);
    }

    /// Atomically transition the stream from idle into the running state before issuing
    /// the initial `ReadSample`. Returns `false` if the stream is already running, stopping,
    /// or still has undrained callbacks from a prior run.
    #[allow(dead_code)]
    pub(crate) fn try_begin_start(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.is_running || state.stopping || state.active_callbacks > 0 {
            return false;
        }
        state.is_running = true;
        state.clear_stopping_when_idle = false;
        state.generation = state.generation.wrapping_add(1);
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
        if state.active_callbacks == 0 {
            state.stopping = false;
            state.clear_stopping_when_idle = false;
        } else {
            state.stopping = true;
            state.clear_stopping_when_idle = true;
        }
        state.generation = state.generation.wrapping_add(1);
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
        let generation = state.generation;
        Some(CallbackGuard {
            sync: self,
            generation,
        })
    }

    /// Enter an unconditional callback (`OnFlush` / `OnEvent`) so shutdown waits for it to exit.
    pub(crate) fn enter_any_callback(&self) -> CallbackGuard<'_, R> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.active_callbacks += 1;
        CallbackGuard {
            sync: self,
            generation: 0,
        }
    }

    /// Return `true` iff the stream is still running, not stopping, and on `generation`.
    #[allow(dead_code)]
    pub(crate) fn is_generation_active(&self, generation: u64) -> bool {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.is_running && !state.stopping && state.generation == generation
    }

    /// Upgrade the reader for `ReadSample` re-issuance only if the stream is still running
    /// and not currently stopping.
    #[allow(dead_code)]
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

    /// Upgrade the reader for `ReadSample` re-issuance only if the stream is still running,
    /// not stopping, and still on the exact `generation` captured by `CallbackGuard`.
    #[allow(dead_code)]
    pub(crate) fn can_reissue_read_sample_for(&self, generation: u64) -> Option<Arc<R>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.is_running || state.stopping || state.generation != generation {
            return None;
        }
        state.reader.upgrade()
    }

    /// Atomically transition from running to stopped on stream error so `set_disconnected`
    /// fires at most once and never during `stop_with_flush` / `prepare_shutdown`.
    #[allow(dead_code)]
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

    /// Generation-checked variant of [`Self::mark_error_if_running`] so a stale callback
    /// from an earlier stream run can never disconnect a newer run.
    #[allow(dead_code)]
    pub(crate) fn mark_error_if_running_for(&self, generation: u64) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.is_running && !state.stopping && state.generation == generation {
            state.is_running = false;
            true
        } else {
            false
        }
    }

    /// Stop the stream, drain in-flight callbacks, run `flush_fn` outside locks, await
    /// `notify_flush` up to `flush_timeout`, and clear `stopping` only if all callbacks
    /// drained (`active_callbacks == 0`). If a stalled callback is still active after the
    /// drain timeout, `stopping` stays `true` until the last `CallbackGuard` drops,
    /// preventing a subsequent `start()` from launching a concurrent `ReadSample` loop.
    pub(crate) fn stop_with_flush(&self, flush_timeout: Duration, flush_fn: impl FnOnce() -> bool) {
        self.stop_with_flush_with_drain_timeout(CALLBACK_DRAIN_TIMEOUT, flush_timeout, flush_fn);
    }

    /// Parameterized variant of [`Self::stop_with_flush`] with an explicit callback drain
    /// timeout (used by unit tests to exercise drain-timeout paths deterministically).
    pub(crate) fn stop_with_flush_with_drain_timeout(
        &self,
        drain_timeout: Duration,
        flush_timeout: Duration,
        flush_fn: impl FnOnce() -> bool,
    ) {
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.is_running = false;
            state.stopping = true;
            state.clear_stopping_when_idle = false;
            state.generation = state.generation.wrapping_add(1);
            let _state = self.wait_for_idle_for(state, drain_timeout);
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
        state = self.wait_for_idle_for(state, drain_timeout);
        if state.active_callbacks == 0 {
            state.stopping = false;
            state.clear_stopping_when_idle = false;
        } else {
            // Keep `stopping = true` so `try_begin_start()` cannot launch a concurrent
            // `ReadSample` loop while a stalled callback from the prior run is still active.
            // `CallbackGuard::drop` clears `stopping` once `active_callbacks` hits `0`.
            state.clear_stopping_when_idle = true;
        }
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
    /// up to `CALLBACK_DRAIN_TIMEOUT` (2 s) for all in-flight callbacks to exit.
    ///
    /// Returns `true` if `active_callbacks == 0` was reached before the timeout, or `false`
    /// if one or more callbacks are still running on Media Foundation work queue threads.
    /// Callers must **not** call `IMFMediaSource::Shutdown()` synchronously when this returns
    /// `false`; use [`defer_teardown_until_idle`] instead.
    pub(crate) fn prepare_shutdown(&self) -> bool {
        self.prepare_shutdown_with_timeout(CALLBACK_DRAIN_TIMEOUT)
    }

    /// Parameterized variant of [`Self::prepare_shutdown`] with an explicit drain timeout
    /// (used by unit tests to exercise timeout paths without waiting 2 seconds).
    pub(crate) fn prepare_shutdown_with_timeout(&self, timeout: Duration) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reader = Weak::new();
        state.is_running = false;
        state.stopping = true;
        state.clear_stopping_when_idle = false;
        state.generation = state.generation.wrapping_add(1);
        let state = self.wait_for_idle_for(state, timeout);
        state.active_callbacks == 0
    }

    /// Block until `active_callbacks == 0` (unbounded wait).
    ///
    /// Intended to be invoked on a dedicated non-callback teardown helper thread (via
    /// [`defer_teardown_until_idle`]) after [`Self::prepare_shutdown`] timed out, ensuring
    /// `IMFSourceReader` and `IMFMediaSource::Shutdown()` are never torn down concurrently
    /// with an active `OnReadSample` callback.
    pub(crate) fn wait_until_idle(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while state.active_callbacks > 0 {
            state = self
                .idle_cvar
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Return the current number of active callbacks (for diagnostics and tests).
    #[allow(dead_code)]
    pub(crate) fn active_callbacks(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_callbacks
    }

    fn wait_for_idle_for<'a>(
        &self,
        mut state: MutexGuard<'a, StreamLifecycleState<R>>,
        timeout: Duration,
    ) -> MutexGuard<'a, StreamLifecycleState<R>> {
        let deadline = Instant::now() + timeout;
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

/// RAII guard used by [`defer_teardown_until_idle`] so `wait_until_idle()` + `cleanup`
/// execute both on the spawned `"rustcv-msmf-teardown"` thread and on `spawn()` failure.
struct DeferredTeardownGuard<S, R, T, F>
where
    F: FnOnce(T, Arc<S>),
{
    owner: Option<Arc<S>>,
    get_sync: fn(&S) -> &MsmfStreamSync<R>,
    payload: Option<(T, F)>,
}

impl<S, R, T, F> Drop for DeferredTeardownGuard<S, R, T, F>
where
    F: FnOnce(T, Arc<S>),
{
    fn drop(&mut self) {
        if let (Some(owner), Some((resources, cleanup))) = (self.owner.take(), self.payload.take())
        {
            (self.get_sync)(&owner).wait_until_idle();
            cleanup(resources, owner);
        }
    }
}

/// Defer COM/stream teardown resources onto a dedicated non-callback helper thread
/// (`"rustcv-msmf-teardown"`) until `active_callbacks == 0`, then invoke `cleanup(resources, owner)`.
///
/// Called when [`MsmfStreamSync::prepare_shutdown`] returns `false` because a stalled driver
/// kept an `OnReadSample` callback active past `CALLBACK_DRAIN_TIMEOUT`. If spawning the
/// helper thread fails, dropping the unexecuted closure still waits for `wait_until_idle()`
/// on the caller thread (never an MF work queue thread) before running `cleanup`, guaranteeing
/// `IMFMediaSource::Shutdown()` never races with an active callback.
pub(crate) fn defer_teardown_until_idle<S, R, T, F>(
    owner: Arc<S>,
    get_sync: fn(&S) -> &MsmfStreamSync<R>,
    resources: T,
    cleanup: F,
) where
    S: Send + Sync + 'static,
    R: Send + Sync + 'static,
    T: Send + 'static,
    F: FnOnce(T, Arc<S>) + Send + 'static,
{
    let guard = DeferredTeardownGuard {
        owner: Some(owner),
        get_sync,
        payload: Some((resources, cleanup)),
    };
    let _ = std::thread::Builder::new()
        .name("rustcv-msmf-teardown".to_string())
        .spawn(move || {
            drop(guard);
        });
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
