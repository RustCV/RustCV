//! Pluggable Camera Hardware Abstraction Layer (HAL) contract.
//!
//! This module defines the zero-cost [`CameraBackend`] trait and shared types
//! ([`RawFrame`], [`ClockDomain`], [`ColorSpace`], [`ColorRange`], [`FrameMetadata`],
//! [`StreamStats`], [`CancelHandle`], [`CancelWakerGuard`], [`FrameSlot`], [`CameraControls`],
//! [`DeviceInfo`], [`CameraMode`], and [`PermissionStatus`]).
//!
//! Built-in OS backends (Linux V4L2, macOS AVFoundation, Windows MSMF), test generators
//! (`rustcv-simulation`), and external third-party vendor crates (RealSense, Orbbec, ZED,
//! GigE/GenICam, custom RTOS BSPs) all implement [`CameraBackend`] to plug seamlessly
//! into [`crate::Camera`] and `rustcv::VideoCapture`.

pub mod controls;
pub mod device;
pub mod frame_slot;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::Result;
use crate::pixel_format::PixelFormat;

pub use controls::CameraControls;
pub use device::{CameraMode, DeviceInfo, PermissionStatus};
pub use frame_slot::FrameSlot;

/// Process-wide monotonic clock epoch used to generate consistent `host_arrival_timestamp_us`
/// values across all platforms and backends.
static MONOTONIC_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Return the elapsed microseconds since this process's monotonic camera epoch.
///
/// Values are strictly positive (`>= 1`) and monotonically non-decreasing.
#[inline]
pub fn monotonic_now_us() -> u64 {
    let epoch = MONOTONIC_EPOCH.get_or_init(Instant::now);
    (epoch.elapsed().as_micros() as u64).saturating_add(1)
}

/// Color space metadata describing the transfer/matrix primaries of raw or decoded pixels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpace {
    /// Driver did not report an explicit color space (decoders assume BT.601 for YUV and sRGB for RGB).
    #[default]
    Unknown,
    /// Standard sRGB / Rec. 709 RGB primaries.
    Srgb,
    /// ITU-R BT.601 (SDTV / legacy UVC YUV default).
    Bt601,
    /// ITU-R BT.709 (HDTV / modern 720p+ YUV standard).
    Bt709,
    /// ITU-R BT.2020 (UHD / HDR wide color gamut).
    Bt2020,
}

/// Quantization range metadata describing nominal pixel value bounds.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorRange {
    /// Driver did not report an explicit quantization range.
    #[default]
    Unknown,
    /// Full-range quantization (`[0, 255]` for 8-bit luma and chroma).
    Full,
    /// Studio / broadcast limited range (`Y ∈ [16, 235]`, `Cb/Cr ∈ [16, 240]`).
    Limited,
}

/// Timebase semantics of [`RawFrame::sensor_timestamp_us`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClockDomain {
    /// Timestamp is referenced to an OS monotonic clock (`CLOCK_MONOTONIC` / `mach_absolute_time` / QPC).
    #[default]
    Monotonic,
    /// Timestamp originated from a stream-relative counter normalized onto the host monotonic epoch.
    StreamRelative,
    /// Timestamp originated from an external hardware sync / PTP (IEEE 1588) clock.
    HardwareSync,
    /// Timestamp domain is unknown or uncalibrated.
    Unknown,
}

/// Optional per-frame physical capture parameters useful for VIO/SLAM and exposure diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FrameMetadata {
    /// Actual sensor exposure time in microseconds, if reported by the driver.
    pub exposure_time_us: Option<u64>,
    /// Actual analog/digital sensor gain multiplier (or normalized value), if reported.
    pub gain: Option<f32>,
    /// Rolling-shutter sensor readout duration in microseconds, if known.
    pub rolling_shutter_readout_us: Option<u32>,
}

/// Zero-copy raw frame view returned by [`CameraBackend::dequeue`].
///
/// The lifetime `'a` is tied to the backend that owns the backing memory (for example,
/// a V4L2 kernel `mmap` ring buffer or a backend-owned staging buffer).
#[derive(Debug)]
pub struct RawFrame<'a> {
    /// Backend-defined buffer index (e.g., V4L2 `mmap` index; `0` when unused).
    pub index: usize,
    /// Borrowed raw pixel payload (`bytesused` valid bytes).
    pub data: &'a [u8],
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Row stride in bytes (`0` indicates tightly packed rows with no padding).
    pub stride: usize,
    /// Pixel encoding of [`Self::data`].
    pub pixel_format: PixelFormat,
    /// Monotonically increasing frame sequence number (gaps indicate dropped frames).
    pub sequence: u64,
    /// Sensor / driver capture timestamp in microseconds (semantics given by [`Self::clock_domain`]).
    pub sensor_timestamp_us: u64,
    /// Host monotonic arrival timestamp in microseconds measured when the frame reached userspace.
    pub host_arrival_timestamp_us: u64,
    /// Clock domain of [`Self::sensor_timestamp_us`].
    pub clock_domain: ClockDomain,
    /// Color space reported by the capture driver (or [`ColorSpace::Unknown`]).
    pub color_space: ColorSpace,
    /// Quantization range reported by the capture driver (or [`ColorRange::Unknown`]).
    pub color_range: ColorRange,
    /// Optional physical capture metadata (exposure, gain, rolling shutter readout).
    pub metadata: Option<FrameMetadata>,
}

/// Cumulative capture health and throughput statistics tracked by [`crate::Camera`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamStats {
    /// Total frames successfully delivered (and decoded, when using `read_decoded`) to the caller.
    pub frames_delivered: u64,
    /// Estimated dropped frames detected from gaps in driver sequence numbers.
    pub frames_dropped: u64,
    /// Total frame dequeue and pixel decoding failures ([`crate::error::CameraError::DecodeError`])
    /// observed during [`crate::Camera::next_frame`] and [`crate::Camera::read_decoded`].
    pub decode_errors: u64,
    /// Sequence number of the most recently dequeued frame with valid header metadata, if any
    /// (also updated on payload decode errors so subsequent frames are not double-counted as dropped).
    pub last_sequence: Option<u64>,
    /// Host monotonic arrival timestamp (microseconds) of the most recently delivered frame.
    pub last_host_arrival_us: u64,
}

type AliveFn = Arc<dyn Fn() -> bool + Send + Sync>;
type WakeFn = Arc<dyn Fn() + Send + Sync>;

struct WakerEntry {
    id: u64,
    is_alive: AliveFn,
    wake: WakeFn,
}

/// Retain only entries satisfying `keep`, moving removed entries into a returned `Vec`
/// so callers can drop them outside the `wakers` mutex.
fn prune_wakers<P>(entries: &mut Vec<WakerEntry>, mut keep: P) -> Vec<WakerEntry>
where
    P: FnMut(&WakerEntry) -> bool,
{
    let mut write = 0;
    for read in 0..entries.len() {
        if keep(&entries[read]) {
            if write != read {
                entries.swap(write, read);
            }
            write += 1;
        }
    }
    if write < entries.len() {
        entries.drain(write..).collect()
    } else {
        Vec::new()
    }
}

/// Internal shared state for [`CancelHandle`].
struct CancelInner {
    cancelled: AtomicBool,
    next_id: AtomicU64,
    wakers: Mutex<Vec<WakerEntry>>,
}

impl std::fmt::Debug for CancelInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelInner")
            .field("cancelled", &self.cancelled.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

/// RAII guard returned by [`CancelHandle::register_waker_scoped`].
///
/// Dropping this guard (or calling [`Self::unregister`]) immediately marks the associated
/// waker inactive, removes its entry from the [`CancelHandle`], and drops the waker closure
/// outside the internal mutex.
#[must_use = "dropping CancelWakerGuard unregisters the waker"]
#[derive(Debug)]
pub struct CancelWakerGuard {
    id: u64,
    alive: Arc<AtomicBool>,
    inner: Arc<CancelInner>,
}

impl CancelWakerGuard {
    /// Unregister the associated wakeup callback immediately and release its closure.
    ///
    /// This is equivalent to calling `drop(self)`.
    pub fn unregister(self) {
        drop(self);
    }
}

impl Drop for CancelWakerGuard {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
        let removed = {
            let mut guard = match self.inner.wakers.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            prune_wakers(&mut guard, |entry| {
                entry.id != self.id && (entry.is_alive)()
            })
        };
        // Drop removed entries outside the mutex so re-entrant `Drop` implementations
        // on captured closures cannot deadlock.
        drop(removed);
    }
}

/// Thread-safe, cloneable cancellation token that unblocks blocking [`CameraBackend::dequeue`]
/// calls from another thread (for example during application shutdown or UI stop actions).
///
/// Cancellation is sticky until the next [`Self::reset`] (called automatically when a backend
/// opens or starts a new stream).
#[derive(Clone)]
pub struct CancelHandle {
    inner: Arc<CancelInner>,
}

impl std::fmt::Debug for CancelHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelHandle")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

impl Default for CancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelHandle {
    /// Create a fresh, non-cancelled handle.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelInner {
                cancelled: AtomicBool::new(false),
                next_id: AtomicU64::new(1),
                wakers: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Signal cancellation and invoke all live registered backend wakeup callbacks once.
    ///
    /// The `cancelled` flag is updated inside the internal waker mutex so concurrent
    /// registrations are totally ordered with cancellation and never fire twice. Dead
    /// prunable wakers are removed under the mutex and dropped outside it, and live
    /// `wake` callbacks are always invoked **outside** the mutex to prevent re-entrant
    /// deadlocks and lock-order inversions.
    ///
    /// # Panics
    ///
    /// If a callback panics, the remaining callbacks in the snapshot are still invoked
    /// before propagating the panic.
    pub fn cancel(&self) {
        let (snapshot, dead): (Vec<WakeFn>, Vec<WakerEntry>) = {
            let mut guard = match self.inner.wakers.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            self.inner.cancelled.store(true, Ordering::Release);
            let dead = prune_wakers(&mut guard, |entry| (entry.is_alive)());
            let snapshot = guard.iter().map(|entry| Arc::clone(&entry.wake)).collect();
            (snapshot, dead)
        };
        drop(dead);

        // Retain caught payloads until notification finishes: even dropping a panic
        // payload (or the last Arc to a callback) can itself panic.
        let mut first_panic = None;
        let mut later_panics = Vec::new();
        for wake in &snapshot {
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wake()))
            {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                } else {
                    later_panics.push(payload);
                }
            }
        }
        // Release later payloads while not unwinding from the first callback panic.
        drop(later_panics);
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    }

    /// Returns `true` if [`Self::cancel`] has been called and not subsequently [`Self::reset`].
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
    }

    /// Clear the cancelled flag so the handle can be reused across stream restarts.
    pub fn reset(&self) {
        let _guard = match self.inner.wakers.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        self.inner.cancelled.store(false, Ordering::Release);
    }

    /// Register a wakeup callback invoked synchronously whenever [`Self::cancel`] is triggered.
    ///
    /// Callbacks registered through this method remain retained for the lifetime of the
    /// [`CancelHandle`]. [`CameraBackend`] implementations that reuse a single [`CancelHandle`]
    /// across `open()` / `start()` / `stop()` cycles should prefer [`Self::register_waker_scoped`]
    /// and retain the returned [`CancelWakerGuard`] so stale closures are released eagerly.
    ///
    /// If the handle is already cancelled at registration time, `waker` is invoked immediately
    /// once (outside the internal waker lock).
    pub fn register_waker<F>(&self, waker: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        let (_id, fire_now, dead, arc_wake) = self.push_waker_inner(|| true, waker);
        finish_unscoped_registration(fire_now, dead, arc_wake);
    }

    /// Register a scoped wakeup callback and return an RAII [`CancelWakerGuard`] that
    /// unregisters and drops the closure when dropped.
    ///
    /// Prefer this over [`Self::register_waker`] whenever a [`CameraBackend`] reuses a single
    /// [`CancelHandle`] across `open()` / `start()` / `stop()` cycles so old closures do not
    /// accumulate across restarts.
    ///
    /// If the handle is already cancelled at registration time, `waker` is invoked immediately
    /// once (outside the internal waker lock).
    pub fn register_waker_scoped<F>(&self, waker: F) -> CancelWakerGuard
    where
        F: Fn() + Send + Sync + 'static,
    {
        let alive = Arc::new(AtomicBool::new(true));
        let alive_check = Arc::clone(&alive);
        let (id, fire_now, dead, arc_wake) =
            self.push_waker_inner(move || alive_check.load(Ordering::Acquire), waker);
        // Build the guard before dropping pruned entries or invoking the waker. If either
        // panics, unwinding drops the guard, which marks this entry inactive and removes it
        // instead of leaking a live entry that would fire on later `cancel()` cycles.
        let guard = CancelWakerGuard {
            id,
            alive,
            inner: Arc::clone(&self.inner),
        };
        drop(dead);
        if fire_now {
            arc_wake();
        }
        guard
    }

    /// Register a prunable wakeup callback paired with a lock-free, side-effect-free `is_alive`
    /// predicate. Dead entries are pruned automatically on both registration and cancellation.
    pub(crate) fn register_prunable_waker<A, F>(&self, is_alive: A, wake: F)
    where
        A: Fn() -> bool + Send + Sync + 'static,
        F: Fn() + Send + Sync + 'static,
    {
        let (_id, fire_now, dead, arc_wake) = self.push_waker_inner(is_alive, wake);
        finish_unscoped_registration(fire_now, dead, arc_wake);
    }

    /// Push a new waker entry and return its id, whether the handle is currently cancelled,
    /// the pruned dead entries (to drop outside the mutex), and the wake callback.
    fn push_waker_inner<A, F>(&self, is_alive: A, wake: F) -> (u64, bool, Vec<WakerEntry>, WakeFn)
    where
        A: Fn() -> bool + Send + Sync + 'static,
        F: Fn() + Send + Sync + 'static,
    {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let arc_wake: WakeFn = Arc::new(wake);
        let entry = WakerEntry {
            id,
            is_alive: Arc::new(is_alive),
            wake: Arc::clone(&arc_wake),
        };
        let (fire_now, dead) = {
            let mut guard = match self.inner.wakers.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let dead = prune_wakers(&mut guard, |e| (e.is_alive)());
            guard.push(entry);
            let fire_now = self.inner.cancelled.load(Ordering::Acquire);
            (fire_now, dead)
        };
        (id, fire_now, dead, arc_wake)
    }
}

/// Finish an unscoped registration: drop pruned entries outside the mutex and invoke the
/// wake callback if the handle is already cancelled. A panic while dropping pruned entries
/// must not suppress the immediate `arc_wake()` call; the first panic is propagated after.
fn finish_unscoped_registration(fire_now: bool, dead: Vec<WakerEntry>, arc_wake: WakeFn) {
    let mut dead_panic = None;
    if !dead.is_empty() {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(dead)))
        {
            dead_panic = Some(payload);
        }
    }
    if fire_now {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arc_wake()))
        {
            if dead_panic.is_none() {
                dead_panic = Some(payload);
            }
        }
    }
    if let Some(payload) = dead_panic {
        std::panic::resume_unwind(payload);
    }
}

/// Pluggable Hardware Abstraction Layer (HAL) trait for synchronous zero-copy camera backends.
///
/// Implementing this trait allows built-in OS drivers, simulators, and external vendor crates
/// to power [`crate::Camera`] and `rustcv::VideoCapture` with zero overhead via static dispatch
/// (`Camera<MyBackend>`) or dynamic dispatch (`Camera<Box<dyn CameraBackend>>`).
///
/// # Re-open & Cancellation Contract
/// - [`Self::open`] may be called repeatedly on a stopped backend (for example during
///   [`crate::Camera::set_resolution`] or rollback) and MUST cleanly release any previously
///   opened device handle before opening the new target.
/// - [`Self::cancel_handle`], when supported, SHOULD return clones of the same underlying
///   [`CancelHandle`] across repeated `open()`/`start()` cycles so handles handed to UI or
///   shutdown threads remain valid across hot-reloads. Backends registering wakeup callbacks on
///   a reused [`CancelHandle`] SHOULD call [`CancelHandle::register_waker_scoped`] and store the
///   returned [`CancelWakerGuard`] for the lifetime of the active stream so stale closures are
///   released eagerly on `stop()` or re-`open()`.
pub trait CameraBackend: Send {
    /// Open the camera identified by `device` (numeric index string, OS device path such as
    /// `/dev/video0`, or stable platform device ID) and apply `config`.
    fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig>;

    /// Start video streaming on the opened device.
    fn start(&mut self) -> Result<()>;

    /// Stop video streaming and release any active stream state.
    fn stop(&mut self) -> Result<()>;

    /// Dequeue the next raw frame (blocking up to the configured timeout or until cancelled).
    fn dequeue(&mut self) -> Result<RawFrame<'_>>;

    /// Return a cloneable [`CancelHandle`] capable of unblocking [`Self::dequeue`] from another
    /// thread, if supported by this backend.
    fn cancel_handle(&self) -> Option<CancelHandle> {
        None
    }

    /// Return a mutable handle to synchronous hardware controls, if supported by this backend.
    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        None
    }
}

impl CameraBackend for Box<dyn CameraBackend> {
    fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        (**self).open(device, config)
    }

    fn start(&mut self) -> Result<()> {
        (**self).start()
    }

    fn stop(&mut self) -> Result<()> {
        (**self).stop()
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        (**self).dequeue()
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        (**self).cancel_handle()
    }

    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        (**self).controls()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn cancel_handle_invokes_registered_wakers_and_resets() {
        let handle = CancelHandle::new();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        handle.register_waker(move || {
            hits_clone.fetch_add(1, Ordering::SeqCst);
        });

        assert!(!handle.is_cancelled());
        handle.cancel();
        assert!(handle.is_cancelled());
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Registering a waker on an already-cancelled handle fires immediately.
        let late_hits = Arc::new(AtomicUsize::new(0));
        let late_clone = Arc::clone(&late_hits);
        handle.register_waker(move || {
            late_clone.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(late_hits.load(Ordering::SeqCst), 1);

        handle.reset();
        assert!(!handle.is_cancelled());
    }

    #[test]
    fn monotonic_clock_is_non_decreasing() {
        let t0 = monotonic_now_us();
        let t1 = monotonic_now_us();
        assert!(t0 >= 1);
        assert!(t1 >= t0);
    }

    #[test]
    fn prunable_wakers_never_leak_or_double_fire() {
        let handle = CancelHandle::new();
        let live_hits = Arc::new(AtomicUsize::new(0));
        let live_hits_c = Arc::clone(&live_hits);
        handle.register_waker(move || {
            live_hits_c.fetch_add(1, Ordering::SeqCst);
        });

        // Simulate repeated slot creation/drop without calling `cancel()`.
        for _ in 0..32 {
            let ephemeral = Arc::new(());
            let alive_weak = Arc::downgrade(&ephemeral);
            handle.register_prunable_waker(move || alive_weak.strong_count() > 0, || {});
            drop(ephemeral);
        }

        // One more registration prunes all 32 dead entries immediately.
        let keep = Arc::new(());
        let keep_weak = Arc::downgrade(&keep);
        handle.register_prunable_waker(move || keep_weak.strong_count() > 0, || {});
        assert_eq!(handle.inner.wakers.lock().unwrap().len(), 2);

        // Drop `keep` so `cancel()` encounters a dead entry alongside the live waker:
        // live waker must fire strictly ONCE (no double invocation, no re-entrant lock).
        drop(keep);
        handle.cancel();
        assert_eq!(live_hits.load(Ordering::SeqCst), 1);
        assert_eq!(handle.inner.wakers.lock().unwrap().len(), 1);
    }

    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("dead waker drop panic");
        }
    }

    #[test]
    fn scoped_waker_removed_when_immediate_wake_panics() {
        let handle = CancelHandle::new();
        handle.cancel();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_c = Arc::clone(&hits);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handle.register_waker_scoped(move || {
                hits_c.fetch_add(1, Ordering::SeqCst);
                panic!("waker panic");
            })
        }));
        assert!(result.is_err());
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        // The entry pushed before the panic must not remain live.
        handle.reset();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.cancel()));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(handle.inner.wakers.lock().unwrap().len(), 0);
    }

    #[test]
    fn scoped_waker_removed_when_dead_drop_panics() {
        let handle = CancelHandle::new();
        // Register a dead prunable waker whose captured state panics on Drop.
        let dead_payload = PanicOnDrop;
        handle.register_prunable_waker(
            || false,
            move || {
                let _ = &dead_payload;
            },
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handle.register_waker_scoped(|| {})
        }));
        assert!(result.is_err());
        // The newly registered scoped entry must be gone, not live forever.
        assert_eq!(handle.inner.wakers.lock().unwrap().len(), 0);
        handle.reset();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.cancel()));
        assert_eq!(handle.inner.wakers.lock().unwrap().len(), 0);
    }

    #[test]
    fn unscoped_waker_fires_when_dead_drop_panics() {
        let handle = CancelHandle::new();
        handle.cancel();
        let dead_payload = PanicOnDrop;
        handle.register_prunable_waker(
            || false,
            move || {
                let _ = &dead_payload;
            },
        );
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_c = Arc::clone(&hits);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handle.register_waker(move || {
                hits_c.fetch_add(1, Ordering::SeqCst);
            })
        }));
        assert!(result.is_err());
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(handle.inner.wakers.lock().unwrap().len(), 1);
    }
}
