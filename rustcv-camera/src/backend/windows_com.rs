//! Platform-agnostic COM apartment lifecycle, Media Foundation refcounting, and
//! single-MTA-thread actor primitives for the Windows MSMF backend.
//!
//! Kept outside `#[cfg(target_os = "windows")]` under `#[cfg(any(target_os = "windows", test))]`
//! so COM apartment balance, STA-to-MTA dispatch, and `MtaActor` thread-affinity invariants
//! can be exhaustively verified on every host platform via `cargo test -p rustcv-camera`.

use std::borrow::Borrow;
use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::error::{CameraError, Result};

thread_local! {
    /// Tracks how many live [`ScopedCom`] guards are active on the current OS thread's stack.
    ///
    /// Used by [`MfRuntime::release_mf`] so cleanup running inside an active `ScopedCom` scope
    /// does not redundantly call `CoInitializeEx`, while cleanup on an uninitialized thread
    /// acquires a temporary `ScopedCom` around `MFShutdown`.
    static ACTIVE_SCOPED_COM: Cell<usize> = const { Cell::new(0) };
}

/// Result of calling `CoInitializeEx(None, COINIT_MULTITHREADED)` on the current thread.
#[derive(Debug)]
pub(crate) enum ComInitStatus {
    /// Thread entered or re-entered MTA (`S_OK` or `S_FALSE`); caller owns one `CoUninitialize`.
    Owned,
    /// Thread was already initialized as STA (`RPC_E_CHANGED_MODE`); must NOT call `CoUninitialize`.
    AlreadySta,
    /// Initialization failed with an OS error.
    Err(CameraError),
}

/// Abstraction over Win32 COM and Media Foundation initialization primitives for testability.
pub(crate) trait ComOps: Send + Sync + 'static {
    /// Initialize COM in MTA mode (`CoInitializeEx(None, COINIT_MULTITHREADED)`).
    fn co_init_mta(&self) -> ComInitStatus;

    /// Balance a successful `Owned` initialization (`CoUninitialize()`).
    fn co_uninit(&self);

    /// Start Windows Media Foundation (`MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)`).
    fn mf_startup(&self) -> Result<()>;

    /// Shut down Windows Media Foundation (`MFShutdown()`).
    fn mf_shutdown(&self);
}

/// Stack-scoped RAII guard for per-thread COM initialization.
///
/// `!Send` and `!Sync` by construction (`PhantomData<*const ()>`), guaranteeing
/// `CoUninitialize` is only ever called on the exact thread that called `CoInitializeEx`,
/// and only when `CoInitializeEx` returned `S_OK` or `S_FALSE` (`ComInitStatus::Owned`).
pub(crate) struct ScopedCom<'a, O: ComOps> {
    ops: &'a O,
    owned: bool,
    is_sta: bool,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl<'a, O: ComOps> ScopedCom<'a, O> {
    /// Acquire COM on the current thread, recording whether the thread is already STA.
    pub(crate) fn acquire(ops: &'a O) -> Result<Self> {
        match ops.co_init_mta() {
            ComInitStatus::Owned => {
                let _ = ACTIVE_SCOPED_COM.try_with(|depth| depth.set(depth.get() + 1));
                Ok(Self {
                    ops,
                    owned: true,
                    is_sta: false,
                    _not_send_or_sync: PhantomData,
                })
            }
            ComInitStatus::AlreadySta => {
                let _ = ACTIVE_SCOPED_COM.try_with(|depth| depth.set(depth.get() + 1));
                Ok(Self {
                    ops,
                    owned: false,
                    is_sta: true,
                    _not_send_or_sync: PhantomData,
                })
            }
            ComInitStatus::Err(err) => Err(err),
        }
    }

    /// Returns `true` if the current thread was already initialized as an STA (`RPC_E_CHANGED_MODE`).
    pub(crate) fn is_sta(&self) -> bool {
        self.is_sta
    }
}

impl<O: ComOps> Drop for ScopedCom<'_, O> {
    fn drop(&mut self) {
        let _ = ACTIVE_SCOPED_COM.try_with(|depth| depth.set(depth.get().saturating_sub(1)));
        if self.owned {
            self.ops.co_uninit();
        }
    }
}

struct MfRuntimeState {
    refcount: usize,
    /// `true` while a `0 -> 1` (`MFStartup`) or `1 -> 0` (`MFShutdown`) transition is running
    /// outside the mutex. Concurrent callers wait on `transition_cv` instead of holding the
    /// mutex across blocking Win32 calls.
    transitioning: bool,
}

/// RAII guard that clears [`MfRuntimeState::transitioning`] and wakes all waiters even if
/// `mf_startup()` or `mf_shutdown()` panics.
struct TransitionGuard<'a, O: ComOps> {
    runtime: &'a MfRuntime<O>,
    new_refcount: Option<usize>,
}

impl<'a, O: ComOps> TransitionGuard<'a, O> {
    fn new(runtime: &'a MfRuntime<O>) -> Self {
        Self {
            runtime,
            new_refcount: None,
        }
    }

    fn commit_refcount(&mut self, refcount: usize) {
        self.new_refcount = Some(refcount);
    }
}

impl<O: ComOps> Drop for TransitionGuard<'_, O> {
    fn drop(&mut self) {
        let mut guard = self
            .runtime
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rc) = self.new_refcount {
            guard.refcount = rc;
        }
        guard.transitioning = false;
        self.runtime.transition_cv.notify_all();
    }
}

/// Owned variant of [`TransitionGuard`] that can be moved into a spawned shutdown thread.
///
/// If `thread::Builder::spawn` fails, dropping the unexecuted closure immediately drops this
/// guard, clearing `transitioning` and waking waiters without calling `MFShutdown()` on the
/// caller (which may be a Media Foundation work queue thread).
struct OwnedTransitionGuard<R, O: ComOps>
where
    R: Borrow<MfRuntime<O>>,
{
    runtime: R,
    _ops: PhantomData<fn() -> O>,
}

impl<R, O: ComOps> OwnedTransitionGuard<R, O>
where
    R: Borrow<MfRuntime<O>>,
{
    fn new(runtime: R) -> Self {
        Self {
            runtime,
            _ops: PhantomData,
        }
    }
}

impl<R, O: ComOps> Drop for OwnedTransitionGuard<R, O>
where
    R: Borrow<MfRuntime<O>>,
{
    fn drop(&mut self) {
        let rt = self.runtime.borrow();
        let mut guard = rt
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.transitioning = false;
        rt.transition_cv.notify_all();
    }
}

/// Process-wide serialized reference counter for `MFStartup` / `MFShutdown`.
///
/// Serializes `0 -> 1` (`MFStartup`) and `1 -> 0` (`MFShutdown`) transitions via a state
/// machine (`transitioning` + `Condvar`) so the mutex is **never** held across blocking Win32
/// calls, and supports off-thread deferred shutdown ([`MfRuntime::release_mf_deferred`]) so
/// `MFShutdown()` is never invoked on a Media Foundation work queue thread.
pub(crate) struct MfRuntime<O: ComOps> {
    state: Mutex<MfRuntimeState>,
    transition_cv: Condvar,
    _ops: PhantomData<fn() -> O>,
}

impl<O: ComOps> MfRuntime<O> {
    /// Create a new Media Foundation runtime refcounter.
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(MfRuntimeState {
                refcount: 0,
                transitioning: false,
            }),
            transition_cv: Condvar::new(),
            _ops: PhantomData,
        }
    }

    /// Increment the Media Foundation refcount and call `MFStartup` on `0 -> 1`.
    ///
    /// Requires an active [`ScopedCom`] proof so COM is guaranteed initialized before `MFStartup`
    /// without calling `CoInitializeEx` a second time. Never holds the internal mutex across
    /// `mf_startup()`.
    pub(crate) fn acquire_mf<'a, T: Borrow<O> + ?Sized>(
        &self,
        ops: &'a T,
        _com: &ScopedCom<'a, O>,
    ) -> Result<()> {
        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while guard.transitioning {
                guard = self
                    .transition_cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if guard.refcount > 0 {
                guard.refcount += 1;
                return Ok(());
            }
            guard.transitioning = true;
        }

        // Run `MFStartup` outside the mutex; `TransitionGuard` resets `transitioning` on
        // error or unwind so waiters are never permanently wedged.
        let mut tx = TransitionGuard::new(self);
        ops.borrow().mf_startup()?;
        tx.commit_refcount(1);
        Ok(())
    }

    /// Synchronously decrement the Media Foundation refcount and call `MFShutdown` on `1 -> 0`
    /// on the calling thread (outside the internal mutex).
    ///
    /// Only call this from threads known **not** to be Media Foundation work queue threads
    /// (for example, [`ScopedCom`] / `run_in_mta` scopes). For `Drop` paths that may execute on
    /// an MF callback work queue thread (such as [`MfSessionToken`](super::windows_sync::MfSessionToken)),
    /// use [`MfRuntime::release_mf_deferred`] instead.
    pub(crate) fn release_mf<T: Borrow<O> + ?Sized>(&self, ops: &T) {
        let ops = ops.borrow();
        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while guard.transitioning {
                guard = self
                    .transition_cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if guard.refcount == 0 {
                return;
            }
            if guard.refcount > 1 {
                guard.refcount -= 1;
                return;
            }
            guard.refcount = 0;
            guard.transitioning = true;
        }

        let _tx = TransitionGuard::new(self);
        Self::run_mf_shutdown_with_com(ops);
    }

    /// Decrement the Media Foundation refcount and, on `1 -> 0`, dispatch `MFShutdown` onto a
    /// dedicated non-MF MTA helper thread (`"rustcv-msmf-shutdown"`).
    ///
    /// Microsoft Media Foundation forbids invoking `MFShutdown()` from a Media Foundation work
    /// queue thread because `MFShutdown()` waits for work queue threads to exit, causing an
    /// immediate deadlock. Returning without joining the helper thread lets any MF callback
    /// thread return cleanly to Media Foundation while `transitioning` serializes any subsequent
    /// [`MfRuntime::acquire_mf`] behind the in-flight shutdown.
    pub(crate) fn release_mf_deferred<R>(runtime: R, ops: Arc<O>)
    where
        R: Borrow<Self> + Send + 'static,
    {
        {
            let rt = runtime.borrow();
            let mut guard = rt
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while guard.transitioning {
                guard = rt
                    .transition_cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if guard.refcount == 0 {
                return;
            }
            if guard.refcount > 1 {
                guard.refcount -= 1;
                return;
            }
            guard.refcount = 0;
            guard.transitioning = true;
        }

        // Move `OwnedTransitionGuard` into the closure so BOTH normal/panic completion on the
        // helper thread AND `spawn()` failure automatically clear `transitioning` and wake waiters.
        let tx = OwnedTransitionGuard::new(runtime);
        let _ = thread::Builder::new()
            .name("rustcv-msmf-shutdown".to_string())
            .spawn(move || {
                let _tx = tx;
                if let Ok(_com) = ScopedCom::acquire(&*ops) {
                    ops.mf_shutdown();
                }
            });
    }

    fn run_mf_shutdown_with_com(ops: &O) {
        let has_active_com = ACTIVE_SCOPED_COM
            .try_with(|depth| depth.get() > 0)
            .unwrap_or(false);
        if has_active_com {
            ops.mf_shutdown();
        } else if let Ok(_com) = ScopedCom::acquire(ops) {
            ops.mf_shutdown();
        }
    }
}

/// Execute `f` inside an active MTA COM apartment without ever mutating an STA caller thread.
///
/// - If the caller thread is uninitialized or already MTA, runs `f` directly under [`ScopedCom`].
/// - If the caller thread is STA (`RPC_E_CHANGED_MODE`), drops the STA probe guard and runs `f`
///   on a short-lived `"rustcv-msmf-mta-probe"` MTA helper thread.
pub(crate) fn run_in_mta<O: ComOps, T: Send>(
    ops: Arc<O>,
    f: impl FnOnce(&ScopedCom<'_, O>) -> Result<T> + Send,
) -> Result<T> {
    let com = ScopedCom::acquire(&*ops)?;
    if !com.is_sta() {
        return f(&com);
    }
    drop(com);

    thread::scope(|scope| {
        let handle = thread::Builder::new()
            .name("rustcv-msmf-mta-probe".to_string())
            .spawn_scoped(scope, move || {
                let mta_com = ScopedCom::acquire(&*ops)?;
                if mta_com.is_sta() {
                    return Err(CameraError::Io(std::io::Error::other(
                        "MSMF MTA helper thread unexpectedly initialized as STA",
                    )));
                }
                f(&mta_com)
            })
            .map_err(|e| {
                CameraError::Io(std::io::Error::other(format!(
                    "failed to spawn MSMF MTA helper thread: {e}"
                )))
            })?;

        match handle.join() {
            Ok(res) => res,
            Err(_) => Err(CameraError::Io(std::io::Error::other(
                "MSMF MTA helper thread panicked",
            ))),
        }
    })
}

type ActorJob<S> = Box<dyn FnOnce(&mut S) + Send>;

/// Exclusive single-MTA-thread actor owning `!Send` COM state `S`.
///
/// `MtaActor<S>` is `Send + Sync` even when `S` is `!Send + !Sync`, ensuring COM interfaces
/// created inside `S` never leave the dedicated `"rustcv-msmf-mta"` worker thread and are
/// always dropped before `CoUninitialize`.
pub(crate) struct MtaActor<S: 'static> {
    tx: Mutex<Option<mpsc::Sender<ActorJob<S>>>>,
    handle: Option<JoinHandle<()>>,
}

impl<S: 'static> MtaActor<S> {
    /// Spawn a dedicated MTA worker thread, initialize `S` inside an active MTA [`ScopedCom`],
    /// and return a handle for executing synchronous closures on that thread.
    pub(crate) fn spawn<O: ComOps>(
        ops: Arc<O>,
        init: impl FnOnce() -> Result<S> + Send + 'static,
    ) -> Result<Self> {
        let (job_tx, job_rx) = mpsc::channel::<ActorJob<S>>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<()>>(1);

        let handle = thread::Builder::new()
            .name("rustcv-msmf-mta".to_string())
            .spawn(move || {
                let com = match ScopedCom::acquire(&*ops) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                if com.is_sta() {
                    drop(com);
                    let _ = init_tx.send(Err(CameraError::Io(std::io::Error::other(
                        "MSMF MTA actor thread unexpectedly initialized as STA",
                    ))));
                    return;
                }

                let mut state = match init() {
                    Ok(s) => s,
                    Err(e) => {
                        drop(com);
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                if init_tx.send(Ok(())).is_err() {
                    drop(state);
                    drop(com);
                    return;
                }

                while let Ok(job) = job_rx.recv() {
                    job(&mut state);
                }

                // Drop COM objects inside `state` strictly before `CoUninitialize` (`com`).
                drop(state);
                drop(com);
            })
            .map_err(|e| {
                CameraError::Io(std::io::Error::other(format!(
                    "failed to spawn MSMF MTA actor thread: {e}"
                )))
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Mutex::new(Some(job_tx)),
                handle: Some(handle),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(CameraError::Io(std::io::Error::other(
                    "MSMF MTA actor initialization channel closed unexpectedly",
                )))
            }
        }
    }

    /// Synchronously run `f` on the MTA worker thread against `&mut S` and return its result.
    pub(crate) fn exec<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut S) -> R + Send + 'static,
    ) -> Result<R> {
        let sender = {
            let guard = self
                .tx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .as_ref()
                .ok_or_else(|| {
                    CameraError::Io(std::io::Error::other("MSMF MTA actor already shut down"))
                })?
                .clone()
        };

        let (resp_tx, resp_rx) = mpsc::sync_channel::<R>(1);
        let job: ActorJob<S> = Box::new(move |state| {
            let _ = resp_tx.send(f(state));
        });

        sender.send(job).map_err(|_| {
            CameraError::Io(std::io::Error::other("MSMF MTA actor thread terminated"))
        })?;

        resp_rx.recv().map_err(|_| {
            CameraError::Io(std::io::Error::other(
                "MSMF MTA actor thread exited before completing operation",
            ))
        })
    }
}

impl<S: 'static> Drop for MtaActor<S> {
    fn drop(&mut self) {
        {
            let mut guard = self
                .tx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.take();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// ─── Safe CoTaskMem UTF-16 Decoding & RAII Guard ─────────────────────────────

/// RAII guard that releases a non-null COM task-memory pointer (`CoTaskMemFree`) on drop,
/// including across stack unwinds (e.g., OOM panics during UTF-16 conversion).
///
/// Null pointers are ignored so callers can construct the guard unconditionally after a
/// Win32 FFI call without risking a free on `NULL`.
pub(crate) struct CoTaskMemGuard<T, F: FnOnce(*mut T)> {
    ptr: *mut T,
    free_fn: Option<F>,
}

impl<T, F: FnOnce(*mut T)> CoTaskMemGuard<T, F> {
    /// Wrap a raw pointer and its release callback.
    ///
    /// If `ptr` is null, `free_fn` will never be invoked when the guard is dropped.
    pub(crate) fn new(ptr: *mut T, free_fn: F) -> Self {
        Self {
            ptr,
            free_fn: Some(free_fn),
        }
    }
}

impl<T, F: FnOnce(*mut T)> Drop for CoTaskMemGuard<T, F> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(free_fn) = self.free_fn.take() {
                free_fn(self.ptr);
            }
        }
    }
}

/// Validate that `length` UTF-16 code units fit within `max_bytes` (typically `isize::MAX`)
/// without arithmetic overflow, satisfying Rust's `std::slice::from_raw_parts` byte-length
/// precondition on both 32-bit and 64-bit targets.
#[inline]
pub(crate) fn validate_utf16_slice_len(length: u32, max_bytes: usize) -> Option<usize> {
    let len = usize::try_from(length).ok()?;
    let byte_len = len.checked_mul(std::mem::size_of::<u16>())?;
    if byte_len > max_bytes {
        return None;
    }
    Some(len)
}

/// Decode a `CoTaskMem`-allocated UTF-16 string buffer returned by Win32 COM APIs such as
/// `IMFActivate::GetAllocatedString`, ensuring `free_fn` runs on every exit path and unwind.
///
/// Returns an empty `String` without constructing a slice when:
/// - `ptr` is null (avoids `std::slice::from_raw_parts(null, 0)` immediate UB),
/// - `ptr` is not aligned to `align_of::<u16>()`,
/// - `length == 0`, or
/// - `length * size_of::<u16>()` overflows or exceeds `isize::MAX` (relevant on 32-bit Windows).
///
/// Any embedded or trailing UTF-16 NUL terminator (`0x0000`) included in `length` is trimmed
/// at the first `0u16` so device symbolic links and friendly names are never corrupted.
///
/// # Safety
///
/// - Any non-null, `u16`-aligned `ptr` must be valid to pass to `free_fn` once (including when
///   `length == 0` or `length * size_of::<u16>() > isize::MAX`).
/// - When `ptr` is non-null, `u16`-aligned, and `length > 0` with
///   `length * size_of::<u16>() <= isize::MAX`, `ptr` must also point to at least `length`
///   initialized `u16` code units valid for reads for the duration of this call.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) unsafe fn decode_cotaskmem_utf16<F>(ptr: *mut u16, length: u32, free_fn: F) -> String
where
    F: FnOnce(*mut u16),
{
    // SAFETY: Caller upholds the `decode_cotaskmem_utf16` contract for `isize::MAX`.
    unsafe { decode_cotaskmem_utf16_with_max_bytes(ptr, length, isize::MAX as usize, free_fn) }
}

/// Parameterized inner helper for [`decode_cotaskmem_utf16`] so unit tests on 64-bit hosts
/// can also exercise 32-bit `i32::MAX` slice byte-length rejection deterministically.
///
/// # Safety
///
/// Same preconditions as [`decode_cotaskmem_utf16`], with `max_bytes <= isize::MAX as usize`.
pub(crate) unsafe fn decode_cotaskmem_utf16_with_max_bytes<F>(
    ptr: *mut u16,
    length: u32,
    max_bytes: usize,
    free_fn: F,
) -> String
where
    F: FnOnce(*mut u16),
{
    // Reject null or misaligned pointers before installing the RAII guard: `CoTaskMemAlloc`
    // always returns pointers aligned to at least 8 bytes, so a misaligned pointer cannot be a
    // valid COM heap allocation and passing it to `CoTaskMemFree` would corrupt the heap.
    if ptr.is_null() || !ptr.is_aligned() {
        return String::new();
    }

    // Install the RAII guard immediately so `free_fn` runs on early returns AND on unwind.
    let _guard = CoTaskMemGuard::new(ptr, free_fn);

    let capped_max = max_bytes.min(isize::MAX as usize);
    let Some(len) = validate_utf16_slice_len(length, capped_max) else {
        return String::new();
    };
    if len == 0 {
        return String::new();
    }

    // SAFETY: `ptr` is verified non-null and `u16`-aligned, `len > 0`, and
    // `len * size_of::<u16>() <= isize::MAX`. Caller guarantees `len` initialized `u16` elements.
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let nul_pos = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    String::from_utf16_lossy(&slice[..nul_pos])
}

#[cfg(test)]
#[path = "windows_com_tests.rs"]
mod tests;
