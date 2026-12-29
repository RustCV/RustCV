//! Platform-agnostic COM apartment lifecycle, Media Foundation refcounting, and
//! single-MTA-thread actor primitives for the Windows MSMF backend.
//!
//! Kept outside `#[cfg(target_os = "windows")]` under `#[cfg(any(target_os = "windows", test))]`
//! so COM apartment balance, STA-to-MTA dispatch, and `MtaActor` thread-affinity invariants
//! can be exhaustively verified on every host platform via `cargo test -p rustcv-camera`.

use std::borrow::Borrow;
use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::{mpsc, Arc, Mutex};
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
                ACTIVE_SCOPED_COM.with(|depth| depth.set(depth.get() + 1));
                Ok(Self {
                    ops,
                    owned: true,
                    is_sta: false,
                    _not_send_or_sync: PhantomData,
                })
            }
            ComInitStatus::AlreadySta => {
                ACTIVE_SCOPED_COM.with(|depth| depth.set(depth.get() + 1));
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
        ACTIVE_SCOPED_COM.with(|depth| depth.set(depth.get().saturating_sub(1)));
        if self.owned {
            self.ops.co_uninit();
        }
    }
}

/// Process-wide serialized reference counter for `MFStartup` / `MFShutdown`.
pub(crate) struct MfRuntime<O: ComOps> {
    refcount: Mutex<usize>,
    _ops: PhantomData<fn() -> O>,
}

impl<O: ComOps> MfRuntime<O> {
    /// Create a new Media Foundation runtime refcounter.
    pub(crate) const fn new() -> Self {
        Self {
            refcount: Mutex::new(0),
            _ops: PhantomData,
        }
    }

    /// Increment the Media Foundation refcount and call `MFStartup` on `0 -> 1`.
    ///
    /// Requires an active [`ScopedCom`] proof so COM is guaranteed initialized before `MFStartup`
    /// without calling `CoInitializeEx` a second time.
    pub(crate) fn acquire_mf<'a, T: Borrow<O> + ?Sized>(
        &self,
        ops: &'a T,
        _com: &ScopedCom<'a, O>,
    ) -> Result<()> {
        let mut guard = self
            .refcount
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == 0 {
            ops.borrow().mf_startup()?;
        }
        *guard += 1;
        Ok(())
    }

    /// Decrement the Media Foundation refcount and call `MFShutdown` on `1 -> 0`.
    ///
    /// If invoked from an uninitialized thread (e.g., an [`MfSessionToken`](super::windows_sync::MfSessionToken)
    /// dropped on an arbitrary thread), acquires a temporary [`ScopedCom`] around `MFShutdown`.
    pub(crate) fn release_mf<T: Borrow<O> + ?Sized>(&self, ops: &T) {
        let ops = ops.borrow();
        let mut guard = self
            .refcount
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == 0 {
            return;
        }
        *guard -= 1;
        if *guard == 0 {
            let has_active_com = ACTIVE_SCOPED_COM.with(|depth| depth.get() > 0);
            if has_active_com {
                ops.mf_shutdown();
            } else if let Ok(_com) = ScopedCom::acquire(ops) {
                ops.mf_shutdown();
            }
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

#[cfg(test)]
#[path = "windows_com_tests.rs"]
mod tests;
