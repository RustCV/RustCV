//! Black-box concurrency, drop-safety, and leak-prevention tests for
//! `rustcv_camera::CancelHandle` and `rustcv_camera::CancelWakerGuard` (Issue #35).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Barrier};
use std::thread;
use std::time::Duration;

use rustcv_camera::hal::CancelWakerGuard as HalCancelWakerGuard;
use rustcv_camera::{
    CameraBackend, CameraConfig, CameraError, CancelHandle, CancelWakerGuard, PixelFormat,
    RawFrame, ResolvedConfig, Result,
};

fn run_with_watchdog<F>(name: &str, timeout: Duration, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = tx.send(res);
    });

    match rx.recv_timeout(timeout) {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name} timed out after {timeout:?} (suspected deadlock)");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("{name} worker thread terminated unexpectedly without sending result");
        }
    }
}

#[test]
fn cancel_notifies_remaining_wakers_before_resuming_panic() {
    for scoped in [false, true] {
        let handle = CancelHandle::new();
        let first_guard = if scoped {
            Some(handle.register_waker_scoped(|| panic!("first waker panic")))
        } else {
            handle.register_waker(|| panic!("first waker panic"));
            None
        };
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        let recording = move || {
            hits_clone.fetch_add(1, Ordering::SeqCst);
        };
        let recording_guard = if scoped {
            Some(handle.register_waker_scoped(recording))
        } else {
            handle.register_waker(recording);
            None
        };

        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.cancel()))
            .expect_err("the original callback panic must propagate");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"first waker panic"));
        assert!(handle.is_cancelled());
        assert_eq!(hits.load(Ordering::SeqCst), 1, "scoped={scoped}");
        drop((first_guard, recording_guard));
    }
}

#[test]
fn cancel_preserves_first_panic_and_notifies_past_multiple_panics() {
    let handle = CancelHandle::new();
    handle.register_waker(|| panic!("first waker panic"));
    handle.register_waker(|| panic!("second waker panic"));
    let called = Arc::new(AtomicBool::new(false));
    let called_clone = Arc::clone(&called);
    handle.register_waker(move || called_clone.store(true, Ordering::SeqCst));

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.cancel()))
        .expect_err("the first callback panic must propagate");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"first waker panic"));
    assert!(called.load(Ordering::SeqCst));
}

#[test]
fn cancel_defers_dropping_secondary_panic_payloads_until_after_notifications() {
    struct PanickingPayload;

    impl Drop for PanickingPayload {
        fn drop(&mut self) {
            panic!("panic payload destructor");
        }
    }

    let handle = CancelHandle::new();
    handle.register_waker(|| panic!("first waker panic"));
    handle.register_waker(|| std::panic::panic_any(PanickingPayload));
    let called = Arc::new(AtomicBool::new(false));
    let called_clone = Arc::clone(&called);
    handle.register_waker(move || called_clone.store(true, Ordering::SeqCst));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.cancel()));
    assert!(result.is_err());
    assert!(
        called.load(Ordering::SeqCst),
        "dropping a caught panic payload must not skip remaining notifications"
    );
}

#[test]
fn concurrent_cancel_and_register_never_double_fires() {
    const ITERATIONS: usize = 500;

    run_with_watchdog(
        "concurrent_cancel_and_register_never_double_fires",
        Duration::from_secs(15),
        || {
            for round in 0..ITERATIONS {
                let handle = CancelHandle::new();
                let barrier = Arc::new(Barrier::new(3));

                let hits_unscoped = Arc::new(AtomicUsize::new(0));
                let hits_scoped = Arc::new(AtomicUsize::new(0));

                let h_cancel = handle.clone();
                let b_cancel = Arc::clone(&barrier);
                let t_cancel = thread::spawn(move || {
                    b_cancel.wait();
                    h_cancel.cancel();
                });

                let h_unscoped = handle.clone();
                let b_unscoped = Arc::clone(&barrier);
                let hits_u = Arc::clone(&hits_unscoped);
                let t_unscoped = thread::spawn(move || {
                    b_unscoped.wait();
                    h_unscoped.register_waker(move || {
                        hits_u.fetch_add(1, Ordering::SeqCst);
                    });
                });

                let h_scoped = handle.clone();
                let b_scoped = Arc::clone(&barrier);
                let hits_s = Arc::clone(&hits_scoped);
                let t_scoped = thread::spawn(move || -> CancelWakerGuard {
                    b_scoped.wait();
                    h_scoped.register_waker_scoped(move || {
                        hits_s.fetch_add(1, Ordering::SeqCst);
                    })
                });

                t_cancel.join().expect("cancel thread panicked");
                t_unscoped
                    .join()
                    .expect("unscoped register thread panicked");
                let guard: HalCancelWakerGuard =
                    t_scoped.join().expect("scoped register thread panicked");

                assert_eq!(
                    hits_unscoped.load(Ordering::SeqCst),
                    1,
                    "round {round}: unscoped waker must fire strictly once"
                );
                assert_eq!(
                    hits_scoped.load(Ordering::SeqCst),
                    1,
                    "round {round}: scoped waker must fire strictly once"
                );

                drop(guard);
            }
        },
    );
}

#[test]
fn cancel_waker_guard_unregisters_eagerly_and_drops_closure() {
    let handle = CancelHandle::new();

    // 1. Implicit Drop unregisters eagerly and releases captured Arc immediately.
    let hits_drop = Arc::new(AtomicUsize::new(0));
    let probe_drop = Arc::new(());
    let hits_drop_c = Arc::clone(&hits_drop);
    let probe_drop_c = Arc::clone(&probe_drop);

    let guard: CancelWakerGuard = handle.register_waker_scoped(move || {
        let _keep = &probe_drop_c;
        hits_drop_c.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(Arc::strong_count(&probe_drop), 2);

    handle.cancel();
    assert_eq!(hits_drop.load(Ordering::SeqCst), 1);

    drop(guard);
    assert_eq!(
        Arc::strong_count(&probe_drop),
        1,
        "dropping CancelWakerGuard must release the waker closure immediately without waiting for another cancel()"
    );

    handle.reset();
    handle.cancel();
    assert_eq!(
        hits_drop.load(Ordering::SeqCst),
        1,
        "unregistered waker must not fire on subsequent cancel()"
    );

    // 2. Explicit guard.unregister() also releases captured Arc immediately.
    handle.reset();
    let hits_explicit = Arc::new(AtomicUsize::new(0));
    let probe_explicit = Arc::new(());
    let hits_explicit_c = Arc::clone(&hits_explicit);
    let probe_explicit_c = Arc::clone(&probe_explicit);

    let guard2: HalCancelWakerGuard = handle.register_waker_scoped(move || {
        let _keep = &probe_explicit_c;
        hits_explicit_c.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(Arc::strong_count(&probe_explicit), 2);

    guard2.unregister();
    assert_eq!(
        Arc::strong_count(&probe_explicit),
        1,
        "CancelWakerGuard::unregister() must release the waker closure immediately"
    );

    handle.cancel();
    assert_eq!(hits_explicit.load(Ordering::SeqCst), 0);
}

#[test]
fn scoped_waker_on_already_cancelled_handle_fires_once_and_unregisters() {
    let handle = CancelHandle::new();
    handle.cancel();

    let hits = Arc::new(AtomicUsize::new(0));
    let probe = Arc::new(());
    let hits_c = Arc::clone(&hits);
    let probe_c = Arc::clone(&probe);

    let guard = handle.register_waker_scoped(move || {
        let _keep = &probe_c;
        hits_c.fetch_add(1, Ordering::SeqCst);
    });

    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "registering on an already-cancelled handle must fire immediately once"
    );

    drop(guard);
    assert_eq!(
        Arc::strong_count(&probe),
        1,
        "dropping guard must release closure probe immediately"
    );

    handle.reset();
    handle.cancel();
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "dropped scoped waker must not fire again after reset() + cancel()"
    );
}

#[test]
fn reentrant_drop_inside_waker_closure_and_guard_drop_does_not_deadlock() {
    struct NestedGuardProbe {
        handle: CancelHandle,
        inner_guard: Option<CancelWakerGuard>,
        observed_cancelled: Arc<AtomicBool>,
        drop_count: Arc<AtomicUsize>,
    }

    impl Drop for NestedGuardProbe {
        fn drop(&mut self) {
            self.observed_cancelled
                .store(self.handle.is_cancelled(), Ordering::SeqCst);
            drop(self.inner_guard.take());
            self.drop_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    run_with_watchdog(
        "reentrant_drop_inside_waker_closure_and_guard_drop_does_not_deadlock",
        Duration::from_secs(3),
        || {
            let handle = CancelHandle::new();
            let inner_hits = Arc::new(AtomicUsize::new(0));
            let outer_hits = Arc::new(AtomicUsize::new(0));
            let observed_cancelled = Arc::new(AtomicBool::new(false));
            let drop_count = Arc::new(AtomicUsize::new(0));

            let inner_hits_c = Arc::clone(&inner_hits);
            let inner_guard = handle.register_waker_scoped(move || {
                inner_hits_c.fetch_add(1, Ordering::SeqCst);
            });

            let probe = NestedGuardProbe {
                handle: handle.clone(),
                inner_guard: Some(inner_guard),
                observed_cancelled: Arc::clone(&observed_cancelled),
                drop_count: Arc::clone(&drop_count),
            };

            let outer_hits_c = Arc::clone(&outer_hits);
            let outer_guard = handle.register_waker_scoped(move || {
                let _keep = &probe;
                outer_hits_c.fetch_add(1, Ordering::SeqCst);
            });

            // Dropping the outer guard removes its entry under the wakers mutex, unlocks,
            // and drops NestedGuardProbe outside the mutex, which drops inner_guard and
            // queries handle.is_cancelled() without deadlocking.
            drop(outer_guard);
            assert_eq!(drop_count.load(Ordering::SeqCst), 1);
            assert!(!observed_cancelled.load(Ordering::SeqCst));

            handle.cancel();
            assert_eq!(outer_hits.load(Ordering::SeqCst), 0);
            assert_eq!(inner_hits.load(Ordering::SeqCst), 0);
        },
    );
}

struct DummyExternalBackend {
    cancel_handle: CancelHandle,
    active_guard: Option<CancelWakerGuard>,
    cycle_hits: Arc<Vec<AtomicUsize>>,
    total_hits: Arc<AtomicUsize>,
    next_cycle: usize,
    pending_probe: Option<Arc<()>>,
    running: bool,
}

impl DummyExternalBackend {
    fn new(max_cycles: usize) -> Self {
        let mut cycle_hits = Vec::with_capacity(max_cycles);
        for _ in 0..max_cycles {
            cycle_hits.push(AtomicUsize::new(0));
        }
        Self {
            cancel_handle: CancelHandle::new(),
            active_guard: None,
            cycle_hits: Arc::new(cycle_hits),
            total_hits: Arc::new(AtomicUsize::new(0)),
            next_cycle: 0,
            pending_probe: None,
            running: false,
        }
    }

    fn set_cycle_probe(&mut self, cycle: usize, probe: Arc<()>) {
        self.next_cycle = cycle;
        self.pending_probe = Some(probe);
    }
}

impl CameraBackend for DummyExternalBackend {
    fn open(&mut self, _device: &str, _config: &CameraConfig) -> Result<ResolvedConfig> {
        self.active_guard.take();
        self.running = false;
        self.cancel_handle.reset();
        Ok(ResolvedConfig {
            width: 640,
            height: 480,
            fps: 30,
            pixel_format: PixelFormat::Bgr24,
            buffer_count: 2,
        })
    }

    fn start(&mut self) -> Result<()> {
        let cycle = self.next_cycle;
        let probe = self
            .pending_probe
            .take()
            .expect("test must set probe before start()");
        let cycle_hits = Arc::clone(&self.cycle_hits);
        let total_hits = Arc::clone(&self.total_hits);

        self.active_guard = Some(self.cancel_handle.register_waker_scoped(move || {
            let _keep = &probe;
            cycle_hits[cycle].fetch_add(1, Ordering::SeqCst);
            total_hits.fetch_add(1, Ordering::SeqCst);
        }));
        self.running = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.active_guard.take();
        self.running = false;
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        Err(CameraError::Cancelled)
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.cancel_handle.clone())
    }
}

#[test]
fn external_backend_reopen_cycles_do_not_leak_wakers() {
    const CYCLES: usize = 50;

    let mut backend = DummyExternalBackend::new(CYCLES);
    let handle = backend
        .cancel_handle()
        .expect("backend must provide CancelHandle");
    let cfg = CameraConfig::new();
    let mut probes: Vec<Arc<()>> = Vec::with_capacity(CYCLES);

    for i in 0..CYCLES {
        let probe = Arc::new(());
        backend.set_cycle_probe(i, Arc::clone(&probe));
        backend.open("dummy://0", &cfg).unwrap();
        if i > 0 {
            assert_eq!(
                Arc::strong_count(&probes[i - 1]),
                1,
                "previous cycle {} probe must remain dropped across reopen",
                i - 1
            );
        }

        backend.start().unwrap();
        assert_eq!(
            Arc::strong_count(&probe),
            2,
            "cycle {i} probe must be retained while stream is started"
        );
        probes.push(probe);

        if i + 1 < CYCLES {
            backend.stop().unwrap();
            assert_eq!(
                Arc::strong_count(&probes[i]),
                1,
                "cycle {i} probe must be released immediately on stop()"
            );
        }
    }

    // Only the final live cycle (CYCLES - 1) is active when cancel() is triggered.
    handle.cancel();
    assert_eq!(backend.total_hits.load(Ordering::SeqCst), 1);
    for i in 0..(CYCLES - 1) {
        assert_eq!(
            backend.cycle_hits[i].load(Ordering::SeqCst),
            0,
            "stale cycle {i} waker must not fire"
        );
    }
    assert_eq!(
        backend.cycle_hits[CYCLES - 1].load(Ordering::SeqCst),
        1,
        "final active cycle waker must fire once"
    );

    backend.stop().unwrap();
    assert_eq!(Arc::strong_count(&probes[CYCLES - 1]), 1);
}
