//! Drop-safety, deadlock, and panic-recovery tests for `rustcv_camera::FrameSlot` (Issue #21).

use std::mem;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};
use std::thread;
use std::time::Duration;

use rustcv_camera::{CameraError, FrameSlot};

fn run_with_watchdog<F>(name: &str, timeout: Duration, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let res = std::panic::catch_unwind(AssertUnwindSafe(f));
        let _ = tx.send(res);
    });

    match rx.recv_timeout(timeout) {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name} timed out after {timeout:?} (suspected deadlock or missed wakeup)");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("{name} worker thread terminated unexpectedly without sending result");
        }
    }
}

struct ReentrantProbe {
    slot: FrameSlot<ReentrantProbe>,
    drops: Arc<AtomicUsize>,
    observed_dropped_count: Arc<AtomicUsize>,
    reenter_push: Arc<AtomicBool>,
    reentrant_push_returned_some: Arc<AtomicBool>,
    reentrant_drops: Arc<AtomicUsize>,
    is_reentrant_child: bool,
}

impl Drop for ReentrantProbe {
    fn drop(&mut self) {
        if self.is_reentrant_child {
            self.reentrant_drops.fetch_add(1, Ordering::SeqCst);
            return;
        }

        self.drops.fetch_add(1, Ordering::SeqCst);
        let cnt = self.slot.dropped_count();
        self.observed_dropped_count
            .store(cnt as usize, Ordering::SeqCst);

        if self.reenter_push.swap(false, Ordering::SeqCst) {
            let child = ReentrantProbe {
                slot: self.slot.clone(),
                drops: Arc::clone(&self.drops),
                observed_dropped_count: Arc::clone(&self.observed_dropped_count),
                reenter_push: Arc::new(AtomicBool::new(false)),
                reentrant_push_returned_some: Arc::clone(&self.reentrant_push_returned_some),
                reentrant_drops: Arc::clone(&self.reentrant_drops),
                is_reentrant_child: true,
            };
            let returned = self.slot.push_latest(child);
            self.reentrant_push_returned_some
                .store(returned.is_some(), Ordering::SeqCst);
        }
    }
}

#[test]
fn reentrant_frame_slot_access_in_drop_during_close_and_reset() {
    // 1a. Re-entrant dropped_count() + bounded push_latest() inside T::drop during close()
    run_with_watchdog(
        "reentrant_drop_during_close",
        Duration::from_secs(3),
        || {
            let slot: FrameSlot<ReentrantProbe> = FrameSlot::new();
            let drops = Arc::new(AtomicUsize::new(0));
            let observed_dropped_count = Arc::new(AtomicUsize::new(usize::MAX));
            let reenter_push = Arc::new(AtomicBool::new(true));
            let reentrant_push_returned_some = Arc::new(AtomicBool::new(false));
            let reentrant_drops = Arc::new(AtomicUsize::new(0));

            let probe = ReentrantProbe {
                slot: slot.clone(),
                drops: Arc::clone(&drops),
                observed_dropped_count: Arc::clone(&observed_dropped_count),
                reenter_push: Arc::clone(&reenter_push),
                reentrant_push_returned_some: Arc::clone(&reentrant_push_returned_some),
                reentrant_drops: Arc::clone(&reentrant_drops),
                is_reentrant_child: false,
            };
            assert!(slot.push_latest(probe).is_none());

            slot.close();

            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert_eq!(observed_dropped_count.load(Ordering::SeqCst), 0);
            assert!(
                reentrant_push_returned_some.load(Ordering::SeqCst),
                "slot must already be closed when old T is dropped in close()"
            );
            assert_eq!(reentrant_drops.load(Ordering::SeqCst), 1);
        },
    );

    // 1b. Re-entrant dropped_count() + bounded push_latest() inside T::drop during reset()
    run_with_watchdog(
        "reentrant_drop_during_reset",
        Duration::from_secs(3),
        || {
            let slot: FrameSlot<ReentrantProbe> = FrameSlot::new();
            let drops = Arc::new(AtomicUsize::new(0));
            let observed_dropped_count = Arc::new(AtomicUsize::new(usize::MAX));
            let reenter_push = Arc::new(AtomicBool::new(true));
            let reentrant_push_returned_some = Arc::new(AtomicBool::new(true));
            let reentrant_drops = Arc::new(AtomicUsize::new(0));

            // Push a dummy child first, then overwrite so dropped_count() == 1 before reset().
            let dummy = ReentrantProbe {
                slot: slot.clone(),
                drops: Arc::clone(&drops),
                observed_dropped_count: Arc::clone(&observed_dropped_count),
                reenter_push: Arc::new(AtomicBool::new(false)),
                reentrant_push_returned_some: Arc::clone(&reentrant_push_returned_some),
                reentrant_drops: Arc::clone(&reentrant_drops),
                is_reentrant_child: true,
            };
            assert!(slot.push_latest(dummy).is_none());

            let probe = ReentrantProbe {
                slot: slot.clone(),
                drops: Arc::clone(&drops),
                observed_dropped_count: Arc::clone(&observed_dropped_count),
                reenter_push: Arc::clone(&reenter_push),
                reentrant_push_returned_some: Arc::clone(&reentrant_push_returned_some),
                reentrant_drops: Arc::clone(&reentrant_drops),
                is_reentrant_child: false,
            };
            assert!(slot.push_latest(probe).is_some());
            assert_eq!(slot.dropped_count(), 1);
            assert_eq!(reentrant_drops.load(Ordering::SeqCst), 1);

            slot.reset();

            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert_eq!(
                observed_dropped_count.load(Ordering::SeqCst),
                0,
                "reset() must zero dropped_count before dropping old T"
            );
            assert!(
                !reentrant_push_returned_some.load(Ordering::SeqCst),
                "slot must already be re-opened when old T is dropped in reset()"
            );

            // The re-entrant child pushed inside reset()'s Drop is now consumable.
            let consumed = slot
                .take_timeout(Some(Duration::from_millis(100)))
                .expect("re-entrantly pushed child should be stored in re-opened slot");
            assert!(consumed.is_reentrant_child);
        },
    );
}

struct PoolFrame {
    id: usize,
    pool: Arc<Mutex<Vec<usize>>>,
}

impl Drop for PoolFrame {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.pool.lock() {
            guard.push(self.id);
        }
    }
}

#[test]
fn abba_external_pool_lock_inversion_close_and_reset() {
    run_with_watchdog(
        "abba_external_pool_lock_inversion_close_and_reset",
        Duration::from_secs(10),
        || {
            let slot: FrameSlot<PoolFrame> = FrameSlot::new();
            let pool = Arc::new(Mutex::new((0..16usize).collect::<Vec<_>>()));
            let done = Arc::new(AtomicBool::new(false));

            let slot_closer = slot.clone();
            let done_closer = Arc::clone(&done);
            let closer = thread::spawn(move || {
                let mut cycle = 0usize;
                while !done_closer.load(Ordering::Acquire) {
                    if cycle.is_multiple_of(2) {
                        slot_closer.close();
                    } else {
                        slot_closer.reset();
                    }
                    cycle = cycle.wrapping_add(1);
                    if cycle.is_multiple_of(4) {
                        thread::yield_now();
                    }
                }
            });

            for i in 0..500usize {
                // Lock order in producer: pool -> slot.state
                // Pre-fix lock order in close()/reset(): slot.state -> PoolFrame::drop -> pool
                let displaced = {
                    let mut guard = pool.lock().unwrap();
                    let id = guard.pop().unwrap_or(i);
                    slot.push_latest(PoolFrame {
                        id,
                        pool: Arc::clone(&pool),
                    })
                };
                drop(displaced);
            }

            done.store(true, Ordering::Release);
            closer.join().unwrap();
            slot.close();
        },
    );
}

struct PanicOnDrop {
    should_panic: bool,
}

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        if self.should_panic {
            panic!("intentional PanicOnDrop panic");
        }
    }
}

#[test]
fn panic_in_close_still_wakes_waiting_consumer_and_recovers_on_reset() {
    let slot: FrameSlot<PanicOnDrop> = FrameSlot::new();

    let mut exercised_panic_close = false;
    for _ in 0..20 {
        // Two consumers ensure at least one is not woken by push_latest's notify_one(),
        // so close() MUST execute notify_all() even when T::drop panics.
        let barrier = Arc::new(Barrier::new(3));
        let mut rxs = Vec::with_capacity(2);
        let mut handles = Vec::with_capacity(2);

        for _ in 0..2 {
            let slot_c = slot.clone();
            let barrier_c = Arc::clone(&barrier);
            let (tx, rx) = mpsc::channel();
            let h = thread::spawn(move || {
                barrier_c.wait();
                let res = slot_c.take_timeout(None);
                match res {
                    Ok(item) => {
                        // Consumer beat close() to the mutex; disarm before returning.
                        mem::forget(item);
                        let _ = tx.send(Ok(()));
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                    }
                }
            });
            rxs.push(rx);
            handles.push(h);
        }

        barrier.wait();
        // Give both consumers a moment to enter cvar.wait() inside take_timeout(None).
        thread::sleep(Duration::from_millis(15));

        let _ = slot.push_latest(PanicOnDrop { should_panic: true });
        let close_res = std::panic::catch_unwind(AssertUnwindSafe(|| slot.close()));

        let mut results = Vec::with_capacity(2);
        for (idx, rx) in rxs.into_iter().enumerate() {
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(res) => results.push(res),
                Err(_) => panic!(
                    "consumer {idx} hung in take_timeout(None) after close() drop panic \
                     (notify_all missed)"
                ),
            }
        }
        for h in handles {
            h.join().unwrap();
        }

        if close_res.is_err() {
            for (idx, res) in results.into_iter().enumerate() {
                assert!(
                    matches!(res, Err(CameraError::StreamNotStarted)),
                    "consumer {idx} expected StreamNotStarted, got {res:?}"
                );
            }
            exercised_panic_close = true;
            break;
        }

        // Rare race where a consumer consumed the frame before close() ran; reset and retry.
        slot.reset();
    }

    assert!(
        exercised_panic_close,
        "failed to observe PanicOnDrop inside close() across retries"
    );

    // Slot must recover cleanly on reset().
    slot.reset();
    assert_eq!(slot.dropped_count(), 0);
    assert!(slot
        .push_latest(PanicOnDrop {
            should_panic: false
        })
        .is_none());
    let recovered = slot
        .take_timeout(Some(Duration::from_millis(100)))
        .expect("slot should recover cleanly after reset()");
    assert!(!recovered.should_panic);
}

#[test]
fn panic_during_reset_preserves_clean_reopened_state() {
    struct TaggedPanicFrame {
        id: u32,
        should_panic: bool,
    }

    impl Drop for TaggedPanicFrame {
        fn drop(&mut self) {
            if self.should_panic {
                panic!("intentional drop panic in reset()");
            }
        }
    }

    let slot: FrameSlot<TaggedPanicFrame> = FrameSlot::new();
    assert!(slot
        .push_latest(TaggedPanicFrame {
            id: 1,
            should_panic: false
        })
        .is_none());
    assert!(slot
        .push_latest(TaggedPanicFrame {
            id: 2,
            should_panic: true
        })
        .is_some());
    assert_eq!(slot.dropped_count(), 1);

    slot.set_disconnected("boom");

    let reset_res = std::panic::catch_unwind(AssertUnwindSafe(|| slot.reset()));
    assert!(reset_res.is_err(), "reset() should propagate T::drop panic");

    assert_eq!(
        slot.dropped_count(),
        0,
        "dropped_count must be reset to 0 even if T::drop panics"
    );
    assert!(
        slot.push_latest(TaggedPanicFrame {
            id: 3,
            should_panic: false
        })
        .is_none(),
        "slot must be re-opened (closed == false) even if T::drop panics in reset()"
    );
    let item = slot
        .take_timeout(Some(Duration::from_millis(100)))
        .expect("terminal_error must be cleared even if T::drop panics in reset()");
    assert_eq!(item.id, 3);
}

#[test]
fn edge_cases_empty_slot_disconnected_close_and_push_when_closed() {
    // 1. close() and reset() on empty slot (latest == None)
    {
        let slot: FrameSlot<u32> = FrameSlot::new();
        slot.close();
        assert!(matches!(
            slot.take_timeout(Some(Duration::from_millis(50))),
            Err(CameraError::StreamNotStarted)
        ));

        slot.reset();
        assert_eq!(slot.dropped_count(), 0);
        assert_eq!(slot.push_latest(7), None);
        assert_eq!(
            slot.take_timeout(Some(Duration::from_millis(50))).unwrap(),
            7
        );
    }

    // 2. close() after set_disconnected() drops latest outside lock and preserves Disconnected error
    run_with_watchdog(
        "close_after_set_disconnected",
        Duration::from_secs(3),
        || {
            struct DropQueryProbe {
                slot: FrameSlot<DropQueryProbe>,
                drops: Arc<AtomicUsize>,
            }

            impl Drop for DropQueryProbe {
                fn drop(&mut self) {
                    let _ = self.slot.dropped_count();
                    self.drops.fetch_add(1, Ordering::SeqCst);
                }
            }

            let slot: FrameSlot<DropQueryProbe> = FrameSlot::new();
            let drops = Arc::new(AtomicUsize::new(0));
            assert!(slot
                .push_latest(DropQueryProbe {
                    slot: slot.clone(),
                    drops: Arc::clone(&drops),
                })
                .is_none());

            slot.set_disconnected("usb unplugged");
            slot.close();

            assert_eq!(drops.load(Ordering::SeqCst), 1);
            let err = match slot.take_timeout(Some(Duration::from_millis(50))) {
                Ok(_) => panic!("expected Disconnected error after set_disconnected + close"),
                Err(e) => e,
            };
            assert!(
                matches!(err, CameraError::Disconnected(ref msg) if msg == "usb unplugged"),
                "expected Disconnected(\"usb unplugged\"), got {err:?}"
            );
        },
    );

    // 3. push_latest() when closed returns Some(item) without storing it
    {
        let slot: FrameSlot<u32> = FrameSlot::new();
        slot.close();
        assert_eq!(slot.push_latest(42), Some(42));
        assert_eq!(slot.dropped_count(), 0);
        assert!(matches!(
            slot.take_timeout(Some(Duration::from_millis(50))),
            Err(CameraError::StreamNotStarted)
        ));
    }
}
