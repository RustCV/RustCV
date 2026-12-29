//! Black-box thread-safety and main-thread affinity tests for `rustcv::highgui` (Issue #45).

#![cfg(all(feature = "highgui", not(target_arch = "wasm32")))]

use std::sync::{mpsc, Arc, Barrier};
use std::time::Duration;

use rustcv::highgui::{destroy_all_windows, destroy_window, is_window_open, wait_key};

fn run_with_watchdog<F>(name: &str, timeout: Duration, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = tx.send(res);
    });

    match rx.recv_timeout(timeout) {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name} timed out after {timeout:?} (suspected lock contention or deadlock)");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("{name} worker thread terminated unexpectedly without sending result");
        }
    }
}

#[test]
fn concurrent_headless_queries_across_threads_do_not_lock_each_other_out() {
    run_with_watchdog(
        "concurrent_headless_queries_across_threads_do_not_lock_each_other_out",
        Duration::from_secs(15),
        || {
            const THREADS: usize = 8;
            const ITERS: usize = 32;

            let barrier = Arc::new(Barrier::new(THREADS));
            let mut handles = Vec::with_capacity(THREADS);

            for tid in 0..THREADS {
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    let name = format!("headless-probe-{tid}");
                    for _ in 0..ITERS {
                        assert!(!is_window_open(&name).expect("is_window_open must succeed"));
                        assert_eq!(wait_key(0).expect("wait_key(0) must succeed"), -1);
                        destroy_window(&name).expect("destroy_window must succeed");
                        destroy_all_windows().expect("destroy_all_windows must succeed");
                    }
                }));
            }

            for handle in handles {
                handle
                    .join()
                    .expect("worker thread panicked during headless highgui queries");
            }
        },
    );
}

#[cfg(target_os = "macos")]
#[test]
fn background_thread_imshow_returns_window_error_without_poisoning() {
    use rustcv::highgui::imshow;
    use rustcv::{Mat, RustCvError};

    run_with_watchdog(
        "background_thread_imshow_returns_window_error_without_poisoning",
        Duration::from_secs(15),
        || {
            let valid = Mat::try_new(2, 2, 3).expect("valid 2x2 BGR Mat");
            let bg = std::thread::spawn(move || imshow("bg-win", &valid))
                .join()
                .expect("background imshow should return Err rather than panic or abort");
            assert!(
                matches!(bg, Err(RustCvError::Window(_))),
                "expected Err(RustCvError::Window(_)) on macOS non-main thread, got {bg:?}"
            );

            // Subsequent headless queries across threads must still succeed without poisoning.
            for idx in 0..4 {
                let res = std::thread::spawn(move || {
                    let name = format!("post-bg-imshow-{idx}");
                    assert!(!is_window_open(&name).expect("is_window_open must succeed"));
                    assert_eq!(wait_key(0).expect("wait_key(0) must succeed"), -1);
                    destroy_window(&name).expect("destroy_window must succeed");
                    destroy_all_windows().expect("destroy_all_windows must succeed");
                })
                .join();
                assert!(
                    res.is_ok(),
                    "thread {idx} failed after background imshow rejection"
                );
            }
        },
    );
}
