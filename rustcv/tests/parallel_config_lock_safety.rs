//! Black-box concurrency and lock-safety tests for `set_parallel_config`, `parallel_config`,
//! and `parallel_enabled` (Issue #39).

#![cfg(not(target_arch = "wasm32"))]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};
use std::time::Duration;

use rustcv::core::parallel::{
    parallel_config, parallel_enabled, set_parallel_config, ParallelConfig,
};

static GLOBAL_CFG_LOCK: Mutex<()> = Mutex::new(());

struct GlobalConfigRestore;

impl Drop for GlobalConfigRestore {
    fn drop(&mut self) {
        let _ = set_parallel_config(ParallelConfig::default());
    }
}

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
fn concurrent_set_parallel_config_and_readers_do_not_deadlock_or_tear() {
    let _guard = GLOBAL_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = GlobalConfigRestore;

    set_parallel_config(ParallelConfig::default()).unwrap();

    run_with_watchdog(
        "concurrent_set_parallel_config_and_readers_do_not_deadlock_or_tear",
        Duration::from_secs(30),
        || {
            let candidates = [
                ParallelConfig::new()
                    .with_num_threads(2)
                    .with_min_pixels(10_000)
                    .with_min_rows_per_chunk(8),
                ParallelConfig::new()
                    .with_num_threads(0)
                    .with_min_pixels(20_000)
                    .with_min_rows_per_chunk(12),
                ParallelConfig::new()
                    .with_num_threads(1)
                    .with_min_pixels(30_000)
                    .with_min_rows_per_chunk(4),
            ];
            let default_cfg = ParallelConfig::default();

            let writer_count = 2usize;
            let reader_count = 4usize;
            let start_barrier = Arc::new(Barrier::new(writer_count + reader_count));
            let writers_done = Arc::new(AtomicBool::new(false));
            let expected_enabled = cfg!(feature = "parallel");

            let mut readers = Vec::with_capacity(reader_count);
            for _ in 0..reader_count {
                let barrier = Arc::clone(&start_barrier);
                let done = Arc::clone(&writers_done);
                readers.push(std::thread::spawn(move || {
                    barrier.wait();
                    let mut reads = 0usize;
                    while !done.load(Ordering::Acquire) || reads < 64 {
                        let cfg = parallel_config();
                        assert_eq!(parallel_enabled(), expected_enabled);
                        assert!(
                            cfg == default_cfg || candidates.contains(&cfg),
                            "observed unexpected/torn ParallelConfig: {cfg:?}"
                        );
                        reads += 1;
                        if reads.is_multiple_of(16) {
                            std::thread::yield_now();
                        }
                    }
                }));
            }

            let mut writers = Vec::with_capacity(writer_count);
            for wid in 0..writer_count {
                let barrier = Arc::clone(&start_barrier);
                writers.push(std::thread::spawn(move || {
                    barrier.wait();
                    for iter in 0..45usize {
                        let cfg = candidates[(wid + iter) % candidates.len()];
                        set_parallel_config(cfg).unwrap();
                    }
                }));
            }

            for w in writers {
                w.join().expect("writer thread panicked");
            }
            writers_done.store(true, Ordering::Release);
            for r in readers {
                r.join().expect("reader thread panicked");
            }

            set_parallel_config(ParallelConfig::default()).unwrap();
            assert_eq!(parallel_config(), ParallelConfig::default());
            assert_eq!(parallel_enabled(), expected_enabled);
        },
    );
}
