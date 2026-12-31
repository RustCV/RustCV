use super::*;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

// ─── Mock Media Foundation Lifecycle Harness ─────────────────────────────────

struct MockEnv {
    mf_shutdown_count: Arc<AtomicUsize>,
    live_callbacks: Arc<AtomicUsize>,
    live_readers: Arc<AtomicUsize>,
    mf_shutdown_while_callback_alive: Arc<AtomicBool>,
    mf_shutdown_while_reader_alive: Arc<AtomicBool>,
}

impl MockEnv {
    fn new() -> (Self, Arc<MfSessionToken>) {
        let mf_shutdown_count = Arc::new(AtomicUsize::new(0));
        let live_callbacks = Arc::new(AtomicUsize::new(0));
        let live_readers = Arc::new(AtomicUsize::new(0));
        let mf_shutdown_while_callback_alive = Arc::new(AtomicBool::new(false));
        let mf_shutdown_while_reader_alive = Arc::new(AtomicBool::new(false));

        let shutdown_count_c = Arc::clone(&mf_shutdown_count);
        let live_callbacks_c = Arc::clone(&live_callbacks);
        let live_readers_c = Arc::clone(&live_readers);
        let cb_violation_c = Arc::clone(&mf_shutdown_while_callback_alive);
        let reader_violation_c = Arc::clone(&mf_shutdown_while_reader_alive);

        let token = Arc::new(MfSessionToken::new(move || {
            if live_callbacks_c.load(Ordering::SeqCst) > 0 {
                cb_violation_c.store(true, Ordering::SeqCst);
            }
            if live_readers_c.load(Ordering::SeqCst) > 0 {
                reader_violation_c.store(true, Ordering::SeqCst);
            }
            shutdown_count_c.fetch_add(1, Ordering::SeqCst);
        }));

        (
            Self {
                mf_shutdown_count,
                live_callbacks,
                live_readers,
                mf_shutdown_while_callback_alive,
                mf_shutdown_while_reader_alive,
            },
            token,
        )
    }

    fn assert_clean(&self) {
        assert!(
            !self.mf_shutdown_while_callback_alive.load(Ordering::SeqCst),
            "MFShutdown fired while MockCallback was still alive"
        );
        assert!(
            !self.mf_shutdown_while_reader_alive.load(Ordering::SeqCst),
            "MFShutdown fired while MockReader was still alive"
        );
    }
}

struct MockMediaSource {
    shutdown_called: Arc<AtomicBool>,
}

impl MockMediaSource {
    fn new() -> Self {
        Self {
            shutdown_called: Arc::new(AtomicBool::new(false)),
        }
    }

    fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown_called)
    }
}

impl Drop for MockMediaSource {
    fn drop(&mut self) {
        self.shutdown_called.store(true, Ordering::SeqCst);
    }
}

struct MockReader {
    flush_started: AtomicBool,
    read_sample_calls: AtomicUsize,
    read_after_flush_calls: AtomicUsize,
    live_readers: Arc<AtomicUsize>,
    source_shutdown: Arc<AtomicBool>,
    dropped_after_shutdown: Arc<AtomicBool>,
}

impl MockReader {
    fn new(env: &MockEnv, source: &MockMediaSource) -> Arc<Self> {
        env.live_readers.fetch_add(1, Ordering::SeqCst);
        Arc::new(Self {
            flush_started: AtomicBool::new(false),
            read_sample_calls: AtomicUsize::new(0),
            read_after_flush_calls: AtomicUsize::new(0),
            live_readers: Arc::clone(&env.live_readers),
            source_shutdown: source.shutdown_flag(),
            dropped_after_shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    fn read_sample(&self) {
        self.read_sample_calls.fetch_add(1, Ordering::SeqCst);
        if self.flush_started.load(Ordering::SeqCst) {
            self.read_after_flush_calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn flush(&self, succeed: bool) -> bool {
        self.flush_started.store(true, Ordering::SeqCst);
        succeed
    }

    fn reset_flush_marker(&self) {
        self.flush_started.store(false, Ordering::SeqCst);
    }
}

impl Drop for MockReader {
    fn drop(&mut self) {
        if self.source_shutdown.load(Ordering::SeqCst) {
            self.dropped_after_shutdown.store(true, Ordering::SeqCst);
        }
        self.live_readers.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockCallback {
    sync: Arc<MsmfStreamSync<MockReader>>,
    live_callbacks: Arc<AtomicUsize>,
}

impl MockCallback {
    fn new(env: &MockEnv, sync: Arc<MsmfStreamSync<MockReader>>) -> Arc<Self> {
        env.live_callbacks.fetch_add(1, Ordering::SeqCst);
        Arc::new(Self {
            sync,
            live_callbacks: Arc::clone(&env.live_callbacks),
        })
    }

    fn on_flush(&self) {
        let _guard = self.sync.enter_any_callback();
        self.sync.notify_flush();
    }

    fn on_event(&self) {
        let _guard = self.sync.enter_any_callback();
    }
}

impl Drop for MockCallback {
    fn drop(&mut self) {
        self.live_callbacks.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockBackend {
    media_source: Option<MockMediaSource>,
    reader: Option<Arc<MockReader>>,
    sync: Option<Arc<MsmfStreamSync<MockReader>>>,
    mf_token: Option<Arc<MfSessionToken>>,
}

impl MockBackend {
    fn new(env: &MockEnv, token: Arc<MfSessionToken>) -> (Self, Arc<MockCallback>) {
        let media_source = MockMediaSource::new();
        let reader = MockReader::new(env, &media_source);
        let sync = Arc::new(MsmfStreamSync::new(Some(Arc::clone(&token))));
        sync.set_reader(&reader);
        let callback = MockCallback::new(env, Arc::clone(&sync));

        (
            Self {
                media_source: Some(media_source),
                reader: Some(reader),
                sync: Some(sync),
                mf_token: Some(token),
            },
            callback,
        )
    }

    fn release_current(&mut self, flush_timeout: Duration, flush_succeeds: bool) {
        if let (Some(sync), Some(reader)) = (&self.sync, &self.reader) {
            sync.stop_with_flush(flush_timeout, || reader.flush(flush_succeeds));
        }
        if let Some(sync) = &self.sync {
            sync.prepare_shutdown();
        }
        let reader_weak: Option<Weak<MockReader>> = self.reader.as_ref().map(Arc::downgrade);
        self.reader = None;
        if let Some(weak) = reader_weak {
            assert_eq!(
                weak.strong_count(),
                0,
                "MockReader must be completely dropped before MockMediaSource::Shutdown()"
            );
        }
        self.media_source = None;
        self.sync = None;
    }
}

impl Drop for MockBackend {
    fn drop(&mut self) {
        self.release_current(Duration::from_millis(50), true);
        self.mf_token = None;
    }
}

// ─── Scenario 1: Normal Lifecycle & abort_start ──────────────────────────────

#[test]
fn normal_lifecycle_and_abort_start() {
    let (env, token) = MockEnv::new();
    let (mut backend, callback) = MockBackend::new(&env, token);
    let sync = Arc::clone(backend.sync.as_ref().expect("sync present"));
    let reader = Arc::clone(backend.reader.as_ref().expect("reader present"));
    let reader_weak = Arc::downgrade(&reader);
    let dropped_after_shutdown = Arc::clone(&reader.dropped_after_shutdown);
    drop(reader);

    // 1. begin_start -> enter_read_sample -> can_reissue_read_sample.
    sync.begin_start();
    {
        let guard = sync
            .enter_read_sample()
            .expect("enter_read_sample should succeed when started");
        assert_eq!(sync.active_callbacks(), 1);

        let upgraded = sync
            .can_reissue_read_sample()
            .expect("can_reissue_read_sample should return reader while running");
        upgraded.read_sample();
        assert_eq!(upgraded.read_sample_calls.load(Ordering::SeqCst), 1);
        assert_eq!(upgraded.read_after_flush_calls.load(Ordering::SeqCst), 0);
        drop(upgraded);
        drop(guard);
    }
    assert_eq!(sync.active_callbacks(), 0);

    // 2. stop_with_flush with OnFlush arriving on a background thread.
    let (flush_tx, flush_rx) = mpsc::channel();
    let cb_for_flush = Arc::clone(&callback);
    let flush_thread = thread::spawn(move || {
        flush_rx.recv().expect("receive flush trigger");
        cb_for_flush.on_flush();
    });

    let stop_start = Instant::now();
    let reader_ref = backend.reader.as_ref().expect("reader present");
    sync.stop_with_flush(Duration::from_millis(500), || {
        let ok = reader_ref.flush(true);
        flush_tx.send(()).expect("signal flush thread");
        ok
    });
    assert!(
        stop_start.elapsed() < Duration::from_millis(250),
        "stop_with_flush should return promptly once notify_flush is called"
    );
    flush_thread.join().expect("flush thread join");

    assert!(sync.enter_read_sample().is_none());
    assert!(sync.can_reissue_read_sample().is_none());

    // 3. abort_start rejects subsequent enter_read_sample / reissue / error marking.
    sync.begin_start();
    sync.abort_start();
    assert!(sync.enter_read_sample().is_none());
    assert!(sync.can_reissue_read_sample().is_none());
    assert!(!sync.mark_error_if_running());

    // 4. prepare_shutdown -> reader drop -> source shutdown -> backend drop -> callback drop.
    sync.prepare_shutdown();
    backend.reader = None;
    assert_eq!(reader_weak.strong_count(), 0);
    backend.media_source = None;
    assert!(!dropped_after_shutdown.load(Ordering::SeqCst));

    backend.sync = None;
    backend.mf_token = None;
    drop(sync);
    drop(backend);

    // Callback still holds Arc<MsmfStreamSync> (which retains Arc<MfSessionToken>).
    assert_eq!(
        env.mf_shutdown_count.load(Ordering::SeqCst),
        0,
        "MFShutdown must not run while callback still holds MsmfStreamSync"
    );

    drop(callback);
    assert_eq!(
        env.mf_shutdown_count.load(Ordering::SeqCst),
        1,
        "MFShutdown must fire exactly once after last callback and token drop"
    );
    env.assert_clean();
}

// ─── Scenario 2: USB Unplug (Failed Flush) + Drop Race ───────────────────────

#[test]
fn usb_unplug_failed_flush_waits_for_callback_and_drops_reader_before_shutdown() {
    let (env, token) = MockEnv::new();
    let (mut backend, callback) = MockBackend::new(&env, token);
    let sync = Arc::clone(backend.sync.as_ref().expect("sync present"));
    let reader_weak = Arc::downgrade(backend.reader.as_ref().expect("reader present"));
    let dropped_after_shutdown = Arc::clone(
        &backend
            .reader
            .as_ref()
            .expect("reader present")
            .dropped_after_shutdown,
    );

    sync.begin_start();

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let entered_c = Arc::clone(&entered);
    let flush_called = Arc::new(AtomicBool::new(false));
    let flush_called_c = Arc::clone(&flush_called);
    let callback_exited = Arc::new(AtomicBool::new(false));
    let callback_exited_c = Arc::clone(&callback_exited);
    let cb_worker = Arc::clone(&callback);

    let worker = thread::spawn(move || {
        let guard = cb_worker
            .sync
            .enter_read_sample()
            .expect("callback enters while running");
        let upgraded_reader = cb_worker
            .sync
            .can_reissue_read_sample()
            .expect("reader available before stop");

        {
            let (lock, cvar) = &*entered_c;
            let mut flag = lock.lock().expect("lock entered");
            *flag = true;
            cvar.notify_all();
        }

        // Wait deterministically until stop_with_flush enters the stopping state.
        let deadline = Instant::now() + Duration::from_secs(2);
        while cb_worker.sync.can_reissue_read_sample().is_some() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for stop_with_flush to suppress reissue"
            );
            thread::sleep(Duration::from_millis(1));
        }

        // Requirement 2c: mark_error_if_running must return false during stop_with_flush.
        assert!(
            !cb_worker.sync.mark_error_if_running(),
            "mark_error_if_running must not trigger disconnect during stop_with_flush"
        );

        // Hold CallbackGuard briefly and confirm flush_fn has NOT been invoked yet.
        thread::sleep(Duration::from_millis(15));
        assert!(
            !flush_called_c.load(Ordering::SeqCst),
            "stop_with_flush must not call flush_fn while CallbackGuard is active"
        );

        drop(upgraded_reader);
        callback_exited_c.store(true, Ordering::SeqCst);
        drop(guard);
    });

    // Wait until worker is inside OnReadSample holding CallbackGuard + Arc<MockReader>.
    {
        let (lock, cvar) = &*entered;
        let guard = lock.lock().expect("lock entered");
        let (_guard, wait_res) = cvar
            .wait_timeout_while(guard, Duration::from_secs(2), |done| !*done)
            .expect("wait entered");
        assert!(!wait_res.timed_out(), "worker failed to enter OnReadSample");
    }

    // Call stop_with_flush simulating Flush() returning false (E_FAIL on USB unplug).
    let reader_ref = backend.reader.as_ref().expect("reader present");
    sync.stop_with_flush(Duration::from_millis(500), || {
        // Requirement 2a: no active callbacks when flush_fn starts.
        assert_eq!(
            sync.active_callbacks(),
            0,
            "active_callbacks must be 0 before flush_fn runs"
        );
        assert!(
            callback_exited.load(Ordering::SeqCst),
            "OnReadSample CallbackGuard must have dropped before flush_fn runs"
        );
        flush_called.store(true, Ordering::SeqCst);
        reader_ref.flush(false)
    });
    assert!(flush_called.load(Ordering::SeqCst));

    // Requirement 2b: prepare_shutdown + reader drop before MockMediaSource::Shutdown().
    sync.prepare_shutdown();
    backend.reader = None;
    assert_eq!(
        reader_weak.strong_count(),
        0,
        "MockReader strong_count must be 0 before MockMediaSource::Shutdown()"
    );
    assert_eq!(env.live_readers.load(Ordering::SeqCst), 0);

    backend.media_source = None;
    assert!(!dropped_after_shutdown.load(Ordering::SeqCst));

    backend.sync = None;
    backend.mf_token = None;
    drop(sync);
    drop(backend);

    worker.join().expect("worker join");
    drop(callback);

    assert_eq!(env.mf_shutdown_count.load(Ordering::SeqCst), 1);
    env.assert_clean();
}

// ─── Scenario 3: Flush Timeout + Late OnFlush / Late Callback Drop ───────────

#[test]
fn flush_timeout_and_late_callback_drop_defers_mf_shutdown() {
    let (env, token) = MockEnv::new();
    let (mut backend, callback) = MockBackend::new(&env, token);
    let sync = Arc::clone(backend.sync.as_ref().expect("sync present"));
    let reader_weak = Arc::downgrade(backend.reader.as_ref().expect("reader present"));

    sync.begin_start();

    let (backend_dropped_tx, backend_dropped_rx) = mpsc::channel();
    let (late_done_tx, late_done_rx) = mpsc::channel();

    // Move MockCallback onto a background MF work-queue thread that outlives MsmfBackend.
    let late_thread = thread::spawn(move || {
        backend_dropped_rx
            .recv()
            .expect("wait for backend drop signal");

        // Late OnReadSample must be rejected cleanly.
        assert!(
            callback.sync.enter_read_sample().is_none(),
            "late OnReadSample after stop/shutdown must return None"
        );
        assert!(callback.sync.can_reissue_read_sample().is_none());
        assert!(!callback.sync.mark_error_if_running());

        // Late OnFlush runs after backend dropped; must not panic or deadlock.
        callback.on_flush();

        // Signal main thread before dropping the final callback Arc.
        late_done_tx.send(()).expect("signal late flush complete");
        drop(callback);
    });

    // Simulate Flush() succeeding at COM call site, but OnFlush never arriving within 20ms.
    let flush_start = Instant::now();
    {
        let reader_ref = backend.reader.as_ref().expect("reader present");
        sync.stop_with_flush(Duration::from_millis(20), || reader_ref.flush(true));
    }
    assert!(
        flush_start.elapsed() >= Duration::from_millis(15),
        "stop_with_flush should wait near flush_timeout when OnFlush does not arrive"
    );

    // Tear down backend completely while delayed callback still holds Arc<MsmfStreamSync>.
    sync.prepare_shutdown();
    backend.reader = None;
    assert_eq!(reader_weak.strong_count(), 0);
    backend.media_source = None;
    backend.sync = None;
    backend.mf_token = None;
    drop(sync);
    drop(backend);

    // Even after MsmfBackend is completely dropped, MFShutdown MUST NOT have fired.
    assert_eq!(
        env.mf_shutdown_count.load(Ordering::SeqCst),
        0,
        "MFShutdown must not fire while delayed MsmfCallback is still alive"
    );

    backend_dropped_tx.send(()).expect("notify late thread");
    late_done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("late OnFlush should complete quickly");
    late_thread.join().expect("late thread join");

    assert_eq!(
        env.mf_shutdown_count.load(Ordering::SeqCst),
        1,
        "MFShutdown must fire once delayed MsmfCallback finally drops"
    );
    env.assert_clean();
}

// ─── Scenario 4: Clean stop() / OnReadSample Race Stress Test (1,000 iters) ──

#[test]
fn stress_stop_on_read_sample_reissue_suppression_1000_iterations() {
    let (done_tx, done_rx) = mpsc::channel();

    let driver = thread::spawn(move || {
        const ITERATIONS: usize = 1_000;

        let read_after_flush_total = Arc::new(AtomicUsize::new(0));
        let spurious_error_total = Arc::new(AtomicUsize::new(0));
        let stop_workers = Arc::new(AtomicBool::new(false));
        let mut envs = Vec::with_capacity(ITERATIONS);

        let active_cb: Arc<RwLock<Option<Arc<MockCallback>>>> = Arc::new(RwLock::new(None));

        // Spawn 2 simulated MF worker threads continuously firing OnReadSample + OnEvent.
        let mut workers = Vec::new();
        for worker_idx in 0..2 {
            let active_cb_c = Arc::clone(&active_cb);
            let stop_c = Arc::clone(&stop_workers);
            let raf_c = Arc::clone(&read_after_flush_total);
            let err_c = Arc::clone(&spurious_error_total);

            workers.push(thread::spawn(move || {
                let mut iter_count = 0usize;
                while !stop_c.load(Ordering::Relaxed) {
                    let cb_opt = {
                        let guard = active_cb_c.read().expect("read active_cb");
                        guard.clone()
                    };
                    let Some(cb) = cb_opt else {
                        thread::yield_now();
                        continue;
                    };

                    if let Some(_guard) = cb.sync.enter_read_sample() {
                        if let Some(reader) = cb.sync.can_reissue_read_sample() {
                            reader.read_sample();
                            if reader.read_after_flush_calls.load(Ordering::SeqCst) > 0 {
                                raf_c.fetch_add(1, Ordering::SeqCst);
                            }
                        } else if cb.sync.mark_error_if_running() {
                            // While holding CallbackGuard after reissue was suppressed by stop/shutdown,
                            // mark_error_if_running must always return false.
                            err_c.fetch_add(1, Ordering::SeqCst);
                        }
                    }

                    if worker_idx == 1 && iter_count % 5 == 0 {
                        cb.on_event();
                    }

                    drop(cb);
                    iter_count = iter_count.wrapping_add(1);
                    if iter_count % 32 == 0 {
                        thread::yield_now();
                    }
                }
            }));
        }

        // Dedicated async flusher thread to avoid artificial 500ms stalls on normal flushes.
        let (flush_req_tx, flush_req_rx) = mpsc::channel::<Option<Arc<MockCallback>>>();
        let flusher = thread::spawn(move || {
            while let Ok(Some(cb)) = flush_req_rx.recv() {
                cb.on_flush();
            }
        });

        for i in 0..ITERATIONS {
            let (env, token) = MockEnv::new();
            let (mut backend, callback) = MockBackend::new(&env, token);
            let sync = Arc::clone(backend.sync.as_ref().expect("sync present"));
            let reader = Arc::clone(backend.reader.as_ref().expect("reader present"));
            let reader_weak = Arc::downgrade(&reader);

            {
                let mut guard = active_cb.write().expect("write active_cb");
                *guard = Some(Arc::clone(&callback));
            }

            // Exercise both stop -> restart -> stop and direct stop -> shutdown paths.
            sync.begin_start();
            thread::yield_now();

            // Alternate normal async flush (90%), failed flush / USB unplug (5%), and timeout (5%).
            match i % 20 {
                0 => {
                    // Simulated USB unplug: Flush() returns false.
                    sync.stop_with_flush(Duration::from_millis(2), || reader.flush(false));
                }
                1 => {
                    // Simulated slow driver timeout (2ms, OnFlush does not arrive in time).
                    sync.stop_with_flush(Duration::from_millis(2), || reader.flush(true));
                }
                _ => {
                    // Normal async OnFlush on another thread.
                    let cb_flush = Arc::clone(&callback);
                    sync.stop_with_flush(Duration::from_millis(50), || {
                        let ok = reader.flush(true);
                        let _ = flush_req_tx.send(Some(cb_flush));
                        ok
                    });
                }
            }

            assert_eq!(
                reader.read_after_flush_calls.load(Ordering::SeqCst),
                0,
                "ReadSample called after Flush started at iteration {i}"
            );
            assert!(
                !sync.mark_error_if_running(),
                "mark_error_if_running must return false while stopped at iteration {i}"
            );

            // Every 3rd iteration, exercise clean restart on the same MsmfStreamSync/MockReader.
            if i % 3 == 0 {
                reader.reset_flush_marker();
                sync.begin_start();
                thread::yield_now();
                let cb_flush = Arc::clone(&callback);
                sync.stop_with_flush(Duration::from_millis(50), || {
                    let ok = reader.flush(true);
                    let _ = flush_req_tx.send(Some(cb_flush));
                    ok
                });
                assert_eq!(
                    reader.read_after_flush_calls.load(Ordering::SeqCst),
                    0,
                    "ReadSample called after restart Flush at iteration {i}"
                );
                assert!(
                    !sync.mark_error_if_running(),
                    "mark_error_if_running must return false after restart stop at iteration {i}"
                );
            }

            sync.prepare_shutdown();

            // Detach worker visibility, drop owner reader & check strong_count == 0 before Shutdown.
            {
                let mut guard = active_cb.write().expect("clear active_cb");
                *guard = None;
            }
            drop(reader);
            backend.reader = None;
            assert_eq!(
                reader_weak.strong_count(),
                0,
                "MockReader still alive after prepare_shutdown at iteration {i}"
            );
            assert_eq!(
                env.live_readers.load(Ordering::SeqCst),
                0,
                "live_readers must be 0 before MockMediaSource::Shutdown() at iteration {i}"
            );

            backend.media_source = None;
            backend.sync = None;
            backend.mf_token = None;
            drop(sync);
            drop(backend);
            drop(callback);
            envs.push(env);
        }

        stop_workers.store(true, Ordering::SeqCst);
        let _ = flush_req_tx.send(None);
        for w in workers {
            w.join().expect("worker thread join");
        }
        flusher.join().expect("flusher thread join");

        assert_eq!(read_after_flush_total.load(Ordering::SeqCst), 0);
        assert_eq!(spurious_error_total.load(Ordering::SeqCst), 0);
        for (i, env) in envs.iter().enumerate() {
            assert_eq!(
                env.mf_shutdown_count.load(Ordering::SeqCst),
                1,
                "MFShutdown did not fire exactly once for iteration {i}"
            );
            env.assert_clean();
        }

        let _ = done_tx.send(());
    });

    // Watchdog timeout: fail explicitly if any deadlock occurs.
    done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("1,000-iteration stress test timed out (possible deadlock)");
    driver.join().expect("stress driver panicked");
}

// ─── Scenario 5: Edge Cases & Nested/Concurrent Callbacks ────────────────────

#[test]
fn edge_cases_pre_start_idempotency_clear_reader_and_nested_callbacks() {
    let (env, token) = MockEnv::new();
    let media_source = MockMediaSource::new();
    let reader = MockReader::new(&env, &media_source);
    let sync = Arc::new(MsmfStreamSync::new(Some(token)));

    // 1. Before begin_start: enter_read_sample & reissue & error marking rejected.
    assert!(sync.enter_read_sample().is_none());
    assert!(sync.can_reissue_read_sample().is_none());
    assert!(!sync.mark_error_if_running());
    assert_eq!(sync.active_callbacks(), 0);

    // 2. Idempotent stop_with_flush & prepare_shutdown before begin_start.
    sync.stop_with_flush(Duration::from_millis(10), || false);
    sync.stop_with_flush(Duration::from_millis(10), || {
        sync.notify_flush();
        true
    });
    sync.prepare_shutdown();
    sync.prepare_shutdown();
    assert_eq!(sync.active_callbacks(), 0);

    // 3. enter_any_callback works unconditionally even before start / after stop.
    {
        let g = sync.enter_any_callback();
        assert_eq!(sync.active_callbacks(), 1);
        drop(g);
    }
    assert_eq!(sync.active_callbacks(), 0);

    // 4. clear_reader prevents reissue even while running.
    sync.set_reader(&reader);
    sync.begin_start();
    assert!(sync.can_reissue_read_sample().is_some());
    sync.clear_reader();
    assert!(sync.can_reissue_read_sample().is_none());
    assert!(sync.enter_read_sample().is_some());

    // 5. Nested & concurrent enter_any_callback alongside enter_read_sample.
    {
        let g_read = sync.enter_read_sample().expect("running");
        let g_evt1 = sync.enter_any_callback();
        let g_evt2 = sync.enter_any_callback();
        assert_eq!(sync.active_callbacks(), 3);

        drop(g_evt2);
        assert_eq!(sync.active_callbacks(), 2);
        drop(g_read);
        assert_eq!(sync.active_callbacks(), 1);
        drop(g_evt1);
    }
    assert_eq!(sync.active_callbacks(), 0);

    // 6. mark_error_if_running succeeds once while running, then rejects subsequent calls.
    assert!(sync.mark_error_if_running());
    assert!(!sync.mark_error_if_running());
    assert!(sync.enter_read_sample().is_none());

    // 7. Concurrent enter_any_callback delays prepare_shutdown until guard drops.
    sync.set_reader(&reader);
    sync.begin_start();

    let (evt_entered_tx, evt_entered_rx) = mpsc::channel();
    let (evt_released_tx, evt_released_rx) = mpsc::channel();
    let sync_bg = Arc::clone(&sync);
    let bg = thread::spawn(move || {
        let g_evt = sync_bg.enter_any_callback();
        evt_entered_tx.send(()).expect("signal event entered");
        thread::sleep(Duration::from_millis(20));
        evt_released_tx.send(()).expect("signal event releasing");
        drop(g_evt);
    });

    evt_entered_rx.recv().expect("wait event entered");
    sync.prepare_shutdown();
    assert!(
        evt_released_rx.try_recv().is_ok(),
        "prepare_shutdown must wait until active enter_any_callback guard drops"
    );
    bg.join().expect("bg join");

    // Idempotent stop_with_flush multiple times after prepare_shutdown.
    sync.stop_with_flush(Duration::from_millis(10), || false);
    sync.stop_with_flush(Duration::from_millis(10), || false);

    drop(reader);
    drop(media_source);
    drop(sync);
    assert_eq!(env.mf_shutdown_count.load(Ordering::SeqCst), 1);
    env.assert_clean();

    // 8. MsmfStreamSync::new(None) operates cleanly without an MfSessionToken.
    let no_token_sync: MsmfStreamSync<()> = MsmfStreamSync::new(None);
    no_token_sync.begin_start();
    assert!(no_token_sync.enter_read_sample().is_some());
    no_token_sync.stop_with_flush(Duration::from_millis(5), || false);
    no_token_sync.prepare_shutdown();
}

// ─── Scenario 6: Issue #44 Lifecycle, Pre-Start Queue & Timestamp Regression ─

#[test]
fn try_begin_start_prevents_double_start_and_is_running_tracks_lifecycle() {
    let sync: MsmfStreamSync<()> = MsmfStreamSync::new(None);
    assert!(!sync.is_running());

    // First start transitions false -> true; duplicate call is rejected.
    assert!(sync.try_begin_start());
    assert!(sync.is_running());
    assert!(!sync.try_begin_start());
    assert!(sync.is_running());

    // abort_start restores is_running() == false and allows a fresh start.
    sync.abort_start();
    assert!(!sync.is_running());
    assert!(sync.try_begin_start());
    assert!(sync.is_running());

    // While stopping (during flush_fn), is_running() is false and try_begin_start() rejects.
    sync.stop_with_flush(Duration::from_millis(50), || {
        assert!(!sync.is_running());
        assert!(!sync.try_begin_start());
        false
    });
    assert!(!sync.is_running());

    // After stop_with_flush finishes, stream can be restarted cleanly.
    assert!(sync.try_begin_start());
    assert!(sync.is_running());

    sync.stop_with_flush(Duration::from_millis(50), || false);
    assert!(!sync.is_running());

    // prepare_shutdown leaves stopping = true, preventing subsequent start.
    sync.prepare_shutdown();
    assert!(!sync.is_running());
    assert!(!sync.try_begin_start());
}

#[test]
fn closed_queue_before_start_returns_stream_not_started_without_blocking() {
    let take_with_watchdog = |queue: &Arc<MsmfSampleQueue<u64>>| {
        let q = Arc::clone(queue);
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let res = q.take_timeout(None);
            let _ = tx.send(res);
        });
        let res = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("take_timeout(None) blocked on closed MsmfSampleQueue");
        handle.join().expect("watchdog thread join");
        res
    };

    let sync: MsmfStreamSync<()> = MsmfStreamSync::new(None);
    let samples: Arc<MsmfSampleQueue<u64>> = Arc::new(MsmfSampleQueue::new());

    // Simulate open(): queue starts closed until start().
    samples.close();
    let err = take_with_watchdog(&samples).unwrap_err();
    assert!(matches!(err, crate::error::CameraError::StreamNotStarted));

    // Simulate start(): try_begin_start() + reset() opens queue for frame delivery.
    assert!(sync.try_begin_start());
    samples.reset();
    samples.push_sample(42, 1, 10_000, 1_000, None);
    let env = take_with_watchdog(&samples).expect("frame should be delivered after start/reset");
    assert_eq!(env.sample, 42);
    assert_eq!(env.sequence, 1);

    // Simulate failed ReadSample rollback: abort_start() + close() returns StreamNotStarted immediately.
    sync.abort_start();
    samples.close();
    assert!(!sync.is_running());
    let err = take_with_watchdog(&samples).unwrap_err();
    assert!(matches!(err, crate::error::CameraError::StreamNotStarted));
}

#[test]
fn normalize_stream_timestamp_skips_zero_and_anchors_first_positive_sample() {
    use crate::hal::ClockDomain;

    let mut ts_anchor: Option<(u64, u64)> = None;

    // Frame 1: zero stream timestamp falls back to host arrival without anchoring.
    let (ts1, dom1) = normalize_stream_timestamp(&mut ts_anchor, 0, 1_000);
    assert_eq!(ts1, 1_000);
    assert_eq!(dom1, ClockDomain::Unknown);
    assert_eq!(ts_anchor, None);

    // Frame 2: subsequent zero timestamp keeps advancing with host arrival (not frozen at 1_000).
    let (ts2, dom2) = normalize_stream_timestamp(&mut ts_anchor, 0, 2_000);
    assert_eq!(ts2, 2_000);
    assert_eq!(dom2, ClockDomain::Unknown);
    assert_eq!(ts_anchor, None);

    // Frame 3: first positive stream timestamp anchors without hour-long uptime jump.
    let (ts3, dom3) = normalize_stream_timestamp(&mut ts_anchor, 3_600_000_000, 3_000);
    assert_eq!(ts3, 3_000);
    assert_eq!(dom3, ClockDomain::StreamRelative);
    assert_eq!(ts_anchor, Some((3_600_000_000, 3_000)));

    // Frame 4: subsequent positive timestamp preserves stream-relative delta from anchor.
    let (ts4, dom4) = normalize_stream_timestamp(&mut ts_anchor, 3_600_033_333, 36_000);
    assert_eq!(ts4, 36_333);
    assert_eq!(dom4, ClockDomain::StreamRelative);
    assert_eq!(ts_anchor, Some((3_600_000_000, 3_000)));

    // Frame 5: isolated zero timestamp after anchoring falls back to host arrival / Unknown.
    let (ts5, dom5) = normalize_stream_timestamp(&mut ts_anchor, 0, 70_000);
    assert_eq!(ts5, 70_000);
    assert_eq!(dom5, ClockDomain::Unknown);
    assert_eq!(ts_anchor, Some((3_600_000_000, 3_000)));
}

// ─── Issue #73: Timed-Out prepare_shutdown & Deferred Teardown Tests ────────

#[test]
fn prepare_shutdown_reports_whether_callbacks_drained_before_timeout() {
    let sync: Arc<MsmfStreamSync<u32>> = Arc::new(MsmfStreamSync::new(None));
    let reader = Arc::new(42u32);
    sync.set_reader(&reader);
    sync.begin_start();

    // Idle stream drains immediately -> returns `true`.
    assert!(sync.prepare_shutdown_with_timeout(Duration::from_millis(20)));

    // Re-arm and hold a live `CallbackGuard` past the drain timeout -> returns `false`.
    sync.set_reader(&reader);
    sync.begin_start();
    let guard = sync
        .enter_read_sample()
        .expect("callback enters while running");
    assert_eq!(sync.active_callbacks(), 1);

    let drained = sync.prepare_shutdown_with_timeout(Duration::from_millis(15));
    assert!(
        !drained,
        "prepare_shutdown must report false when callbacks remain active after timeout"
    );
    assert_eq!(sync.active_callbacks(), 1);
    assert!(!sync.is_running());
    assert!(
        sync.enter_read_sample().is_none(),
        "new callbacks must be rejected after prepare_shutdown"
    );

    // Once the active callback exits, a subsequent prepare_shutdown succeeds immediately.
    drop(guard);
    assert!(sync.prepare_shutdown_with_timeout(Duration::from_millis(20)));
}

#[test]
fn defer_teardown_until_idle_preserves_resources_until_all_callbacks_exit_off_callback_thread() {
    let sync: Arc<MsmfStreamSync<u32>> = Arc::new(MsmfStreamSync::new(None));
    let reader = Arc::new(7u32);
    sync.set_reader(&reader);
    sync.begin_start();

    // Hold two concurrent callbacks on a simulated MF work queue thread.
    let (cb_ready_tx, cb_ready_rx) = std::sync::mpsc::channel();
    let (release_first_tx, release_first_rx) = std::sync::mpsc::channel();
    let (release_second_tx, release_second_rx) = std::sync::mpsc::channel();
    let sync_cb = Arc::clone(&sync);
    let cb_handle = std::thread::spawn(move || {
        let tid = std::thread::current().id();
        let g1 = sync_cb.enter_read_sample().expect("callback 1");
        let g2 = sync_cb.enter_read_sample().expect("callback 2");
        cb_ready_tx.send(tid).unwrap();
        release_first_rx.recv().unwrap();
        drop(g1);
        release_second_rx.recv().unwrap();
        drop(g2);
    });
    let callback_tid = cb_ready_rx.recv().unwrap();

    // Bounded prepare_shutdown times out because 2 callbacks are active.
    assert!(!sync.prepare_shutdown_with_timeout(Duration::from_millis(15)));

    let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let teardown_done = Arc::new((Mutex::new(None), Condvar::new()));

    struct OrderDrop {
        label: &'static str,
        events: Arc<Mutex<Vec<&'static str>>>,
    }
    impl Drop for OrderDrop {
        fn drop(&mut self) {
            self.events.lock().unwrap().push(self.label);
        }
    }

    let reader_guard = OrderDrop {
        label: "reader",
        events: Arc::clone(&events),
    };
    let source_guard = OrderDrop {
        label: "media_source",
        events: Arc::clone(&events),
    };

    let caller_tid = std::thread::current().id();
    let done_clone = Arc::clone(&teardown_done);
    defer_teardown_until_idle(
        Arc::clone(&sync),
        |s| s,
        (reader_guard, source_guard),
        move |(reader_guard, source_guard), _sync| {
            let tid = std::thread::current().id();
            let name = std::thread::current().name().map(str::to_string);
            drop(reader_guard);
            drop(source_guard);
            let (lock, cv) = &*done_clone;
            *lock.lock().unwrap() = Some((tid, name));
            cv.notify_all();
        },
    );

    // While both callbacks are active, neither reader nor media_source may be dropped.
    std::thread::sleep(Duration::from_millis(25));
    assert!(
        events.lock().unwrap().is_empty(),
        "resources must stay alive while 2 callbacks are active"
    );

    // Drop first callback (1 still active): resources must STILL stay alive.
    release_first_tx.send(()).unwrap();
    std::thread::sleep(Duration::from_millis(25));
    assert!(
        events.lock().unwrap().is_empty(),
        "resources must stay alive while 1 callback is still active"
    );

    // Drop second callback (active_callbacks -> 0): deferred teardown completes in strict order.
    release_second_tx.send(()).unwrap();
    cb_handle.join().expect("callback thread join");

    let (lock, cv) = &*teardown_done;
    let mut info = lock.lock().unwrap();
    while info.is_none() {
        info = cv.wait(info).unwrap();
    }
    let (cleanup_tid, cleanup_name) = info.take().unwrap();

    assert_eq!(&*events.lock().unwrap(), &["reader", "media_source"]);
    assert_ne!(
        cleanup_tid, callback_tid,
        "deferred teardown must not run on the MF callback thread"
    );
    assert_ne!(
        cleanup_tid, caller_tid,
        "deferred teardown must run asynchronously off the caller thread"
    );
    assert_eq!(cleanup_name.as_deref(), Some("rustcv-msmf-teardown"));
}

// ─── Scenario 9 (Issue #82): stop_with_flush Drain Timeout & Generation Guard ─

#[test]
fn stop_with_flush_timeout_keeps_stopping_until_stalled_callback_drains() {
    let sync: Arc<MsmfStreamSync<u32>> = Arc::new(MsmfStreamSync::new(None));
    let reader = Arc::new(7u32);
    sync.set_reader(&reader);

    assert!(sync.try_begin_start());
    let stalled_guard = sync
        .enter_read_sample()
        .expect("callback enters running stream");
    let stale_gen = stalled_guard.generation();
    assert!(sync.is_generation_active(stale_gen));
    assert!(sync.can_reissue_read_sample_for(stale_gen).is_some());

    // Simulate a stalled callback outliving the drain timeout during stop_with_flush.
    sync.stop_with_flush_with_drain_timeout(
        Duration::from_millis(15),
        Duration::from_millis(15),
        || false,
    );

    // Because `stalled_guard` is still active, `stopping` MUST remain true so a new
    // `start()` cannot launch a concurrent `ReadSample` loop.
    assert!(
        !sync.try_begin_start(),
        "try_begin_start must fail while a stalled callback from the prior run is still active"
    );
    assert!(
        !sync.is_generation_active(stale_gen),
        "stale generation must not be active after stop_with_flush"
    );
    assert!(
        sync.can_reissue_read_sample_for(stale_gen).is_none(),
        "stale callback must not be permitted to re-issue ReadSample"
    );
    assert!(
        !sync.mark_error_if_running_for(stale_gen),
        "stale callback must not disconnect stream after stop_with_flush"
    );

    // Once the stalled callback finally exits, `stopping` clears and a new run can start.
    drop(stalled_guard);
    assert_eq!(sync.active_callbacks(), 0);
    assert!(
        sync.try_begin_start(),
        "try_begin_start must succeed once the stalled callback has drained"
    );

    // Even after a new run starts, the old generation remains permanently invalidated.
    assert!(!sync.is_generation_active(stale_gen));
    assert!(sync.can_reissue_read_sample_for(stale_gen).is_none());
    assert!(!sync.mark_error_if_running_for(stale_gen));

    let fresh_guard = sync
        .enter_read_sample()
        .expect("new callback enters new run");
    assert_ne!(fresh_guard.generation(), stale_gen);
    assert!(sync.is_generation_active(fresh_guard.generation()));
    assert!(sync
        .can_reissue_read_sample_for(fresh_guard.generation())
        .is_some());
    drop(fresh_guard);
}

#[test]
fn prepare_shutdown_prevents_stalled_callback_drop_from_re_enabling_start() {
    let sync: Arc<MsmfStreamSync<u32>> = Arc::new(MsmfStreamSync::new(None));
    let reader = Arc::new(9u32);
    sync.set_reader(&reader);

    assert!(sync.try_begin_start());
    let stalled_guard = sync.enter_read_sample().expect("callback enters");

    sync.stop_with_flush_with_drain_timeout(
        Duration::from_millis(10),
        Duration::from_millis(10),
        || false,
    );
    assert!(!sync.try_begin_start());

    // Now enter permanent shutdown before the stalled callback exits.
    assert!(!sync.prepare_shutdown_with_timeout(Duration::from_millis(10)));
    drop(stalled_guard);

    // `prepare_shutdown` cleared `clear_stopping_when_idle`, so `stopping` stays true forever.
    assert!(
        !sync.try_begin_start(),
        "try_begin_start must remain false after prepare_shutdown even once callbacks drain"
    );
}
