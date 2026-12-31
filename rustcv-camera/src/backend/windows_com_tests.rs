use super::*;

use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

// ─── Thread-Local Simulated Windows COM Apartment State ──────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApartmentState {
    Unsubscribed,
    Mta(usize),
    Sta(usize),
}

thread_local! {
    static THREAD_APARTMENT: Cell<ApartmentState> = const { Cell::new(ApartmentState::Unsubscribed) };
}

#[derive(Debug, Default, Clone, Copy)]
struct ThreadComStats {
    co_init_calls: usize,
    co_uninit_calls: usize,
}

/// In-process mock implementing [`ComOps`] with faithful per-thread COM apartment rules
/// (`Unsubscribed`, `Mta(depth)`, `Sta(depth)`), global Media Foundation refcounting,
/// and deterministic error injection.
struct MockComRuntime {
    mf_refcount: Mutex<usize>,
    mf_startup_count: AtomicUsize,
    mf_shutdown_count: AtomicUsize,
    co_init_calls: AtomicUsize,
    co_init_owned_calls: AtomicUsize,
    co_init_sta_probes: AtomicUsize,
    co_uninit_calls: AtomicUsize,
    fail_co_init: AtomicBool,
    fail_mf_startup: AtomicBool,
    fail_actor_init: AtomicBool,
    per_thread_stats: Mutex<HashMap<ThreadId, ThreadComStats>>,
    co_uninit_underflows: AtomicUsize,
    mf_shutdown_underflows: AtomicUsize,
    mf_without_com_violations: AtomicUsize,
}

impl MockComRuntime {
    fn new() -> Self {
        Self {
            mf_refcount: Mutex::new(0),
            mf_startup_count: AtomicUsize::new(0),
            mf_shutdown_count: AtomicUsize::new(0),
            co_init_calls: AtomicUsize::new(0),
            co_init_owned_calls: AtomicUsize::new(0),
            co_init_sta_probes: AtomicUsize::new(0),
            co_uninit_calls: AtomicUsize::new(0),
            fail_co_init: AtomicBool::new(false),
            fail_mf_startup: AtomicBool::new(false),
            fail_actor_init: AtomicBool::new(false),
            per_thread_stats: Mutex::new(HashMap::new()),
            co_uninit_underflows: AtomicUsize::new(0),
            mf_shutdown_underflows: AtomicUsize::new(0),
            mf_without_com_violations: AtomicUsize::new(0),
        }
    }

    fn current_apartment() -> ApartmentState {
        THREAD_APARTMENT.with(Cell::get)
    }

    fn mf_refcount(&self) -> usize {
        *self
            .mf_refcount
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn thread_stats(&self, tid: ThreadId) -> ThreadComStats {
        self.per_thread_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&tid)
            .copied()
            .unwrap_or_default()
    }

    fn record_thread_init(&self, tid: ThreadId) {
        let mut map = self
            .per_thread_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.entry(tid).or_default().co_init_calls += 1;
    }

    fn record_thread_uninit(&self, tid: ThreadId) {
        let mut map = self
            .per_thread_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.entry(tid).or_default().co_uninit_calls += 1;
    }

    /// Simulates `CoInitializeEx(None, COINIT_APARTMENTTHREADED)`.
    /// Returns `Ok(true)` for `S_OK`, `Ok(false)` for `S_FALSE`, or `Err` for `RPC_E_CHANGED_MODE`.
    fn simulate_co_init_sta(&self) -> Result<bool> {
        THREAD_APARTMENT.with(|cell| match cell.get() {
            ApartmentState::Unsubscribed => {
                cell.set(ApartmentState::Sta(1));
                Ok(true)
            }
            ApartmentState::Sta(depth) => {
                cell.set(ApartmentState::Sta(depth + 1));
                Ok(false)
            }
            ApartmentState::Mta(_) => Err(CameraError::Io(std::io::Error::other(
                "RPC_E_CHANGED_MODE: thread already initialized as MTA",
            ))),
        })
    }

    /// Simulates external `CoInitializeEx(None, COINIT_MULTITHREADED)` before calling into `rustcv`.
    fn simulate_external_co_init_mta(&self) -> Result<bool> {
        THREAD_APARTMENT.with(|cell| match cell.get() {
            ApartmentState::Unsubscribed => {
                cell.set(ApartmentState::Mta(1));
                Ok(true)
            }
            ApartmentState::Mta(depth) => {
                cell.set(ApartmentState::Mta(depth + 1));
                Ok(false)
            }
            ApartmentState::Sta(_) => Err(CameraError::Io(std::io::Error::other(
                "RPC_E_CHANGED_MODE: thread already initialized as STA",
            ))),
        })
    }

    /// Simulates external `CoUninitialize()` matching a prior `simulate_co_init_*` call.
    fn simulate_external_co_uninit(&self) {
        THREAD_APARTMENT.with(|cell| match cell.get() {
            ApartmentState::Mta(depth @ 2..) => cell.set(ApartmentState::Mta(depth - 1)),
            ApartmentState::Mta(1) => cell.set(ApartmentState::Unsubscribed),
            ApartmentState::Sta(depth @ 2..) => cell.set(ApartmentState::Sta(depth - 1)),
            ApartmentState::Sta(1) => cell.set(ApartmentState::Unsubscribed),
            ApartmentState::Unsubscribed | ApartmentState::Mta(0) | ApartmentState::Sta(0) => {
                self.co_uninit_underflows.fetch_add(1, Ordering::SeqCst);
            }
        });
    }

    /// RAII guard for setting up an existing `Sta(1)` apartment on a test thread.
    fn enter_sta_guard(self: &Arc<Self>) -> TestApartmentGuard {
        let s_ok = self
            .simulate_co_init_sta()
            .expect("test thread must not already be MTA");
        assert!(s_ok, "expected S_OK entering fresh STA apartment");
        TestApartmentGuard {
            ops: Arc::clone(self),
        }
    }

    /// RAII guard for setting up an existing `Mta(1)` apartment on a test thread.
    fn enter_mta_guard(self: &Arc<Self>) -> TestApartmentGuard {
        let s_ok = self
            .simulate_external_co_init_mta()
            .expect("test thread must not already be STA");
        assert!(s_ok, "expected S_OK entering fresh MTA apartment");
        TestApartmentGuard {
            ops: Arc::clone(self),
        }
    }

    fn assert_no_violations(&self) {
        assert_eq!(
            self.co_uninit_underflows.load(Ordering::SeqCst),
            0,
            "CoUninitialize called on an uninitialized thread (underflow)"
        );
        assert_eq!(
            self.mf_shutdown_underflows.load(Ordering::SeqCst),
            0,
            "MFShutdown called when mf_refcount was already 0"
        );
        assert_eq!(
            self.mf_without_com_violations.load(Ordering::SeqCst),
            0,
            "MFStartup or MFShutdown called on a thread with Unsubscribed COM"
        );
    }
}

impl ComOps for MockComRuntime {
    fn co_init_mta(&self) -> ComInitStatus {
        let tid = thread::current().id();
        self.co_init_calls.fetch_add(1, Ordering::SeqCst);
        self.record_thread_init(tid);

        if self.fail_co_init.load(Ordering::SeqCst) {
            return ComInitStatus::Err(CameraError::Io(std::io::Error::other(
                "injected CoInitializeEx(COINIT_MULTITHREADED) failure",
            )));
        }

        THREAD_APARTMENT.with(|cell| match cell.get() {
            ApartmentState::Unsubscribed => {
                cell.set(ApartmentState::Mta(1));
                self.co_init_owned_calls.fetch_add(1, Ordering::SeqCst);
                ComInitStatus::Owned
            }
            ApartmentState::Mta(depth) => {
                cell.set(ApartmentState::Mta(depth + 1));
                self.co_init_owned_calls.fetch_add(1, Ordering::SeqCst);
                ComInitStatus::Owned
            }
            ApartmentState::Sta(_) => {
                self.co_init_sta_probes.fetch_add(1, Ordering::SeqCst);
                ComInitStatus::AlreadySta
            }
        })
    }

    fn co_uninit(&self) {
        let tid = thread::current().id();
        self.co_uninit_calls.fetch_add(1, Ordering::SeqCst);
        self.record_thread_uninit(tid);

        THREAD_APARTMENT.with(|cell| match cell.get() {
            ApartmentState::Mta(depth @ 2..) => cell.set(ApartmentState::Mta(depth - 1)),
            ApartmentState::Mta(1) => cell.set(ApartmentState::Unsubscribed),
            ApartmentState::Sta(depth @ 2..) => cell.set(ApartmentState::Sta(depth - 1)),
            ApartmentState::Sta(1) => cell.set(ApartmentState::Unsubscribed),
            ApartmentState::Unsubscribed | ApartmentState::Mta(0) | ApartmentState::Sta(0) => {
                self.co_uninit_underflows.fetch_add(1, Ordering::SeqCst);
            }
        });
    }

    fn mf_startup(&self) -> Result<()> {
        if Self::current_apartment() == ApartmentState::Unsubscribed {
            self.mf_without_com_violations
                .fetch_add(1, Ordering::SeqCst);
            return Err(CameraError::Io(std::io::Error::other(
                "MFStartup called without COM initialized",
            )));
        }
        if self.fail_mf_startup.load(Ordering::SeqCst) {
            return Err(CameraError::Io(std::io::Error::other(
                "injected MFStartup failure",
            )));
        }
        let mut guard = self
            .mf_refcount
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard += 1;
        self.mf_startup_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn mf_shutdown(&self) {
        if Self::current_apartment() == ApartmentState::Unsubscribed {
            self.mf_without_com_violations
                .fetch_add(1, Ordering::SeqCst);
        }
        let mut guard = self
            .mf_refcount
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == 0 {
            self.mf_shutdown_underflows.fetch_add(1, Ordering::SeqCst);
        } else {
            *guard -= 1;
        }
        self.mf_shutdown_count.fetch_add(1, Ordering::SeqCst);
    }
}

struct TestApartmentGuard {
    ops: Arc<MockComRuntime>,
}

impl Drop for TestApartmentGuard {
    fn drop(&mut self) {
        self.ops.simulate_external_co_uninit();
    }
}

// ─── !Send Mock COM State for MtaActor Soundness Tests ───────────────────────

#[derive(Default)]
struct ActorComTracker {
    init_count: AtomicUsize,
    start_count: AtomicUsize,
    sample_count: AtomicUsize,
    controls_count: AtomicUsize,
    stop_count: AtomicUsize,
    drop_count: AtomicUsize,
    thread_violations: AtomicUsize,
    apartment_violations: AtomicUsize,
    owner_thread_id: Mutex<Option<ThreadId>>,
}

impl ActorComTracker {
    fn owner_tid(&self) -> Option<ThreadId> {
        *self
            .owner_thread_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn assert_clean(&self) {
        assert_eq!(
            self.thread_violations.load(Ordering::SeqCst),
            0,
            "MockComHandle accessed or dropped from wrong thread"
        );
        assert_eq!(
            self.apartment_violations.load(Ordering::SeqCst),
            0,
            "MockComHandle initialized, accessed, or dropped outside active MTA apartment"
        );
    }
}

/// `!Send` and `!Sync` mock COM object container verifying strict single-MTA-thread affinity
/// across initialization, method execution, and `Drop`.
struct MockComHandle {
    owner_thread_id: ThreadId,
    started: bool,
    tracker: Arc<ActorComTracker>,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl MockComHandle {
    fn new(ops: &MockComRuntime, tracker: Arc<ActorComTracker>) -> Result<Self> {
        if !matches!(MockComRuntime::current_apartment(), ApartmentState::Mta(d) if d >= 1) {
            tracker.apartment_violations.fetch_add(1, Ordering::SeqCst);
            return Err(CameraError::Io(std::io::Error::other(
                "MockComHandle::new called without active MTA apartment",
            )));
        }

        if ops.fail_actor_init.load(Ordering::SeqCst) {
            return Err(CameraError::DeviceNotFound(
                "injected actor init failure".to_string(),
            ));
        }

        let tid = thread::current().id();
        *tracker
            .owner_thread_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tid);
        tracker.init_count.fetch_add(1, Ordering::SeqCst);

        Ok(Self {
            owner_thread_id: tid,
            started: false,
            tracker,
            _not_send_or_sync: PhantomData,
        })
    }

    fn verify_affinity(&self) {
        if thread::current().id() != self.owner_thread_id {
            self.tracker
                .thread_violations
                .fetch_add(1, Ordering::SeqCst);
        }
        if !matches!(MockComRuntime::current_apartment(), ApartmentState::Mta(d) if d >= 1) {
            self.tracker
                .apartment_violations
                .fetch_add(1, Ordering::SeqCst);
        }
    }

    fn start(&mut self) -> Result<()> {
        self.verify_affinity();
        self.started = true;
        self.tracker.start_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn copy_sample(&mut self, seq: u64) -> Result<Vec<u8>> {
        self.verify_affinity();
        if !self.started {
            return Err(CameraError::StreamNotStarted);
        }
        self.tracker.sample_count.fetch_add(1, Ordering::SeqCst);
        Ok(vec![(seq & 0xFF) as u8; 8])
    }

    fn controls(&mut self) -> Result<u32> {
        self.verify_affinity();
        self.tracker.controls_count.fetch_add(1, Ordering::SeqCst);
        Ok(42)
    }

    fn stop(&mut self) -> Result<()> {
        self.verify_affinity();
        self.started = false;
        self.tracker.stop_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

impl Drop for MockComHandle {
    fn drop(&mut self) {
        // Must still be on the exact MTA worker thread AND before ScopedCom drops (Mta(d >= 1)).
        self.verify_affinity();
        self.tracker.drop_count.fetch_add(1, Ordering::SeqCst);
    }
}

// ─── Scenario 1: No MTA Leak on Fresh Thread (list_devices -> STA init) ─────

#[test]
fn fresh_thread_run_in_mta_does_not_leak_mta_and_allows_sta_init() {
    let ops = Arc::new(MockComRuntime::new());
    let mf = Arc::new(MfRuntime::new());

    let ops_t = Arc::clone(&ops);
    let mf_t = Arc::clone(&mf);

    thread::spawn(move || {
        let fresh_tid = thread::current().id();
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );

        let devices = run_in_mta(Arc::clone(&ops_t), {
            let ops_inner = Arc::clone(&ops_t);
            let mf_inner = Arc::clone(&mf_t);
            move |com| {
                assert!(!com.is_sta());
                assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Mta(1));
                mf_inner.acquire_mf(&ops_inner, com)?;
                assert_eq!(ops_inner.mf_refcount(), 1);
                let out = vec!["USB Camera 0".to_string()];
                mf_inner.release_mf(&ops_inner);
                Ok(out)
            }
        })
        .expect("run_in_mta should succeed on fresh thread");

        assert_eq!(devices, vec!["USB Camera 0".to_string()]);
        assert_eq!(
            ops_t.co_init_calls.load(Ordering::SeqCst),
            1,
            "COM must not be double-initialized"
        );
        assert_eq!(
            ops_t.co_uninit_calls.load(Ordering::SeqCst),
            1,
            "COM must be uninitialized exactly once"
        );
        assert_eq!(ops_t.thread_stats(fresh_tid).co_init_calls, 1);
        assert_eq!(ops_t.thread_stats(fresh_tid).co_uninit_calls, 1);
        assert_eq!(ops_t.mf_startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.mf_shutdown_count.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.mf_refcount(), 0);
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed,
            "fresh thread must return to Unsubscribed after run_in_mta"
        );

        // Simulating CoInitializeEx(COINIT_APARTMENTTHREADED) on GUI main thread after list_devices().
        let s_ok = ops_t
            .simulate_co_init_sta()
            .expect("STA init after list_devices must not fail with RPC_E_CHANGED_MODE");
        assert!(
            s_ok,
            "expected S_OK when entering STA after clean run_in_mta"
        );
        assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Sta(1));
        ops_t.simulate_external_co_uninit();
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );
    })
    .join()
    .expect("fresh thread should not panic");

    ops.assert_no_violations();
}

// ─── Scenario 2: Caller Already on STA (winit / Tauri / Win32 GUI Thread) ───

#[test]
fn sta_caller_dispatches_to_mta_helper_and_preserves_caller_sta() {
    let ops = Arc::new(MockComRuntime::new());
    let mf = Arc::new(MfRuntime::new());

    let ops_t = Arc::clone(&ops);
    let mf_t = Arc::clone(&mf);

    thread::spawn(move || {
        let _sta_guard = ops_t.enter_sta_guard();
        let caller_tid = thread::current().id();
        assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Sta(1));

        let (worker_tid, worker_apt) = run_in_mta(Arc::clone(&ops_t), {
            let ops_inner = Arc::clone(&ops_t);
            let mf_inner = Arc::clone(&mf_t);
            move |com| {
                assert!(!com.is_sta(), "helper thread must be MTA, never STA");
                let tid = thread::current().id();
                let apt = MockComRuntime::current_apartment();
                mf_inner.acquire_mf(&ops_inner, com)?;
                assert_eq!(ops_inner.mf_refcount(), 1);
                mf_inner.release_mf(&ops_inner);
                Ok((tid, apt))
            }
        })
        .expect("run_in_mta from STA thread should succeed via MTA helper");

        assert_ne!(
            worker_tid, caller_tid,
            "STA caller must dispatch closure onto a dedicated MTA helper thread"
        );
        assert_eq!(worker_apt, ApartmentState::Mta(1));
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Sta(1),
            "caller thread STA apartment and depth must remain untouched"
        );

        let caller_stats = ops_t.thread_stats(caller_tid);
        assert_eq!(
            caller_stats.co_uninit_calls, 0,
            "co_uninit must NEVER be called on the STA caller thread"
        );

        let worker_stats = ops_t.thread_stats(worker_tid);
        assert_eq!(worker_stats.co_init_calls, 1);
        assert_eq!(worker_stats.co_uninit_calls, 1);

        assert_eq!(ops_t.mf_startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.mf_shutdown_count.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.mf_refcount(), 0);
    })
    .join()
    .expect("STA caller thread should not panic");

    ops.assert_no_violations();
}

// ─── Scenario 3: Caller Already on MTA (S_FALSE Balance) ────────────────────

#[test]
fn existing_mta_caller_balances_s_false_increment_without_underflow() {
    let ops = Arc::new(MockComRuntime::new());
    let mf = Arc::new(MfRuntime::new());

    let ops_t = Arc::clone(&ops);
    let mf_t = Arc::clone(&mf);

    thread::spawn(move || {
        let _mta_guard = ops_t.enter_mta_guard();
        let caller_tid = thread::current().id();
        assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Mta(1));

        let (exec_tid, exec_apt) = run_in_mta(Arc::clone(&ops_t), {
            let ops_inner = Arc::clone(&ops_t);
            let mf_inner = Arc::clone(&mf_t);
            move |com| {
                assert!(!com.is_sta());
                let tid = thread::current().id();
                let apt = MockComRuntime::current_apartment();
                mf_inner.acquire_mf(&ops_inner, com)?;
                assert_eq!(ops_inner.mf_refcount(), 1);
                mf_inner.release_mf(&ops_inner);
                Ok((tid, apt))
            }
        })
        .expect("run_in_mta on existing MTA thread should succeed");

        assert_eq!(
            exec_tid, caller_tid,
            "MTA caller should execute directly without spawning helper thread"
        );
        assert_eq!(
            exec_apt,
            ApartmentState::Mta(2),
            "ScopedCom must increment Mta(1) -> Mta(2) on S_FALSE"
        );
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Mta(1),
            "ScopedCom drop must restore Mta(2) -> Mta(1)"
        );
        assert_eq!(ops_t.co_init_calls.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.co_uninit_calls.load(Ordering::SeqCst), 1);

        // Nested ScopedCom guards also balance cleanly: Mta(1) -> Mta(2) -> Mta(3) -> Mta(2) -> Mta(1).
        {
            let g1 = ScopedCom::acquire(&*ops_t).expect("nested acquire 1");
            assert!(!g1.is_sta());
            assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Mta(2));
            {
                let g2 = ScopedCom::acquire(&*ops_t).expect("nested acquire 2");
                assert!(!g2.is_sta());
                assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Mta(3));
            }
            assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Mta(2));
        }
        assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Mta(1));
    })
    .join()
    .expect("MTA caller thread should not panic");

    ops.assert_no_violations();
}

// ─── Scenario 4: Error & Failure Paths ───────────────────────────────────────

#[test]
fn error_co_init_mta_failure_skips_mf_startup_and_co_uninit() {
    let ops = Arc::new(MockComRuntime::new());
    let mf = MfRuntime::new();
    ops.fail_co_init.store(true, Ordering::SeqCst);

    let ops_t = Arc::clone(&ops);
    thread::spawn(move || {
        assert!(ScopedCom::acquire(&*ops_t).is_err());
        assert_eq!(ops_t.co_uninit_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ops_t.mf_startup_count.load(Ordering::SeqCst), 0);
        assert_eq!(ops_t.mf_shutdown_count.load(Ordering::SeqCst), 0);
        assert_eq!(ops_t.mf_refcount(), 0);
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );

        let res = run_in_mta(Arc::clone(&ops_t), |com| mf.acquire_mf(&ops_t, com));
        assert!(res.is_err());
        assert_eq!(ops_t.co_uninit_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ops_t.mf_startup_count.load(Ordering::SeqCst), 0);
        assert_eq!(ops_t.mf_refcount(), 0);
    })
    .join()
    .expect("co_init failure thread should not panic");

    ops.assert_no_violations();
}

#[test]
fn error_mf_startup_failure_still_drops_scoped_com_and_recovers() {
    let ops = Arc::new(MockComRuntime::new());
    let mf = Arc::new(MfRuntime::new());
    ops.fail_mf_startup.store(true, Ordering::SeqCst);

    let ops_t = Arc::clone(&ops);
    let mf_t = Arc::clone(&mf);
    thread::spawn(move || {
        let res = run_in_mta(Arc::clone(&ops_t), {
            let ops_inner = Arc::clone(&ops_t);
            let mf_inner = Arc::clone(&mf_t);
            move |com| mf_inner.acquire_mf(&ops_inner, com)
        });
        assert!(res.is_err());
        assert_eq!(ops_t.co_init_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            ops_t.co_uninit_calls.load(Ordering::SeqCst),
            1,
            "ScopedCom must still call co_uninit when mf_startup fails"
        );
        assert_eq!(ops_t.mf_refcount(), 0);
        assert_eq!(ops_t.mf_startup_count.load(Ordering::SeqCst), 0);
        assert_eq!(ops_t.mf_shutdown_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );

        // Subsequent acquire_mf after transient failure must succeed cleanly (no stale refcount).
        ops_t.fail_mf_startup.store(false, Ordering::SeqCst);
        run_in_mta(Arc::clone(&ops_t), {
            let ops_inner = Arc::clone(&ops_t);
            let mf_inner = Arc::clone(&mf_t);
            move |com| {
                mf_inner.acquire_mf(&ops_inner, com)?;
                assert_eq!(ops_inner.mf_refcount(), 1);
                mf_inner.release_mf(&ops_inner);
                Ok(())
            }
        })
        .expect("recovery after mf_startup failure must succeed");

        assert_eq!(ops_t.mf_startup_count.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.mf_shutdown_count.load(Ordering::SeqCst), 1);
        assert_eq!(ops_t.mf_refcount(), 0);
    })
    .join()
    .expect("mf_startup failure thread should not panic");

    ops.assert_no_violations();
}

#[test]
fn error_mta_actor_spawn_init_failure_cleans_up_scoped_com() {
    for start_on_sta in [false, true] {
        let ops = Arc::new(MockComRuntime::new());
        ops.fail_actor_init.store(true, Ordering::SeqCst);
        let tracker = Arc::new(ActorComTracker::default());

        let ops_t = Arc::clone(&ops);
        let tracker_t = Arc::clone(&tracker);
        thread::spawn(move || {
            let _sta_guard = if start_on_sta {
                Some(ops_t.enter_sta_guard())
            } else {
                None
            };
            let expected_apt = if start_on_sta {
                ApartmentState::Sta(1)
            } else {
                ApartmentState::Unsubscribed
            };
            let caller_tid = thread::current().id();

            let ops_init = Arc::clone(&ops_t);
            let tr_init = Arc::clone(&tracker_t);
            let res: Result<MtaActor<MockComHandle>> =
                MtaActor::spawn(Arc::clone(&ops_t), move || {
                    MockComHandle::new(&ops_init, tr_init)
                });
            assert!(res.is_err(), "MtaActor::spawn must return init error");

            assert_eq!(MockComRuntime::current_apartment(), expected_apt);
            assert_eq!(ops_t.thread_stats(caller_tid).co_init_calls, 0);
            assert_eq!(ops_t.thread_stats(caller_tid).co_uninit_calls, 0);
            assert_eq!(ops_t.co_init_calls.load(Ordering::SeqCst), 1);
            assert_eq!(
                ops_t.co_uninit_calls.load(Ordering::SeqCst),
                1,
                "worker thread must drop ScopedCom and call co_uninit on init failure"
            );
            assert_eq!(tracker_t.init_count.load(Ordering::SeqCst), 0);
            assert_eq!(tracker_t.drop_count.load(Ordering::SeqCst), 0);
        })
        .join()
        .expect("actor init failure thread should not panic");

        tracker.assert_clean();
        ops.assert_no_violations();
    }
}

#[test]
fn mf_runtime_refcount_balances_and_arbitrary_thread_release_does_not_leak() {
    let ops = Arc::new(MockComRuntime::new());
    let mf = Arc::new(MfRuntime::new());

    // Acquire two MF references inside MTA scopes, releasing only one before exiting.
    let ops_1 = Arc::clone(&ops);
    let mf_1 = Arc::clone(&mf);
    thread::spawn(move || {
        run_in_mta(Arc::clone(&ops_1), {
            let ops_a = Arc::clone(&ops_1);
            let mf_a = Arc::clone(&mf_1);
            move |com| {
                mf_a.acquire_mf(&ops_a, com)?;
                mf_a.acquire_mf(&ops_a, com)?;
                assert_eq!(ops_a.mf_refcount(), 1);
                mf_a.release_mf(&ops_a);
                // Second reference still held: MF must remain started.
                assert_eq!(ops_a.mf_refcount(), 1);
                assert_eq!(ops_a.mf_shutdown_count.load(Ordering::SeqCst), 0);
                Ok(())
            }
        })
        .expect("first run_in_mta succeeds");
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );
    })
    .join()
    .expect("acquiring thread join");

    assert_eq!(ops.mf_startup_count.load(Ordering::SeqCst), 1);
    assert_eq!(ops.mf_shutdown_count.load(Ordering::SeqCst), 0);
    assert_eq!(ops.mf_refcount(), 1);

    // Simulate MfSessionToken::drop releasing the final reference on an arbitrary fresh thread.
    let ops_2 = Arc::clone(&ops);
    let mf_2 = Arc::clone(&mf);
    thread::spawn(move || {
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );
        mf_2.release_mf(&ops_2);
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed,
            "release_mf on arbitrary thread must not leak COM apartment"
        );
    })
    .join()
    .expect("arbitrary release thread join");

    assert_eq!(ops.mf_refcount(), 0);
    assert_eq!(ops.mf_startup_count.load(Ordering::SeqCst), 1);
    assert_eq!(ops.mf_shutdown_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        ops.co_init_calls.load(Ordering::SeqCst),
        ops.co_uninit_calls.load(Ordering::SeqCst)
    );
    ops.assert_no_violations();
}

// ─── Scenario 5: MtaActor Send Soundness Across STA & Fresh Threads ──────────

#[test]
fn mta_actor_send_soundness_across_sta_uninitialized_and_fresh_threads() {
    fn assert_send<T: Send>() {}
    assert_send::<MtaActor<MockComHandle>>();

    let ops = Arc::new(MockComRuntime::new());
    let tracker = Arc::new(ActorComTracker::default());

    let (to_b_tx, to_b_rx) = mpsc::channel::<MtaActor<MockComHandle>>();
    let (to_c_tx, to_c_rx) = mpsc::channel::<MtaActor<MockComHandle>>();

    // Thread A: STA(1) GUI main thread spawns MtaActor and sends it to Thread B.
    let ops_a = Arc::clone(&ops);
    let tracker_a = Arc::clone(&tracker);
    let thread_a = thread::spawn(move || {
        let _sta_guard = ops_a.enter_sta_guard();
        let tid_a = thread::current().id();
        assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Sta(1));

        let ops_init = Arc::clone(&ops_a);
        let tr_init = Arc::clone(&tracker_a);
        let actor = MtaActor::spawn(Arc::clone(&ops_a), move || {
            MockComHandle::new(&ops_init, tr_init)
        })
        .expect("MtaActor::spawn from STA(1) thread must succeed");

        assert_eq!(MockComRuntime::current_apartment(), ApartmentState::Sta(1));
        assert_eq!(ops_a.thread_stats(tid_a).co_init_calls, 0);
        assert_eq!(ops_a.thread_stats(tid_a).co_uninit_calls, 0);

        to_b_tx.send(actor).expect("send actor A -> B");
        tid_a
    });

    // Thread B: Uninitialized thread receives MtaActor, runs start/copy_sample/controls/stop, sends to C.
    let ops_b = Arc::clone(&ops);
    let thread_b = thread::spawn(move || {
        let tid_b = thread::current().id();
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );

        let actor = to_b_rx.recv().expect("receive actor on Thread B");

        actor
            .exec(|h| h.start())
            .expect("exec start")
            .expect("handle start");
        for seq in 1..=5 {
            let buf = actor
                .exec(move |h| h.copy_sample(seq))
                .expect("exec copy_sample")
                .expect("handle copy_sample");
            assert_eq!(buf, vec![(seq & 0xFF) as u8; 8]);
        }
        let ctrl_val = actor
            .exec(|h| h.controls())
            .expect("exec controls")
            .expect("handle controls");
        assert_eq!(ctrl_val, 42);
        actor
            .exec(|h| h.stop())
            .expect("exec stop")
            .expect("handle stop");

        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );
        assert_eq!(ops_b.thread_stats(tid_b).co_init_calls, 0);
        assert_eq!(ops_b.thread_stats(tid_b).co_uninit_calls, 0);

        to_c_tx.send(actor).expect("send actor B -> C");
        tid_b
    });

    // Thread C: Brand-new uninitialized thread receives MtaActor, queries controls, and drops it.
    let ops_c = Arc::clone(&ops);
    let tracker_c = Arc::clone(&tracker);
    let thread_c = thread::spawn(move || {
        let tid_c = thread::current().id();
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );

        let actor = to_c_rx.recv().expect("receive actor on Thread C");
        let ctrl_val = actor
            .exec(|h| h.controls())
            .expect("exec controls on C")
            .expect("handle controls on C");
        assert_eq!(ctrl_val, 42);

        drop(actor);

        assert_eq!(
            tracker_c.drop_count.load(Ordering::SeqCst),
            1,
            "MtaActor::drop must synchronously join worker and drop MockComHandle"
        );
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );
        assert_eq!(ops_c.thread_stats(tid_c).co_init_calls, 0);
        assert_eq!(ops_c.thread_stats(tid_c).co_uninit_calls, 0);
        tid_c
    });

    let tid_a = thread_a.join().expect("Thread A join");
    let tid_b = thread_b.join().expect("Thread B join");
    let tid_c = thread_c.join().expect("Thread C join");

    let owner_tid = tracker.owner_tid().expect("owner_thread_id recorded");
    assert_ne!(owner_tid, tid_a);
    assert_ne!(owner_tid, tid_b);
    assert_ne!(owner_tid, tid_c);

    assert_eq!(tracker.init_count.load(Ordering::SeqCst), 1);
    assert_eq!(tracker.start_count.load(Ordering::SeqCst), 1);
    assert_eq!(tracker.sample_count.load(Ordering::SeqCst), 5);
    assert_eq!(tracker.controls_count.load(Ordering::SeqCst), 2);
    assert_eq!(tracker.stop_count.load(Ordering::SeqCst), 1);
    assert_eq!(tracker.drop_count.load(Ordering::SeqCst), 1);
    tracker.assert_clean();

    let owner_stats = ops.thread_stats(owner_tid);
    assert_eq!(owner_stats.co_init_calls, 1);
    assert_eq!(owner_stats.co_uninit_calls, 1);
    assert_eq!(ops.co_init_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ops.co_uninit_calls.load(Ordering::SeqCst), 1);
    ops.assert_no_violations();
}

// ─── Scenario 6: Multi-Threaded Concurrent Stress Test (100+ Cycles) ─────────

#[test]
fn concurrent_stress_mixed_apartments_run_in_mta_and_mta_actor() {
    const WORKER_THREADS: usize = 9;
    const CYCLES_PER_THREAD: usize = 15; // 135 total run_in_mta + MtaActor cycles

    let ops = Arc::new(MockComRuntime::new());
    let mf = Arc::new(MfRuntime::new());
    let tracker = Arc::new(ActorComTracker::default());
    let barrier = Arc::new(Barrier::new(WORKER_THREADS));

    // Dedicated cross-thread drop consumer exercising Send across threads under load.
    let (drop_tx, drop_rx) = mpsc::channel::<Option<MtaActor<MockComHandle>>>();
    let ops_consumer = Arc::clone(&ops);
    let consumer = thread::spawn(move || {
        let consumer_tid = thread::current().id();
        while let Ok(Some(actor)) = drop_rx.recv() {
            let val = actor
                .exec(|h| h.controls())
                .expect("consumer exec controls")
                .expect("consumer handle controls");
            assert_eq!(val, 42);
            drop(actor);
        }
        assert_eq!(
            MockComRuntime::current_apartment(),
            ApartmentState::Unsubscribed
        );
        assert_eq!(ops_consumer.thread_stats(consumer_tid).co_init_calls, 0);
        assert_eq!(ops_consumer.thread_stats(consumer_tid).co_uninit_calls, 0);
    });

    let mut workers = Vec::with_capacity(WORKER_THREADS);
    for worker_idx in 0..WORKER_THREADS {
        let ops_w = Arc::clone(&ops);
        let mf_w = Arc::clone(&mf);
        let tracker_w = Arc::clone(&tracker);
        let barrier_w = Arc::clone(&barrier);
        let drop_tx_w = drop_tx.clone();

        workers.push(thread::spawn(move || {
            let (initial_apt, _guard) = match worker_idx % 3 {
                0 => (ApartmentState::Unsubscribed, None),
                1 => (ApartmentState::Sta(1), Some(ops_w.enter_sta_guard())),
                _ => (ApartmentState::Mta(1), Some(ops_w.enter_mta_guard())),
            };
            assert_eq!(MockComRuntime::current_apartment(), initial_apt);

            barrier_w.wait();

            for cycle in 0..CYCLES_PER_THREAD {
                // 1. run_in_mta + acquire_mf / release_mf
                run_in_mta(Arc::clone(&ops_w), {
                    let ops_inner = Arc::clone(&ops_w);
                    let mf_inner = Arc::clone(&mf_w);
                    move |com| {
                        assert!(!com.is_sta());
                        assert!(matches!(
                            MockComRuntime::current_apartment(),
                            ApartmentState::Mta(d) if d >= 1
                        ));
                        mf_inner.acquire_mf(&ops_inner, com)?;
                        if cycle % 5 == 0 {
                            thread::sleep(Duration::from_micros(50));
                        }
                        mf_inner.release_mf(&ops_inner);
                        Ok(())
                    }
                })
                .expect("stress run_in_mta must succeed");

                assert_eq!(MockComRuntime::current_apartment(), initial_apt);

                // 2. MtaActor spawn / exec / cross-thread move / drop
                let ops_init = Arc::clone(&ops_w);
                let tr_init = Arc::clone(&tracker_w);
                let actor = MtaActor::spawn(Arc::clone(&ops_w), move || {
                    MockComHandle::new(&ops_init, tr_init)
                })
                .expect("stress MtaActor::spawn must succeed");

                actor
                    .exec(|h| h.start())
                    .expect("exec start")
                    .expect("handle start");
                let sample = actor
                    .exec(move |h| h.copy_sample(cycle as u64))
                    .expect("exec copy_sample")
                    .expect("handle copy_sample");
                assert_eq!(sample.len(), 8);
                actor
                    .exec(|h| h.stop())
                    .expect("exec stop")
                    .expect("handle stop");

                match cycle % 2 {
                    0 => drop(actor),
                    _ => drop_tx_w.send(Some(actor)).expect("send actor to consumer"),
                }

                assert_eq!(MockComRuntime::current_apartment(), initial_apt);
            }
        }));
    }

    drop(drop_tx);
    for w in workers {
        w.join().expect("stress worker thread panicked");
    }
    consumer.join().expect("stress consumer thread panicked");

    let total_cycles = WORKER_THREADS * CYCLES_PER_THREAD;
    assert_eq!(tracker.init_count.load(Ordering::SeqCst), total_cycles);
    assert_eq!(tracker.start_count.load(Ordering::SeqCst), total_cycles);
    assert_eq!(tracker.sample_count.load(Ordering::SeqCst), total_cycles);
    assert_eq!(tracker.stop_count.load(Ordering::SeqCst), total_cycles);
    assert_eq!(tracker.drop_count.load(Ordering::SeqCst), total_cycles);
    tracker.assert_clean();

    assert_eq!(ops.mf_refcount(), 0, "mf_refcount must be 0 after stress");
    let startups = ops.mf_startup_count.load(Ordering::SeqCst);
    let shutdowns = ops.mf_shutdown_count.load(Ordering::SeqCst);
    assert!(startups >= 1, "at least one MFStartup must have occurred");
    assert_eq!(startups, shutdowns, "MFStartup and MFShutdown must balance");
    let sta_workers = WORKER_THREADS / 3;
    assert_eq!(
        ops.co_init_sta_probes.load(Ordering::SeqCst),
        sta_workers * CYCLES_PER_THREAD,
        "each STA run_in_mta should record one AlreadySta probe without co_uninit"
    );
    assert_eq!(
        ops.co_init_owned_calls.load(Ordering::SeqCst),
        ops.co_uninit_calls.load(Ordering::SeqCst),
        "all Owned ComOps co_init_mta / co_uninit calls must balance 1:1"
    );
    ops.assert_no_violations();
}

// ─── Issue #74: CoTaskMem UTF-16 FFI Decoding & RAII Guard Tests ────────────

#[test]
fn cotaskmem_utf16_rejects_null_pointer_without_free_or_ub() {
    for len in [0u32, 1, 5, u32::MAX] {
        let mut freed = 0usize;
        // SAFETY: Null pointer is rejected before any slice construction or dereference.
        let s = unsafe {
            decode_cotaskmem_utf16(std::ptr::null_mut(), len, |_| {
                freed += 1;
            })
        };
        assert!(s.is_empty(), "null ptr with len={len} must yield empty");
        assert_eq!(freed, 0, "null ptr must never invoke free_fn");
    }
}

#[test]
fn cotaskmem_utf16_zero_length_non_null_frees_without_dereference() {
    let mut unit: u16 = 0x1234;
    let expected_ptr = &mut unit as *mut u16;
    let mut freed_ptr: Option<*mut u16> = None;

    // SAFETY: `len == 0` returns early before constructing a slice; `free_fn` only records ptr.
    let s = unsafe {
        decode_cotaskmem_utf16(expected_ptr, 0, |p| {
            freed_ptr = Some(p);
        })
    };
    assert!(s.is_empty());
    assert_eq!(
        freed_ptr,
        Some(expected_ptr),
        "non-null zero-length buffer must still be freed"
    );
}

#[test]
fn cotaskmem_utf16_rejects_unaligned_pointer_without_dereference() {
    let mut raw = [0u8; 8];
    // Offset by 1 byte to guarantee odd alignment (violates align_of::<u16>() == 2).
    let unaligned = unsafe { raw.as_mut_ptr().add(1).cast::<u16>() };
    assert!(!unaligned.is_aligned());

    let mut freed = 0usize;
    // SAFETY: Unaligned pointer is rejected before any slice construction or dereference.
    let s = unsafe {
        decode_cotaskmem_utf16(unaligned, 3, |_| {
            freed += 1;
        })
    };
    assert!(s.is_empty());
    assert_eq!(
        freed, 0,
        "unaligned pointer cannot be a valid CoTaskMemAlloc allocation and must not be freed"
    );
}

#[test]
fn cotaskmem_utf16_validates_byte_length_against_32bit_and_host_isize_max() {
    // 32-bit `isize::MAX` = 0x7FFF_FFFF -> max u16 count is 0x3FFF_FFFF (2_147_483_646 bytes).
    let max_32bit = i32::MAX as usize;
    assert_eq!(validate_utf16_slice_len(0, max_32bit), Some(0));
    assert_eq!(
        validate_utf16_slice_len(0x3FFF_FFFF, max_32bit),
        Some(0x3FFF_FFFF)
    );
    assert_eq!(validate_utf16_slice_len(0x4000_0000, max_32bit), None);
    assert_eq!(validate_utf16_slice_len(u32::MAX, max_32bit), None);

    // Oversized length must return empty without dereferencing and must still free `ptr`.
    let mut dummy: u16 = 0;
    let expected_ptr = &mut dummy as *mut u16;
    let mut freed = 0usize;
    // SAFETY: `0x4000_0000 * 2 > i32::MAX`, so the function returns before `from_raw_parts`.
    let s = unsafe {
        decode_cotaskmem_utf16_with_max_bytes(expected_ptr, 0x4000_0000, max_32bit, |p| {
            assert_eq!(p, expected_ptr);
            freed += 1;
        })
    };
    assert!(s.is_empty());
    assert_eq!(freed, 1);
}

#[test]
fn cotaskmem_utf16_trims_trailing_embedded_and_leading_nuls() {
    let cases: [(&[u16], &str); 3] = [
        // Trailing NUL included in `pcchLength`.
        (&[b'C' as u16, b'a' as u16, b'm' as u16, 0], "Cam"),
        // Embedded NUL stops decoding early.
        (
            &[
                b'U' as u16,
                b'S' as u16,
                b'B' as u16,
                0,
                b'X' as u16,
                b'Y' as u16,
            ],
            "USB",
        ),
        // Leading NUL yields empty string.
        (&[0, b'A' as u16, b'B' as u16], ""),
    ];

    for (units, expected) in cases {
        let mut buf = units.to_vec();
        let mut freed = 0usize;
        // SAFETY: `buf` holds `buf.len()` initialized `u16` elements for the call duration.
        let decoded = unsafe {
            decode_cotaskmem_utf16(buf.as_mut_ptr(), buf.len() as u32, |_| {
                freed += 1;
            })
        };
        assert_eq!(decoded, expected);
        assert_eq!(freed, 1);
    }
}

#[test]
fn cotaskmem_utf16_decodes_ascii_cjk_surrogate_pairs_and_lone_surrogates() {
    // Valid ASCII, CJK, and emoji (UTF-16 surrogate pair).
    for text in ["HD Pro Webcam C920", "高清摄像头 📷"] {
        let mut buf: Vec<u16> = text.encode_utf16().collect();
        let mut freed = 0usize;
        // SAFETY: `buf` holds valid initialized UTF-16 code units.
        let decoded = unsafe {
            decode_cotaskmem_utf16(buf.as_mut_ptr(), buf.len() as u32, |_| {
                freed += 1;
            })
        };
        assert_eq!(decoded, text);
        assert_eq!(freed, 1);
    }

    // Lone high surrogate must decode lossily to U+FFFD without panicking.
    let mut lone = vec![0xD800u16, b'A' as u16];
    let mut freed = 0usize;
    // SAFETY: `lone` holds 2 initialized `u16` code units.
    let decoded = unsafe {
        decode_cotaskmem_utf16(lone.as_mut_ptr(), lone.len() as u32, |_| {
            freed += 1;
        })
    };
    assert_eq!(decoded, "\u{FFFD}A");
    assert_eq!(freed, 1);
}

#[test]
fn cotaskmem_guard_frees_on_unwind_and_ignores_null() {
    let freed_count = Arc::new(AtomicUsize::new(0));
    let mut val: u16 = 7;
    let ptr = &mut val as *mut u16;

    // Unwind with non-null pointer must still execute `free_fn` exactly once.
    let freed_clone = Arc::clone(&freed_count);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = CoTaskMemGuard::new(ptr, move |p| {
            assert_eq!(p, ptr);
            freed_clone.fetch_add(1, Ordering::SeqCst);
        });
        panic!("simulated OOM during String::from_utf16_lossy");
    }));
    assert!(res.is_err());
    assert_eq!(freed_count.load(Ordering::SeqCst), 1);

    // Null pointer must never call `free_fn` on normal drop or unwind.
    let freed_null = Arc::new(AtomicUsize::new(0));
    let freed_null_clone = Arc::clone(&freed_null);
    let res_null = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = CoTaskMemGuard::new(std::ptr::null_mut::<u16>(), move |_| {
            freed_null_clone.fetch_add(1, Ordering::SeqCst);
        });
        panic!("simulated unwind with null guard");
    }));
    assert!(res_null.is_err());
    assert_eq!(freed_null.load(Ordering::SeqCst), 0);
}

// ─── Issue #72: Deferred Non-MF-Thread MFShutdown & Serialization Tests ─────

struct DeferredShutdownOps {
    co_inits: AtomicUsize,
    co_uninits: AtomicUsize,
    mf_startups: AtomicUsize,
    mf_shutdowns: AtomicUsize,
    shutdown_thread_id: Mutex<Option<thread::ThreadId>>,
    shutdown_thread_name: Mutex<Option<String>>,
    /// Optional barrier/gate to pause inside `mf_shutdown()` and verify non-blocking caller
    /// return plus `acquire_mf()` serialization behind in-flight shutdown.
    shutdown_entered: (Mutex<bool>, std::sync::Condvar),
    allow_shutdown_finish: (Mutex<bool>, std::sync::Condvar),
    fail_startup_with_panic: AtomicBool,
    fail_shutdown_with_panic: AtomicBool,
}

impl DeferredShutdownOps {
    fn new(block_shutdown: bool) -> Arc<Self> {
        Arc::new(Self {
            co_inits: AtomicUsize::new(0),
            co_uninits: AtomicUsize::new(0),
            mf_startups: AtomicUsize::new(0),
            mf_shutdowns: AtomicUsize::new(0),
            shutdown_thread_id: Mutex::new(None),
            shutdown_thread_name: Mutex::new(None),
            shutdown_entered: (Mutex::new(false), std::sync::Condvar::new()),
            allow_shutdown_finish: (Mutex::new(!block_shutdown), std::sync::Condvar::new()),
            fail_startup_with_panic: AtomicBool::new(false),
            fail_shutdown_with_panic: AtomicBool::new(false),
        })
    }

    fn wait_shutdown_entered(&self) {
        let (lock, cv) = &self.shutdown_entered;
        let mut entered = lock.lock().unwrap();
        while !*entered {
            entered = cv.wait(entered).unwrap();
        }
    }

    fn release_shutdown(&self) {
        let (lock, cv) = &self.allow_shutdown_finish;
        let mut allowed = lock.lock().unwrap();
        *allowed = true;
        cv.notify_all();
    }
}

impl ComOps for DeferredShutdownOps {
    fn co_init_mta(&self) -> ComInitStatus {
        self.co_inits.fetch_add(1, Ordering::SeqCst);
        ComInitStatus::Owned
    }

    fn co_uninit(&self) {
        self.co_uninits.fetch_add(1, Ordering::SeqCst);
    }

    fn mf_startup(&self) -> Result<()> {
        if self.fail_startup_with_panic.swap(false, Ordering::SeqCst) {
            panic!("simulated MFStartup panic");
        }
        self.mf_startups.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn mf_shutdown(&self) {
        *self.shutdown_thread_id.lock().unwrap() = Some(thread::current().id());
        *self.shutdown_thread_name.lock().unwrap() = thread::current().name().map(str::to_string);
        {
            let (lock, cv) = &self.shutdown_entered;
            let mut entered = lock.lock().unwrap();
            *entered = true;
            cv.notify_all();
        }
        {
            let (lock, cv) = &self.allow_shutdown_finish;
            let mut allowed = lock.lock().unwrap();
            while !*allowed {
                allowed = cv.wait(allowed).unwrap();
            }
        }
        if self.fail_shutdown_with_panic.swap(false, Ordering::SeqCst) {
            panic!("simulated MFShutdown panic");
        }
        self.mf_shutdowns.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn release_mf_deferred_runs_shutdown_off_callback_thread_and_serializes_next_acquire() {
    use crate::backend::windows_sync::MfSessionToken;

    let ops = DeferredShutdownOps::new(true);
    let mf = Arc::new(MfRuntime::<DeferredShutdownOps>::new());

    // Acquire MF on an actor-like thread and wrap release in MfSessionToken.
    let com = ScopedCom::acquire(&*ops).unwrap();
    mf.acquire_mf(&ops, &com).unwrap();
    drop(com);

    let mf_for_token = Arc::clone(&mf);
    let ops_for_token = Arc::clone(&ops);
    let token = Arc::new(MfSessionToken::new(move || {
        MfRuntime::release_mf_deferred(mf_for_token, ops_for_token);
    }));

    // Drop the final token on a foreign thread simulating an MF work queue thread.
    // It MUST return immediately even while `mf_shutdown()` is blocked on `allow_shutdown_finish`.
    let callback_tid = thread::spawn(move || {
        let tid = thread::current().id();
        drop(token);
        tid
    })
    .join()
    .expect("callback thread must return immediately without deadlocking on MFShutdown");

    // Wait until the dedicated helper thread enters `mf_shutdown()`.
    ops.wait_shutdown_entered();
    let shutdown_tid = ops
        .shutdown_thread_id
        .lock()
        .unwrap()
        .expect("shutdown thread id recorded");
    assert_ne!(
        shutdown_tid, callback_tid,
        "MFShutdown must never execute on the MF work queue callback thread"
    );
    assert_eq!(
        ops.shutdown_thread_name.lock().unwrap().as_deref(),
        Some("rustcv-msmf-shutdown")
    );

    // A concurrent `acquire_mf()` must wait behind the in-flight deferred `MFShutdown`.
    let mf_next = Arc::clone(&mf);
    let ops_next = Arc::clone(&ops);
    let next_handle = thread::spawn(move || {
        let com = ScopedCom::acquire(&*ops_next).unwrap();
        mf_next.acquire_mf(&ops_next, &com).unwrap();
        mf_next.release_mf(&ops_next);
    });

    // Give the acquiring thread a brief moment; `mf_startups` must still be 1 while shutdown blocks.
    thread::sleep(std::time::Duration::from_millis(20));
    assert_eq!(
        ops.mf_startups.load(Ordering::SeqCst),
        1,
        "next MFStartup must wait for in-flight deferred MFShutdown to complete"
    );

    // Unblock `mf_shutdown()` -> next acquire/release completes cleanly.
    ops.release_shutdown();
    next_handle.join().expect("next acquire_mf join");

    assert_eq!(ops.mf_startups.load(Ordering::SeqCst), 2);
    assert_eq!(ops.mf_shutdowns.load(Ordering::SeqCst), 2);
    assert_eq!(
        ops.co_inits.load(Ordering::SeqCst),
        ops.co_uninits.load(Ordering::SeqCst),
        "COM init/uninit must balance across deferred shutdown helper thread"
    );
}

#[test]
fn release_mf_deferred_fast_path_does_not_shutdown_while_refcount_above_one() {
    let ops = DeferredShutdownOps::new(false);
    let mf = Arc::new(MfRuntime::<DeferredShutdownOps>::new());

    let com = ScopedCom::acquire(&*ops).unwrap();
    mf.acquire_mf(&ops, &com).unwrap();
    mf.acquire_mf(&ops, &com).unwrap();
    drop(com);

    // 2 -> 1 must not trigger shutdown or spawn a helper thread.
    MfRuntime::release_mf_deferred(Arc::clone(&mf), Arc::clone(&ops));
    assert_eq!(ops.mf_shutdowns.load(Ordering::SeqCst), 0);
    assert!(ops.shutdown_thread_id.lock().unwrap().is_none());

    // 1 -> 0 dispatches shutdown onto the helper thread.
    let caller_tid = thread::current().id();
    MfRuntime::release_mf_deferred(Arc::clone(&mf), Arc::clone(&ops));
    ops.wait_shutdown_entered();
    let deferred_tid = ops.shutdown_thread_id.lock().unwrap().unwrap();
    assert_ne!(deferred_tid, caller_tid);

    // Synchronize via a follow-up acquire/release so the helper thread finishes cleanly.
    let com2 = ScopedCom::acquire(&*ops).unwrap();
    mf.acquire_mf(&ops, &com2).unwrap();
    mf.release_mf(&ops);
    drop(com2);

    assert_eq!(ops.mf_startups.load(Ordering::SeqCst), 2);
    assert_eq!(ops.mf_shutdowns.load(Ordering::SeqCst), 2);
}

#[test]
fn mf_runtime_recovers_transition_state_after_startup_or_shutdown_panic() {
    let ops = DeferredShutdownOps::new(false);
    let mf = Arc::new(MfRuntime::<DeferredShutdownOps>::new());

    // 1. Panic inside `mf_startup()` must not leave `transitioning == true`.
    ops.fail_startup_with_panic.store(true, Ordering::SeqCst);
    let mf_p1 = Arc::clone(&mf);
    let ops_p1 = Arc::clone(&ops);
    let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let com = ScopedCom::acquire(&*ops_p1).unwrap();
        let _ = mf_p1.acquire_mf(&ops_p1, &com);
    }));
    assert!(res1.is_err());

    // Subsequent acquire succeeds without hanging.
    let com = ScopedCom::acquire(&*ops).unwrap();
    mf.acquire_mf(&ops, &com).unwrap();

    // 2. Panic inside `mf_shutdown()` must not leave `transitioning == true`.
    ops.fail_shutdown_with_panic.store(true, Ordering::SeqCst);
    let mf_p2 = Arc::clone(&mf);
    let ops_p2 = Arc::clone(&ops);
    let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        mf_p2.release_mf(&ops_p2);
    }));
    assert!(res2.is_err());

    // Subsequent acquire + release succeeds cleanly.
    mf.acquire_mf(&ops, &com).unwrap();
    mf.release_mf(&ops);
    drop(com);

    assert_eq!(ops.mf_startups.load(Ordering::SeqCst), 2);
    assert_eq!(ops.mf_shutdowns.load(Ordering::SeqCst), 1);
}

#[test]
fn mf_runtime_concurrent_acquire_and_deferred_release_stress() {
    const THREADS: usize = 8;
    const CYCLES: usize = 25;

    let ops = DeferredShutdownOps::new(false);
    let mf = Arc::new(MfRuntime::<DeferredShutdownOps>::new());

    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let mf_t = Arc::clone(&mf);
        let ops_t = Arc::clone(&ops);
        handles.push(thread::spawn(move || {
            for _ in 0..CYCLES {
                let com = ScopedCom::acquire(&*ops_t).unwrap();
                mf_t.acquire_mf(&ops_t, &com).unwrap();
                drop(com);
                MfRuntime::release_mf_deferred(Arc::clone(&mf_t), Arc::clone(&ops_t));
            }
        }));
    }
    for h in handles {
        h.join().expect("stress worker join");
    }

    // Drain any final in-flight deferred shutdown by acquiring and synchronously releasing once.
    let com = ScopedCom::acquire(&*ops).unwrap();
    mf.acquire_mf(&ops, &com).unwrap();
    mf.release_mf(&ops);
    drop(com);

    let startups = ops.mf_startups.load(Ordering::SeqCst);
    let shutdowns = ops.mf_shutdowns.load(Ordering::SeqCst);
    assert!(startups >= 1);
    assert_eq!(startups, shutdowns);
    assert_eq!(
        ops.co_inits.load(Ordering::SeqCst),
        ops.co_uninits.load(Ordering::SeqCst)
    );
}
