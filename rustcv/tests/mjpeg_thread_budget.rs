//! Isolate each configuration in a fresh process so Rayon's global pool starts uninitialized.

#![cfg(all(
    feature = "camera",
    feature = "imgcodecs",
    not(feature = "turbojpeg"),
    not(target_arch = "wasm32")
))]

use rustcv::imgcodecs::{imencode, ImageFormat};
use rustcv::{set_parallel_config, Frame, Mat, ParallelConfig, ParallelPool, PixelFormat};
use std::process::Command;

const CASE_ENV: &str = "RUSTCV_MJPEG_THREAD_BUDGET_CASE";

#[cfg(target_os = "linux")]
fn thread_count() -> usize {
    std::fs::read_dir("/proc/self/task").unwrap().count()
}

#[cfg(target_os = "macos")]
fn thread_count() -> usize {
    unsafe extern "C" {
        fn proc_pidinfo(
            pid: i32,
            flavor: i32,
            arg: u64,
            buffer: *mut std::ffi::c_void,
            size: i32,
        ) -> i32;
    }
    // PROC_PIDLISTTHREADS returns an array of 64-bit thread IDs. This process creates at
    // most four pool workers, plus the test harness and the thread running the test.
    const PROC_PIDLISTTHREADS: i32 = 6;
    let mut ids = [0u64; 128];
    // SAFETY: ids is aligned writable storage, and the supplied size bounds the write.
    let written = unsafe {
        proc_pidinfo(
            std::process::id() as i32,
            PROC_PIDLISTTHREADS,
            0,
            ids.as_mut_ptr().cast(),
            size_of_val(&ids) as i32,
        )
    };
    assert!(
        written > 0,
        "proc_pidinfo: {}",
        std::io::Error::last_os_error()
    );
    assert!((written as usize) < size_of_val(&ids));
    written as usize / size_of::<u64>()
}

fn check_case(case: &str) {
    let (mode, budget) = case.split_once(':').unwrap();
    let budget: usize = budget.parse().unwrap();
    // Odd dimensions and row stripes exercise the final partial RGB-to-BGR chunk.
    let (width, height) = (641u32, 481u32);
    let mut input = Mat::try_new(height as i32, width as i32, 3).unwrap();
    for (i, value) in input.data.iter_mut().enumerate() {
        *value = ((i * 17 + i / 29) & 255) as u8;
    }
    let jpeg = imencode(ImageFormat::Jpeg, &input).unwrap();
    let frame = Frame::from_slice(&jpeg, width, height, 0, PixelFormat::Mjpeg, 0, 0);
    let config = ParallelConfig::new()
        .with_num_threads(budget)
        .with_min_pixels(1)
        .with_min_rows_per_chunk(7);
    let pool = match mode {
        "pool" => Some(ParallelPool::new(config).unwrap()),
        "shared" => {
            set_parallel_config(config).unwrap();
            None
        }
        _ => panic!("unexpected test case: {case}"),
    };

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let before = thread_count();
    let decoded = match &pool {
        Some(pool) => pool.install(|| frame.decode_bgr()).unwrap(),
        None => frame.decode_bgr().unwrap(),
    };
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    assert_eq!(
        thread_count(),
        before,
        "{case} started extra decode threads"
    );

    assert_eq!(
        (decoded.cols(), decoded.rows(), decoded.channels()),
        (width, height, 3)
    );
    let serial = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();
    let mut reused = serial.install(|| frame.decode_bgr()).unwrap();
    assert_eq!(decoded.data(), reused.data(), "{case} differs from serial");
    match &pool {
        Some(pool) => pool.install(|| frame.decode_into(&mut reused)).unwrap(),
        None => frame.decode_into(&mut reused).unwrap(),
    }
    assert_eq!(decoded.data(), reused.data(), "{case} reuse differs");

    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("MJPEG decoding initialized the application's global Rayon pool");
}

#[test]
fn mjpeg_decode_respects_thread_budget() {
    if let Ok(case) = std::env::var(CASE_ENV) {
        check_case(&case);
        return;
    }
    for mode in ["pool", "shared"] {
        for budget in [0, 1, 2, 4] {
            let case = format!("{mode}:{budget}");
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mjpeg_decode_respects_thread_budget",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CASE_ENV, &case)
                .env_remove("RAYON_NUM_THREADS")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "MJPEG case {case} failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
