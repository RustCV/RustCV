//! Regression, stress, and edge-case tests for `ParallelPool` and `set_parallel_config`
//! worker priming (Issue #17: deadlock avoidance in `build_rayon_pool`).

#![cfg(not(target_arch = "wasm32"))]

use std::sync::{mpsc, Mutex};
use std::time::Duration;

use rustcv::core::mat::{Mat, ScratchBuf};
use rustcv::core::parallel::{
    parallel_config, parallel_enabled, set_parallel_config, ParallelConfig, ParallelPool,
};
use rustcv::imgproc::{
    cvt_color_into, gaussian_blur_into, resize_into, BlurKernel, ColorConversionCode, Interpolation,
};

static GLOBAL_CFG_LOCK: Mutex<()> = Mutex::new(());

struct GlobalConfigRestore(ParallelConfig);

impl Drop for GlobalConfigRestore {
    fn drop(&mut self) {
        let _ = set_parallel_config(self.0);
    }
}

fn make_test_bgr(rows: i32, cols: i32) -> Mat {
    let mut mat = Mat::try_new(rows, cols, 3).unwrap();
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            let idx = (r * cols as usize + c) * 3;
            mat.data[idx] = ((r * 13 + c * 7) & 0xFF) as u8;
            mat.data[idx + 1] = ((r * 5 + c * 19 + 31) & 0xFF) as u8;
            mat.data[idx + 2] = ((r * 11 + c * 3 + 97) & 0xFF) as u8;
        }
    }
    mat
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
            panic!("{name} timed out after {timeout:?} (suspected thread-pool priming deadlock)");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("{name} worker thread terminated unexpectedly without sending result");
        }
    }
}

#[test]
fn parallel_pool_install_matches_serial_across_thread_counts() {
    let src = make_test_bgr(160, 200);
    let seq_pool = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();

    let mut expected_gray = Mat::empty();
    let mut expected_resized = Mat::empty();
    let mut expected_blur = Mat::empty();
    let mut scratch_seq = ScratchBuf::new();

    seq_pool.install(|| {
        cvt_color_into(&src, &mut expected_gray, ColorConversionCode::BgrToGray).unwrap();
        resize_into(
            &src,
            &mut expected_resized,
            256,
            192,
            Interpolation::Bilinear,
        )
        .unwrap();
        gaussian_blur_into(
            &src,
            &mut expected_blur,
            BlurKernel::Size5,
            &mut scratch_seq,
        )
        .unwrap();
    });

    for num_threads in [1usize, 2, 3, 4, 8] {
        let cfg = ParallelConfig::new()
            .with_num_threads(num_threads)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(4);
        let pool = ParallelPool::new(cfg).unwrap();
        assert_eq!(pool.config(), cfg);

        let mut got_gray = Mat::empty();
        let mut got_resized = Mat::empty();
        let mut got_blur = Mat::empty();
        let mut scratch = ScratchBuf::new();

        pool.install(|| {
            assert_eq!(parallel_config(), cfg);
            cvt_color_into(&src, &mut got_gray, ColorConversionCode::BgrToGray).unwrap();
            resize_into(&src, &mut got_resized, 256, 192, Interpolation::Bilinear).unwrap();
            gaussian_blur_into(&src, &mut got_blur, BlurKernel::Size5, &mut scratch).unwrap();
        });

        assert_eq!(
            got_gray.data, expected_gray.data,
            "cvt_color mismatch for num_threads={num_threads}"
        );
        assert_eq!(
            got_resized.data, expected_resized.data,
            "resize mismatch for num_threads={num_threads}"
        );
        assert_eq!(
            got_blur.data, expected_blur.data,
            "gaussian_blur mismatch for num_threads={num_threads}"
        );
    }
}

#[test]
fn set_parallel_config_transitions_across_thread_counts() {
    let _guard = GLOBAL_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = GlobalConfigRestore(parallel_config());

    let src = make_test_bgr(480, 640);
    let mut expected = Mat::empty();
    set_parallel_config(ParallelConfig::new().with_num_threads(1)).unwrap();
    cvt_color_into(&src, &mut expected, ColorConversionCode::BgrToGray).unwrap();

    for num_threads in [1usize, 4, 2, 1, 8, 0, 3] {
        let cfg = ParallelConfig::new()
            .with_num_threads(num_threads)
            .with_min_pixels(640 * 480)
            .with_min_rows_per_chunk(16);
        set_parallel_config(cfg).unwrap();
        assert_eq!(parallel_config(), cfg);

        #[cfg(feature = "camera")]
        {
            let dec = rustcv_camera::decode::decode_parallel_config();
            assert_eq!(dec.num_threads, cfg.num_threads);
            assert_eq!(dec.min_pixels, cfg.min_pixels);
            assert_eq!(dec.min_rows_per_chunk, cfg.min_rows_per_chunk);
        }

        let mut got = Mat::empty();
        cvt_color_into(&src, &mut got, ColorConversionCode::BgrToGray).unwrap();
        assert_eq!(
            got.data, expected.data,
            "global set_parallel_config mismatch at num_threads={num_threads}"
        );
    }
}

#[test]
fn parallel_pool_edge_cases_and_nesting_contract() {
    let _guard = GLOBAL_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = GlobalConfigRestore(parallel_config());

    // num_threads = 0 (auto) vs num_threads = 1 (strictly sequential)
    let cfg_auto = ParallelConfig::new()
        .with_num_threads(0)
        .with_min_pixels(1)
        .with_min_rows_per_chunk(4);
    assert_eq!(cfg_auto.should_parallelize(64, 64), parallel_enabled());
    assert!(cfg_auto.chunk_rows(64) >= 4);

    let cfg_zero_chunk = cfg_auto.with_min_rows_per_chunk(0);
    assert!(cfg_zero_chunk.chunk_rows(0) >= 1);
    assert!(cfg_zero_chunk.chunk_rows(64) >= 1);
    assert_eq!(
        cfg_zero_chunk.should_parallelize(64, 64),
        parallel_enabled()
    );

    let cfg_single = ParallelConfig::new()
        .with_num_threads(1)
        .with_min_pixels(1)
        .with_min_rows_per_chunk(4);
    assert!(!cfg_single.should_parallelize(1080, 1920));

    let src = make_test_bgr(96, 128);
    let mut seq_out = Mat::empty();
    let pool_single = ParallelPool::new(cfg_single).unwrap();
    pool_single.install(|| {
        cvt_color_into(&src, &mut seq_out, ColorConversionCode::BgrToRgb).unwrap();
    });

    let pool_auto = ParallelPool::new(cfg_auto).unwrap();
    let mut auto_out = Mat::empty();
    pool_auto.install(|| {
        assert_eq!(parallel_config().num_threads, 0);
        cvt_color_into(&src, &mut auto_out, ColorConversionCode::BgrToRgb).unwrap();
    });
    assert_eq!(auto_out.data, seq_out.data);

    // Nesting: outer num_threads=3 -> inner num_threads=0 -> inner num_threads=1 -> unwind
    set_parallel_config(cfg_single).unwrap();
    let pool3 = ParallelPool::new(
        ParallelConfig::new()
            .with_num_threads(3)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(4),
    )
    .unwrap();

    pool3.install(|| {
        assert_eq!(parallel_config().num_threads, 3);
        #[cfg(feature = "camera")]
        assert_eq!(
            rustcv_camera::decode::decode_parallel_config().num_threads,
            3
        );

        // Nested num_threads = 0 inherits enclosing pool cleanly
        pool_auto.install(|| {
            assert_eq!(parallel_config().num_threads, 0);
            let mut nested_auto = Mat::empty();
            cvt_color_into(&src, &mut nested_auto, ColorConversionCode::BgrToRgb).unwrap();
            assert_eq!(nested_auto.data, seq_out.data);
        });
        assert_eq!(parallel_config().num_threads, 3);

        // Nested num_threads = 1 forces sequential within inner scope
        pool_single.install(|| {
            assert_eq!(parallel_config().num_threads, 1);
            assert!(!parallel_config().should_parallelize(1080, 1920));
        });
        assert_eq!(parallel_config().num_threads, 3);

        // Worker config propagation across stolen Rayon tasks
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            (0..32).into_par_iter().for_each(|_| {
                assert_eq!(parallel_config().num_threads, 3);
                #[cfg(feature = "camera")]
                assert_eq!(
                    rustcv_camera::decode::decode_parallel_config().num_threads,
                    3
                );
            });
        }
    });

    assert_eq!(parallel_config().num_threads, 1);

    // Panic unwind safety inside install
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool3.install(|| panic!("unwind check"));
    }));
    assert!(unwind.is_err());
    assert_eq!(parallel_config().num_threads, 1);
}

#[test]
fn stress_repeated_parallel_pool_create_drop_no_deadlock() {
    run_with_watchdog(
        "stress_repeated_parallel_pool_create_drop_no_deadlock",
        Duration::from_secs(20),
        || {
            let src = make_test_bgr(64, 64);
            let mut dst = Mat::empty();
            for i in 0..600usize {
                let pool = ParallelPool::new(
                    ParallelConfig::new()
                        .with_num_threads(4)
                        .with_min_pixels(1)
                        .with_min_rows_per_chunk(4),
                )
                .unwrap();
                if i % 50 == 0 {
                    pool.install(|| {
                        cvt_color_into(&src, &mut dst, ColorConversionCode::BgrToGray).unwrap();
                    });
                }
            }
        },
    );
}

#[test]
fn stress_concurrent_multi_thread_pool_create_drop_no_deadlock() {
    run_with_watchdog(
        "stress_concurrent_multi_thread_pool_create_drop_no_deadlock",
        Duration::from_secs(25),
        || {
            let threads: Vec<_> = (0..4usize)
                .map(|tid| {
                    std::thread::spawn(move || {
                        let src = make_test_bgr(48, 64);
                        let mut dst = Mat::empty();
                        for iter in 0..150usize {
                            let n = 2 + ((tid + iter) % 5); // 2..=6
                            let pool = ParallelPool::new(
                                ParallelConfig::new()
                                    .with_num_threads(n)
                                    .with_min_pixels(1)
                                    .with_min_rows_per_chunk(4),
                            )
                            .unwrap();
                            if iter % 25 == 0 {
                                pool.install(|| {
                                    cvt_color_into(&src, &mut dst, ColorConversionCode::BgrToRgb)
                                        .unwrap();
                                });
                            }
                        }
                    })
                })
                .collect();

            for h in threads {
                h.join().unwrap();
            }
        },
    );
}

#[test]
fn stress_set_parallel_config_toggling_no_deadlock() {
    let _guard = GLOBAL_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = GlobalConfigRestore(parallel_config());

    run_with_watchdog(
        "stress_set_parallel_config_toggling_no_deadlock",
        Duration::from_secs(20),
        || {
            let src = make_test_bgr(64, 64);
            let mut dst = Mat::empty();
            for i in 0..250usize {
                let n = if i % 2 == 0 { 4 } else { 2 };
                set_parallel_config(
                    ParallelConfig::new()
                        .with_num_threads(n)
                        .with_min_pixels(1)
                        .with_min_rows_per_chunk(4),
                )
                .unwrap();
                if i % 25 == 0 {
                    cvt_color_into(&src, &mut dst, ColorConversionCode::BgrToGray).unwrap();
                }
            }
        },
    );
}
