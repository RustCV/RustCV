//! Regression, stress, and edge-case tests for `rustcv-camera` decode thread-pool
//! priming (`set_decode_parallel_config` / `build_decode_rayon_pool`, Issue #17).

#![cfg(all(feature = "parallel", not(target_arch = "wasm32")))]

use std::sync::{mpsc, Mutex};
use std::time::Duration;

use rustcv_camera::decode::{
    decode_parallel_config, set_decode_parallel_config, DecodeParallelConfig,
};
use rustcv_camera::{ColorRange, ColorSpace, Frame, Mat, PixelFormat};

static DECODE_CFG_LOCK: Mutex<()> = Mutex::new(());

struct DecodeConfigRestore(DecodeParallelConfig);

impl Drop for DecodeConfigRestore {
    fn drop(&mut self) {
        let _ = set_decode_parallel_config(self.0);
    }
}

fn make_yuyv_frame_bytes(width: usize, height: usize, stride: usize) -> Vec<u8> {
    let mut data = vec![0xA5u8; height * stride];
    for y in 0..height {
        for x in 0..(width * 2) {
            data[y * stride + x] = ((y * 13 + x * 7 + 19) & 0xFF) as u8;
        }
    }
    data
}

fn make_nv12_frame_bytes(width: usize, height: usize, stride: usize) -> Vec<u8> {
    let uv_height = height.div_ceil(2);
    let mut data = vec![0x5Au8; (height + uv_height) * stride];
    for y in 0..height {
        for x in 0..width {
            data[y * stride + x] = ((y * 17 + x * 5 + 3) & 0xFF) as u8;
        }
    }
    let uv_base = height * stride;
    for y in 0..uv_height {
        for x in 0..width {
            data[uv_base + y * stride + x] = ((y * 23 + x * 11 + 41) & 0xFF) as u8;
        }
    }
    data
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
            panic!("{name} timed out after {timeout:?} (suspected decode pool priming deadlock)");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("{name} worker thread terminated unexpectedly without sending result");
        }
    }
}

#[test]
fn decode_parallel_config_transitions_and_pixel_parity() {
    let _guard = DECODE_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = DecodeConfigRestore(decode_parallel_config());

    let w = 640usize;
    let h = 480usize;
    let yuyv_stride = w * 2 + 16;
    let nv12_stride = w + 16;
    let yuyv_bytes = make_yuyv_frame_bytes(w, h, yuyv_stride);
    let nv12_bytes = make_nv12_frame_bytes(w, h, nv12_stride);

    let yuyv_frame = Frame::from_slice(
        &yuyv_bytes,
        w as u32,
        h as u32,
        yuyv_stride,
        PixelFormat::Yuyv,
        0,
        0,
    )
    .with_colorimetry(ColorSpace::Bt601, ColorRange::Limited);

    let nv12_frame = Frame::from_slice(
        &nv12_bytes,
        w as u32,
        h as u32,
        nv12_stride,
        PixelFormat::Nv12,
        1,
        0,
    )
    .with_colorimetry(ColorSpace::Bt709, ColorRange::Full);

    // Baseline sequential decode (`num_threads = 1`)
    set_decode_parallel_config(DecodeParallelConfig::new().with_num_threads(1)).unwrap();
    let mut seq_yuyv = Mat::new();
    let mut seq_nv12 = Mat::new();
    yuyv_frame.decode_into(&mut seq_yuyv).unwrap();
    nv12_frame.decode_into(&mut seq_nv12).unwrap();

    for num_threads in [1usize, 4, 2, 1, 8, 0, 3] {
        let cfg = DecodeParallelConfig::new()
            .with_num_threads(num_threads)
            .with_min_pixels(640 * 480)
            .with_min_rows_per_chunk(16);
        set_decode_parallel_config(cfg).unwrap();
        assert_eq!(decode_parallel_config(), cfg);

        let mut got_yuyv = Mat::new();
        let mut got_nv12 = Mat::new();
        yuyv_frame.decode_into(&mut got_yuyv).unwrap();
        nv12_frame.decode_into(&mut got_nv12).unwrap();

        assert_eq!(
            got_yuyv.data(),
            seq_yuyv.data(),
            "YUYV decode mismatch for num_threads={num_threads}"
        );
        assert_eq!(
            got_nv12.data(),
            seq_nv12.data(),
            "NV12 decode mismatch for num_threads={num_threads}"
        );
    }
}

#[test]
fn decode_parallel_config_boundary_and_edge_cases() {
    let _guard = DECODE_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = DecodeConfigRestore(decode_parallel_config());

    // num_threads = 0 (auto)
    let auto_cfg = DecodeParallelConfig::new()
        .with_num_threads(0)
        .with_min_pixels(640 * 480)
        .with_min_rows_per_chunk(16);
    assert!(auto_cfg.should_parallelize(480, 640));
    assert!(!auto_cfg.should_parallelize(240, 320));
    assert!(auto_cfg.chunk_rows(480) >= 16);

    // min_rows_per_chunk = 0 never divides by zero
    let zero_chunk = auto_cfg.with_min_rows_per_chunk(0);
    assert_eq!(zero_chunk.chunk_rows(0), 1);
    assert!(zero_chunk.chunk_rows(480) >= 1);
    assert!(zero_chunk.should_parallelize(480, 640));

    // num_threads = 1 forces sequential even on large frames
    let seq_cfg = DecodeParallelConfig::new()
        .with_num_threads(1)
        .with_min_pixels(1)
        .with_min_rows_per_chunk(1);
    assert!(!seq_cfg.should_parallelize(1080, 1920));

    // Applying 0 after a bounded pool cleanly replaces/drops the bounded pool
    set_decode_parallel_config(DecodeParallelConfig::new().with_num_threads(4)).unwrap();
    set_decode_parallel_config(auto_cfg).unwrap();
    assert_eq!(decode_parallel_config().num_threads, 0);
}

#[test]
fn stress_decode_parallel_config_toggling_no_deadlock() {
    let _guard = DECODE_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = DecodeConfigRestore(decode_parallel_config());

    run_with_watchdog(
        "stress_decode_parallel_config_toggling_no_deadlock",
        Duration::from_secs(20),
        || {
            let yuyv_bytes = make_yuyv_frame_bytes(640, 480, 640 * 2);
            let frame = Frame::from_slice(&yuyv_bytes, 640, 480, 0, PixelFormat::Yuyv, 0, 0);
            let mut mat = Mat::new();

            for i in 0..250usize {
                let n = match i % 4 {
                    0 => 4,
                    1 => 2,
                    2 => 4,
                    _ => 3,
                };
                set_decode_parallel_config(
                    DecodeParallelConfig::new()
                        .with_num_threads(n)
                        .with_min_pixels(640 * 480)
                        .with_min_rows_per_chunk(16),
                )
                .unwrap();
                if i % 25 == 0 {
                    frame.decode_into(&mut mat).unwrap();
                    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (640, 480, 3));
                }
            }
        },
    );
}
