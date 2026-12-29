use super::*;

use std::collections::{BTreeSet, VecDeque};
use std::io;

use crate::error::CameraError;

// Linux errno constants kept local so these tests remain cross-platform with zero `libc` dependency.
const TEST_EIO: i32 = 5;
const TEST_EAGAIN: i32 = 11;
const TEST_EBUSY: i32 = 16;
const TEST_ENODEV: i32 = 19;

fn assert_ring_invariants(
    driver_queue: &VecDeque<usize>,
    pending_queue: Option<usize>,
    total: usize,
) {
    assert_eq!(
        driver_queue.len() + usize::from(pending_queue.is_some()),
        total,
        "buffer pool count drifted: driver_queue={driver_queue:?}, pending_queue={pending_queue:?}"
    );
    let mut seen: BTreeSet<usize> = driver_queue.iter().copied().collect();
    if let Some(idx) = pending_queue {
        assert!(
            seen.insert(idx),
            "duplicate buffer index {idx} in driver_queue={driver_queue:?}"
        );
    }
    let expected: BTreeSet<usize> = (0..total).collect();
    assert_eq!(
        seen, expected,
        "buffer pool lost or corrupted indices: seen={seen:?}, expected={expected:?}"
    );
}

// ─── 1. Normal Path ──────────────────────────────────────────────────────────

#[test]
fn requeue_pending_buffer_noop_when_none() {
    for initial_streaming in [true, false] {
        let mut pending_queue = None;
        let mut streaming = initial_streaming;
        let mut called = false;

        let res = requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |_| {
            called = true;
            Ok(())
        });

        assert!(
            res.is_ok(),
            "expected Ok(()) when pending_queue is None, got {res:?}"
        );
        assert!(
            !called,
            "queue_fn must not be called when pending_queue is None"
        );
        assert_eq!(pending_queue, None);
        assert_eq!(streaming, initial_streaming);
    }
}

#[test]
fn requeue_pending_buffer_clears_pending_and_keeps_streaming_on_success() {
    for idx in [0usize, 2, 7] {
        let mut pending_queue = Some(idx);
        let mut streaming = true;
        let mut queued = Vec::new();

        let res =
            requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
                queued.push(buf_idx);
                Ok(())
            });

        assert!(res.is_ok(), "expected Ok(()) for index {idx}, got {res:?}");
        assert_eq!(queued, vec![idx as u32]);
        assert_eq!(pending_queue, None);
        assert!(streaming);
    }
}

// ─── 2. Hot-Unplug ENODEV Path ───────────────────────────────────────────────

#[test]
fn requeue_pending_buffer_enodev_disconnects_and_clears_state() {
    let mut pending_queue = Some(1);
    let mut streaming = true;
    let mut queued = Vec::new();

    let res = requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
        queued.push(buf_idx);
        Err(io::Error::from_raw_os_error(TEST_ENODEV))
    });

    assert!(
        matches!(res, Err(CameraError::Disconnected(_))),
        "expected CameraError::Disconnected on ENODEV, got {res:?}"
    );
    assert_eq!(queued, vec![1]);
    assert!(!streaming, "ENODEV must clear streaming to false");
    assert_eq!(
        pending_queue, None,
        "ENODEV must clear pending_queue to None"
    );
}

// ─── 3. Transient Error Path & Retry Recovery ────────────────────────────────

#[test]
fn requeue_pending_buffer_transient_errors_preserve_pending_and_recover_on_retry() {
    let transient_cases = [
        (TEST_EAGAIN, "EAGAIN"),
        (TEST_EBUSY, "EBUSY"),
        (TEST_EIO, "EIO"),
    ];

    for (errno, label) in transient_cases {
        let mut pending_queue = Some(3);
        let mut streaming = true;
        let mut queued = Vec::new();

        let err_res =
            requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
                queued.push(buf_idx);
                Err(io::Error::from_raw_os_error(errno))
            });

        match err_res {
            Err(CameraError::Io(ref e)) => {
                assert_eq!(
                    e.raw_os_error(),
                    Some(errno),
                    "expected errno {errno} ({label}), got {:?}",
                    e.raw_os_error()
                );
            }
            other => panic!("expected CameraError::Io for {label}, got {other:?}"),
        }
        assert_eq!(queued, vec![3]);
        assert!(streaming, "{label} must keep streaming == true");
        assert_eq!(
            pending_queue,
            Some(3),
            "{label} must preserve pending_queue == Some(3) so index 3 is not leaked"
        );

        // Simulate next dequeue() retrying requeue_pending_buffer where QBUF succeeds.
        let mut retried = Vec::new();
        let retry_res =
            requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
                retried.push(buf_idx);
                Ok(())
            });

        assert!(
            retry_res.is_ok(),
            "retry after {label} failed: {retry_res:?}"
        );
        assert_eq!(retried, vec![3]);
        assert!(streaming);
        assert_eq!(pending_queue, None);
    }
}

// ─── 4. Edge Cases ───────────────────────────────────────────────────────────

#[test]
fn requeue_pending_buffer_multiple_transient_errors_then_enodev() {
    let mut pending_queue = Some(3);
    let mut streaming = true;

    for (errno, label) in [
        (TEST_EAGAIN, "EAGAIN"),
        (TEST_EBUSY, "EBUSY"),
        (TEST_EIO, "EIO"),
    ] {
        let mut passed_idx = None;
        let res =
            requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
                passed_idx = Some(buf_idx);
                Err(io::Error::from_raw_os_error(errno))
            });
        assert!(
            matches!(res, Err(CameraError::Io(ref e)) if e.raw_os_error() == Some(errno)),
            "expected Io({label}), got {res:?}"
        );
        assert_eq!(passed_idx, Some(3));
        assert!(streaming);
        assert_eq!(pending_queue, Some(3));
    }

    let mut final_idx = None;
    let disconnect_res =
        requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
            final_idx = Some(buf_idx);
            Err(io::Error::from_raw_os_error(TEST_ENODEV))
        });

    assert!(
        matches!(disconnect_res, Err(CameraError::Disconnected(_))),
        "expected Disconnected after transient errors followed by ENODEV, got {disconnect_res:?}"
    );
    assert_eq!(final_idx, Some(3));
    assert!(!streaming);
    assert_eq!(pending_queue, None);

    let mut called_after_disconnect = false;
    let after_res = requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |_| {
        called_after_disconnect = true;
        Ok(())
    });
    assert!(after_res.is_ok());
    assert!(!called_after_disconnect);
    assert!(!streaming);
    assert_eq!(pending_queue, None);
}

#[test]
fn requeue_pending_buffer_multi_buffer_ring_recovers_without_starvation() {
    const BUFFER_COUNT: usize = 4;
    const SUCCESSFUL_ITERATIONS: usize = 100;

    let mut driver_queue: VecDeque<usize> = (0..BUFFER_COUNT).collect();
    let mut pending_queue: Option<usize> = None;
    let mut streaming = true;

    let mut dequeued_counts = [0usize; BUFFER_COUNT];
    let mut post_recovery_counts = [0usize; BUFFER_COUNT];
    let mut index2_requeue_attempts = 0usize;
    let mut transient_failures_observed = 0usize;
    let mut successful_frames = 0usize;

    while successful_frames < SUCCESSFUL_ITERATIONS {
        assert_ring_invariants(&driver_queue, pending_queue, BUFFER_COUNT);

        let requeue_res =
            requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |buf_idx| {
                if buf_idx == 2 {
                    index2_requeue_attempts += 1;
                    // Inject transient QBUF failures on index 2 (first and fifth re-queue attempts).
                    if index2_requeue_attempts == 1 || index2_requeue_attempts == 5 {
                        return Err(io::Error::from_raw_os_error(TEST_EAGAIN));
                    }
                }
                driver_queue.push_back(buf_idx as usize);
                Ok(())
            });

        match requeue_res {
            Ok(()) => {
                assert_eq!(pending_queue, None);
                let next_idx = driver_queue
                    .pop_front()
                    .expect("driver ring starved despite recovery");
                pending_queue = Some(next_idx);
                dequeued_counts[next_idx] += 1;
                if transient_failures_observed >= 2 {
                    post_recovery_counts[next_idx] += 1;
                }
                successful_frames += 1;
            }
            Err(CameraError::Io(ref e)) if e.raw_os_error() == Some(TEST_EAGAIN) => {
                transient_failures_observed += 1;
                assert!(streaming);
                assert_eq!(
                    pending_queue,
                    Some(2),
                    "transient failure must retain index 2 in pending_queue"
                );
            }
            other => panic!("unexpected requeue result in ring simulation: {other:?}"),
        }

        assert_ring_invariants(&driver_queue, pending_queue, BUFFER_COUNT);
    }

    assert_eq!(transient_failures_observed, 2);
    assert!(streaming);
    for idx in 0..BUFFER_COUNT {
        assert!(
            dequeued_counts[idx] >= 20,
            "buffer {idx} under-utilized across {SUCCESSFUL_ITERATIONS} frames: {dequeued_counts:?}"
        );
        assert!(
            post_recovery_counts[idx] > 0,
            "buffer {idx} dropped from circulation after recovery: {post_recovery_counts:?}"
        );
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn requeue_pending_buffer_index_overflow_returns_io_without_calling_queue_fn() {
    let mut pending_queue = Some((u32::MAX as usize) + 1);
    let mut streaming = true;
    let mut called = false;

    let res = requeue_pending_buffer(&mut pending_queue, &mut streaming, TEST_ENODEV, |_| {
        called = true;
        Ok(())
    });

    assert!(
        matches!(res, Err(CameraError::Io(_))),
        "expected CameraError::Io on u32 index overflow, got {res:?}"
    );
    assert!(!called);
    assert!(streaming);
}

// ─── 5. Issue #31: mmap 64-bit Offset & Portable _IOC Bit Layout ─────────────

#[test]
fn mmap_offset_to_off64_zero_extends_without_sign_extension() {
    let normal_and_boundary_cases = [0u32, 4096, 0x7FFF_FFFF];
    for offset in normal_and_boundary_cases {
        let converted = mmap_offset_to_off64(offset);
        assert!(
            converted >= 0,
            "offset {offset:#010x} must remain non-negative, got {converted}"
        );
        assert_eq!(
            converted,
            u64::from(offset) as i64,
            "offset {offset:#010x} mismatch"
        );
    }

    let msb_set_cases = [0x8000_0000u32, 0xFFFF_F000, 0xFFFF_FFFF];
    for offset in msb_set_cases {
        let converted = mmap_offset_to_off64(offset);
        let buggy_sign_extended = (offset as i32) as i64;
        assert!(
            converted >= 0,
            "MSB-set offset {offset:#010x} must be strictly non-negative, got {converted}"
        );
        assert_eq!(
            converted,
            u64::from(offset) as i64,
            "MSB-set offset {offset:#010x} must zero-extend to u64"
        );
        assert_ne!(
            converted, buggy_sign_extended,
            "MSB-set offset {offset:#010x} must not sign-extend like (offset as i32) as i64"
        );
    }
}

#[test]
fn encode_ioc_generic_matches_linux_uapi_constants() {
    let cases = [
        (
            "VIDIOC_QUERYCAP",
            IocDir::Read,
            b'V',
            0u8,
            104usize,
            0x8068_5600u32,
        ),
        (
            "VIDIOC_STREAMON",
            IocDir::Write,
            b'V',
            18u8,
            4usize,
            0x4004_5612u32,
        ),
        (
            "VIDIOC_S_FMT",
            IocDir::ReadWrite,
            b'V',
            5u8,
            208usize,
            0xC0D0_5605u32,
        ),
        (
            "_IO('V', 0)",
            IocDir::None,
            b'V',
            0u8,
            0usize,
            0x0000_5600u32,
        ),
    ];

    for (name, dir, typ, nr, size, expected) in cases {
        assert_eq!(
            encode_ioc(IoctlArch::Generic, dir, typ, nr, size),
            Some(expected),
            "Generic {name} encoding mismatch"
        );
    }
}

#[test]
fn encode_ioc_powerpc_mips_sparc_matches_arch_uapi_constants() {
    let cases = [
        (
            "VIDIOC_QUERYCAP",
            IocDir::Read,
            b'V',
            0u8,
            104usize,
            0x4068_5600u32,
        ),
        (
            "VIDIOC_STREAMON",
            IocDir::Write,
            b'V',
            18u8,
            4usize,
            0x8004_5612u32,
        ),
        (
            "VIDIOC_S_FMT",
            IocDir::ReadWrite,
            b'V',
            5u8,
            208usize,
            0xC0D0_5605u32,
        ),
        (
            "_IO('V', 0)",
            IocDir::None,
            b'V',
            0u8,
            0usize,
            0x2000_5600u32,
        ),
    ];

    for (name, dir, typ, nr, size, expected) in cases {
        assert_eq!(
            encode_ioc(IoctlArch::PowerPcMipsSparc, dir, typ, nr, size),
            Some(expected),
            "PowerPcMipsSparc {name} encoding mismatch"
        );
    }
}

#[test]
fn encode_ioc_enforces_arch_size_boundaries() {
    let boundary_cases = [
        (IoctlArch::Generic, 0x3FFFusize, Some(0xBFFF_5600u32)),
        (IoctlArch::Generic, 0x4000usize, None),
        (
            IoctlArch::PowerPcMipsSparc,
            0x1FFFusize,
            Some(0x5FFF_5600u32),
        ),
        (IoctlArch::PowerPcMipsSparc, 0x2000usize, None),
        (IoctlArch::PowerPcMipsSparc, 0x3FFFusize, None),
    ];

    for (arch, size, expected) in boundary_cases {
        assert_eq!(
            encode_ioc(arch, IocDir::Read, b'V', 0, size),
            expected,
            "size boundary check failed for size {size:#x}"
        );
    }
}
