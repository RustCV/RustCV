use super::*;

use std::collections::{BTreeSet, VecDeque};
use std::io;
use std::time::Duration;

use crate::error::CameraError;
use crate::pixel_format::PixelFormat;

// Linux errno constants kept local so these tests remain cross-platform with zero `libc` dependency.
const TEST_EINTR: i32 = 4;
const TEST_EIO: i32 = 5;
const TEST_EAGAIN: i32 = 11;
const TEST_EBUSY: i32 = 16;
const TEST_ENODEV: i32 = 19;
const TEST_ENOTTY: i32 = 25;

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

        let res = requeue_pending_buffer(
            &mut pending_queue,
            || streaming = false,
            TEST_ENODEV,
            |_| {
                called = true;
                Ok(())
            },
        );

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

        let res = requeue_pending_buffer(
            &mut pending_queue,
            || streaming = false,
            TEST_ENODEV,
            |buf_idx| {
                queued.push(buf_idx);
                Ok(())
            },
        );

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

    let res = requeue_pending_buffer(
        &mut pending_queue,
        || streaming = false,
        TEST_ENODEV,
        |buf_idx| {
            queued.push(buf_idx);
            Err(io::Error::from_raw_os_error(TEST_ENODEV))
        },
    );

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

        let err_res = requeue_pending_buffer(
            &mut pending_queue,
            || streaming = false,
            TEST_ENODEV,
            |buf_idx| {
                queued.push(buf_idx);
                Err(io::Error::from_raw_os_error(errno))
            },
        );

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
        let retry_res = requeue_pending_buffer(
            &mut pending_queue,
            || streaming = false,
            TEST_ENODEV,
            |buf_idx| {
                retried.push(buf_idx);
                Ok(())
            },
        );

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
        let res = requeue_pending_buffer(
            &mut pending_queue,
            || streaming = false,
            TEST_ENODEV,
            |buf_idx| {
                passed_idx = Some(buf_idx);
                Err(io::Error::from_raw_os_error(errno))
            },
        );
        assert!(
            matches!(res, Err(CameraError::Io(ref e)) if e.raw_os_error() == Some(errno)),
            "expected Io({label}), got {res:?}"
        );
        assert_eq!(passed_idx, Some(3));
        assert!(streaming);
        assert_eq!(pending_queue, Some(3));
    }

    let mut final_idx = None;
    let disconnect_res = requeue_pending_buffer(
        &mut pending_queue,
        || streaming = false,
        TEST_ENODEV,
        |buf_idx| {
            final_idx = Some(buf_idx);
            Err(io::Error::from_raw_os_error(TEST_ENODEV))
        },
    );

    assert!(
        matches!(disconnect_res, Err(CameraError::Disconnected(_))),
        "expected Disconnected after transient errors followed by ENODEV, got {disconnect_res:?}"
    );
    assert_eq!(final_idx, Some(3));
    assert!(!streaming);
    assert_eq!(pending_queue, None);

    let mut called_after_disconnect = false;
    let after_res = requeue_pending_buffer(
        &mut pending_queue,
        || streaming = false,
        TEST_ENODEV,
        |_| {
            called_after_disconnect = true;
            Ok(())
        },
    );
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

        let requeue_res = requeue_pending_buffer(
            &mut pending_queue,
            || streaming = false,
            TEST_ENODEV,
            |buf_idx| {
                if buf_idx == 2 {
                    index2_requeue_attempts += 1;
                    // Inject transient QBUF failures on index 2 (first and fifth re-queue attempts).
                    if index2_requeue_attempts == 1 || index2_requeue_attempts == 5 {
                        return Err(io::Error::from_raw_os_error(TEST_EAGAIN));
                    }
                }
                driver_queue.push_back(buf_idx as usize);
                Ok(())
            },
        );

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

    let res = requeue_pending_buffer(
        &mut pending_queue,
        || streaming = false,
        TEST_ENODEV,
        |_| {
            called = true;
            Ok(())
        },
    );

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

// ─── 6. Issue #41: Non-Blocking Duration::ZERO Poll & cancel_efd Guard ──────

#[test]
fn poll_readable_zero_timeout_probes_once_before_returning_timeout() {
    let cases = [
        (
            "ready",
            Some(PollProbeResult {
                dev_ready: true,
                dev_error: false,
                cancel_ready: false,
                cancel_error: false,
            }),
            LinuxPollOutcome::Ready,
            0usize,
        ),
        (
            "cancelled",
            Some(PollProbeResult {
                dev_ready: false,
                dev_error: false,
                cancel_ready: true,
                cancel_error: false,
            }),
            LinuxPollOutcome::Cancelled,
            1usize,
        ),
        (
            "disconnected",
            Some(PollProbeResult {
                dev_ready: false,
                dev_error: true,
                cancel_ready: false,
                cancel_error: false,
            }),
            LinuxPollOutcome::Disconnected,
            0usize,
        ),
        ("timeout", None, LinuxPollOutcome::Timeout, 0usize),
    ];

    for (label, probe, expected_outcome, expected_drains) in cases {
        let mut timeouts = Vec::new();
        let mut drain_calls = 0usize;
        let mut probe_opt = Some(probe);

        let res = poll_readable_with(
            true,
            Some(Duration::ZERO),
            TEST_EINTR,
            |timeout_ms| {
                timeouts.push(timeout_ms);
                Ok(probe_opt
                    .take()
                    .expect("Duration::ZERO must probe at most once"))
            },
            || {
                drain_calls += 1;
                Ok(true)
            },
        )
        .unwrap_or_else(|e| panic!("{label} case failed unexpectedly: {e:?}"));

        assert_eq!(res, expected_outcome, "outcome mismatch for {label}");
        assert_eq!(
            timeouts,
            vec![0],
            "{label} must invoke poll_fn exactly once with timeout_ms == 0"
        );
        assert_eq!(
            drain_calls, expected_drains,
            "drain_cancel_fn call count mismatch for {label}"
        );
    }
}

#[test]
fn poll_readable_cancel_efd_error_fails_without_spinning_and_prefers_ready_cancel() {
    // 1. cancel_error without cancel_ready under timeout == None must fail immediately (BrokenPipe).
    let mut error_timeouts = Vec::new();
    let mut error_drains = 0usize;
    let err = poll_readable_with(
        true,
        None,
        TEST_EINTR,
        |timeout_ms| {
            error_timeouts.push(timeout_ms);
            assert_eq!(
                error_timeouts.len(),
                1,
                "cancel_efd error must not busy-spin"
            );
            Ok(Some(PollProbeResult {
                dev_ready: false,
                dev_error: false,
                cancel_ready: false,
                cancel_error: true,
            }))
        },
        || {
            error_drains += 1;
            Ok(true)
        },
    )
    .expect_err("expected BrokenPipe error when cancel_efd reports POLLERR/POLLHUP/POLLNVAL");

    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    assert_eq!(error_timeouts, vec![-1]);
    assert_eq!(error_drains, 0);

    // 2. cancel_ready takes precedence over cancel_error and drains cancel_efd.
    let mut cancel_timeouts = Vec::new();
    let mut cancel_drains = 0usize;
    let cancel_res = poll_readable_with(
        true,
        None,
        TEST_EINTR,
        |timeout_ms| {
            cancel_timeouts.push(timeout_ms);
            Ok(Some(PollProbeResult {
                dev_ready: true,
                dev_error: false,
                cancel_ready: true,
                cancel_error: true,
            }))
        },
        || {
            cancel_drains += 1;
            Ok(true)
        },
    )
    .expect("cancel_ready must take precedence over cancel_error");

    assert_eq!(cancel_res, LinuxPollOutcome::Cancelled);
    assert_eq!(cancel_timeouts, vec![-1]);
    assert_eq!(cancel_drains, 1);

    // 3. When has_cancel == false, cancel_error (and cancel_ready) must be ignored.
    let mut no_cancel_polls = 0usize;
    let mut no_cancel_drains = 0usize;
    let no_cancel_res = poll_readable_with(
        false,
        None,
        TEST_EINTR,
        |timeout_ms| {
            assert_eq!(timeout_ms, -1);
            no_cancel_polls += 1;
            if no_cancel_polls == 1 {
                Ok(Some(PollProbeResult {
                    dev_ready: false,
                    dev_error: false,
                    cancel_ready: true,
                    cancel_error: true,
                }))
            } else {
                Ok(Some(PollProbeResult {
                    dev_ready: true,
                    dev_error: false,
                    cancel_ready: false,
                    cancel_error: true,
                }))
            }
        },
        || {
            no_cancel_drains += 1;
            Ok(true)
        },
    )
    .expect("has_cancel == false must ignore cancel_error");

    assert_eq!(no_cancel_res, LinuxPollOutcome::Ready);
    assert_eq!(no_cancel_polls, 2);
    assert_eq!(no_cancel_drains, 0);
}

#[test]
fn poll_readable_handles_dev_disconnect_eintr_and_spurious_wakeup_bounds() {
    // 1. dev_error without dev_ready -> Disconnected.
    let mut disconnect_polls = 0usize;
    let disconnect_res = poll_readable_with(
        true,
        Some(Duration::from_millis(50)),
        TEST_EINTR,
        |timeout_ms| {
            assert!(timeout_ms > 0);
            disconnect_polls += 1;
            Ok(Some(PollProbeResult {
                dev_ready: false,
                dev_error: true,
                cancel_ready: false,
                cancel_error: false,
            }))
        },
        || panic!("drain_cancel_fn must not be called on dev disconnect"),
    )
    .expect("dev_error without dev_ready should return Disconnected");
    assert_eq!(disconnect_res, LinuxPollOutcome::Disconnected);
    assert_eq!(disconnect_polls, 1);

    // 2. dev_error with dev_ready -> Ready (matches existing V4L2 poll_readable contract).
    let mut ready_with_err_polls = 0usize;
    let ready_with_err_res = poll_readable_with(
        true,
        Some(Duration::from_millis(50)),
        TEST_EINTR,
        |_| {
            ready_with_err_polls += 1;
            Ok(Some(PollProbeResult {
                dev_ready: true,
                dev_error: true,
                cancel_ready: false,
                cancel_error: false,
            }))
        },
        || panic!("drain_cancel_fn must not be called on dev ready"),
    )
    .expect("dev_error with dev_ready should return Ready");
    assert_eq!(ready_with_err_res, LinuxPollOutcome::Ready);
    assert_eq!(ready_with_err_polls, 1);

    // 3. EINTR retries cleanly and returns Ready on subsequent poll.
    let mut eintr_polls = 0usize;
    let eintr_res = poll_readable_with(
        true,
        Some(Duration::from_millis(50)),
        TEST_EINTR,
        |timeout_ms| {
            assert!(timeout_ms > 0);
            eintr_polls += 1;
            if eintr_polls == 1 {
                Err(io::Error::from_raw_os_error(TEST_EINTR))
            } else {
                Ok(Some(PollProbeResult {
                    dev_ready: true,
                    dev_error: false,
                    cancel_ready: false,
                    cancel_error: false,
                }))
            }
        },
        || panic!("drain_cancel_fn must not be called during EINTR recovery"),
    )
    .expect("EINTR must retry and succeed with Ready");
    assert_eq!(eintr_res, LinuxPollOutcome::Ready);
    assert_eq!(eintr_polls, 2);

    // 4. Spurious empty PollProbeResult under Duration::ZERO exits cleanly with Timeout (no spin).
    let mut spurious_timeouts = Vec::new();
    let spurious_res = poll_readable_with(
        true,
        Some(Duration::ZERO),
        TEST_EINTR,
        |timeout_ms| {
            spurious_timeouts.push(timeout_ms);
            assert!(
                spurious_timeouts.len() <= 2,
                "spurious wakeup under Duration::ZERO must not spin"
            );
            Ok(Some(PollProbeResult {
                dev_ready: false,
                dev_error: false,
                cancel_ready: false,
                cancel_error: false,
            }))
        },
        || panic!("drain_cancel_fn must not be called on spurious wakeup"),
    )
    .expect("spurious wakeup under Duration::ZERO must terminate with Timeout");
    assert_eq!(spurious_res, LinuxPollOutcome::Timeout);
    assert_eq!(spurious_timeouts, vec![0]);
}

#[test]
fn finite_timeouts_span_multiple_poll_calls_even_when_instant_would_overflow() {
    for timeout in [Duration::MAX, Duration::from_secs(3_000_000)] {
        let mut probes = 0;
        let mut streaming = true;
        let frame = dequeue_with_poll_and_eagain(
            Some(timeout),
            TEST_ENODEV,
            || streaming = false,
            || false,
            |remaining| {
                poll_readable_with(
                    false,
                    remaining,
                    TEST_EINTR,
                    |ms| {
                        assert_eq!(ms, i32::MAX);
                        probes += 1;
                        if probes == 1 {
                            return Ok(None);
                        }
                        Ok(Some(PollProbeResult {
                            dev_ready: true,
                            ..Default::default()
                        }))
                    },
                    || unreachable!(),
                )
            },
            || Ok(42),
        );
        assert_eq!(frame.unwrap(), 42);
        assert_eq!(probes, 2);
        assert!(streaming);
    }
}

// ─── 7. Issue #42: MPLANE Caps, Stepwise Modes, Open FD Leak & Format Check ─

#[test]
fn capture_buf_type_for_caps_supports_single_and_multi_planar_with_device_caps() {
    const V4L2_CAP_VIDEO_OUTPUT: u32 = 0x0000_0002;
    const V4L2_CAP_META_CAPTURE: u32 = 0x0080_0000;

    // 1. Single-planar streaming capture -> V4L2_BUF_TYPE_VIDEO_CAPTURE
    assert_eq!(
        capture_buf_type_for_caps(V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING, 0),
        Some(V4L2_BUF_TYPE_VIDEO_CAPTURE)
    );

    // 2. Multi-planar-only capture (SoC ISPs) -> V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
    assert_eq!(
        capture_buf_type_for_caps(V4L2_CAP_VIDEO_CAPTURE_MPLANE | V4L2_CAP_STREAMING, 0),
        Some(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
    );

    // 3. Both single- and multi-planar set -> prefers single-planar
    assert_eq!(
        capture_buf_type_for_caps(
            V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE | V4L2_CAP_STREAMING,
            0
        ),
        Some(V4L2_BUF_TYPE_VIDEO_CAPTURE)
    );

    // 4. V4L2_CAP_DEVICE_CAPS set: uses `device_caps` even when `capabilities` has capture bits
    assert_eq!(
        capture_buf_type_for_caps(
            V4L2_CAP_DEVICE_CAPS | V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_META_CAPTURE,
            V4L2_CAP_META_CAPTURE | V4L2_CAP_STREAMING
        ),
        None
    );
    assert_eq!(
        capture_buf_type_for_caps(
            V4L2_CAP_DEVICE_CAPS | V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE,
            V4L2_CAP_VIDEO_CAPTURE_MPLANE | V4L2_CAP_STREAMING
        ),
        Some(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
    );

    // 5. Zero or output-only capabilities -> None
    assert_eq!(capture_buf_type_for_caps(0, 0), None);
    assert_eq!(capture_buf_type_for_caps(V4L2_CAP_VIDEO_OUTPUT, 0), None);
    assert_eq!(
        capture_buf_type_for_caps(V4L2_CAP_DEVICE_CAPS, V4L2_CAP_VIDEO_OUTPUT),
        None
    );
}

#[test]
fn synthesize_stepwise_resolutions_covers_bounds_and_aligned_standards() {
    // 1. Continuous 160x120..=3840x2160 step 1x1
    let continuous = synthesize_stepwise_resolutions(160, 3840, 1, 120, 2160, 1);
    assert!(continuous.contains(&(160, 120)));
    for expected in [(640, 480), (1280, 720), (1920, 1080), (3840, 2160)] {
        assert!(
            continuous.contains(&expected),
            "continuous modes missing {expected:?}: {continuous:?}"
        );
    }
    let continuous_unique: BTreeSet<(u32, u32)> = continuous.iter().copied().collect();
    assert_eq!(
        continuous_unique.len(),
        continuous.len(),
        "continuous modes contain duplicates: {continuous:?}"
    );

    // 2. Stepwise 320x240..=1920x1080 step 16x16 (1080 - 240 = 840 = 52*16 + 8 -> snaps to 1072)
    let stepwise_16 = synthesize_stepwise_resolutions(320, 1920, 16, 240, 1080, 16);
    assert!(!stepwise_16.is_empty());
    for &(w, h) in &stepwise_16 {
        assert!(
            (320..=1920).contains(&w) && (w - 320) % 16 == 0,
            "width {w} not aligned to 320..=1920 step 16"
        );
        assert!(
            (240..=1080).contains(&h) && (h - 240) % 16 == 0,
            "height {h} not aligned to 240..=1080 step 16"
        );
        assert_ne!(h, 1080, "step 16 must not emit unaligned height 1080");
    }
    for expected in [(320, 240), (640, 480), (1280, 720), (1920, 1072)] {
        assert!(
            stepwise_16.contains(&expected),
            "stepwise (16x16) modes missing aligned mode {expected:?}: {stepwise_16:?}"
        );
    }
    let stepwise_16_unique: BTreeSet<(u32, u32)> = stepwise_16.iter().copied().collect();
    assert_eq!(
        stepwise_16_unique.len(),
        stepwise_16.len(),
        "stepwise (16x16) modes contain duplicates: {stepwise_16:?}"
    );

    // 3. Stepwise 320x240..=1920x1080 step 16x8 (840 is divisible by 8 -> includes 1920x1080)
    let stepwise_16x8 = synthesize_stepwise_resolutions(320, 1920, 16, 240, 1080, 8);
    assert!(!stepwise_16x8.is_empty());
    for &(w, h) in &stepwise_16x8 {
        assert!(
            (320..=1920).contains(&w) && (w - 320) % 16 == 0,
            "width {w} not aligned to 320..=1920 step 16"
        );
        assert!(
            (240..=1080).contains(&h) && (h - 240) % 8 == 0,
            "height {h} not aligned to 240..=1080 step 8"
        );
    }
    assert!(
        stepwise_16x8.contains(&(1920, 1080)),
        "stepwise (16x8) modes missing (1920, 1080): {stepwise_16x8:?}"
    );
    let stepwise_16x8_unique: BTreeSet<(u32, u32)> = stepwise_16x8.iter().copied().collect();
    assert_eq!(
        stepwise_16x8_unique.len(),
        stepwise_16x8.len(),
        "stepwise (16x8) modes contain duplicates: {stepwise_16x8:?}"
    );

    // 4. Fixed min == max (800x600, step 0) -> vec![(800, 600)]
    assert_eq!(
        synthesize_stepwise_resolutions(800, 800, 0, 600, 600, 0),
        vec![(800, 600)]
    );

    // 5. Invalid bounds -> empty vec
    let invalid_cases = [
        (0, 640, 1, 480, 480, 1),
        (640, 640, 1, 0, 480, 1),
        (1280, 640, 1, 480, 720, 1),
        (640, 1280, 1, 720, 480, 1),
    ];
    for (min_w, max_w, step_w, min_h, max_h, step_h) in invalid_cases {
        assert!(
            synthesize_stepwise_resolutions(min_w, max_w, step_w, min_h, max_h, step_h)
                .is_empty(),
            "expected empty vec for invalid bounds ({min_w}..={max_w} step {step_w}, {min_h}..={max_h} step {step_h})"
        );
    }
}

#[test]
fn open_and_query_caps_closes_fd_on_error_or_unsupported_caps_and_retries_eintr() {
    // 1. open_device_with_eintr retries EINTR and succeeds cleanly
    let mut open_attempts = 0usize;
    let fd = open_device_with_eintr(TEST_EINTR, || {
        open_attempts += 1;
        if open_attempts <= 2 {
            Err(io::Error::from_raw_os_error(TEST_EINTR))
        } else {
            Ok(42)
        }
    })
    .expect("open_device_with_eintr must retry EINTR and return Ok(42)");
    assert_eq!(fd, 42);
    assert_eq!(open_attempts, 3);

    // 2. open_and_query_caps_with closes fd once on query_caps_fn error (ENOTTY)
    let mut closed_fds = Vec::new();
    let err_res = open_and_query_caps_with(
        || Ok(42),
        |opened_fd| {
            assert_eq!(opened_fd, 42);
            Err(CameraError::Io(io::Error::from_raw_os_error(TEST_ENOTTY)))
        },
        |fd_to_close| closed_fds.push(fd_to_close),
    );
    assert!(
        matches!(err_res, Err(CameraError::Io(ref e)) if e.raw_os_error() == Some(TEST_ENOTTY)),
        "expected ENOTTY Io error, got {err_res:?}"
    );
    assert_eq!(closed_fds, vec![42]);

    // 3. open_and_query_caps_with closes fd once on Ok(None) (non-capture node)
    let mut closed_fds = Vec::new();
    let unsupported_res = open_and_query_caps_with(
        || Ok(42),
        |opened_fd| {
            assert_eq!(opened_fd, 42);
            Ok(None)
        },
        |fd_to_close| closed_fds.push(fd_to_close),
    );
    assert!(
        matches!(unsupported_res, Err(CameraError::DeviceNotFound(_))),
        "expected DeviceNotFound for non-capture node, got {unsupported_res:?}"
    );
    assert_eq!(closed_fds, vec![42]);

    // 4. open_and_query_caps_with returns Ok((42, MPLANE)) without closing fd when valid
    let mut closed_fds = Vec::new();
    let ok_res = open_and_query_caps_with(
        || Ok(42),
        |opened_fd| {
            assert_eq!(opened_fd, 42);
            Ok(Some(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE))
        },
        |fd_to_close| closed_fds.push(fd_to_close),
    )
    .expect("valid MPLANE device should succeed");
    assert_eq!(ok_res, (42, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE));
    assert!(closed_fds.is_empty(), "valid open must not close fd");
}

#[test]
fn validate_applied_pixel_format_rejects_silent_driver_override() {
    assert!(matches!(
        validate_applied_pixel_format(Some(PixelFormat::Mjpeg), PixelFormat::Yuyv),
        Err(CameraError::FormatNotSupported)
    ));
    assert!(validate_applied_pixel_format(Some(PixelFormat::Mjpeg), PixelFormat::Mjpeg).is_ok());
    assert!(validate_applied_pixel_format(None, PixelFormat::Yuyv).is_ok());
}

// ─── Issue #80: Non-Blocking V4L2 Dequeue with EAGAIN Retry & Deadline ──────

#[test]
fn dequeue_with_poll_and_eagain_retries_transient_would_block_then_succeeds() {
    let mut streaming = true;
    let mut poll_calls = 0usize;
    let mut dqbuf_calls = 0usize;

    let buf = dequeue_with_poll_and_eagain(
        Some(Duration::from_millis(500)),
        TEST_ENODEV,
        || streaming = false,
        || false,
        |_rem| {
            poll_calls += 1;
            Ok(LinuxPollOutcome::Ready)
        },
        || {
            dqbuf_calls += 1;
            if dqbuf_calls <= 2 {
                Err(io::Error::from(io::ErrorKind::WouldBlock))
            } else {
                Ok(99u32)
            }
        },
    )
    .expect("transient WouldBlock should retry and succeed");

    assert_eq!(buf, 99);
    assert_eq!(poll_calls, 3);
    assert_eq!(dqbuf_calls, 3);
    assert!(streaming);
}

#[test]
fn dequeue_with_poll_and_eagain_honors_shared_deadline_and_zero_timeout() {
    // 1. Finite deadline expires across repeated WouldBlock retries.
    let mut streaming = true;
    let err = dequeue_with_poll_and_eagain::<u32, _, _, _>(
        Some(Duration::from_millis(20)),
        TEST_ENODEV,
        || streaming = false,
        || false,
        |_rem| {
            std::thread::sleep(Duration::from_millis(8));
            Ok(LinuxPollOutcome::Ready)
        },
        || Err(io::Error::from(io::ErrorKind::WouldBlock)),
    );
    assert!(matches!(err, Err(CameraError::Timeout)));
    assert!(streaming);

    // 2. Zero timeout performs exactly one non-blocking probe and returns Timeout on WouldBlock.
    let mut zero_polls = 0usize;
    let err_zero = dequeue_with_poll_and_eagain::<u32, _, _, _>(
        Some(Duration::ZERO),
        TEST_ENODEV,
        || streaming = false,
        || false,
        |rem| {
            zero_polls += 1;
            assert_eq!(rem, Some(Duration::ZERO));
            Ok(LinuxPollOutcome::Ready)
        },
        || Err(io::Error::from(io::ErrorKind::WouldBlock)),
    );
    assert!(matches!(err_zero, Err(CameraError::Timeout)));
    assert_eq!(zero_polls, 1);
}

#[test]
fn dequeue_with_poll_and_eagain_honors_cancel_race_and_disconnect() {
    // 1. Cancel racing between poll() -> Ready and dqbuf() aborts before calling dqbuf().
    let mut streaming = true;
    let cancelled = std::cell::Cell::new(false);
    let mut dqbuf_called = false;
    let err = dequeue_with_poll_and_eagain::<u32, _, _, _>(
        Some(Duration::from_secs(5)),
        TEST_ENODEV,
        || streaming = false,
        || cancelled.get(),
        |_rem| {
            cancelled.set(true);
            Ok(LinuxPollOutcome::Ready)
        },
        || {
            dqbuf_called = true;
            Ok(1)
        },
    );
    assert!(matches!(err, Err(CameraError::Cancelled)));
    assert!(!dqbuf_called);
    assert!(streaming);

    // 2. ENODEV from dqbuf() marks streaming = false and returns Disconnected.
    let err_enodev = dequeue_with_poll_and_eagain::<u32, _, _, _>(
        None,
        TEST_ENODEV,
        || streaming = false,
        || false,
        |_rem| Ok(LinuxPollOutcome::Ready),
        || Err(io::Error::from_raw_os_error(TEST_ENODEV)),
    );
    assert!(matches!(err_enodev, Err(CameraError::Disconnected(_))));
    assert!(!streaming);

    // 3. Disconnected from poll() marks streaming = false and returns Disconnected.
    streaming = true;
    let err_poll_disc = dequeue_with_poll_and_eagain::<u32, _, _, _>(
        None,
        TEST_ENODEV,
        || streaming = false,
        || false,
        |_rem| Ok(LinuxPollOutcome::Disconnected),
        || Ok(1),
    );
    assert!(matches!(err_poll_disc, Err(CameraError::Disconnected(_))));
    assert!(!streaming);
}

// ─── Issue #81: Bounded V4L2 Enumeration Loop Guards ────────────────────────

#[test]
fn bounded_v4l2_enum_caps_non_terminating_drivers_and_honors_break_and_err() {
    use std::ops::ControlFlow;

    // 1. Non-terminating driver (always returns Ok) stops cleanly at `max_items`.
    let mut visited = Vec::new();
    bounded_v4l2_enum(MAX_V4L2_ENUM_FORMATS, Ok, |item| {
        visited.push(item);
        ControlFlow::Continue(())
    });
    assert_eq!(visited.len(), MAX_V4L2_ENUM_FORMATS as usize);
    assert_eq!(visited.first().copied(), Some(0));
    assert_eq!(visited.last().copied(), Some(MAX_V4L2_ENUM_FORMATS - 1));

    // 2. Normal driver returning Err at index 5 stops after 5 items.
    let mut count = 0usize;
    bounded_v4l2_enum(
        MAX_V4L2_ENUM_FRAME_SIZES,
        |idx| {
            if idx < 5 {
                Ok(idx)
            } else {
                Err(io::Error::from_raw_os_error(22))
            }
        },
        |_| {
            count += 1;
            ControlFlow::Continue(())
        },
    );
    assert_eq!(count, 5);

    // 3. Unknown descriptor type returning ControlFlow::Break terminates immediately.
    let mut queries = 0usize;
    bounded_v4l2_enum(
        MAX_V4L2_ENUM_FRAME_INTERVALS,
        |idx| {
            queries += 1;
            Ok(idx)
        },
        |item| {
            if item == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    assert_eq!(queries, 3);

    // 4. `max_items == 0` performs zero queries.
    let mut zero_queries = 0usize;
    bounded_v4l2_enum(
        0,
        |idx| {
            zero_queries += 1;
            Ok(idx)
        },
        |_| ControlFlow::Continue(()),
    );
    assert_eq!(zero_queries, 0);
}

#[test]
fn resolve_v4l2_device_path_rejects_traversal_and_non_canonical_indices() {
    assert_eq!(resolve_v4l2_device_path("0").unwrap(), "/dev/video0");
    assert_eq!(resolve_v4l2_device_path("12").unwrap(), "/dev/video12");
    assert_eq!(
        resolve_v4l2_device_path("/dev/video0").unwrap(),
        "/dev/video0"
    );
    assert_eq!(
        resolve_v4l2_device_path("/dev/v4l/by-id/usb-cam").unwrap(),
        "/dev/v4l/by-id/usb-cam"
    );

    for bad in [
        "",
        "0/../tty0",
        "0/../../etc/passwd",
        "0/foo",
        "+0",
        "-1",
        "00",
        "01",
        "video0",
        "999999999999",
        "/dev/video0\0",
        "0\0",
    ] {
        let err = resolve_v4l2_device_path(bad);
        assert!(
            matches!(err, Err(CameraError::DeviceNotFound(_))),
            "expected DeviceNotFound for '{bad:?}', got {err:?}"
        );
    }

    assert_eq!(parse_canonical_u32("0"), Some(0));
    assert_eq!(parse_canonical_u32("42"), Some(42));
    assert_eq!(parse_canonical_u32("+0"), None);
    assert_eq!(parse_canonical_u32("00"), None);
    assert_eq!(parse_canonical_u32("01"), None);
    assert_eq!(parse_canonical_u32(""), None);
}
