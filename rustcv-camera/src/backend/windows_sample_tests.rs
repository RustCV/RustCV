#![allow(clippy::manual_is_multiple_of)]

use super::*;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use crate::error::CameraError;
use crate::hal::{CancelHandle, ColorRange, ColorSpace, FrameSlot};
use crate::pixel_format::PixelFormat;

#[derive(Debug, Clone, PartialEq, Eq)]
struct MockSample {
    width: u32,
    height: u32,
    stride: usize,
    tag: u64,
}

fn mock_sample(width: u32, height: u32, tag: u64) -> MockSample {
    MockSample {
        width,
        height,
        stride: (width as usize) * 2,
        tag,
    }
}

fn snapshot(width: u32, height: u32, pixel_format: PixelFormat) -> MediaTypeSnapshot {
    let stride = (width as usize) * 2;
    MediaTypeSnapshot {
        width,
        height,
        stride,
        default_stride: stride as i32,
        pixel_format,
        color_space: ColorSpace::Bt709,
        color_range: ColorRange::Limited,
    }
}

// ─── Scenario 1: TOCTOU Interleaving Regression ───────────────────────────────

#[test]
fn toctou_interleaving_preserves_popped_frame_media_type() {
    let queue: MsmfSampleQueue<MockSample> =
        MsmfSampleQueue::with_cancel_handle(CancelHandle::new());
    let mt_720p = snapshot(1280, 720, PixelFormat::Yuyv);

    // 1. Producer pushes Frame N (640x480, no media type change).
    queue.push_sample(mock_sample(640, 480, 1), 1, 1_000, 100, None);

    // 2. Consumer pops Frame N via take_timeout.
    let env_n = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N");

    // 3. Before consumer processes Frame N, producer pushes Frame N+1 (1280x720)
    //    with MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.
    queue.push_sample(mock_sample(1280, 720, 2), 2, 2_000, 200, Some(mt_720p));

    // 4. Frame N MUST still have media_type == None (retains 640x480),
    //    while Frame N+1 carries Some(mt_720p).
    assert_eq!(env_n.sequence, 1);
    assert_eq!(env_n.sample, mock_sample(640, 480, 1));
    assert_eq!(env_n.media_type, None);

    let env_n1 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+1");
    assert_eq!(env_n1.sequence, 2);
    assert_eq!(env_n1.sample, mock_sample(1280, 720, 2));
    assert_eq!(env_n1.media_type, Some(mt_720p));
}

// ─── Scenario 2: Overwrite Latch Propagation & Drop Outside Mutex ────────────

#[test]
fn overwrite_latch_propagates_media_type_when_newer_sample_has_none() {
    let queue: MsmfSampleQueue<MockSample> = MsmfSampleQueue::new();
    let mt_720p = snapshot(1280, 720, PixelFormat::Yuyv);

    // Push N+1 with Some(mt_720p), then overwrite with N+2 having None before consumer pops.
    queue.push_sample(mock_sample(1280, 720, 1), 1, 1_000, 100, Some(mt_720p));
    queue.push_sample(mock_sample(1280, 720, 2), 2, 2_000, 200, None);

    let env = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+2");
    assert_eq!(env.sequence, 2);
    assert_eq!(env.sample, mock_sample(1280, 720, 2));
    assert_eq!(
        env.media_type,
        Some(mt_720p),
        "media_type latch from displaced Frame N+1 must propagate to Frame N+2"
    );
}

struct ReentrantDropItem {
    id: u64,
    latch: bool,
    slot: Arc<FrameSlot<ReentrantDropItem>>,
    dropped_called: Arc<AtomicBool>,
    observed_dropped: Arc<AtomicU64>,
}

impl Drop for ReentrantDropItem {
    fn drop(&mut self) {
        if self.id == 1 {
            // Re-entrantly locks FrameSlot::state; would deadlock if push_latest_with
            // dropped displaced T while still holding the mutex.
            let count = self.slot.dropped_count();
            self.observed_dropped.store(count, Ordering::SeqCst);
            self.dropped_called.store(true, Ordering::SeqCst);
        }
    }
}

#[test]
fn frame_slot_push_latest_with_drops_displaced_item_outside_mutex() {
    let (done_tx, done_rx) = mpsc::channel();

    let handle = thread::spawn(move || {
        let slot: Arc<FrameSlot<ReentrantDropItem>> = Arc::new(FrameSlot::new());
        let dropped_called = Arc::new(AtomicBool::new(false));
        let observed_dropped = Arc::new(AtomicU64::new(0));

        let item_1 = ReentrantDropItem {
            id: 1,
            latch: true,
            slot: Arc::clone(&slot),
            dropped_called: Arc::clone(&dropped_called),
            observed_dropped: Arc::clone(&observed_dropped),
        };
        let item_2 = ReentrantDropItem {
            id: 2,
            latch: false,
            slot: Arc::clone(&slot),
            dropped_called: Arc::clone(&dropped_called),
            observed_dropped: Arc::clone(&observed_dropped),
        };

        assert!(slot.push_latest_with(item_1, |_, _| {}).is_none());
        let displaced = slot.push_latest_with(item_2, |old, new| {
            if !new.latch && old.latch {
                new.latch = true;
            }
        });
        assert!(displaced.is_some());
        drop(displaced);

        assert!(
            dropped_called.load(Ordering::SeqCst),
            "displaced item Drop must run"
        );
        assert_eq!(
            observed_dropped.load(Ordering::SeqCst),
            1,
            "dropped_count() inside Drop must observe the updated count without deadlocking"
        );

        let popped = slot
            .take_timeout(Some(Duration::from_millis(50)))
            .expect("pop item_2");
        assert_eq!(popped.id, 2);
        assert!(popped.latch);
        // Prevent item_2 drop from touching anything unexpected; only id == 1 checks slot.
        drop(popped);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("push_latest_with deadlocked while dropping displaced item");
    handle.join().expect("worker join");
}

// ─── Scenario 3: Multiple Media Type Changes Before Consumption ──────────────

#[test]
fn multiple_media_type_changes_before_consumption_newest_wins() {
    let queue: MsmfSampleQueue<MockSample> = MsmfSampleQueue::new();
    let mt_720p = snapshot(1280, 720, PixelFormat::Yuyv);
    let mt_1080p = snapshot(1920, 1080, PixelFormat::Nv12);

    // Push N+1 (720p), overwrite with N+2 (1080p), overwrite with N+3 (None).
    queue.push_sample(mock_sample(1280, 720, 1), 1, 1_000, 100, Some(mt_720p));
    queue.push_sample(mock_sample(1920, 1080, 2), 2, 2_000, 200, Some(mt_1080p));
    queue.push_sample(mock_sample(1920, 1080, 3), 3, 3_000, 300, None);

    let env = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+3");
    assert_eq!(env.sequence, 3);
    assert_eq!(env.sample, mock_sample(1920, 1080, 3));
    assert_eq!(
        env.media_type,
        Some(mt_1080p),
        "newest media type change (1080p) must win over stale 720p"
    );

    // Direct overwrite of Some(mt_720p) by Some(mt_1080p) must also keep newest.
    queue.push_sample(mock_sample(1280, 720, 4), 4, 4_000, 400, Some(mt_720p));
    queue.push_sample(mock_sample(1920, 1080, 5), 5, 5_000, 500, Some(mt_1080p));

    let env_direct = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+5");
    assert_eq!(env_direct.sequence, 5);
    assert_eq!(env_direct.media_type, Some(mt_1080p));
}

// ─── Scenario 4: Sample-less CURRENTMEDIATYPECHANGED & Lifecycle ─────────────

#[test]
fn sample_less_media_type_changed_pending_and_reset_semantics() {
    let queue: MsmfSampleQueue<MockSample> = MsmfSampleQueue::new();
    let mt_720p = snapshot(1280, 720, PixelFormat::Yuyv);
    let mt_1080p = snapshot(1920, 1080, PixelFormat::Nv12);

    // 1. Sample-less CURRENTMEDIATYPECHANGED attaches to next sample with new_mt = None,
    //    and does not leak to subsequent samples.
    queue.record_pending_media_type(mt_720p);
    queue.push_sample(mock_sample(1280, 720, 1), 1, 1_000, 100, None);
    let env_1 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+1");
    assert_eq!(env_1.media_type, Some(mt_720p));

    queue.push_sample(mock_sample(1280, 720, 2), 2, 2_000, 200, None);
    let env_2 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+2");
    assert_eq!(env_2.media_type, None);

    // 2. Pending mt_720p followed by push_sample(..., Some(mt_1080p)) lets mt_1080p win
    //    and clears pending_media_type.
    queue.record_pending_media_type(mt_720p);
    queue.push_sample(mock_sample(1920, 1080, 3), 3, 3_000, 300, Some(mt_1080p));
    let env_3 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+3");
    assert_eq!(env_3.media_type, Some(mt_1080p));

    queue.push_sample(mock_sample(1920, 1080, 4), 4, 4_000, 400, None);
    let env_4 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+4");
    assert_eq!(
        env_4.media_type, None,
        "pending_media_type must be cleared when superseded by Some(mt_1080p)"
    );

    // 3. Multiple sample-less events before a sample arrives keep the latest pending snapshot.
    queue.record_pending_media_type(mt_720p);
    queue.record_pending_media_type(mt_1080p);
    queue.push_sample(mock_sample(1920, 1080, 5), 5, 5_000, 500, None);
    let env_5 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+5");
    assert_eq!(env_5.media_type, Some(mt_1080p));

    // 4. reset() clears any unconsumed pending_media_type and queued sample.
    queue.record_pending_media_type(mt_720p);
    queue.reset();
    queue.push_sample(mock_sample(640, 480, 6), 6, 6_000, 600, None);
    let env_6 = queue
        .take_timeout(Some(Duration::from_millis(50)))
        .expect("pop Frame N+6 after reset");
    assert_eq!(
        env_6.media_type, None,
        "reset() must clear unconsumed pending_media_type"
    );
}

#[test]
fn queue_timeout_close_and_disconnect_propagate_errors() {
    let queue: MsmfSampleQueue<MockSample> = MsmfSampleQueue::new();

    let err = queue
        .take_timeout(Some(Duration::from_millis(5)))
        .unwrap_err();
    assert!(matches!(err, CameraError::Timeout));

    queue.close();
    let err = queue
        .take_timeout(Some(Duration::from_millis(5)))
        .unwrap_err();
    assert!(matches!(err, CameraError::StreamNotStarted));

    queue.reset();
    queue.set_disconnected("usb unplugged");
    let err = queue
        .take_timeout(Some(Duration::from_millis(5)))
        .unwrap_err();
    assert!(matches!(err, CameraError::Disconnected(_)));
}

// ─── Scenario 5: Concurrent Producer / Consumer Stress Test ──────────────────

#[test]
fn concurrent_producer_consumer_stress_2000_frames_zero_toctou_mismatch() {
    const TOTAL_FRAMES: u64 = 2_000;
    const RESOLUTIONS: [(u32, u32, PixelFormat); 4] = [
        (640, 480, PixelFormat::Yuyv),
        (1280, 720, PixelFormat::Nv12),
        (1920, 1080, PixelFormat::Bgr24),
        (800, 600, PixelFormat::Yuyv),
    ];

    let (done_tx, done_rx) = mpsc::channel();

    let driver = thread::spawn(move || {
        let queue = Arc::new(MsmfSampleQueue::<MockSample>::new());
        let (ready_tx, ready_rx) = mpsc::channel();

        let consumer_q = Arc::clone(&queue);
        let consumer = thread::spawn(move || {
            let mut active_mt = snapshot(RESOLUTIONS[0].0, RESOLUTIONS[0].1, RESOLUTIONS[0].2);
            let mut last_seq = 0u64;
            let mut consumed = 0u64;

            ready_tx.send(()).expect("signal consumer ready");

            loop {
                let env = consumer_q
                    .take_timeout(Some(Duration::from_secs(5)))
                    .expect("consumer take_timeout");
                assert!(
                    env.sequence > last_seq,
                    "sequence must increase monotonically (prev={last_seq}, cur={})",
                    env.sequence
                );
                last_seq = env.sequence;

                if let Some(mt) = env.media_type {
                    active_mt = mt;
                }

                assert_eq!(
                    (active_mt.width, active_mt.height, active_mt.stride),
                    (env.sample.width, env.sample.height, env.sample.stride),
                    "TOCTOU metadata mismatch at sequence {}: active_mt={}x{} (stride {}) vs sample={}x{} (stride {})",
                    env.sequence,
                    active_mt.width,
                    active_mt.height,
                    active_mt.stride,
                    env.sample.width,
                    env.sample.height,
                    env.sample.stride,
                );

                consumed += 1;
                if env.sequence == TOTAL_FRAMES {
                    break;
                }
            }

            (consumed, last_seq)
        });

        ready_rx.recv().expect("wait for consumer ready");

        let mut res_idx = 0usize;
        let mut transition_count = 0usize;
        for seq in 1..=TOTAL_FRAMES {
            let new_mt = if seq > 1 && (seq - 1) % 17 == 0 {
                res_idx = (res_idx + 1) % RESOLUTIONS.len();
                transition_count += 1;
                let (w, h, fmt) = RESOLUTIONS[res_idx];
                let mt = snapshot(w, h, fmt);
                if transition_count % 3 == 0 {
                    // Simulate sample-less MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.
                    queue.record_pending_media_type(mt);
                    None
                } else {
                    Some(mt)
                }
            } else {
                None
            };

            let (w, h, _) = RESOLUTIONS[res_idx];
            queue.push_sample(
                mock_sample(w, h, seq),
                seq,
                (seq as i64) * 333_333,
                seq * 33_333,
                new_mt,
            );

            if seq % 8 == 0 {
                thread::yield_now();
            }
        }

        let (consumed, last_seq) = consumer.join().expect("consumer join");
        assert!(consumed > 0);
        assert_eq!(last_seq, TOTAL_FRAMES);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(15))
        .expect("2,000-frame concurrent stress test timed out");
    driver.join().expect("stress driver join");
}
