use super::*;

use crate::error::CameraError;

// ─── Test Helpers ────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum StubProbe {
    Video(&'static str),
    NonVideo,
    Unavailable,
    PermissionDenied(&'static str),
    IoError(&'static str),
}

fn run_probe_sequence(
    outcomes: &[StubProbe],
) -> (
    std::result::Result<(u32, &'static str), CameraError>,
    Vec<u32>,
) {
    let mut probed = Vec::new();
    let stream_count = u32::try_from(outcomes.len()).expect("test stream count fits in u32");
    let res = select_first_video_stream(stream_count, |idx| {
        probed.push(idx);
        match outcomes[idx as usize] {
            StubProbe::Video(tag) => Ok(StreamProbe::Video(tag)),
            StubProbe::NonVideo => Ok(StreamProbe::NonVideo),
            StubProbe::Unavailable => Ok(StreamProbe::Unavailable),
            StubProbe::PermissionDenied(msg) => Err(CameraError::PermissionDenied(msg.to_string())),
            StubProbe::IoError(msg) => Err(CameraError::Io(std::io::Error::other(msg))),
        }
    });
    (res, probed)
}

// ─── 1. Normal Multi-Stream Selection ────────────────────────────────────────

#[test]
fn select_first_video_stream_picks_lowest_video_index_and_short_circuits() {
    let cases: &[(&[StubProbe], (u32, &str), &[u32], &str)] = &[
        (
            &[StubProbe::Video("rgb0"), StubProbe::Video("ir1")],
            (0, "rgb0"),
            &[0],
            "stream 0 is video -> picks 0 and stops probing",
        ),
        (
            &[StubProbe::NonVideo, StubProbe::Video("rgb1")],
            (1, "rgb1"),
            &[0, 1],
            "stream 0 audio, stream 1 video -> picks 1",
        ),
        (
            &[
                StubProbe::NonVideo,
                StubProbe::NonVideo,
                StubProbe::Video("rgb2"),
            ],
            (2, "rgb2"),
            &[0, 1, 2],
            "stream 0 metadata, stream 1 audio, stream 2 video -> picks 2",
        ),
        (
            &[
                StubProbe::NonVideo,
                StubProbe::Video("rgb1"),
                StubProbe::Video("ir2"),
            ],
            (1, "rgb1"),
            &[0, 1],
            "audio + RGB + IR -> picks lowest-index video stream (1) and stops",
        ),
    ];

    for &(outcomes, expected_winner, expected_probed, label) in cases {
        let (res, probed) = run_probe_sequence(outcomes);
        let winner = res.unwrap_or_else(|e| panic!("{label}: unexpected error {e:?}"));
        assert_eq!(winner, expected_winner, "winner mismatch for: {label}");
        assert_eq!(
            probed.as_slice(),
            expected_probed,
            "probe sequence mismatch for: {label}"
        );
    }
}

#[test]
fn select_first_video_stream_supports_move_only_handler() {
    #[derive(Debug, PartialEq, Eq)]
    struct MoveOnlyHandler(u32);

    let res = select_first_video_stream(3, |idx| match idx {
        0 => Ok(StreamProbe::NonVideo),
        1 => Ok(StreamProbe::Video(MoveOnlyHandler(42))),
        _ => panic!("should short-circuit before probing stream {idx}"),
    });

    assert_eq!(
        res.expect("stream 1 video should succeed"),
        (1, MoveOnlyHandler(42))
    );
}

// ─── 2. Resilient Fallback & Fatal Error Propagation ─────────────────────────

#[test]
fn select_first_video_stream_skips_unavailable_descriptors() {
    let cases: &[(&[StubProbe], (u32, &str), &[u32], &str)] = &[
        (
            &[StubProbe::Unavailable, StubProbe::Video("rgb1")],
            (1, "rgb1"),
            &[0, 1],
            "unavailable stream 0 -> skips to video stream 1",
        ),
        (
            &[
                StubProbe::Unavailable,
                StubProbe::NonVideo,
                StubProbe::Unavailable,
                StubProbe::Video("rgb3"),
                StubProbe::Video("ir4"),
            ],
            (3, "rgb3"),
            &[0, 1, 2, 3],
            "mixed unavailable/non-video before video stream 3",
        ),
    ];

    for &(outcomes, expected_winner, expected_probed, label) in cases {
        let (res, probed) = run_probe_sequence(outcomes);
        let winner = res.unwrap_or_else(|e| panic!("{label}: unexpected error {e:?}"));
        assert_eq!(winner, expected_winner, "winner mismatch for: {label}");
        assert_eq!(
            probed.as_slice(),
            expected_probed,
            "probe sequence mismatch for: {label}"
        );
    }
}

#[test]
fn select_first_video_stream_propagates_fatal_probe_errors_immediately() {
    let (res_perm, probed_perm) = run_probe_sequence(&[
        StubProbe::PermissionDenied("denied"),
        StubProbe::Video("rgb1"),
    ]);
    assert!(
        matches!(res_perm, Err(CameraError::PermissionDenied(ref msg)) if msg == "denied"),
        "expected PermissionDenied propagation, got {res_perm:?}"
    );
    assert_eq!(
        probed_perm,
        vec![0],
        "fatal error on stream 0 must stop probing immediately"
    );

    let (res_io, probed_io) = run_probe_sequence(&[
        StubProbe::NonVideo,
        StubProbe::IoError("descriptor failure"),
        StubProbe::Video("rgb2"),
    ]);
    assert!(
        matches!(res_io, Err(CameraError::Io(ref err)) if err.to_string().contains("descriptor failure")),
        "expected Io error propagation, got {res_io:?}"
    );
    assert_eq!(
        probed_io,
        vec![0, 1],
        "fatal error on stream 1 must stop before probing stream 2"
    );
}

// ─── 3. Edge Cases (Zero Streams & No Video Streams) ─────────────────────────

#[test]
fn select_first_video_stream_handles_zero_and_non_video_devices() {
    let cases: &[(&[StubProbe], &[u32], &str)] = &[
        (&[], &[], "stream_count == 0 never invokes probe"),
        (
            &[StubProbe::NonVideo],
            &[0],
            "single audio/metadata-only stream",
        ),
        (
            &[
                StubProbe::NonVideo,
                StubProbe::NonVideo,
                StubProbe::NonVideo,
            ],
            &[0, 1, 2],
            "all streams NonVideo",
        ),
        (
            &[StubProbe::Unavailable, StubProbe::Unavailable],
            &[0, 1],
            "all streams Unavailable",
        ),
        (
            &[
                StubProbe::NonVideo,
                StubProbe::Unavailable,
                StubProbe::NonVideo,
            ],
            &[0, 1, 2],
            "mix of NonVideo and Unavailable",
        ),
    ];

    for &(outcomes, expected_probed, label) in cases {
        let (res, probed) = run_probe_sequence(outcomes);
        assert!(
            matches!(res, Err(CameraError::FormatNotSupported)),
            "expected FormatNotSupported for {label}, got {res:?}"
        );
        assert_eq!(
            probed.as_slice(),
            expected_probed,
            "probe sequence mismatch for: {label}"
        );
    }
}
