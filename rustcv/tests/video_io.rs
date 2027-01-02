//! Integration tests for pure-Rust `video-io` (`VideoCapture::from_file`, `VideoWriter`,
//! AVI/MP4/image-sequence containers, seeking, zero-reencode `EncodedPacket` passthrough,
//! and corrupt/OOM-bomb container rejection).
//!
//! All synthetic media files are generated in temporary directories and cleaned up automatically
//! (zero binary fixtures committed).

#![cfg(all(feature = "video-io", not(target_arch = "wasm32")))]

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rustcv::core::mat::{ElementType, Mat};
use rustcv::error::RustCvError;
use rustcv::videoio::container::{AviDemuxer, Mp4Demuxer};
use rustcv::videoio::{EncodedPacket, VideoCapture, VideoCodec, VideoDecodeLimits, VideoWriter};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustcv_video_io_test_{tag}_{}_{id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct DirCleanup(PathBuf);
impl Drop for DirCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_frame(rows: i32, cols: i32, frame_idx: u8, extra_pad: usize) -> Mat {
    let row_bytes = (cols as usize) * 3;
    let step = row_bytes + extra_pad;
    let mut data = vec![0xA5u8; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            let off = r * step + c * 3;
            data[off] = ((c * 7 + usize::from(frame_idx) * 37) % 256) as u8;
            data[off + 1] = ((r * 11 + usize::from(frame_idx) * 53) % 256) as u8;
            data[off + 2] = (((r + c) * 5 + usize::from(frame_idx) * 19) % 256) as u8;
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, 3, ElementType::U8).unwrap()
}

#[test]
fn avi_raw_bgr24_and_mjpeg_roundtrip_seek_and_packet_passthrough() {
    let dir = unique_temp_dir("avi");
    let _cleanup = DirCleanup(dir.clone());

    // 1. Lossless RawBgr24 AVI roundtrip on odd width (35x24 -> tests 4-byte DIB row alignment!)
    let raw_path = dir.join("raw_odd.avi");
    let frames: Vec<Mat> = (0..5u8).map(|i| make_frame(24, 35, i, 7)).collect();
    {
        let mut writer = VideoWriter::new(&raw_path, VideoCodec::RawBgr24, 25.0, 35, 24).unwrap();
        for f in &frames {
            writer.write(f).unwrap();
        }
        assert_eq!(writer.frames_written(), 5);
        writer.finish().unwrap();
    }

    let mut cap = VideoCapture::from_file(&raw_path).unwrap();
    let info = cap.stream_info().unwrap().clone();
    assert_eq!(info.width, 35);
    assert_eq!(info.height, 24);
    assert_eq!(info.codec, VideoCodec::RawBgr24);
    assert_eq!(info.frame_count, Some(5));
    assert!((info.fps - 25.0).abs() < 1e-3);

    let mut decoded = Mat::empty();
    for (idx, expected) in frames.iter().enumerate() {
        assert!(cap.read(&mut decoded).unwrap(), "frame {idx}");
        assert_eq!((decoded.rows, decoded.cols, decoded.channels), (24, 35, 3));
        assert_eq!(
            decoded.data,
            expected.clone_packed().data,
            "RawBgr24 AVI frame {idx} mismatch"
        );
    }
    assert!(!cap.read(&mut decoded).unwrap()); // EOF

    // Exact frame seek + timestamp seek
    cap.seek_frame(3).unwrap();
    assert!(cap.read(&mut decoded).unwrap());
    assert_eq!(decoded.data, frames[3].clone_packed().data);

    // At 25 fps (40_000 us/frame), timestamp 80_000 us lands on frame 2
    cap.seek_timestamp_us(80_000).unwrap();
    assert!(cap.read(&mut decoded).unwrap());
    assert_eq!(decoded.data, frames[2].clone_packed().data);

    // 2. MJPEG AVI roundtrip + zero-reencode packet passthrough copy
    let mjpg_path = dir.join("mjpg.avi");
    let copy_path = dir.join("mjpg_copy.avi");
    {
        let mut writer = VideoWriter::new(&mjpg_path, VideoCodec::Mjpeg, 30.0, 32, 24).unwrap();
        for i in 0..4u8 {
            writer.write(&make_frame(24, 32, i, 5)).unwrap();
        }
        writer.finish().unwrap();
    }

    let mut mjpg_cap = VideoCapture::from_file(&mjpg_path).unwrap();
    assert_eq!(mjpg_cap.stream_info().unwrap().codec, VideoCodec::Mjpeg);
    let mut pkt_buf = Vec::new();
    let mut passthrough_writer =
        VideoWriter::new(&copy_path, VideoCodec::Mjpeg, 30.0, 32, 24).unwrap();
    let mut pkt_count = 0usize;
    while let Some(pkt) = mjpg_cap.read_packet_into(&mut pkt_buf).unwrap() {
        assert_eq!(pkt.codec, VideoCodec::Mjpeg);
        assert!(pkt.is_keyframe);
        assert!(!pkt.data.is_empty());
        passthrough_writer.write_packet(&pkt).unwrap();
        pkt_count += 1;
    }
    assert_eq!(pkt_count, 4);
    passthrough_writer.finish().unwrap();

    let mut copy_cap = VideoCapture::from_file(&copy_path).unwrap();
    let mut out = Mat::empty();
    let mut decoded_count = 0usize;
    while copy_cap.read(&mut out).unwrap() {
        assert_eq!((out.rows, out.cols, out.channels), (24, 32, 3));
        decoded_count += 1;
    }
    assert_eq!(decoded_count, 4);
}

#[test]
fn mp4_mjpeg_and_h264_h265_passthrough_roundtrip_and_seek() {
    let dir = unique_temp_dir("mp4");
    let _cleanup = DirCleanup(dir.clone());

    // 1. MP4 MJPEG write -> read + seek
    let mjpg_mp4 = dir.join("clip.mp4");
    {
        let mut writer = VideoWriter::new(&mjpg_mp4, VideoCodec::Mjpeg, 20.0, 32, 24).unwrap();
        for i in 0..4u8 {
            writer.write(&make_frame(24, 32, i, 3)).unwrap();
        }
        writer.finish().unwrap();
    }
    let mut cap = VideoCapture::from_file(&mjpg_mp4).unwrap();
    let info = cap.stream_info().unwrap().clone();
    assert_eq!(info.codec, VideoCodec::Mjpeg);
    assert_eq!(info.width, 32);
    assert_eq!(info.height, 24);
    assert_eq!(info.frame_count, Some(4));

    let mut mat = Mat::empty();
    let mut seen = 0usize;
    while cap.read(&mut mat).unwrap() {
        assert_eq!((mat.rows, mat.cols, mat.channels), (24, 32, 3));
        seen += 1;
    }
    assert_eq!(seen, 4);

    cap.seek_frame(2).unwrap();
    assert!(cap.read(&mut mat).unwrap());
    assert!(cap.read(&mut mat).unwrap());
    assert!(!cap.read(&mut mat).unwrap());

    // 2. MP4 H.264 & H.265 zero-reencode packet passthrough with avcC / hvcC extra_data & keyframes
    for (codec, fname, extra) in [
        (
            VideoCodec::H264,
            "stream_h264.mp4",
            vec![1u8, 0x64, 0x00, 0x1F, 0xFF],
        ),
        (
            VideoCodec::H265,
            "stream_h265.mp4",
            vec![1u8, 0x01, 0x60, 0x00, 0x00, 0x03],
        ),
    ] {
        let path = dir.join(fname);
        let payloads: Vec<Vec<u8>> = vec![
            vec![0x00, 0x00, 0x00, 0x04, 0x65, 0xAA, 0xBB, 0xCC],
            vec![0x00, 0x00, 0x00, 0x03, 0x41, 0x11, 0x22],
            vec![0x00, 0x00, 0x00, 0x03, 0x41, 0x33, 0x44],
            vec![0x00, 0x00, 0x00, 0x05, 0x65, 0xDE, 0xAD, 0xBE, 0xEF],
        ];
        {
            let mut writer =
                VideoWriter::with_extra_data(&path, codec, 30.0, 640, 480, extra.clone()).unwrap();
            for (i, payload) in payloads.iter().enumerate() {
                let pkt = EncodedPacket {
                    codec,
                    data: payload,
                    pts_us: (i as u64) * 33_333,
                    dts_us: (i as u64) * 33_333,
                    duration_us: 33_333,
                    is_keyframe: i == 0 || i == 3,
                    width: 640,
                    height: 480,
                };
                writer.write_packet(&pkt).unwrap();
            }
            writer.finish().unwrap();
        }

        let mut p_cap = VideoCapture::from_file(&path).unwrap();
        let p_info = p_cap.stream_info().unwrap().clone();
        assert_eq!(p_info.codec, codec);
        assert_eq!(p_info.width, 640);
        assert_eq!(p_info.height, 480);
        assert_eq!(p_info.frame_count, Some(4));
        assert_eq!(p_info.extra_data, extra);

        // Pixel `read()` on H264/H265 must return UnsupportedFormat directing callers to read_packet_into
        assert!(matches!(
            p_cap.read(&mut mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let mut buf = Vec::new();
        for (i, expected_payload) in payloads.iter().enumerate() {
            let pkt = p_cap.read_packet_into(&mut buf).unwrap().unwrap();
            assert_eq!(pkt.codec, codec);
            assert_eq!(pkt.data, expected_payload.as_slice());
            assert_eq!(pkt.is_keyframe, i == 0 || i == 3);
            assert_eq!(pkt.width, 640);
            assert_eq!(pkt.height, 480);
        }
        assert!(p_cap.read_packet_into(&mut buf).unwrap().is_none());

        // Seek back to keyframe 3 via timestamp
        p_cap.seek_timestamp_us(99_999).unwrap();
        let pkt3 = p_cap.read_packet_into(&mut buf).unwrap().unwrap();
        assert_eq!(pkt3.data, payloads[3].as_slice());
        assert!(pkt3.is_keyframe);
    }
}

#[test]
fn image_sequence_pattern_and_directory_roundtrip() {
    let dir = unique_temp_dir("seq");
    let _cleanup = DirCleanup(dir.clone());
    let pattern = dir.join("frame_%04d.png");

    let frames: Vec<Mat> = (0..3u8).map(|i| make_frame(16, 20, i, 4)).collect();
    {
        let mut writer = VideoWriter::new(&pattern, VideoCodec::RawBgr24, 15.0, 20, 16).unwrap();
        for f in &frames {
            writer.write(f).unwrap();
        }
        assert_eq!(writer.frames_written(), 3);
        writer.finish().unwrap();
    }

    // Open by printf pattern
    let mut cap = VideoCapture::from_file(&pattern).unwrap();
    assert_eq!(cap.stream_info().unwrap().frame_count, Some(3));
    let mut out = Mat::empty();
    for expected in &frames {
        assert!(cap.read(&mut out).unwrap());
        assert_eq!(out.data, expected.clone_packed().data);
    }
    assert!(!cap.read(&mut out).unwrap());

    // Open by directory path (sorted lexicographically)
    let mut dir_cap = VideoCapture::from_file(&dir).unwrap();
    assert_eq!(dir_cap.stream_info().unwrap().frame_count, Some(3));
    dir_cap.seek_frame(2).unwrap();
    assert!(dir_cap.read(&mut out).unwrap());
    assert_eq!(out.data, frames[2].clone_packed().data);
}

#[test]
fn corrupt_truncated_and_oom_bomb_containers_are_rejected_without_panic() {
    let tight = VideoDecodeLimits {
        max_width: 128,
        max_height: 128,
        max_packet_bytes: 4096,
        max_frames: 32,
    };

    // Random/truncated headers must cleanly return Err without panicking.
    for garbage in [
        &b""[..],
        &b"RIFF\xFF\xFF\xFF\xFFAVI "[..],
        &b"\x00\x00\x00\x08ftypisom\x00\x00\x00\x00moov"[..],
        &b"\x00\x00\x00\x01moov\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF"[..],
        &[0xFFu8; 64][..],
    ] {
        assert!(AviDemuxer::open_with_limits(Cursor::new(garbage), tight).is_err());
        assert!(Mp4Demuxer::open_with_limits(Cursor::new(garbage), tight).is_err());
    }

    // Atomic TempFileGuard: dropping VideoWriter without finish() must NOT leave a truncated file!
    let dir = unique_temp_dir("atomic_drop");
    let _cleanup = DirCleanup(dir.clone());
    let target = dir.join("aborted.avi");
    {
        let mut w = VideoWriter::new(&target, VideoCodec::RawBgr24, 30.0, 16, 16).unwrap();
        w.write(&make_frame(16, 16, 0, 0)).unwrap();
        // Drop without calling `finish()`
    }
    assert!(
        !target.exists(),
        "unfinished VideoWriter must not publish output file"
    );
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        0,
        "TempFileGuard must clean up sibling temp file on drop"
    );
}
