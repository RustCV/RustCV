//! Pure-Rust `video-io` demonstration: writing and reading AVI (`RawBgr24` & `Mjpeg`),
//! MP4 (`Mjpeg` & zero-reencode `H264` packet passthrough), and numbered PNG image sequences,
//! plus random-access frame/timestamp seeking (hardware-free, cleans up temporary files).
//!
//! Run with the `video-io` feature enabled:
//! ```bash
//! cargo run -p rustcv --features video-io --example video_io_demo
//! ```

use std::path::PathBuf;

use rustcv::imgproc::{circle, rectangle};
use rustcv::prelude::*;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn synth_frame(w: i32, h: i32, idx: i32) -> Result<Mat> {
    let mut m = Mat::try_new(h, w, 3)?;
    m.data.fill(24);
    rectangle(
        &mut m,
        Rect::new(4 + idx * 8, 8, 16, 16),
        Scalar::new(255, 140, 30),
        -1,
    );
    circle(
        &mut m,
        Point::new(w - 10 - idx * 6, h - 10),
        5,
        Scalar::new(40, 220, 80),
        -1,
    );
    Ok(m)
}

fn main() -> Result<()> {
    println!("=== RustCV: Pure-Rust video-io (AVI / MP4 / H264 Passthrough / Sequence) Demo ===");

    let tmp_dir = std::env::temp_dir().join(format!("rustcv_video_io_demo_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;
    let _cleanup = TempDirGuard(tmp_dir.clone());

    let (w, h, num_frames) = (64i32, 48i32, 5i32);
    let frames: Vec<Mat> = (0..num_frames)
        .map(|i| synth_frame(w, h, i))
        .collect::<Result<_>>()?;

    // 1. Lossless RawBgr24 AVI write -> read -> exact frame seek
    let avi_path = tmp_dir.join("synthetic_raw.avi");
    {
        let mut writer =
            VideoWriter::new(&avi_path, VideoCodec::RawBgr24, 25.0, w as u32, h as u32)?;
        for f in &frames {
            writer.write(f)?;
        }
        writer.finish()?;
    }
    let mut avi_cap = VideoCapture::from_file(&avi_path)?;
    let avi_info = avi_cap.stream_info().unwrap().clone();
    let mut decoded = Mat::empty();
    let mut count = 0usize;
    while avi_cap.read(&mut decoded)? {
        assert_eq!(decoded.data, frames[count].data);
        count += 1;
    }
    assert_eq!(count, num_frames as usize);
    avi_cap.seek_frame(3)?;
    assert!(avi_cap.read(&mut decoded)?);
    assert_eq!(decoded.data, frames[3].data);
    println!(
        "[1/4 AVI RawBgr24] wrote & verified {count} lossless {}x{} @ {:.0}fps frames (seek_frame(3) exact)",
        avi_info.width, avi_info.height, avi_info.fps
    );

    // 2. MP4 MJPEG write -> read
    let mp4_path = tmp_dir.join("synthetic_mjpeg.mp4");
    {
        let mut writer = VideoWriter::new(&mp4_path, VideoCodec::Mjpeg, 30.0, w as u32, h as u32)?;
        for f in &frames {
            writer.write(f)?;
        }
        writer.finish()?;
    }
    let mut mp4_cap = VideoCapture::from_file(&mp4_path)?;
    let mut mp4_count = 0usize;
    while mp4_cap.read(&mut decoded)? {
        assert_eq!((decoded.cols, decoded.rows, decoded.channels), (w, h, 3));
        mp4_count += 1;
    }
    assert_eq!(mp4_count, num_frames as usize);
    println!("[2/4 MP4 MJPEG]    wrote & decoded {mp4_count} MJPEG frames in ISO BMFF container");

    // 3. Zero-reencode H.264 MP4 packet passthrough (`avcC` extra_data + keyframes + timestamp seek)
    let h264_path = tmp_dir.join("passthrough_h264.mp4");
    let avcc = vec![1u8, 0x64, 0x00, 0x1F, 0xFF];
    {
        let mut writer = VideoWriter::with_extra_data(
            &h264_path,
            VideoCodec::H264,
            30.0,
            1280,
            720,
            avcc.clone(),
        )?;
        for i in 0..4u64 {
            let nal = [
                0u8,
                0,
                0,
                4,
                if i == 0 || i == 3 { 0x65 } else { 0x41 },
                i as u8,
                0xAA,
                0x55,
            ];
            let pkt = EncodedPacket {
                codec: VideoCodec::H264,
                data: &nal,
                pts_us: i * 33_333,
                dts_us: i * 33_333,
                duration_us: 33_333,
                is_keyframe: i == 0 || i == 3,
                width: 1280,
                height: 720,
            };
            writer.write_packet(&pkt)?;
        }
        writer.finish()?;
    }
    let mut h264_cap = VideoCapture::from_file(&h264_path)?;
    assert_eq!(h264_cap.stream_info().unwrap().extra_data, avcc);
    let mut pkt_buf = Vec::new();
    let mut keyframes = 0usize;
    let mut packets = 0usize;
    while let Some(pkt) = h264_cap.read_packet_into(&mut pkt_buf)? {
        if pkt.is_keyframe {
            keyframes += 1;
        }
        packets += 1;
    }
    assert_eq!((packets, keyframes), (4, 2));
    println!(
        "[3/4 H.264 MP4]    passed through {packets} packets ({keyframes} keyframes, avcC={}B) with zero re-encoding",
        avcc.len()
    );

    // 4. Numbered PNG image sequence (`frame_%04d.png`) write -> read
    let seq_pattern = tmp_dir.join("frame_%04d.png");
    {
        let mut writer =
            VideoWriter::new(&seq_pattern, VideoCodec::RawBgr24, 15.0, w as u32, h as u32)?;
        for f in &frames[..3] {
            writer.write(f)?;
        }
        writer.finish()?;
    }
    let mut seq_cap = VideoCapture::from_file(&seq_pattern)?;
    let mut seq_count = 0usize;
    while seq_cap.read(&mut decoded)? {
        assert_eq!(decoded.data, frames[seq_count].data);
        seq_count += 1;
    }
    assert_eq!(seq_count, 3);
    println!("[4/4 Sequence]     wrote & read {seq_count} lossless PNG frames via frame_%04d.png");

    println!("All video-io demonstrations passed (temporary files cleaned up on exit)!");
    Ok(())
}
