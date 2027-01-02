#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use rustcv::videoio::container::{AviDemuxer, Mp4Demuxer};
use rustcv::videoio::VideoDecodeLimits;

fuzz_target!(|data: &[u8]| {
    let limits = VideoDecodeLimits {
        max_width: 256,
        max_height: 256,
        max_packet_bytes: 64 * 1024,
        max_frames: 256,
    };

    let mut pkt_buf = Vec::new();

    if let Ok(mut avi) = AviDemuxer::open_with_limits(Cursor::new(data), limits) {
        let count = avi.stream_info().frame_count.unwrap_or(0);
        for _ in 0..8 {
            match avi.read_packet_into(&mut pkt_buf) {
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            }
        }
        let _ = avi.seek_frame(count / 2);
        let _ = avi.read_packet_into(&mut pkt_buf);
        let _ = avi.seek_frame(count.saturating_add(1));
        let _ = avi.seek_timestamp_us(123_456);
        let _ = avi.read_packet_into(&mut pkt_buf);
    }

    if let Ok(mut mp4) = Mp4Demuxer::open_with_limits(Cursor::new(data), limits) {
        let count = mp4.stream_info().frame_count.unwrap_or(0);
        for _ in 0..8 {
            match mp4.read_packet_into(&mut pkt_buf) {
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            }
        }
        let _ = mp4.seek_frame(count / 2);
        let _ = mp4.read_packet_into(&mut pkt_buf);
        let _ = mp4.seek_frame(count.saturating_add(1));
        let _ = mp4.seek_timestamp_us(123_456);
        let _ = mp4.read_packet_into(&mut pkt_buf);
    }
});
