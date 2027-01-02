#![no_main]

use libfuzzer_sys::fuzz_target;
use rustcv_camera::decode::{decode_frame_with_limits, ensure_mjpeg_huffman_tables};
use rustcv_camera::{Frame, FrameDecodeLimits, Mat, PixelFormat};

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }

    let fmt_sel = data[0];
    let width = u32::from(u16::from_le_bytes([data[1], data[2]]));
    let height = u32::from(u16::from_le_bytes([data[3], data[4]]));
    let stride = usize::from(u16::from_le_bytes([data[5], data[6]]));
    let max_dim = u32::from(data[7]).max(1) * 4;
    let payload = &data[8..];

    let pixel_format = match fmt_sel % 6 {
        0 => PixelFormat::Mjpeg,
        1 => PixelFormat::Yuyv,
        2 => PixelFormat::Nv12,
        3 => PixelFormat::Bgr24,
        4 => PixelFormat::Rgb24,
        _ => PixelFormat::Bgra32,
    };

    // Always exercise Annex K DHT repair directly on arbitrary bytes.
    let _ = ensure_mjpeg_huffman_tables(payload);

    let limits = FrameDecodeLimits::default()
        .with_max_dimensions(max_dim.min(512), max_dim.min(512))
        .with_max_output_bytes(4 * 1024 * 1024);

    let frame = Frame::from_slice(payload, width, height, stride, pixel_format, 0, 0);
    let mut mat = Mat::new();
    let _ = decode_frame_with_limits(&frame, &mut mat, limits, None);
});
