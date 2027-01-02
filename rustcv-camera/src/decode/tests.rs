use std::borrow::Cow;

use super::dht::MJPEG_ANNEX_K_DHT;
#[cfg(not(feature = "turbojpeg"))]
use super::mjpeg::estimate_zune_coeff_working_set_bytes;
use super::mjpeg::{
    has_eoi_after_sos, try_resize_vec, validate_turbojpeg_working_set, ScratchStageGuard,
};
use super::*;

#[test]
fn yuyv_to_bgr_basic() {
    let yuyv = [235u8, 128, 235, 128];
    let mut bgr = [0u8; 6];
    yuyv_to_bgr(&yuyv, &mut bgr, 2, 1);

    for i in 0..2 {
        assert!(bgr[i * 3] > 240);
        assert!(bgr[i * 3 + 1] > 240);
        assert!(bgr[i * 3 + 2] > 240);
    }
}

#[test]
fn yuyv_colorimetry_full_vs_limited_and_bt709_differ_accurately() {
    // Y=16, U=128, V=128 maps to black (0) in Limited range, but dark gray (16) in Full range.
    let yuyv = [16u8, 128, 16, 128];
    let mut mat_limited = Mat::new();
    let mut mat_full = Mat::new();

    Frame::from_slice(&yuyv, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
        .with_colorimetry(ColorSpace::Bt601, ColorRange::Limited)
        .decode_into(&mut mat_limited)
        .unwrap();
    Frame::from_slice(&yuyv, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
        .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
        .decode_into(&mut mat_full)
        .unwrap();

    assert_eq!(mat_limited.data()[0], 0);
    assert_eq!(mat_full.data()[0], 16);

    // Chroma shift between BT.601 and BT.709 for saturated red (Y=128, U=128, V=220).
    let chroma = [128u8, 128, 128, 220];
    let mut mat_601 = Mat::new();
    let mut mat_709 = Mat::new();
    Frame::from_slice(&chroma, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
        .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
        .decode_into(&mut mat_601)
        .unwrap();
    Frame::from_slice(&chroma, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
        .with_colorimetry(ColorSpace::Bt709, ColorRange::Full)
        .decode_into(&mut mat_709)
        .unwrap();
    assert_ne!(mat_601.data(), mat_709.data());
}

#[test]
fn mjpeg_missing_dht_repair_injects_annex_k_before_sos() {
    // Minimal mock SOI + APP0 + SOS without DHT.
    let raw = [
        0xFF, 0xD8, // SOI
        0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0 (len=4)
        0xFF, 0xDA, 0x00, 0x02, // SOS
        0x00, 0xFF, 0xD9, // scan data + EOI
    ];
    let repaired = ensure_mjpeg_huffman_tables(&raw);
    assert!(matches!(repaired, Cow::Owned(_)));
    assert_eq!(repaired.len(), raw.len() + MJPEG_ANNEX_K_DHT.len());
    // DHT marker injected right at offset 8 (immediately before SOS).
    assert_eq!(&repaired[8..10], &[0xFF, 0xC4]);
    assert_eq!(
        &repaired[8 + MJPEG_ANNEX_K_DHT.len()..10 + MJPEG_ANNEX_K_DHT.len()],
        &[0xFF, 0xDA]
    );

    // Re-running on the repaired JPEG is a zero-copy borrow because DHT is now present.
    let second = ensure_mjpeg_huffman_tables(&repaired);
    assert!(matches!(second, Cow::Borrowed(_)));
}

#[test]
fn mjpeg_grayscale_without_dht_checks_header_limits_and_preserves_mat_on_error() {
    // One 8x8 grayscale block with unit quantization and no Huffman tables.
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
    jpeg.extend([1; 64]);
    jpeg.extend([
        0xff, 0xc0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, // SOF0
        0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0,    // SOS
        0x2b, // DC difference 0, end of block, padding
        0xff, 0xd9, // EOI
    ]);
    // Deliberately smaller driver dimensions. The JPEG header determines the output.
    let frame = Frame::from_slice(&jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0);
    let mut mat = frame.decode_bgr().unwrap();
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));
    assert_eq!(mat.data(), &[128; 8 * 8 * 3]);
    assert_eq!(mat.color_space(), ColorSpace::Srgb);
    assert_eq!(mat.color_range(), ColorRange::Full);

    mat.data_mut().fill(42);
    for limits in [
        FrameDecodeLimits::default().with_max_dimensions(7, 8),
        FrameDecodeLimits::default().with_max_output_bytes(8 * 8 * 3 - 1),
    ] {
        assert!(matches!(
            frame.decode_into_with_limits(&mut mat, limits),
            Err(CameraError::DecodeError(_))
        ));
    }
    let truncated = Frame::from_slice(&jpeg[..jpeg.len() - 3], 8, 8, 0, PixelFormat::Mjpeg, 0, 0);
    assert!(matches!(
        truncated.decode_into(&mut mat),
        Err(CameraError::DecodeError(_))
    ));
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));
    assert_eq!(mat.data(), &[42; 8 * 8 * 3]);
}

fn build_solid_jpeg(
    width: u16,
    height: u16,
    comp_ids: &[u8],
    comp_values: &[u8],
    include_dht: bool,
    extra_ff_before_sos: bool,
) -> Vec<u8> {
    assert_eq!(comp_ids.len(), comp_values.len());
    let n = comp_ids.len();

    // Canonical Annex K DC table 0 codes (categories 0..=11) and AC table 0 EOB (0x00).
    const DC0_CODES: [(u16, u8); 12] = [
        (0b00, 2),
        (0b010, 3),
        (0b011, 3),
        (0b100, 3),
        (0b101, 3),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b111110, 6),
        (0b1111110, 7),
        (0b11111110, 8),
        (0b111111110, 9),
    ];
    const AC0_EOB: (u16, u8) = (0b1010, 4);

    struct BitWriter {
        out: Vec<u8>,
        acc: u32,
        bits: u8,
    }
    impl BitWriter {
        fn push(&mut self, val: u16, len: u8) {
            self.acc = (self.acc << len) | (val as u32 & ((1u32 << len) - 1));
            self.bits += len;
            while self.bits >= 8 {
                self.bits -= 8;
                let byte = ((self.acc >> self.bits) & 0xFF) as u8;
                self.out.push(byte);
                if byte == 0xFF {
                    self.out.push(0x00);
                }
            }
        }
        fn flush(mut self) -> Vec<u8> {
            if self.bits > 0 {
                let pad = 8 - self.bits;
                self.push((1u16 << pad) - 1, pad);
            }
            self.out
        }
        fn encode_dc_diff(&mut self, diff: i32) {
            if diff == 0 {
                self.push(DC0_CODES[0].0, DC0_CODES[0].1);
                return;
            }
            let abs = diff.unsigned_abs();
            let cat = (32 - abs.leading_zeros()) as usize;
            self.push(DC0_CODES[cat].0, DC0_CODES[cat].1);
            let bits = if diff > 0 {
                diff as u16
            } else {
                (diff + (1 << cat) - 1) as u16
            };
            self.push(bits, cat as u8);
        }
    }

    let mut jpeg = Vec::new();
    // SOI + DQT (unit quantization table 0)
    jpeg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00]);
    jpeg.extend_from_slice(&[1u8; 64]);

    // SOF0
    let sof_len = (8 + 3 * n) as u16;
    jpeg.extend_from_slice(&[0xFF, 0xC0]);
    jpeg.extend_from_slice(&sof_len.to_be_bytes());
    jpeg.push(8); // precision
    jpeg.extend_from_slice(&height.to_be_bytes());
    jpeg.extend_from_slice(&width.to_be_bytes());
    jpeg.push(n as u8);
    for &id in comp_ids {
        jpeg.extend_from_slice(&[id, 0x11, 0x00]); // 1x1 sampling, quant table 0
    }

    if include_dht {
        jpeg.extend_from_slice(&MJPEG_ANNEX_K_DHT);
    }
    if extra_ff_before_sos {
        jpeg.extend_from_slice(&[0xFF, 0xFF]);
    }

    // SOS (all components use DC table 0 and AC table 0)
    let sos_len = (6 + 2 * n) as u16;
    jpeg.extend_from_slice(&[0xFF, 0xDA]);
    jpeg.extend_from_slice(&sos_len.to_be_bytes());
    jpeg.push(n as u8);
    for &id in comp_ids {
        jpeg.extend_from_slice(&[id, 0x00]);
    }
    jpeg.extend_from_slice(&[0x00, 63, 0x00]);

    let mcu_cols = (width as usize).div_ceil(8);
    let mcu_rows = (height as usize).div_ceil(8);
    let mut bw = BitWriter {
        out: Vec::new(),
        acc: 0,
        bits: 0,
    };
    let mut prev_dc = vec![0i32; n];
    for _ in 0..(mcu_cols * mcu_rows) {
        for (c, &val) in comp_values.iter().enumerate() {
            let target_dc = (val as i32 - 128) * 8;
            let diff = target_dc - prev_dc[c];
            prev_dc[c] = target_dc;
            bw.encode_dc_diff(diff);
            bw.push(AC0_EOB.0, AC0_EOB.1);
        }
    }
    jpeg.extend_from_slice(&bw.flush());
    jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI
    jpeg
}

#[cfg(not(feature = "turbojpeg"))]
fn reference_rgb_to_bgr(jpeg: &[u8]) -> Vec<u8> {
    use zune_jpeg::zune_core::{
        bytestream::ZCursor, colorspace::ColorSpace as JpegColorSpace, options::DecoderOptions,
    };
    use zune_jpeg::JpegDecoder;

    let repaired = ensure_mjpeg_huffman_tables(jpeg);
    let opts = DecoderOptions::default()
        .set_num_threads(1)
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(JpegColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(&repaired), opts);
    dec.decode_headers().unwrap();
    let rgb = dec.decode().unwrap();
    let mut bgr = vec![0u8; rgb.len()];
    rgb_to_bgr(&rgb, &mut bgr);
    bgr
}

#[test]
#[cfg(not(feature = "turbojpeg"))]
fn mjpeg_ycbcr_direct_bgr_channel_order_odd_dims_and_missing_dht() {
    // Pure red in JFIF YCbCr: Y=76, Cb=85, Cr=255 -> BGR should have low B/G and high R.
    let red_jpeg = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
    let red_mat = Frame::from_slice(&red_jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(
        (red_mat.cols(), red_mat.rows(), red_mat.channels()),
        (8, 8, 3)
    );
    assert_eq!(red_mat.color_space(), ColorSpace::Srgb);
    assert_eq!(red_mat.color_range(), ColorRange::Full);
    for px in red_mat.data().as_chunks::<3>().0 {
        assert!(px[0] < 20, "expected low B for red, got {:?}", px);
        assert!(px[1] < 20, "expected low G for red, got {:?}", px);
        assert!(px[2] > 235, "expected high R for red, got {:?}", px);
    }
    assert_eq!(red_mat.data(), reference_rgb_to_bgr(&red_jpeg));

    // Pure blue in JFIF YCbCr: Y=29, Cb=255, Cr=107 -> BGR should have high B and low G/R.
    let blue_jpeg = build_solid_jpeg(17, 13, &[1, 2, 3], &[29, 255, 107], true, false);
    let blue_mat = Frame::from_slice(&blue_jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(
        (blue_mat.cols(), blue_mat.rows(), blue_mat.channels()),
        (17, 13, 3)
    );
    for px in blue_mat.data().as_chunks::<3>().0 {
        assert!(px[0] > 235, "expected high B for blue, got {:?}", px);
        assert!(px[1] < 20, "expected low G for blue, got {:?}", px);
        assert!(px[2] < 20, "expected low R for blue, got {:?}", px);
    }
    assert_eq!(blue_mat.data(), reference_rgb_to_bgr(&blue_jpeg));

    // Missing-DHT YCbCr frame repairs via Annex K and matches the with-DHT decode exactly.
    let no_dht = build_solid_jpeg(17, 13, &[1, 2, 3], &[29, 255, 107], false, false);
    let repaired_mat = Frame::from_slice(&no_dht, 17, 13, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(repaired_mat.data(), blue_mat.data());

    // Real repository 1280x752 YCbCr photo matches reference RGB -> BGR bit-for-bit.
    let real_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/images/1280x720.jpg");
    if let Ok(real_jpeg) = std::fs::read(&real_path) {
        let real_mat = Frame::from_slice(&real_jpeg, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(real_mat.data(), reference_rgb_to_bgr(&real_jpeg));
    }
}

#[test]
#[cfg(not(feature = "turbojpeg"))]
fn mjpeg_non_ycbcr_fallback_supports_rgb_luma_and_cmyk() {
    // RGB JPEG (component IDs 'R', 'G', 'B') must take the RGB -> BGR fallback and swap R/B.
    let rgb_jpeg = build_solid_jpeg(8, 8, b"RGB", &[240, 120, 16], true, false);
    let rgb_mat = Frame::from_slice(&rgb_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(
        (rgb_mat.cols(), rgb_mat.rows(), rgb_mat.channels()),
        (8, 8, 3)
    );
    assert_eq!(rgb_mat.data(), reference_rgb_to_bgr(&rgb_jpeg));
    for px in rgb_mat.data().as_chunks::<3>().0 {
        assert_eq!(px, &[16, 120, 240]);
    }

    // Luma JPEG with DHT present.
    let luma_jpeg = build_solid_jpeg(8, 8, &[1], &[200], true, false);
    let luma_mat = Frame::from_slice(&luma_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(luma_mat.data(), &[200u8; 8 * 8 * 3]);

    // CMYK 4-component JPEG must fall back cleanly to RGB -> BGR without unsupported-colorspace errors.
    let cmyk_jpeg = build_solid_jpeg(8, 8, &[1, 2, 3, 4], &[200, 100, 50, 255], true, false);
    let cmyk_mat = Frame::from_slice(&cmyk_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(
        (cmyk_mat.cols(), cmyk_mat.rows(), cmyk_mat.channels()),
        (8, 8, 3)
    );
    assert_eq!(cmyk_mat.data(), reference_rgb_to_bgr(&cmyk_jpeg));
}

#[test]
fn mjpeg_uvc_trailing_padding_and_marker_fill_bytes_succeed() {
    let base = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255], true, false);
    let expected = Frame::from_slice(&base, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();

    // Trailing 0x00 DMA buffer padding (1B, 64B, 4096B).
    for pad_len in [1usize, 64, 4096] {
        let mut padded = base.clone();
        padded.extend(std::iter::repeat_n(0x00u8, pad_len));
        let mat = Frame::from_slice(&padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap();
        assert_eq!(mat.data(), expected.data(), "0x00 pad_len={pad_len}");
    }

    // Trailing 0xFF padding after EOI.
    let mut ff_padded = base.clone();
    ff_padded.extend_from_slice(&[0xFFu8; 64]);
    let ff_mat = Frame::from_slice(&ff_padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(ff_mat.data(), expected.data());

    // Arbitrary trailing garbage from an uncleared ring buffer after EOI.
    let mut garbage_padded = base.clone();
    garbage_padded.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0xFF, 0xD8]);
    let garbage_mat = Frame::from_slice(&garbage_padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(garbage_mat.data(), expected.data());

    // Extra 0xFF fill bytes before SOS marker (permitted by JPEG spec, common in HW encoders).
    let with_ff_fill = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255], true, true);
    let fill_mat = Frame::from_slice(&with_ff_fill, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    assert_eq!(fill_mat.data(), expected.data());
}

#[test]
fn mjpeg_ycbcr_errors_and_limits_preserve_existing_mat() {
    let valid = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255], true, false);

    // Sentinel Mat that must remain completely untouched across every error case.
    let mut mat = Mat::new();
    mat.try_resize(4, 4, 3).unwrap();
    mat.data_mut().fill(42);
    mat.set_colorimetry(ColorSpace::Bt709, ColorRange::Limited);
    let assert_sentinel_intact = |m: &Mat, label: &str| {
        assert_eq!(
            (m.rows(), m.cols(), m.channels(), m.step()),
            (4, 4, 3, 12),
            "{label}: dimensions mutated"
        );
        assert_eq!(m.data(), &[42u8; 4 * 4 * 3], "{label}: pixels mutated");
        assert_eq!(m.color_space(), ColorSpace::Bt709, "{label}: color_space");
        assert_eq!(m.color_range(), ColorRange::Limited, "{label}: color_range");
    };

    // Empty, non-JPEG garbage, PNG magic, SOI-only.
    let bad_inputs: [(&str, Vec<u8>); 4] = [
        ("empty", vec![]),
        ("zero_garbage", vec![0x00; 32]),
        (
            "png_header",
            vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        ),
        ("soi_only", vec![0xFF, 0xD8]),
    ];
    for (label, bytes) in &bad_inputs {
        let err =
            Frame::from_slice(bytes, 16, 8, 0, PixelFormat::Mjpeg, 0, 0).decode_into(&mut mat);
        assert!(matches!(err, Err(CameraError::DecodeError(_))), "{label}");
        assert_sentinel_intact(&mat, label);
    }

    // Missing trailing EOI, missing EOI + 0x00 padding, and truncated scans.
    let no_eoi = valid[..valid.len() - 2].to_vec();
    let mut no_eoi_padded = no_eoi.clone();
    no_eoi_padded.extend_from_slice(&[0x00; 64]);
    let trunc_3 = valid[..valid.len() - 3].to_vec();
    let trunc_half = valid[..valid.len() / 2].to_vec();
    let sos_pos = valid
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .expect("SOS marker");
    let header_only = valid[..sos_pos].to_vec();
    let zero_height = build_solid_jpeg(16, 0, &[1, 2, 3], &[76, 85, 255], true, false);
    let zero_width = build_solid_jpeg(0, 8, &[1, 2, 3], &[76, 85, 255], true, false);

    for (label, bytes) in [
        ("missing_eoi", no_eoi),
        ("missing_eoi_padded", no_eoi_padded),
        ("trunc_3", trunc_3),
        ("trunc_half", trunc_half),
        ("header_only", header_only),
        ("zero_height_sof", zero_height),
        ("zero_width_sof", zero_width),
    ] {
        let err =
            Frame::from_slice(&bytes, 16, 8, 0, PixelFormat::Mjpeg, 0, 0).decode_into(&mut mat);
        assert!(matches!(err, Err(CameraError::DecodeError(_))), "{label}");
        assert_sentinel_intact(&mat, label);
    }

    // FrameDecodeLimits rejections on YCbCr direct path.
    for (label, limits) in [
        (
            "max_width",
            FrameDecodeLimits::default().with_max_dimensions(15, 8),
        ),
        (
            "max_height",
            FrameDecodeLimits::default().with_max_dimensions(16, 7),
        ),
        (
            "max_output_bytes",
            FrameDecodeLimits::default().with_max_output_bytes(16 * 8 * 3 - 1),
        ),
    ] {
        let err = Frame::from_slice(&valid, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_into_with_limits(&mut mat, limits);
        assert!(matches!(err, Err(CameraError::DecodeError(_))), "{label}");
        assert_sentinel_intact(&mat, label);
    }
}

#[test]
fn mat_clone_skips_mjpeg_scratch_after_bgr_reuse() {
    let jpeg = build_solid_jpeg(128, 128, &[1, 2, 3], &[76, 85, 255], true, false);
    let mut mat = Frame::from_slice(&jpeg, 128, 128, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .unwrap();
    let pixels = [42; 16 * 4 * 3];
    Frame::from_slice(&pixels, 16, 4, 0, PixelFormat::Bgr24, 1, 0)
        .with_colorimetry(ColorSpace::Bt709, ColorRange::Limited)
        .decode_into(&mut mat)
        .unwrap();

    let mut copy = mat.clone();
    assert!(!mat.scratch.is_empty());
    assert_eq!(copy.scratch.capacity(), 0);
    assert_eq!(copy.data(), pixels);
    assert_eq!((copy.cols(), copy.rows()), (16, 4));
    assert_eq!((copy.channels(), copy.step()), (3, 48));
    assert_eq!(copy.color_space(), ColorSpace::Bt709);
    assert_eq!(copy.color_range(), ColorRange::Limited);

    copy.data_mut()[0] = 17;
    assert_eq!(mat.data()[0], 42);
}

#[test]
fn mjpeg_decode_into_cross_size_and_cross_format_reuse() {
    let ycbcr_small = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
    let ycbcr_large = build_solid_jpeg(16, 8, &[1, 2, 3], &[29, 255, 107], true, false);
    let luma = build_solid_jpeg(8, 8, &[1], &[180], true, false);
    let yuyv = [16u8, 128, 16, 128].repeat(4 * 4 / 2);

    let mut mat = Mat::new();

    // 1. Small YCbCr -> 2. Larger YCbCr -> 3. Non-YCbCr Luma -> 4. YUYV.
    Frame::from_slice(&ycbcr_small, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut mat)
        .unwrap();
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));

    Frame::from_slice(&ycbcr_large, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut mat)
        .unwrap();
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (16, 8, 3));

    Frame::from_slice(&luma, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut mat)
        .unwrap();
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (8, 8, 3));
    assert_eq!(mat.data(), &[180u8; 8 * 8 * 3]);

    Frame::from_slice(&yuyv, 4, 4, 0, PixelFormat::Yuyv, 0, 0)
        .decode_into(&mut mat)
        .unwrap();
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (4, 4, 3));
    let yuyv_snapshot = mat.data().to_vec();

    // 5. Truncated YCbCr MJPEG must fail and preserve the previous YUYV frame intact.
    let truncated = &ycbcr_large[..ycbcr_large.len() - 3];
    let err =
        Frame::from_slice(truncated, 16, 8, 0, PixelFormat::Mjpeg, 0, 0).decode_into(&mut mat);
    assert!(matches!(err, Err(CameraError::DecodeError(_))));
    assert_eq!((mat.cols(), mat.rows(), mat.channels()), (4, 4, 3));
    assert_eq!(mat.data(), yuyv_snapshot.as_slice());
}

#[test]
fn decode_limits_reject_oversized_frames_before_mutating_mat() {
    let raw = [1u8; 4 * 4 * 3];
    let frame = Frame::from_slice(&raw, 4, 4, 0, PixelFormat::Bgr24, 0, 0);
    let mut mat = Mat::new();
    let tight = FrameDecodeLimits::default().with_max_dimensions(2, 2);
    let err = frame.decode_into_with_limits(&mut mat, tight).unwrap_err();
    assert!(matches!(err, CameraError::DecodeError(_)));
    assert!(mat.is_empty());
}

#[test]
fn yuyv_to_bgr_black() {
    let yuyv = [16u8, 128, 16, 128];
    let mut bgr = [0u8; 6];
    yuyv_to_bgr(&yuyv, &mut bgr, 2, 1);

    for &val in &bgr {
        assert!(val < 10, "expected near-zero, got {}", val);
    }
}

#[test]
fn yuyv_to_bgr_with_stride_padding() {
    let src = [
        235, 128, 235, 128, 0xFF, 0x00, 0xAA, 0x55, 16, 128, 16, 128, 0xDE, 0xAD, 0xBE, 0xEF,
    ];
    let mut bgr = [0u8; 12];
    yuyv_to_bgr_strided(&src, &mut bgr, 2, 2, 8);

    for &v in &bgr[0..6] {
        assert!(v > 240, "row0 expected white, got {}", v);
    }
    for &v in &bgr[6..12] {
        assert!(v < 10, "row1 expected black, got {}", v);
    }
}

#[test]
fn nv12_to_bgr_white_and_black_with_stride() {
    let src = [
        235, 235, 0x99, 0x99, 16, 16, 0x88, 0x88, 128, 128, 0x77, 0x77,
    ];
    let mut bgr = [0u8; 12];
    nv12_to_bgr_strided(&src, &mut bgr, 2, 2, 4);

    for &v in &bgr[0..6] {
        assert!(v > 240, "row0 expected white, got {}", v);
    }
    for &v in &bgr[6..12] {
        assert!(v < 10, "row1 expected black, got {}", v);
    }
}

#[test]
fn bgra32_to_bgr_with_stride() {
    let src = [
        10, 20, 30, 255, 40, 50, 60, 255, 0xFF, 0xFF, 0xFF, 0xFF, 70, 80, 90, 255, 100, 110, 120,
        255, 0xEE, 0xEE, 0xEE, 0xEE,
    ];
    let mut dst = [0u8; 12];
    bgra32_to_bgr_strided(&src, &mut dst, 2, 2, 12);
    assert_eq!(dst, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
}

#[test]
fn standalone_converters_reject_short_strides_without_writing() {
    // Supply enough bytes for packed rows so only the stride is invalid.
    let src = [128; 32];
    let mut dst = [0xA5; 24];

    yuyv_to_bgr_strided(&src, &mut dst, 4, 2, 7);
    assert_eq!(dst, [0xA5; 24]);
    nv12_to_bgr_strided(&src, &mut dst, 4, 2, 3);
    assert_eq!(dst, [0xA5; 24]);
    bgra32_to_bgr_strided(&src, &mut dst, 4, 2, 15);
    assert_eq!(dst, [0xA5; 24]);
}

#[test]
fn odd_width_nv12_requires_an_explicit_stride_that_fits_uv_pairs() {
    let src = [235, 235, 235, 0, 16, 16, 16, 0, 128, 128, 128, 128];
    let mut dst = [0xA5; 18];

    nv12_to_bgr(&src, &mut dst, 3, 2);
    assert_eq!(dst, [0xA5; 18]);
    nv12_to_bgr_strided(&src, &mut dst, 3, 2, 3);
    assert_eq!(dst, [0xA5; 18]);

    nv12_to_bgr_strided(&src, &mut dst, 3, 2, 4);
    assert_eq!(&dst[..9], &[255; 9]);
    assert_eq!(&dst[9..], &[0; 9]);
}

#[test]
fn rgb_to_bgr_swap() {
    let rgb = [255u8, 0, 0, 0, 255, 0];
    let mut bgr = [0u8; 6];
    rgb_to_bgr(&rgb, &mut bgr);
    assert_eq!(bgr, [0, 0, 255, 0, 255, 0]);
}

#[test]
fn decode_frame_bgr24_strided_via_frame_api() {
    let raw = [
        1, 2, 3, 4, 5, 6, 0xAA, 0xBB, 7, 8, 9, 10, 11, 12, 0xCC, 0xDD,
    ];
    let frame = Frame::from_slice(&raw, 2, 2, 8, PixelFormat::Bgr24, 1, 1000);
    let mut mat = Mat::new();
    frame.decode_into(&mut mat).unwrap();
    assert_eq!(mat.cols(), 2);
    assert_eq!(mat.rows(), 2);
    assert_eq!(mat.data(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
}

#[test]
fn decode_frame_rejects_truncated_corrupt_and_extreme_frames_without_corrupting_mat() {
    let valid_raw = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let valid_frame = Frame::from_slice(&valid_raw, 2, 2, 0, PixelFormat::Bgr24, 0, 0);
    let mut mat = Mat::new();
    valid_frame.decode_into(&mut mat).unwrap();
    let expected_data = mat.data().to_vec();

    let truncated_cases = [
        Frame::from_slice(&[0u8; 4], 4, 2, 0, PixelFormat::Yuyv, 1, 0),
        Frame::from_slice(&[0u8; 4], 4, 4, 0, PixelFormat::Nv12, 2, 0),
        Frame::from_slice(&[0u8; 5], 2, 2, 0, PixelFormat::Bgr24, 3, 0),
        Frame::from_slice(&[0u8; 5], 2, 2, 0, PixelFormat::Rgb24, 4, 0),
        Frame::from_slice(&[0u8; 8], 2, 2, 0, PixelFormat::Bgra32, 5, 0),
        Frame::from_slice(&[0u8; 64], 4, 2, 4, PixelFormat::Bgr24, 6, 0),
        Frame::from_slice(&[0u8; 64], 3, 4, 0, PixelFormat::Nv12, 6, 0),
        Frame::from_slice(&[0u8; 64], 3, 4, 3, PixelFormat::Nv12, 6, 0),
        Frame::from_slice(&[0u8; 16], 0, 4, 0, PixelFormat::Bgr24, 7, 0),
        Frame::from_slice(&[], 4, 4, 0, PixelFormat::Mjpeg, 8, 0),
        Frame::from_slice(&[0xFF, 0x00, 0x12, 0x34], 4, 4, 0, PixelFormat::Mjpeg, 9, 0),
        Frame::from_slice(&[0u8; 16], u32::MAX, u32::MAX, 0, PixelFormat::Bgr24, 10, 0),
    ];

    for frame in &truncated_cases {
        let err = frame.decode_into(&mut mat);
        assert!(
            matches!(err, Err(CameraError::DecodeError(_))),
            "expected DecodeError for {:?} {}x{}, got {:?}",
            frame.pixel_format(),
            frame.width(),
            frame.height(),
            err
        );
        assert_eq!(mat.cols(), 2);
        assert_eq!(mat.rows(), 2);
        assert_eq!(mat.channels(), 3);
        assert_eq!(mat.step(), 6);
        assert_eq!(mat.data(), expected_data.as_slice());
    }
}

#[test]
fn large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact() {
    // 640x480 exercises the parallel row-stripe path under `--features parallel`
    // as well as SIMD + strided padding across all rows.
    let width = 640usize;
    let height = 480usize;
    let coeffs = YuvCoeffs::from_colorimetry(ColorSpace::Bt709, ColorRange::Limited);

    // Strided YUYV (packed = 1280, stride = 1312)
    let yuyv_stride = width * 2 + 32;
    let mut yuyv = vec![0xA5u8; height * yuyv_stride];
    for y in 0..height {
        for x in 0..(width * 2) {
            yuyv[y * yuyv_stride + x] = ((y * 13 + x * 7 + 19) & 0xFF) as u8;
        }
    }
    let mut mat_yuyv = Mat::new();
    Frame::from_slice(
        &yuyv,
        width as u32,
        height as u32,
        yuyv_stride,
        PixelFormat::Yuyv,
        0,
        0,
    )
    .with_colorimetry(ColorSpace::Bt709, ColorRange::Limited)
    .decode_into(&mut mat_yuyv)
    .unwrap();

    let mut exp_row = vec![0u8; width * 3];
    for y in 0..height {
        crate::simd::yuyv_row_to_bgr_scalar(
            &yuyv[y * yuyv_stride..y * yuyv_stride + width * 2],
            &mut exp_row,
            width / 2,
            coeffs,
        );
        let got_row = &mat_yuyv.data()[y * width * 3..(y + 1) * width * 3];
        assert_eq!(got_row, exp_row.as_slice(), "YUYV 640x480 row {y} mismatch");
    }

    // Strided NV12 (width = 640, stride = 672)
    let nv12_stride = width + 32;
    let mut nv12 = vec![0xA5u8; (height + height / 2) * nv12_stride];
    for y in 0..height {
        for x in 0..width {
            nv12[y * nv12_stride + x] = ((y * 17 + x * 5 + 3) & 0xFF) as u8;
        }
    }
    let uv_base = height * nv12_stride;
    for y in 0..(height / 2) {
        for x in 0..width {
            nv12[uv_base + y * nv12_stride + x] = ((y * 23 + x * 11 + 41) & 0xFF) as u8;
        }
    }
    let mut mat_nv12 = Mat::new();
    Frame::from_slice(
        &nv12,
        width as u32,
        height as u32,
        nv12_stride,
        PixelFormat::Nv12,
        1,
        0,
    )
    .with_colorimetry(ColorSpace::Bt709, ColorRange::Limited)
    .decode_into(&mut mat_nv12)
    .unwrap();

    for y in 0..height {
        crate::simd::nv12_row_to_bgr_scalar(
            &nv12[y * nv12_stride..y * nv12_stride + width],
            &nv12[uv_base + (y / 2) * nv12_stride..uv_base + (y / 2) * nv12_stride + width],
            &mut exp_row,
            width,
            coeffs,
        );
        let got_row = &mat_nv12.data()[y * width * 3..(y + 1) * width * 3];
        assert_eq!(got_row, exp_row.as_slice(), "NV12 640x480 row {y} mismatch");
    }
}

#[test]
fn odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy() {
    struct DecodePolicyReset(DecodeParallelConfig);
    impl Drop for DecodePolicyReset {
        fn drop(&mut self) {
            let _ = set_decode_parallel_config(self.0);
        }
    }
    let _guard = DecodePolicyReset(decode_parallel_config());
    let coeffs = YuvCoeffs::from_colorimetry(ColorSpace::Bt601, ColorRange::Full);

    // 1. Odd height (1000x313 => 313_000 px >= 640x480) with odd chunk_rows = 19 so
    //    NV12 UV rows are shared across stripe boundaries and a remainder chunk exists.
    let width = 1000usize;
    let height = 313usize;
    let nv12_stride = width + 24;
    let uv_height = height.div_ceil(2);
    let mut nv12 = vec![0x5Au8; (height + uv_height) * nv12_stride];
    for y in 0..height {
        for x in 0..width {
            nv12[y * nv12_stride + x] = ((y * 19 + x * 7 + 11) & 0xFF) as u8;
        }
    }
    let uv_base = height * nv12_stride;
    for y in 0..uv_height {
        for x in 0..width {
            nv12[uv_base + y * nv12_stride + x] = ((y * 29 + x * 13 + 37) & 0xFF) as u8;
        }
    }

    for num_threads in [1usize, 2] {
        set_decode_parallel_config(
            DecodeParallelConfig::new()
                .with_num_threads(num_threads)
                .with_min_pixels(1)
                .with_min_rows_per_chunk(19),
        )
        .unwrap();
        let mut mat = Mat::new();
        Frame::from_slice(
            &nv12,
            width as u32,
            height as u32,
            nv12_stride,
            PixelFormat::Nv12,
            0,
            0,
        )
        .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
        .decode_into(&mut mat)
        .unwrap();

        let mut exp_row = vec![0u8; width * 3];
        for y in 0..height {
            crate::simd::nv12_row_to_bgr_scalar(
                &nv12[y * nv12_stride..y * nv12_stride + width],
                &nv12[uv_base + (y / 2) * nv12_stride..uv_base + (y / 2) * nv12_stride + width],
                &mut exp_row,
                width,
                coeffs,
            );
            assert_eq!(
                &mat.data()[y * width * 3..(y + 1) * width * 3],
                exp_row.as_slice(),
                "NV12 1000x313 (threads={num_threads}) row {y} mismatch"
            );
        }
    }

    // 2. Odd-width strided NV12 (641x481, stride = 672 >= uv_row_bytes=642)
    let odd_w = 641usize;
    let odd_h = 481usize;
    let uv_row_bytes = odd_w.div_ceil(2) * 2;
    let odd_stride = uv_row_bytes + 30;
    let odd_uv_h = odd_h.div_ceil(2);
    let mut odd_nv12 = vec![0x3Cu8; (odd_h + odd_uv_h) * odd_stride];
    for y in 0..odd_h {
        for x in 0..odd_w {
            odd_nv12[y * odd_stride + x] = ((y * 31 + x * 3 + 5) & 0xFF) as u8;
        }
    }
    let odd_uv_base = odd_h * odd_stride;
    for y in 0..odd_uv_h {
        for x in 0..uv_row_bytes {
            odd_nv12[odd_uv_base + y * odd_stride + x] = ((y * 17 + x * 9 + 61) & 0xFF) as u8;
        }
    }
    set_decode_parallel_config(
        DecodeParallelConfig::new()
            .with_num_threads(2)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(17),
    )
    .unwrap();
    let mut odd_mat = Mat::new();
    Frame::from_slice(
        &odd_nv12,
        odd_w as u32,
        odd_h as u32,
        odd_stride,
        PixelFormat::Nv12,
        0,
        0,
    )
    .with_colorimetry(ColorSpace::Bt601, ColorRange::Full)
    .decode_into(&mut odd_mat)
    .unwrap();

    let mut odd_exp = vec![0u8; odd_w * 3];
    for y in 0..odd_h {
        crate::simd::nv12_row_to_bgr_scalar(
            &odd_nv12[y * odd_stride..y * odd_stride + odd_w],
            &odd_nv12[odd_uv_base + (y / 2) * odd_stride
                ..odd_uv_base + (y / 2) * odd_stride + uv_row_bytes],
            &mut odd_exp,
            odd_w,
            coeffs,
        );
        assert_eq!(
            &odd_mat.data()[y * odd_w * 3..(y + 1) * odd_w * 3],
            odd_exp.as_slice(),
            "NV12 641x481 row {y} mismatch"
        );
    }
}

#[test]
fn yuyv_to_bgr_rejects_odd_width_atomically_without_stale_tail() {
    const SENTINEL: u8 = 0xA5;

    for (width, height) in [(1usize, 1usize), (3, 2), (5, 2)] {
        let packed_src = vec![235u8, 128, 235, 128]
            .into_iter()
            .cycle()
            .take(width * 2 * height)
            .collect::<Vec<_>>();
        let mut dst = vec![SENTINEL; width * height * 3];
        yuyv_to_bgr(&packed_src, &mut dst, width, height);
        assert!(
            dst.iter().all(|&b| b == SENTINEL),
            "yuyv_to_bgr mutated dst for odd width {width}x{height}"
        );

        let stride = width * 2 + 8;
        let strided_src = vec![235u8, 128, 235, 128]
            .into_iter()
            .cycle()
            .take(stride * height)
            .collect::<Vec<_>>();
        let mut strided_dst = vec![SENTINEL; width * height * 3];
        yuyv_to_bgr_strided(&strided_src, &mut strided_dst, width, height, stride);
        assert!(
            strided_dst.iter().all(|&b| b == SENTINEL),
            "yuyv_to_bgr_strided mutated dst for odd width {width}x{height}"
        );
    }

    // Even-width parity (2 and 4, packed and strided) converts all pixels cleanly.
    for width in [2usize, 4] {
        let height = 2usize;
        let packed_src = [235u8, 128, 235, 128].repeat((width / 2) * height);
        let mut packed_dst = vec![SENTINEL; width * height * 3];
        yuyv_to_bgr(&packed_src, &mut packed_dst, width, height);
        assert!(
            packed_dst.iter().all(|&b| b > 240),
            "packed even width {width} did not convert all pixels"
        );

        let stride = width * 2 + 6;
        let mut strided_src = vec![0x11u8; stride * height];
        for y in 0..height {
            for chunk in strided_src[y * stride..y * stride + width * 2]
                .as_chunks_mut::<4>()
                .0
            {
                chunk.copy_from_slice(&[235, 128, 235, 128]);
            }
        }
        let mut strided_dst = vec![SENTINEL; width * height * 3];
        yuyv_to_bgr_strided(&strided_src, &mut strided_dst, width, height, stride);
        assert_eq!(strided_dst, packed_dst);
    }
}

#[test]
fn ensure_mjpeg_huffman_tables_preserves_compliant_and_invalid_inputs_borrowed() {
    let with_dht = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
    assert!(matches!(
        ensure_mjpeg_huffman_tables(&with_dht),
        Cow::Borrowed(_)
    ));

    let without_dht = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], false, false);
    assert!(matches!(
        ensure_mjpeg_huffman_tables(&without_dht),
        Cow::Owned(_)
    ));

    for invalid in [
        &[][..],
        &[0xFF, 0xD8][..],
        &[0xFF, 0xD8, 0xFF][..],
        &[0x00, 0x01, 0x02, 0x03][..],
        &[0xFF, 0xD8, 0x00, 0xFF, 0xDA][..],
        &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10][..],
    ] {
        let res = ensure_mjpeg_huffman_tables(invalid);
        assert!(matches!(res, Cow::Borrowed(_)));
        assert_eq!(res.as_ref(), invalid);
    }
}

#[test]
fn has_eoi_after_sos_accepts_valid_and_rejects_truncated_or_exif_only_eoi() {
    let valid = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
    assert!(has_eoi_after_sos(&valid));

    // Valid with trailing DMA 0x00 / 0xFF padding after EOI.
    let mut padded = valid.clone();
    padded.extend_from_slice(&[0x00; 64]);
    assert!(has_eoi_after_sos(&padded));

    // Missing EOI after SOS -> rejected before scratch allocation.
    assert!(!has_eoi_after_sos(&valid[..valid.len() - 2]));

    // Empty scan immediately followed by EOI (0 scan bytes) -> rejected.
    let sos_pos = valid
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .expect("SOS");
    let sos_len = u16::from_be_bytes([valid[sos_pos + 2], valid[sos_pos + 3]]) as usize;
    let mut empty_scan = valid[..sos_pos + 2 + sos_len].to_vec();
    empty_scan.extend_from_slice(&[0xFF, 0xD9]);
    assert!(!has_eoi_after_sos(&empty_scan));

    // Embedded EOI inside APP1 EXIF before SOS, with truncated scan after SOS -> rejected.
    let mut exif_eoi_no_scan_eoi = vec![0xFF, 0xD8];
    exif_eoi_no_scan_eoi.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD8, 0xFF, 0xD9]);
    exif_eoi_no_scan_eoi.extend_from_slice(&valid[2..valid.len() - 2]);
    assert!(!has_eoi_after_sos(&exif_eoi_no_scan_eoi));
}

#[test]
fn scratch_stage_guard_reclaims_uncommitted_growth_and_preserves_prewarmed_capacity() {
    // 1. Fresh slot (prev_cap == 0) grown then dropped uncommitted -> capacity released to 0.
    let mut fresh = Vec::new();
    {
        let mut stage = ScratchStageGuard::new(&mut fresh);
        try_resize_vec(&mut stage.buf, 1024 * 1024).unwrap();
        assert!(stage.buf.capacity() >= 1024 * 1024);
    }
    assert_eq!(fresh.capacity(), 0);
    assert!(fresh.is_empty());

    // 2. Pre-warmed slot grown for a rejected frame -> shrunk back to <= prev_cap.
    let mut warmed = Vec::with_capacity(4096);
    let prev_cap = warmed.capacity();
    {
        let mut stage = ScratchStageGuard::new(&mut warmed);
        try_resize_vec(&mut stage.buf, 1024 * 1024).unwrap();
    }
    assert!(warmed.capacity() <= prev_cap);

    // 3. Pre-warmed slot NOT grown (needed <= prev_cap) -> pointer & capacity preserved.
    let mut steady = vec![0u8; 4096];
    let steady_ptr = steady.as_ptr();
    let steady_cap = steady.capacity();
    {
        let mut stage = ScratchStageGuard::new(&mut steady);
        try_resize_vec(&mut stage.buf, 2048).unwrap();
    }
    assert_eq!(steady.as_ptr(), steady_ptr);
    assert_eq!(steady.capacity(), steady_cap);

    // 4. Committed growth -> retained in slot for steady-state reuse.
    let mut committed_slot = Vec::new();
    {
        let mut stage = ScratchStageGuard::new(&mut committed_slot);
        try_resize_vec(&mut stage.buf, 8192).unwrap();
        stage.commit();
    }
    assert!(committed_slot.capacity() >= 8192);
}

#[test]
#[cfg(not(feature = "turbojpeg"))]
fn decode_mjpeg_corrupt_large_header_does_not_pin_scratch_on_mat() {
    // Construct a tiny ~150-byte corrupt JPEG declaring 2048x2048 (12 MiB) WITH a fake EOI
    // so it passes `has_eoi_after_sos` and exercises `ScratchStageGuard` rollback.
    let mut stub = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    stub.extend_from_slice(&[1u8; 64]);
    // SOF0: 2048x2048, 3 components (YCbCr 4:4:4)
    stub.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 17, 8, 0x08, 0x00, 0x08, 0x00, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
    ]);
    stub.extend_from_slice(&MJPEG_ANNEX_K_DHT);
    stub.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,    // SOS
        0x00, // 1 bogus scan byte
        0xFF, 0xD9, // fake EOI
    ]);

    // Case A: fresh Mat -> scratch capacity must be 0 after error.
    let mut fresh_mat = Mat::new();
    let frame = Frame::from_slice(&stub, 2048, 2048, 0, PixelFormat::Mjpeg, 0, 0);
    assert!(matches!(
        frame.decode_into(&mut fresh_mat),
        Err(CameraError::DecodeError(_))
    ));
    assert_eq!(fresh_mat.scratch.capacity(), 0);
    assert!(fresh_mat.is_empty());

    // Case B: pre-warmed 8x8 Mat -> scratch capacity must not stay pinned at 12 MiB.
    let small = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255], true, false);
    let mut warmed_mat = Mat::new();
    Frame::from_slice(&small, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut warmed_mat)
        .unwrap();
    let warmed_cap = warmed_mat.scratch.capacity();
    assert!(matches!(
        frame.decode_into(&mut warmed_mat),
        Err(CameraError::DecodeError(_))
    ));
    assert!(
        warmed_mat.scratch.capacity() <= warmed_cap,
        "corrupt large-header frame permanently inflated scratch from {warmed_cap} to {}",
        warmed_mat.scratch.capacity()
    );
    assert_eq!((warmed_mat.cols(), warmed_mat.rows()), (8, 8));
}

#[test]
#[cfg(not(feature = "turbojpeg"))]
fn zune_working_set_accounts_for_i32_multiscan_nonzero_mask_and_mcu_rounding() {
    // 1. MCU rounding for odd-dimension high-sampling 17x13 (4x4 Y, 1x1 Cb/Cr):
    //    mcu_w = 32, mcu_h = 32 -> mcu_cols = 1, mcu_rows = 1 -> 16 + 1 + 1 = 18 blocks.
    let mcu_prog =
        estimate_zune_coeff_working_set_bytes(17, 13, &[(4, 4), (1, 1), (1, 1)], true).unwrap();
    assert_eq!(mcu_prog, 18 * (64 * 2 + 8));
    let mcu_ms =
        estimate_zune_coeff_working_set_bytes(17, 13, &[(4, 4), (1, 1), (1, 1)], false).unwrap();
    assert_eq!(mcu_ms, 18 * (64 * 4));

    // 2. Multi-scan baseline SOF0 (ns=1 < 3) for 64x64 4:4:4:
    //    output = 12,288 B; old i16 estimate = 24,576 B (total 36,864 B);
    //    actual i32 working set = 49,152 B (total 61,440 B).
    //    A limit of 45,000 B (> 36,864 B, < 61,440 B) must reject it.
    let mut multiscan = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    multiscan.extend_from_slice(&[1u8; 64]);
    multiscan.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 17, 8, 0x00, 64, 0x00, 64, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
    ]);
    multiscan.extend_from_slice(&MJPEG_ANNEX_K_DHT);
    multiscan.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0, // SOS with ns=1 (< 3 components)
        0x00, 0xFF, 0xD9,
    ]);
    let mut mat = Mat::new();
    let ms_limits = FrameDecodeLimits::default().with_max_output_bytes(45_000);
    let err = Frame::from_slice(&multiscan, 64, 64, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into_with_limits(&mut mat, ms_limits)
        .unwrap_err();
    assert!(
        matches!(err, CameraError::DecodeError(ref msg) if msg.contains("working set")),
        "expected working-set rejection for i32 multi-scan SOF0, got {err:?}"
    );

    // 3. Progressive SOF2 for 64x64 4:4:4:
    //    output = 12,288 B; i16 coeffs = 24,576 B; nonzero u64 mask = 192 * 8 = 1,536 B;
    //    total = 38,400 B. A limit of 37,500 B (> 36,864 B without mask, < 38,400 B) must reject.
    let mut prog = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    prog.extend_from_slice(&[1u8; 64]);
    prog.extend_from_slice(&[
        0xFF, 0xC2, 0x00, 17, 8, 0x00, 64, 0x00, 64, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
    ]);
    prog.extend_from_slice(&MJPEG_ANNEX_K_DHT);
    prog.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 0, 0, // Progressive DC SOS
        0x00, 0xFF, 0xD9,
    ]);
    let prog_limits = FrameDecodeLimits::default().with_max_output_bytes(37_500);
    let err = Frame::from_slice(&prog, 64, 64, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into_with_limits(&mut mat, prog_limits)
        .unwrap_err();
    assert!(
        matches!(err, CameraError::DecodeError(ref msg) if msg.contains("working set")),
        "expected working-set rejection including nonzero u64 mask, got {err:?}"
    );
}

#[test]
fn turbojpeg_working_set_enforces_cmyk_staging_and_progressive_multiscan_jblocks() {
    // 1. Baseline 64x64 CMYK (4 bpp = 16,384 B): limit of 12,288 B (64*64*3) must reject!
    let mut baseline_cmyk = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 20, 8, 0x00, 64, 0x00, 64, 4];
    for id in 1..=4u8 {
        baseline_cmyk.extend_from_slice(&[id, 0x11, 0]);
    }
    baseline_cmyk.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 14, 4, 1, 0, 2, 0, 3, 0, 4, 0, 0, 63, 0, 0x00, 0xFF, 0xD9,
    ]);
    let bgr_exact = FrameDecodeLimits::default().with_max_output_bytes(64 * 64 * 3);
    assert!(matches!(
        validate_turbojpeg_working_set(&baseline_cmyk, 64, 64, true, bgr_exact),
        Err(CameraError::DecodeError(_))
    ));
    // Exact 4-bpp limit succeeds for single-scan baseline CMYK.
    let cmyk_exact = FrameDecodeLimits::default().with_max_output_bytes(64 * 64 * 4);
    assert_eq!(
        validate_turbojpeg_working_set(&baseline_cmyk, 64, 64, true, cmyk_exact).unwrap(),
        (64 * 4, 64 * 64 * 4)
    );

    // 2. Progressive SOF2 64x64 CMYK: staging = 16,384 B + JBLOCK = 4 * 64 * 128 = 32,768 B
    //    -> total = 49,152 B. Limit of 40,000 B must reject; 49,152 B must pass.
    let mut prog_cmyk = baseline_cmyk.clone();
    prog_cmyk[3] = 0xC2; // SOF2
    let under_prog = FrameDecodeLimits::default().with_max_output_bytes(40_000);
    assert!(matches!(
        validate_turbojpeg_working_set(&prog_cmyk, 64, 64, true, under_prog),
        Err(CameraError::DecodeError(ref msg)) if msg.contains("working set")
    ));
    let exact_prog = FrameDecodeLimits::default().with_max_output_bytes(49_152);
    assert_eq!(
        validate_turbojpeg_working_set(&prog_cmyk, 64, 64, true, exact_prog).unwrap(),
        (64 * 4, 16_384)
    );

    // 3. Multi-scan baseline SOF0 64x64 YCbCr (ns=1 < 3):
    //    staging = 12,288 B + JBLOCK = 3 * 64 * 128 = 24,576 B -> total = 36,864 B.
    let mut multiscan_ycbcr = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 17, 8, 0x00, 64, 0x00, 64, 3, 1, 0x11, 0, 2, 0x11, 0, 3,
        0x11, 0,
    ];
    multiscan_ycbcr.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0, 0, 63, 0, 0x00, 0xFF, 0xD9]);
    let under_ms = FrameDecodeLimits::default().with_max_output_bytes(30_000);
    assert!(matches!(
        validate_turbojpeg_working_set(&multiscan_ycbcr, 64, 64, false, under_ms),
        Err(CameraError::DecodeError(ref msg)) if msg.contains("working set")
    ));
    let exact_ms = FrameDecodeLimits::default().with_max_output_bytes(36_864);
    assert_eq!(
        validate_turbojpeg_working_set(&multiscan_ycbcr, 64, 64, false, exact_ms).unwrap(),
        (64 * 3, 12_288)
    );
}
