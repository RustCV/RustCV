//! Colorimetry-aware decoding (`BT.601`, `BT.709`, `BT.2020` x `Limited`/`Full`),
//! [`FrameDecodeLimits`] bomb protection, and automatic ISO/IEC 10918-1 Annex K Huffman
//! table (`DHT`) injection for UVC MJPEG frames.
//!
//! Hardware-free: runs deterministically in headless CI with zero physical camera hardware.
//!
//! Run with:
//! ```bash
//! cargo run --example colorimetry_and_limits_demo -p rustcv-camera
//! ```

use std::borrow::Cow;

use rustcv_camera::decode::ensure_mjpeg_huffman_tables;
use rustcv_camera::{
    CameraError, ColorRange, ColorSpace, Frame, FrameDecodeLimits, Mat, PixelFormat,
};

fn main() -> rustcv_camera::Result<()> {
    println!("=== rustcv-camera: Colorimetry, FrameDecodeLimits & MJPEG DHT Repair Demo ===");

    // 1. Compare BT.601 Limited vs BT.601 Full vs BT.709 Full vs BT.2020 Full on identical YUYV pixels.
    //    Single 2x1 YUYV macro-pixel: Y0=180, U=70, Y1=180, V=210 (saturated chroma).
    let yuyv = [180u8, 70, 180, 210];
    let cases = [
        ("BT.601 Limited", ColorSpace::Bt601, ColorRange::Limited),
        ("BT.601 Full   ", ColorSpace::Bt601, ColorRange::Full),
        ("BT.709 Full   ", ColorSpace::Bt709, ColorRange::Full),
        ("BT.2020 Full  ", ColorSpace::Bt2020, ColorRange::Full),
    ];

    let mut decoded_samples = Vec::new();
    let mut mat = Mat::new();
    println!("\n1. Colorimetry-aware YUYV -> BGR24 decoding:");
    for (label, space, range) in cases {
        let frame = Frame::from_slice(&yuyv, 2, 1, 0, PixelFormat::Yuyv, 0, 0)
            .with_colorimetry(space, range);
        frame.decode_into(&mut mat)?;
        let px = [mat.data()[0], mat.data()[1], mat.data()[2]];
        println!(
            "  {label} -> BGR={px:?} (output colorimetry={:?}/{:?})",
            mat.color_space(),
            mat.color_range()
        );
        decoded_samples.push(px);
    }
    // Verify distinct matrices produce distinct RGB/BGR outputs.
    assert_ne!(decoded_samples[0], decoded_samples[1]);
    assert_ne!(decoded_samples[1], decoded_samples[2]);
    assert_ne!(decoded_samples[2], decoded_samples[3]);

    // 2. Enforce FrameDecodeLimits BEFORE mutating the caller's Mat buffer.
    println!("\n2. FrameDecodeLimits pre-allocation protection:");
    let valid_bgr = [42u8; 4 * 4 * 3];
    let ok_frame = Frame::from_slice(&valid_bgr, 4, 4, 0, PixelFormat::Bgr24, 1, 0);
    let mut safe_mat = Mat::new();
    ok_frame.decode_into(&mut safe_mat)?;

    let tight_limits = FrameDecodeLimits::default().with_max_dimensions(2, 2);
    let err = ok_frame
        .decode_into_with_limits(&mut safe_mat, tight_limits)
        .unwrap_err();
    println!("  Rejected 4x4 frame under 2x2 limit: {err}");
    assert!(matches!(err, CameraError::DecodeError(_)));
    // Existing Mat contents remain intact when decode_into_with_limits rejects a frame.
    assert_eq!((safe_mat.cols(), safe_mat.rows()), (4, 4));
    assert_eq!(safe_mat.data()[0], 42);

    // 3. Automatic ISO/IEC 10918-1 Annex K DHT injection for UVC MJPEG streams omitting DHT.
    println!("\n3. MJPEG missing-DHT Annex K repair:");
    let raw_missing_dht = [
        0xFF, 0xD8, // SOI
        0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0 (len=4)
        0xFF, 0xDA, 0x00, 0x02, // SOS (missing DHT before scan!)
        0x00, 0xFF, 0xD9, // scan data + EOI
    ];
    let repaired = ensure_mjpeg_huffman_tables(&raw_missing_dht);
    assert!(matches!(repaired, Cow::Owned(_)));
    println!(
        "  Missing-DHT MJPEG: {} bytes -> repaired {} bytes (injected 420-byte Annex K DHT before SOS)",
        raw_missing_dht.len(),
        repaired.len()
    );

    let compliant = ensure_mjpeg_huffman_tables(&repaired);
    assert!(matches!(compliant, Cow::Borrowed(_)));
    println!("  Compliant MJPEG:   zero-copy borrow (0 bytes allocated)");

    println!("\nAll colorimetry, decode limits, and MJPEG DHT repair checks passed!");
    Ok(())
}
