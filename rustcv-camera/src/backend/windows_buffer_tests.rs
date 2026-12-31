use super::*;

use crate::error::CameraError;
use crate::pixel_format::PixelFormat;

// ─── Test Helpers ────────────────────────────────────────────────────────────

/// Deterministic row payload whose bytes are strictly in `0x00..=0x7F`,
/// guaranteeing `0xAA` padding bytes can never collide with valid pixel data.
fn make_row_bytes(row_idx: usize, packed_stride: usize) -> Vec<u8> {
    (0..packed_stride)
        .map(|col| ((row_idx.wrapping_mul(13).wrapping_add(col).wrapping_add(1)) & 0x7F) as u8)
        .collect()
}

fn make_logical_rows(total_rows: usize, packed_stride: usize) -> Vec<Vec<u8>> {
    (0..total_rows)
        .map(|r| make_row_bytes(r, packed_stride))
        .collect()
}

fn flatten_rows(rows: &[Vec<u8>]) -> Vec<u8> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}

fn build_strided_buffer(
    rows: &[Vec<u8>],
    src_pitch: usize,
    bottom_up: bool,
    include_last_row_padding: bool,
) -> Vec<u8> {
    let n = rows.len();
    assert!(n > 0);
    let packed_stride = rows[0].len();
    assert!(src_pitch >= packed_stride);

    let total_bytes = if include_last_row_padding {
        n * src_pitch
    } else {
        (n - 1) * src_pitch + packed_stride
    };
    let mut buf = vec![0xAAu8; total_bytes];

    for (logical_r, row_data) in rows.iter().enumerate() {
        let mem_r = if bottom_up {
            n - 1 - logical_r
        } else {
            logical_r
        };
        let start = mem_r * src_pitch;
        buf[start..start + packed_stride].copy_from_slice(row_data);
    }
    buf
}

fn assert_decode_err<T: std::fmt::Debug>(res: Result<T>, context: &str) {
    match res {
        Err(CameraError::DecodeError(_)) => {}
        other => panic!("expected Err(CameraError::DecodeError(_)) for {context}, got {other:?}"),
    }
}

// ─── 1. resolve_default_stride & calculate_buffer_size ───────────────────────

#[test]
fn resolve_default_stride_handles_positive_negative_and_fallbacks() {
    let packed = 1920usize;

    let cases: &[(Option<u32>, Option<i32>, usize, i32, &str)] = &[
        // Normal positive MF_MT_DEFAULT_STRIDE (tightly packed and padded)
        (Some(1920), None, packed, 1920, "positive tightly packed"),
        (Some(2048), None, packed, 2048, "positive padded"),
        (
            Some(2048),
            Some(1920),
            packed,
            2048,
            "mt_default_stride takes precedence over valid bmi_stride",
        ),
        // Negative bottom-up MF_MT_DEFAULT_STRIDE
        (
            Some((-1920i32) as u32),
            None,
            packed,
            -1920,
            "negative bottom-up tightly packed",
        ),
        (
            Some((-2048i32) as u32),
            Some(1920),
            packed,
            -2048,
            "negative bottom-up padded",
        ),
        // Fallback to bmi_stride when MF_MT_DEFAULT_STRIDE is absent, 0, or invalid (|s| < packed)
        (
            None,
            Some(1920),
            packed,
            1920,
            "None -> positive bmi_stride",
        ),
        (
            None,
            Some(-1920),
            packed,
            -1920,
            "None -> negative bmi_stride",
        ),
        (
            Some(0),
            Some(2048),
            packed,
            2048,
            "zero mt_default_stride -> padded bmi_stride",
        ),
        (
            Some(0),
            Some(-2048),
            packed,
            -2048,
            "zero mt_default_stride -> negative padded bmi_stride",
        ),
        (
            Some(1024),
            Some(2048),
            packed,
            2048,
            "undersized positive mt_default_stride -> bmi_stride",
        ),
        (
            Some((-1024i32) as u32),
            Some(-1920),
            packed,
            -1920,
            "undersized negative mt_default_stride -> negative bmi_stride",
        ),
        // Fallback to packed_stride when both are absent or invalid
        (None, None, packed, 1920, "both absent -> packed_stride"),
        (Some(0), Some(0), packed, 1920, "both zero -> packed_stride"),
        (
            Some(1919),
            Some(1919),
            packed,
            1920,
            "both positive undersized -> packed_stride",
        ),
        (
            Some((-1919i32) as u32),
            Some(-1919),
            packed,
            1920,
            "both negative undersized -> packed_stride",
        ),
        (
            None,
            None,
            0,
            0,
            "compressed packed_stride == 0 with absent strides -> 0",
        ),
    ];

    for &(mt_stride, bmi_stride, packed_stride, expected, label) in cases {
        let actual = resolve_default_stride(mt_stride, bmi_stride, packed_stride);
        assert_eq!(actual, expected, "mismatch for case: {label}");
    }
}

#[test]
fn calculate_buffer_size_all_supported_formats() {
    let cases: &[(u32, u32, PixelFormat, Option<(usize, usize)>, &str)] = &[
        (
            640,
            480,
            PixelFormat::Nv12,
            Some((640, 640 * 480 + 640 * 240)),
            "Nv12 even height",
        ),
        (
            6,
            5,
            PixelFormat::Nv12,
            Some((6, 6 * 5 + 6 * 3)),
            "Nv12 odd height div_ceil",
        ),
        (
            640,
            480,
            PixelFormat::P010,
            Some((1280, 1280 * 480 + 1280 * 240)),
            "P010 even height",
        ),
        (
            6,
            5,
            PixelFormat::P010,
            Some((12, 12 * 5 + 12 * 3)),
            "P010 odd height div_ceil",
        ),
        (
            640,
            480,
            PixelFormat::Yuyv,
            Some((1280, 1280 * 480)),
            "Yuyv",
        ),
        (
            640,
            480,
            PixelFormat::Bgr24,
            Some((1920, 1920 * 480)),
            "Bgr24",
        ),
        (
            640,
            480,
            PixelFormat::Bgra32,
            Some((2560, 2560 * 480)),
            "Bgra32",
        ),
        (
            640,
            480,
            PixelFormat::Mjpeg,
            Some((0, 0)),
            "Mjpeg avoids upfront 3*w*h allocation",
        ),
        (
            u32::MAX,
            u32::MAX,
            PixelFormat::Bgra32,
            None,
            "u32::MAX x u32::MAX Bgra32 overflows",
        ),
        (
            0x4000_0001,
            1,
            PixelFormat::Bgra32,
            None,
            "0x4000_0001 x 1 Bgra32 exceeds i32::MAX stride",
        ),
    ];

    for &(w, h, fmt, expected, label) in cases {
        assert_eq!(
            checked_calculate_buffer_size(w, h, fmt),
            expected,
            "{label}"
        );
    }
}

#[test]
fn validate_frame_allocation_and_copy_limits_enforce_decode_limits() {
    let limits = FrameDecodeLimits::default();

    // Oversized 65536x65536 exceeds max_width/max_height and max_output_bytes.
    assert!(matches!(
        validate_frame_allocation(65_536, 65_536, PixelFormat::Bgra32, limits),
        Err(CameraError::DecodeError(_))
    ));

    // Zero dimensions rejected.
    assert!(matches!(
        validate_frame_allocation(0, 480, PixelFormat::Yuyv, limits),
        Err(CameraError::DecodeError(_))
    ));

    // Valid Mjpeg within limits returns (0, 0) without allocating w*h*3 upfront.
    assert_eq!(
        validate_frame_allocation(1920, 1080, PixelFormat::Mjpeg, limits).unwrap(),
        (0, 0)
    );

    // Tight byte budget rejects raw frame exceeding max_output_bytes.
    let tight = FrameDecodeLimits::default().with_max_output_bytes(1024);
    assert!(matches!(
        validate_frame_allocation(64, 64, PixelFormat::Bgr24, tight),
        Err(CameraError::DecodeError(_))
    ));

    // Oversized compressed MJPEG payload rejected without resizing `frame_buf`.
    let oversized_mjpeg = vec![0xAAu8; 2048];
    let mut frame_buf = Vec::new();
    // SAFETY: `oversized_mjpeg` is valid for reads over its full length.
    let err = unsafe {
        copy_flat_buffer_strided_with_limit(
            oversized_mjpeg.as_ptr(),
            oversized_mjpeg.len(),
            &mut frame_buf,
            480,
            0,
            0,
            PixelFormat::Mjpeg,
            max_payload_bytes_for_format(tight, PixelFormat::Mjpeg),
        )
    };
    assert!(matches!(err, Err(CameraError::DecodeError(_))));
    assert!(
        frame_buf.is_empty(),
        "frame_buf must remain unallocated on limit rejection"
    );

    // Oversized 2D copy rejected without resizing `frame_buf`.
    let src_2d = vec![0x55u8; 64 * 64 * 3];
    // SAFETY: `src_2d` is valid for reads over `src_2d.len()`.
    let err_2d = unsafe {
        copy_2d_rows_bounded_with_limit(
            src_2d.as_ptr(),
            64 * 3,
            (src_2d.as_ptr(), src_2d.len()),
            &mut frame_buf,
            64,
            64 * 3,
            PixelFormat::Bgr24,
            max_payload_bytes_for_format(tight, PixelFormat::Bgr24),
        )
    };
    assert!(matches!(err_2d, Err(CameraError::DecodeError(_))));
    assert!(frame_buf.is_empty());
}

#[test]
fn buffer_lock_guard_unlocks_on_normal_return_error_and_panic_unwind() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let unlocks = AtomicUsize::new(0);

    // 1. Normal Ok return unlocks exactly once.
    let ok_res: Result<usize> = {
        let _guard = BufferLockGuard::new(|| {
            unlocks.fetch_add(1, Ordering::SeqCst);
        });
        Ok(42)
    };
    assert_eq!(ok_res.unwrap(), 42);
    assert_eq!(unlocks.load(Ordering::SeqCst), 1);

    // 2. Early Err return unlocks exactly once.
    let err_res: Result<usize> = {
        let _guard = BufferLockGuard::new(|| {
            unlocks.fetch_add(1, Ordering::SeqCst);
        });
        Err(CameraError::DecodeError("simulated copy failure".into()))
    };
    assert!(err_res.is_err());
    assert_eq!(unlocks.load(Ordering::SeqCst), 2);

    // 3. Panic unwind unlocks exactly once.
    let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = BufferLockGuard::new(|| {
            unlocks.fetch_add(1, Ordering::SeqCst);
        });
        panic!("simulated copy panic");
    }));
    assert!(unwind_res.is_err());
    assert_eq!(unlocks.load(Ordering::SeqCst), 3);
}

// ─── 2. copy_2d_rows_bounded (IMF2DBuffer2::Lock2DSize) ─────────────────────

#[test]
fn copy_2d_rows_bounded_positive_tight_and_padded() {
    let height = 4u32;
    let packed_stride = 12usize; // e.g., 4px Bgr24
    let rows = make_logical_rows(height as usize, packed_stride);
    let expected = flatten_rows(&rows);

    for &(src_pitch, include_last_pad) in &[
        (packed_stride, true),
        (packed_stride + 16, true),
        (packed_stride + 16, false),
    ] {
        let src = build_strided_buffer(&rows, src_pitch, false, include_last_pad);
        let pitch = src_pitch as i32;
        let mut frame_buf = Vec::new();
        // SAFETY: `src` stays alive and `(src.as_ptr(), src.len())` accurately bounds `src`.
        let written = unsafe {
            copy_2d_rows_bounded(
                src.as_ptr(),
                pitch,
                (src.as_ptr(), src.len()),
                &mut frame_buf,
                height,
                packed_stride,
                PixelFormat::Bgr24,
            )
        }
        .expect("positive 2D copy should succeed");

        assert_eq!(written, expected.len());
        assert_eq!(&frame_buf[..written], expected.as_slice());
        assert!(
            !frame_buf[..written].contains(&0xAA),
            "padding byte 0xAA leaked into output"
        );
    }
}

#[test]
fn copy_2d_rows_bounded_negative_bottom_up_tight_and_padded() {
    let height = 5u32;
    let packed_stride = 16usize; // e.g., 4px Bgra32
    let rows = make_logical_rows(height as usize, packed_stride);
    let expected = flatten_rows(&rows);

    for &(src_pitch, include_last_pad) in &[
        (packed_stride, true),
        (packed_stride + 12, true),
        (packed_stride + 12, false),
    ] {
        let src = build_strided_buffer(&rows, src_pitch, true, include_last_pad);
        // In MF Lock2DSize, scanline0 points to logical row 0,
        // which resides at the last row in memory when pitch < 0.
        // SAFETY: `(height - 1) * src_pitch` is within `src`.
        let scanline0 = unsafe { src.as_ptr().add((height as usize - 1) * src_pitch) };
        let pitch = -(src_pitch as i32);

        let mut frame_buf = vec![0xFFu8; expected.len() + 32];
        // SAFETY: `scanline0` and `src` span all `height` rows downward in address order.
        let written = unsafe {
            copy_2d_rows_bounded(
                scanline0,
                pitch,
                (src.as_ptr(), src.len()),
                &mut frame_buf,
                height,
                packed_stride,
                PixelFormat::Bgra32,
            )
        }
        .expect("negative bottom-up 2D copy should succeed");

        assert_eq!(written, expected.len());
        assert_eq!(&frame_buf[..written], expected.as_slice());
        assert!(
            !frame_buf[..written].contains(&0xAA),
            "padding byte 0xAA leaked into negative-pitch 2D output"
        );
    }
}

#[test]
fn copy_2d_rows_bounded_nv12_and_p010_odd_height_padded() {
    let height = 5u32; // uv_h = 3, total_h = 8
    let uv_height = height.div_ceil(2);
    assert_eq!(uv_height, 3);
    let total_rows = (height + uv_height) as usize;

    for (fmt, packed_stride, src_pitch) in [
        (PixelFormat::Nv12, 6usize, 16usize),
        (PixelFormat::P010, 12usize, 32usize),
    ] {
        let rows = make_logical_rows(total_rows, packed_stride);
        let expected = flatten_rows(&rows);
        let src = build_strided_buffer(&rows, src_pitch, false, true);
        let pitch = src_pitch as i32;

        let mut frame_buf = Vec::new();
        // SAFETY: `src` contains `total_rows` rows at `src_pitch`.
        let written = unsafe {
            copy_2d_rows_bounded(
                src.as_ptr(),
                pitch,
                (src.as_ptr(), src.len()),
                &mut frame_buf,
                height,
                packed_stride,
                fmt,
            )
        }
        .expect("planar odd-height 2D copy should succeed");

        assert_eq!(written, expected.len());
        assert_eq!(&frame_buf[..written], expected.as_slice());
        assert!(!frame_buf[..written].contains(&0xAA));
    }
}

#[test]
fn copy_2d_rows_bounded_rejects_invalid_ptrs_pitches_and_bounds() {
    let height = 4u32;
    let packed_stride = 12usize;
    let src_pitch = 16usize;
    let buf = vec![0u8; (height as usize) * src_pitch + 32];
    let sentinel = vec![0x5Au8; 16];
    let mut frame_buf = sentinel.clone();

    // 1. Null scanline0
    // SAFETY: Testing explicit null-pointer rejection.
    let res = unsafe {
        copy_2d_rows_bounded(
            std::ptr::null(),
            src_pitch as i32,
            (buf.as_ptr(), buf.len()),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "null scanline0");
    assert_eq!(frame_buf, sentinel);

    // 2. Null buf_start
    // SAFETY: Testing explicit null `buf_start` rejection.
    let res = unsafe {
        copy_2d_rows_bounded(
            buf.as_ptr(),
            src_pitch as i32,
            (std::ptr::null(), buf.len()),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "null buf_start");
    assert_eq!(frame_buf, sentinel);

    // 3. buf_len == 0
    // SAFETY: Testing explicit zero `buf_len` rejection.
    let res = unsafe {
        copy_2d_rows_bounded(
            buf.as_ptr(),
            src_pitch as i32,
            (buf.as_ptr(), 0),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "buf_len == 0");
    assert_eq!(frame_buf, sentinel);

    // 4. |pitch| < packed_stride (positive, negative, and zero)
    for bad_pitch in [
        0i32,
        (packed_stride - 1) as i32,
        -((packed_stride - 1) as i32),
    ] {
        // SAFETY: Testing explicit pitch validation before any pointer dereference.
        let res = unsafe {
            copy_2d_rows_bounded(
                buf.as_ptr(),
                bad_pitch,
                (buf.as_ptr(), buf.len()),
                &mut frame_buf,
                height,
                packed_stride,
                PixelFormat::Bgr24,
            )
        };
        assert_decode_err(res, &format!("pitch={bad_pitch} < packed_stride"));
        assert_eq!(frame_buf, sentinel);
    }

    // 5. packed_stride == 0
    // SAFETY: Testing explicit zero `packed_stride` rejection.
    let res = unsafe {
        copy_2d_rows_bounded(
            buf.as_ptr(),
            src_pitch as i32,
            (buf.as_ptr(), buf.len()),
            &mut frame_buf,
            height,
            0,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "packed_stride == 0");
    assert_eq!(frame_buf, sentinel);

    // 6. Out-of-bounds positive row: 1 byte short of last row end
    let min_needed = (height as usize - 1) * src_pitch + packed_stride;
    // SAFETY: `buf` is larger than `min_needed`; passing smaller `buf_len` tests bounds check.
    let res = unsafe {
        copy_2d_rows_bounded(
            buf.as_ptr(),
            src_pitch as i32,
            (buf.as_ptr(), min_needed - 1),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "positive row exceeding end_addr");
    assert_eq!(frame_buf, sentinel);

    // 7. Out-of-bounds positive row: scanline0 before buf_start
    // SAFETY: `buf.as_ptr().add(1)` is within `buf`.
    let res = unsafe {
        copy_2d_rows_bounded(
            buf.as_ptr(),
            src_pitch as i32,
            (buf.as_ptr().add(1), min_needed),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "positive scanline0 before buf_start");
    assert_eq!(frame_buf, sentinel);

    // 8. Out-of-bounds negative row: bottom row goes below buf_start
    // SAFETY: Both pointers stay inside `buf`, with `scanline0` 1 byte too low for `height` rows.
    let res = unsafe {
        let buf_start = buf.as_ptr().add(16);
        let scanline0 = buf_start.add((height as usize - 1) * src_pitch - 1);
        copy_2d_rows_bounded(
            scanline0,
            -(src_pitch as i32),
            (buf_start, min_needed),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "negative row below buf_start");
    assert_eq!(frame_buf, sentinel);

    // 9. Out-of-bounds negative row: row 0 (at scanline0) exceeds end_addr by 1 byte
    // SAFETY: Both pointers stay inside `buf`, while `buf_len` is 1 byte short of `scanline0 + packed_stride`.
    let res = unsafe {
        let scanline0 = buf.as_ptr().add((height as usize - 1) * src_pitch);
        copy_2d_rows_bounded(
            scanline0,
            -(src_pitch as i32),
            (buf.as_ptr(), min_needed - 1),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "negative row 0 exceeding end_addr");
    assert_eq!(frame_buf, sentinel);

    // 10. Truncated planar NV12 / P010 buffer (Y plane fits, UV plane exceeds `buf_len`)
    for (fmt, p_stride) in [(PixelFormat::Nv12, 8usize), (PixelFormat::P010, 16usize)] {
        let y_only_len = (height as usize) * src_pitch;
        // SAFETY: `buf` is non-null; `y_only_len` intentionally omits the UV plane rows.
        let res = unsafe {
            copy_2d_rows_bounded(
                buf.as_ptr(),
                src_pitch as i32,
                (buf.as_ptr(), y_only_len),
                &mut frame_buf,
                height,
                p_stride,
                fmt,
            )
        };
        assert_decode_err(res, &format!("{fmt:?} missing UV plane rows"));
        assert_eq!(frame_buf, sentinel);
    }

    // 11. `base_addr + buf_len` address-space overflow
    // SAFETY: Overflow is caught via `checked_add` before any pointer dereference.
    let res = unsafe {
        copy_2d_rows_bounded(
            buf.as_ptr(),
            src_pitch as i32,
            (buf.as_ptr(), usize::MAX),
            &mut frame_buf,
            height,
            packed_stride,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "base_addr + buf_len overflow");
    assert_eq!(frame_buf, sentinel);
}

// ─── 3. copy_flat_buffer_strided (IMFMediaBuffer::Lock path) ─────────────────

#[test]
fn copy_flat_buffer_strided_top_down_tight_and_padded() {
    let height = 4u32;
    let packed_stride = 12usize;
    let rows = make_logical_rows(height as usize, packed_stride);
    let expected = flatten_rows(&rows);

    for &(src_pitch, include_last_pad) in &[
        (packed_stride, true),
        (packed_stride + 16, true),
        (packed_stride + 16, false),
    ] {
        let src = build_strided_buffer(&rows, src_pitch, false, include_last_pad);
        let mut frame_buf = Vec::new();
        // SAFETY: `src` is valid for `src.len()` bytes.
        let written = unsafe {
            copy_flat_buffer_strided(
                src.as_ptr(),
                src.len(),
                &mut frame_buf,
                height,
                packed_stride,
                src_pitch as i32,
                PixelFormat::Bgr24,
            )
        }
        .expect("top-down flat strided copy should succeed");

        assert_eq!(written, expected.len());
        assert_eq!(&frame_buf[..written], expected.as_slice());
        assert!(!frame_buf[..written].contains(&0xAA));
    }
}

#[test]
fn copy_flat_buffer_strided_bottom_up_tight_and_padded() {
    let height = 5u32;
    let packed_stride = 16usize;
    let rows = make_logical_rows(height as usize, packed_stride);
    let expected = flatten_rows(&rows);

    for &(src_pitch, include_last_pad) in &[
        (packed_stride, true),
        (packed_stride + 16, true),
        (packed_stride + 16, false),
    ] {
        // Flat DIB buffer starts at memory row 0 (bottom-most image row `height - 1`).
        let src = build_strided_buffer(&rows, src_pitch, true, include_last_pad);
        let mut frame_buf = vec![0xFFu8; expected.len() + 24];
        // SAFETY: `src` is valid for `src.len()` bytes.
        let written = unsafe {
            copy_flat_buffer_strided(
                src.as_ptr(),
                src.len(),
                &mut frame_buf,
                height,
                packed_stride,
                -(src_pitch as i32),
                PixelFormat::Bgra32,
            )
        }
        .expect("bottom-up flat strided copy should succeed");

        assert_eq!(written, expected.len());
        assert_eq!(&frame_buf[..written], expected.as_slice());
        assert!(
            !frame_buf[..written].contains(&0xAA),
            "padding byte 0xAA leaked into bottom-up flat output"
        );
    }
}

#[test]
fn copy_flat_buffer_strided_nv12_and_p010_odd_height_padded() {
    let height = 5u32; // uv_h = 3, total_h = 8
    let total_rows = (height + height.div_ceil(2)) as usize;

    for (fmt, packed_stride, src_pitch) in [
        (PixelFormat::Nv12, 8usize, 24usize),
        (PixelFormat::P010, 16usize, 32usize),
    ] {
        let rows = make_logical_rows(total_rows, packed_stride);
        let expected = flatten_rows(&rows);
        let src = build_strided_buffer(&rows, src_pitch, false, true);
        let mut frame_buf = Vec::new();

        // SAFETY: `src` holds `total_rows` rows at `src_pitch`.
        let written = unsafe {
            copy_flat_buffer_strided(
                src.as_ptr(),
                src.len(),
                &mut frame_buf,
                height,
                packed_stride,
                src_pitch as i32,
                fmt,
            )
        }
        .expect("planar flat strided copy should succeed");

        assert_eq!(written, expected.len());
        assert_eq!(&frame_buf[..written], expected.as_slice());
        assert!(!frame_buf[..written].contains(&0xAA));
    }
}

#[test]
fn copy_flat_buffer_strided_compressed_verbatim_and_empty() {
    let payload = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xAA, 0xFF, 0xD9];
    for fmt in [PixelFormat::Mjpeg, PixelFormat::Other(0x3132_3334)] {
        let mut frame_buf = Vec::new();
        // SAFETY: `payload` is valid for `payload.len()` bytes.
        let written = unsafe {
            copy_flat_buffer_strided(
                payload.as_ptr(),
                payload.len(),
                &mut frame_buf,
                480,
                0,
                0,
                fmt,
            )
        }
        .expect("compressed verbatim copy should succeed");
        assert_eq!(written, payload.len());
        assert_eq!(&frame_buf[..written], payload.as_slice());

        // Empty compressed frame (len == 0) must return Ok(0) without UB.
        // SAFETY: `len == 0` reads zero bytes.
        let written_empty = unsafe {
            copy_flat_buffer_strided(payload.as_ptr(), 0, &mut frame_buf, 480, 0, 0, fmt)
        }
        .expect("empty compressed frame should be handled safely");
        assert_eq!(written_empty, 0);
    }
}

#[test]
fn copy_flat_buffer_strided_rejects_null_empty_truncated_and_handles_zero_height() {
    let mut frame_buf = Vec::new();
    let dummy = vec![0x55u8; 256];

    // 1. Null ptr (both uncompressed and non-empty compressed)
    // SAFETY: Testing explicit null-pointer rejection.
    let res = unsafe {
        copy_flat_buffer_strided(
            std::ptr::null(),
            64,
            &mut frame_buf,
            4,
            12,
            12,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "null ptr uncompressed");

    // SAFETY: Testing explicit null-pointer rejection for non-empty compressed buffer.
    let res = unsafe {
        copy_flat_buffer_strided(
            std::ptr::null(),
            16,
            &mut frame_buf,
            4,
            0,
            0,
            PixelFormat::Mjpeg,
        )
    };
    assert_decode_err(res, "null ptr compressed");

    // 2. len == 0 for uncompressed format with non-zero height and packed_stride
    // SAFETY: Testing explicit zero-length rejection for uncompressed frame.
    let res = unsafe {
        copy_flat_buffer_strided(
            dummy.as_ptr(),
            0,
            &mut frame_buf,
            4,
            12,
            12,
            PixelFormat::Bgr24,
        )
    };
    assert_decode_err(res, "len == 0 uncompressed");

    // 3. Truncated buffers: len < (total_h - 1) * src_pitch + packed_stride
    let trunc_cases: &[(u32, usize, i32, PixelFormat, &str)] = &[
        (4, 12, 12, PixelFormat::Bgr24, "tight top-down"),
        (4, 12, 16, PixelFormat::Bgr24, "padded top-down"),
        (4, 12, -12, PixelFormat::Bgr24, "tight bottom-up"),
        (4, 12, -16, PixelFormat::Bgr24, "padded bottom-up"),
        (5, 8, 16, PixelFormat::Nv12, "padded odd-height Nv12"),
        (5, 16, 24, PixelFormat::P010, "padded odd-height P010"),
    ];
    for &(h, packed_stride, default_stride, fmt, label) in trunc_cases {
        let total_h = if matches!(fmt, PixelFormat::Nv12 | PixelFormat::P010) {
            h as usize + (h as usize).div_ceil(2)
        } else {
            h as usize
        };
        let src_pitch = default_stride.unsigned_abs() as usize;
        let min_len = (total_h - 1) * src_pitch + packed_stride;
        // SAFETY: `dummy.len()` >= `min_len - 1` and we pass `min_len - 1` as `len`.
        let res = unsafe {
            copy_flat_buffer_strided(
                dummy.as_ptr(),
                min_len - 1,
                &mut frame_buf,
                h,
                packed_stride,
                default_stride,
                fmt,
            )
        };
        assert_decode_err(res, &format!("truncated buffer ({label})"));
    }

    // 4. height == 0 edge case: must not underflow (h - 1) or panic
    for &(len, default_stride) in &[(64usize, 12i32), (64, -12), (0, 12)] {
        // SAFETY: `dummy` is valid for `len` bytes; `height == 0` must not underflow.
        let res = unsafe {
            copy_flat_buffer_strided(
                dummy.as_ptr(),
                len,
                &mut frame_buf,
                0,
                12,
                default_stride,
                PixelFormat::Bgr24,
            )
        };
        assert!(
            matches!(res, Ok(0) | Err(CameraError::DecodeError(_))),
            "height == 0 must safely return Ok(0) or Err(DecodeError), got {res:?}"
        );
    }
}
