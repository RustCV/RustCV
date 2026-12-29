//! Black-box acceptance and regression tests for Issue #23:
//! `--features turbojpeg` Mat preservation on all error paths, CMYK/YCCK and
//! colorspace parity, UVC padding tolerance, progressive scan-count DoS protection,
//! and steady-state zero-allocation `Mat` / `Camera::read_decoded` reuse.

#![cfg(feature = "turbojpeg")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraError, ClockDomain, ColorRange, ColorSpace, Frame,
    FrameDecodeLimits, Mat, PixelFormat, RawFrame, ResolvedConfig, Result,
};

/// Minimum allocation size tracked as a "large" frame/buffer allocation.
/// Chosen well below `128 * 96 * 3 = 36_864` bytes while ignoring tiny metadata allocations.
const LARGE_ALLOC_THRESHOLD: usize = 16_384;

struct CountingAllocator;

static TRACKING_ENABLED: AtomicBool = AtomicBool::new(false);
static LARGE_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static LARGE_REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static LARGE_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ENABLED.load(Ordering::Relaxed) && layout.size() >= LARGE_ALLOC_THRESHOLD {
            LARGE_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            LARGE_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING_ENABLED.load(Ordering::Relaxed) && new_size >= LARGE_ALLOC_THRESHOLD {
            LARGE_REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            LARGE_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

static ALLOC_TEST_MUTEX: Mutex<()> = Mutex::new(());

struct AllocScope {
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl AllocScope {
    fn new() -> Self {
        let guard = ALLOC_TEST_MUTEX
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self { _guard: guard }
    }

    fn reset_and_enable(&self) {
        LARGE_ALLOC_COUNT.store(0, Ordering::SeqCst);
        LARGE_REALLOC_COUNT.store(0, Ordering::SeqCst);
        LARGE_ALLOC_BYTES.store(0, Ordering::SeqCst);
        TRACKING_ENABLED.store(true, Ordering::SeqCst);
    }

    fn stop_and_read(&self) -> (usize, usize, usize) {
        TRACKING_ENABLED.store(false, Ordering::SeqCst);
        (
            LARGE_ALLOC_COUNT.load(Ordering::SeqCst),
            LARGE_REALLOC_COUNT.load(Ordering::SeqCst),
            LARGE_ALLOC_BYTES.load(Ordering::SeqCst),
        )
    }
}

impl Drop for AllocScope {
    fn drop(&mut self) {
        TRACKING_ENABLED.store(false, Ordering::SeqCst);
    }
}

// ─── Minimal Deterministic JPEG Builders ─────────────────────────────────────

/// Standard Annex K Huffman table (DC0 + AC0).
#[rustfmt::skip]
const ANNEX_K_DC0_AC0_DHT: [u8; 212] = [
    0xFF, 0xC4, 0x00, 0xD2,
    // DC table 0 (class=0, id=0)
    0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
    // AC table 0 (class=1, id=0)
    0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D,
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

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
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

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

struct JpegBuildOptions {
    include_dht: bool,
    extra_ff_before_sos: bool,
    adobe_app14_transform: Option<u8>,
    progressive: bool,
}

impl Default for JpegBuildOptions {
    fn default() -> Self {
        Self {
            include_dht: true,
            extra_ff_before_sos: false,
            adobe_app14_transform: None,
            progressive: false,
        }
    }
}

fn build_solid_jpeg_with_options(
    width: u16,
    height: u16,
    comp_ids: &[u8],
    comp_values: &[u8],
    opts: JpegBuildOptions,
) -> Vec<u8> {
    assert_eq!(comp_ids.len(), comp_values.len());
    let n = comp_ids.len();

    let mut jpeg = Vec::new();
    // SOI
    jpeg.extend_from_slice(&[0xFF, 0xD8]);

    // Optional Adobe APP14 segment (`transform = 0` CMYK, `transform = 2` YCCK).
    if let Some(transform) = opts.adobe_app14_transform {
        jpeg.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
        jpeg.extend_from_slice(b"Adobe");
        jpeg.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, transform]);
    }

    // DQT (unit quantization table 0)
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    jpeg.extend_from_slice(&[1u8; 64]);

    // SOF0 (0xC0 baseline) or SOF2 (0xC2 progressive)
    let sof_len = (8 + 3 * n) as u16;
    jpeg.extend_from_slice(&[0xFF, if opts.progressive { 0xC2 } else { 0xC0 }]);
    jpeg.extend_from_slice(&sof_len.to_be_bytes());
    jpeg.push(8); // precision
    jpeg.extend_from_slice(&height.to_be_bytes());
    jpeg.extend_from_slice(&width.to_be_bytes());
    jpeg.push(n as u8);
    for &id in comp_ids {
        jpeg.extend_from_slice(&[id, 0x11, 0x00]); // 1x1 sampling, quant table 0
    }

    if opts.include_dht {
        jpeg.extend_from_slice(&ANNEX_K_DC0_AC0_DHT);
    }
    if opts.extra_ff_before_sos {
        jpeg.extend_from_slice(&[0xFF, 0xFF]);
    }

    // SOS
    let sos_len = (6 + 2 * n) as u16;
    jpeg.extend_from_slice(&[0xFF, 0xDA]);
    jpeg.extend_from_slice(&sos_len.to_be_bytes());
    jpeg.push(n as u8);
    for &id in comp_ids {
        jpeg.extend_from_slice(&[id, 0x00]);
    }
    if opts.progressive {
        jpeg.extend_from_slice(&[0x00, 0x00, 0x00]);
    } else {
        jpeg.extend_from_slice(&[0x00, 63, 0x00]);
    }

    let mcu_cols = (width as usize).div_ceil(8);
    let mcu_rows = (height as usize).div_ceil(8);
    let mut bw = BitWriter::new();
    let mut prev_dc = vec![0i32; n];
    for _ in 0..(mcu_cols * mcu_rows) {
        for (c, &val) in comp_values.iter().enumerate() {
            let target_dc = (val as i32 - 128) * 8;
            let diff = target_dc - prev_dc[c];
            prev_dc[c] = target_dc;
            bw.encode_dc_diff(diff);
            if !opts.progressive {
                bw.push(AC0_EOB.0, AC0_EOB.1);
            }
        }
    }
    jpeg.extend_from_slice(&bw.flush());
    jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI
    jpeg
}

fn build_solid_jpeg(width: u16, height: u16, comp_ids: &[u8], comp_values: &[u8]) -> Vec<u8> {
    build_solid_jpeg_with_options(
        width,
        height,
        comp_ids,
        comp_values,
        JpegBuildOptions::default(),
    )
}

#[inline]
fn adobe_cmyk_channel(c_sample: u8, k_sample: u8) -> u8 {
    ((u16::from(c_sample) * u16::from(k_sample) + 127) / 255) as u8
}

#[inline]
fn assert_pixel_near(actual: &[u8], expected: [u8; 3], tol: u8, label: &str) {
    assert_eq!(actual.len(), 3);
    for ch in 0..3 {
        let diff = actual[ch].abs_diff(expected[ch]);
        assert!(
            diff <= tol,
            "{label}: channel {ch} expected {:?} (±{tol}), got {:?}",
            expected,
            actual
        );
    }
}

// ─── Mock MJPEG CameraBackend ────────────────────────────────────────────────

struct MockMjpegBackend {
    frames: Vec<(u32, u32, Vec<u8>)>,
    width: u32,
    height: u32,
    cursor: usize,
    started: bool,
}

impl MockMjpegBackend {
    fn new(width: u32, height: u32, frames: Vec<Vec<u8>>) -> Self {
        let tagged = frames.into_iter().map(|f| (width, height, f)).collect();
        Self {
            frames: tagged,
            width,
            height,
            cursor: 0,
            started: false,
        }
    }

    fn with_tagged_frames(width: u32, height: u32, frames: Vec<(u32, u32, Vec<u8>)>) -> Self {
        Self {
            frames,
            width,
            height,
            cursor: 0,
            started: false,
        }
    }
}

impl CameraBackend for MockMjpegBackend {
    fn open(&mut self, _device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        Ok(ResolvedConfig {
            width: self.width,
            height: self.height,
            fps: config.target_fps().unwrap_or(30),
            pixel_format: PixelFormat::Mjpeg,
            buffer_count: config.requested_buffer_count(),
        })
    }

    fn start(&mut self) -> Result<()> {
        self.started = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.started = false;
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        if !self.started {
            return Err(CameraError::StreamNotStarted);
        }
        if self.cursor >= self.frames.len() {
            return Err(CameraError::EndOfStream);
        }
        let idx = self.cursor;
        self.cursor += 1;
        let seq = (idx + 1) as u64;
        let (fw, fh, ref data) = self.frames[idx];
        Ok(RawFrame {
            index: 0,
            data,
            width: fw,
            height: fh,
            stride: 0,
            pixel_format: PixelFormat::Mjpeg,
            sequence: seq,
            sensor_timestamp_us: seq * 33_333,
            host_arrival_timestamp_us: seq * 33_333,
            clock_domain: ClockDomain::Monotonic,
            color_space: ColorSpace::Unknown,
            color_range: ColorRange::Unknown,
            metadata: None,
        })
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[test]
fn mjpeg_errors_and_limits_preserve_existing_mat_under_turbojpeg() {
    let _scope = AllocScope::new();

    let valid_16x8 = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255]);
    let valid_32x16 = build_solid_jpeg(32, 16, &[1, 2, 3], &[29, 255, 107]);
    let valid_8x8 = build_solid_jpeg(8, 8, &[1, 2, 3], &[29, 255, 107]);

    // Warm up a real 16x8 Mat, then tag custom colorimetry to confirm error paths
    // never wipe pixels, dimensions, channels (must stay 3!), step, ptr, or colorimetry.
    let mut mat = Mat::new();
    Frame::from_slice(&valid_16x8, 16, 8, 0, PixelFormat::Mjpeg, 1, 0)
        .decode_into(&mut mat)
        .expect("warmup valid 16x8 YCbCr JPEG");
    mat.set_colorimetry(ColorSpace::Bt709, ColorRange::Limited);

    let saved_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());
    assert_eq!(saved_dims, (8, 16, 3, 48));
    let saved_ptr = mat.data().as_ptr();
    let saved_bytes = mat.data().to_vec();

    let assert_sentinel_intact = |m: &Mat, label: &str| {
        assert!(!m.is_empty(), "{label}: mat became empty");
        assert_eq!(
            (m.rows(), m.cols(), m.channels(), m.step()),
            saved_dims,
            "{label}: mat dims/channels/step mutated (channels must stay 3)"
        );
        assert_eq!(
            m.data().as_ptr(),
            saved_ptr,
            "{label}: mat backing pointer mutated on error"
        );
        assert_eq!(
            m.data(),
            saved_bytes.as_slice(),
            "{label}: mat pixel contents mutated on error"
        );
        assert_eq!(
            (m.color_space(), m.color_range()),
            (ColorSpace::Bt709, ColorRange::Limited),
            "{label}: mat colorimetry mutated on error"
        );
    };

    let no_eoi = valid_16x8[..valid_16x8.len() - 2].to_vec();
    let mut no_eoi_padded = no_eoi.clone();
    no_eoi_padded.extend_from_slice(&[0x00u8; 64]);
    let sos_pos = valid_16x8
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .expect("SOS marker");

    let error_cases: [(&str, Vec<u8>, u32, u32); 14] = [
        ("empty", vec![], 16, 8),
        ("zero_garbage", vec![0x00; 32], 16, 8),
        (
            "png_header",
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec(),
            16,
            8,
        ),
        ("soi_only", vec![0xFF, 0xD8], 16, 8),
        ("missing_eoi", no_eoi, 16, 8),
        ("missing_eoi_padded", no_eoi_padded, 16, 8),
        (
            "trunc_3",
            valid_16x8[..valid_16x8.len() - 3].to_vec(),
            16,
            8,
        ),
        (
            "trunc_half",
            valid_16x8[..valid_16x8.len() / 2].to_vec(),
            16,
            8,
        ),
        ("header_only", valid_16x8[..sos_pos].to_vec(), 16, 8),
        (
            "zero_height_sof",
            build_solid_jpeg(16, 0, &[1, 2, 3], &[76, 85, 255]),
            16,
            8,
        ),
        (
            "zero_width_sof",
            build_solid_jpeg(0, 8, &[1, 2, 3], &[76, 85, 255]),
            16,
            8,
        ),
        // Different resolution (32x16) with valid header + truncated entropy data:
        // pre-fix turbojpeg called try_resize(16, 32, 3) then clear_metadata() -> channels=0!
        (
            "diff_res_32x16_trunc_entropy",
            valid_32x16[..valid_32x16.len() - 4].to_vec(),
            32,
            16,
        ),
        (
            "diff_res_32x16_missing_eoi",
            valid_32x16[..valid_32x16.len() - 2].to_vec(),
            32,
            16,
        ),
        (
            "diff_res_8x8_trunc_entropy",
            valid_8x8[..valid_8x8.len() - 4].to_vec(),
            8,
            8,
        ),
    ];

    for (label, payload, fw, fh) in &error_cases {
        let err =
            Frame::from_slice(payload, *fw, *fh, 0, PixelFormat::Mjpeg, 2, 0).decode_into(&mut mat);
        assert!(
            matches!(err, Err(CameraError::DecodeError(_))),
            "{label}: expected Err(DecodeError), got {err:?}"
        );
        assert_sentinel_intact(&mat, label);
    }

    for (label, limits) in [
        (
            "limit_max_width",
            FrameDecodeLimits::default().with_max_dimensions(15, 8),
        ),
        (
            "limit_max_height",
            FrameDecodeLimits::default().with_max_dimensions(16, 7),
        ),
        (
            "limit_max_output_bytes",
            FrameDecodeLimits::default().with_max_output_bytes(16 * 8 * 3 - 1),
        ),
    ] {
        let err = Frame::from_slice(&valid_16x8, 16, 8, 0, PixelFormat::Mjpeg, 3, 0)
            .decode_into_with_limits(&mut mat, limits);
        assert!(
            matches!(err, Err(CameraError::DecodeError(_))),
            "{label}: expected Err(DecodeError), got {err:?}"
        );
        assert_sentinel_intact(&mat, label);
    }

    // Also verify Camera::read_decoded preserves a valid Mat on a 32x16 truncated frame.
    let backend = MockMjpegBackend::with_tagged_frames(
        16,
        8,
        vec![
            (16, 8, valid_16x8.clone()),
            (32, 16, valid_32x16[..valid_32x16.len() - 4].to_vec()),
        ],
    );
    let mut cam = Camera::from_backend(
        backend,
        "mock-err-preserve",
        CameraConfig::new()
            .resolution(16, 8)
            .pixel_format(PixelFormat::Mjpeg),
    )
    .expect("open mock camera");

    let mut cam_mat = Mat::new();
    assert!(cam.read_decoded(&mut cam_mat).expect("first valid frame"));
    cam_mat.set_colorimetry(ColorSpace::Bt709, ColorRange::Limited);
    let cam_ptr = cam_mat.data().as_ptr();
    let cam_bytes = cam_mat.data().to_vec();

    let cam_err = cam.read_decoded(&mut cam_mat).unwrap_err();
    assert!(matches!(cam_err, CameraError::DecodeError(_)));
    assert_eq!(cam.stats().decode_errors, 1);
    assert_eq!(
        (
            cam_mat.rows(),
            cam_mat.cols(),
            cam_mat.channels(),
            cam_mat.step()
        ),
        (8, 16, 3, 48)
    );
    assert_eq!(cam_mat.data().as_ptr(), cam_ptr);
    assert_eq!(cam_mat.data(), cam_bytes.as_slice());
    assert_eq!(
        (cam_mat.color_space(), cam_mat.color_range()),
        (ColorSpace::Bt709, ColorRange::Limited)
    );
}

#[test]
fn mjpeg_cmyk_ycck_and_colorspace_parity_under_turbojpeg() {
    let _scope = AllocScope::new();

    // 1. 4-component CMYK JPEG without APP14: Adobe CMYK (C*K + 127) / 255 -> BGR.
    let cmyk_no_app14 = build_solid_jpeg(8, 8, &[1, 2, 3, 4], &[200, 100, 50, 128]);
    let expected_cmyk_no_app14 = [
        adobe_cmyk_channel(50, 128),
        adobe_cmyk_channel(100, 128),
        adobe_cmyk_channel(200, 128),
    ];
    let cmyk_mat = Frame::from_slice(&cmyk_no_app14, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("CMYK (no APP14) decode_bgr should succeed under turbojpeg");
    assert_eq!(
        (cmyk_mat.cols(), cmyk_mat.rows(), cmyk_mat.channels()),
        (8, 8, 3)
    );
    assert_eq!(
        (cmyk_mat.color_space(), cmyk_mat.color_range()),
        (ColorSpace::Srgb, ColorRange::Full)
    );
    for px in cmyk_mat.data().as_chunks::<3>().0 {
        assert_pixel_near(px, expected_cmyk_no_app14, 1, "CMYK no-APP14");
    }

    // 2. 4-component CMYK JPEG with Adobe APP14 transform=0.
    let cmyk_app14_t0 = build_solid_jpeg_with_options(
        8,
        8,
        &[1, 2, 3, 4],
        &[200, 100, 50, 255],
        JpegBuildOptions {
            adobe_app14_transform: Some(0),
            ..Default::default()
        },
    );
    let mut reuse_mat = Mat::new();
    Frame::from_slice(&cmyk_app14_t0, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut reuse_mat)
        .expect("CMYK (APP14 transform=0) decode_into should succeed");
    assert_eq!(
        (reuse_mat.cols(), reuse_mat.rows(), reuse_mat.channels()),
        (8, 8, 3)
    );
    for px in reuse_mat.data().as_chunks::<3>().0 {
        assert_pixel_near(px, [50, 100, 200], 1, "CMYK APP14 transform=0");
    }

    // 3. 4-component YCCK JPEG with Adobe APP14 transform=2:
    // (Y=179, Cb=171, Cr=0) -> YCbCr RGB ~ (0, 255, 255) -> inverted CMY ~ (255, 0, 0).
    let ycck_red_full_k = build_solid_jpeg_with_options(
        8,
        8,
        &[1, 2, 3, 4],
        &[179, 171, 0, 255],
        JpegBuildOptions {
            adobe_app14_transform: Some(2),
            ..Default::default()
        },
    );
    let ycck_mat = Frame::from_slice(&ycck_red_full_k, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("YCCK (APP14 transform=2, K=255) decode_bgr should succeed");
    assert_eq!(
        (ycck_mat.cols(), ycck_mat.rows(), ycck_mat.channels()),
        (8, 8, 3)
    );
    for px in ycck_mat.data().as_chunks::<3>().0 {
        assert!(
            px[0] < 15 && px[1] < 15 && px[2] > 240,
            "YCCK red K=255 expected ~[0, 0, 255], got {px:?}"
        );
    }

    // YCCK with K=128 scales red down to ~128.
    let ycck_red_half_k = build_solid_jpeg_with_options(
        8,
        8,
        &[1, 2, 3, 4],
        &[179, 171, 0, 128],
        JpegBuildOptions {
            adobe_app14_transform: Some(2),
            ..Default::default()
        },
    );
    Frame::from_slice(&ycck_red_half_k, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut reuse_mat)
        .expect("YCCK (APP14 transform=2, K=128) decode_into should succeed");
    assert_eq!(
        (reuse_mat.cols(), reuse_mat.rows(), reuse_mat.channels()),
        (8, 8, 3)
    );
    for px in reuse_mat.data().as_chunks::<3>().0 {
        assert!(
            px[0] < 15 && px[1] < 15 && (118..=138).contains(&px[2]),
            "YCCK red K=128 expected ~[0, 0, 128], got {px:?}"
        );
    }

    // YCCK cyan: (Y=76, Cb=85, Cr=255, K=255) -> YCbCr RGB ~ (255, 0, 0) -> CMY ~ (0, 255, 255) -> BGR ~ [255, 255, 0].
    let ycck_cyan = build_solid_jpeg_with_options(
        8,
        8,
        &[1, 2, 3, 4],
        &[76, 85, 255, 255],
        JpegBuildOptions {
            adobe_app14_transform: Some(2),
            ..Default::default()
        },
    );
    let ycck_cyan_mat = Frame::from_slice(&ycck_cyan, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("YCCK cyan decode_bgr should succeed");
    for px in ycck_cyan_mat.data().as_chunks::<3>().0 {
        assert!(
            px[0] > 240 && px[1] > 240 && px[2] < 15,
            "YCCK cyan expected ~[255, 255, 0], got {px:?}"
        );
    }

    // 4. YCbCr (even and odd dimensions), RGB, Grayscale, and missing-DHT repair.
    let red_ycbcr = build_solid_jpeg(8, 8, &[1, 2, 3], &[76, 85, 255]);
    let red_mat = Frame::from_slice(&red_ycbcr, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("YCbCr red");
    assert_eq!(
        (red_mat.cols(), red_mat.rows(), red_mat.channels()),
        (8, 8, 3)
    );
    for px in red_mat.data().as_chunks::<3>().0 {
        assert!(px[0] < 20 && px[1] < 20 && px[2] > 235, "got {px:?}");
    }

    let blue_odd = build_solid_jpeg(17, 13, &[1, 2, 3], &[29, 255, 107]);
    let blue_mat = Frame::from_slice(&blue_odd, 1, 1, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("YCbCr odd-dim 17x13 blue");
    assert_eq!(
        (blue_mat.cols(), blue_mat.rows(), blue_mat.channels()),
        (17, 13, 3)
    );
    for px in blue_mat.data().as_chunks::<3>().0 {
        assert!(px[0] > 235 && px[1] < 20 && px[2] < 20, "got {px:?}");
    }

    let blue_no_dht = build_solid_jpeg_with_options(
        17,
        13,
        &[1, 2, 3],
        &[29, 255, 107],
        JpegBuildOptions {
            include_dht: false,
            ..Default::default()
        },
    );
    let repaired_mat = Frame::from_slice(&blue_no_dht, 17, 13, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("missing-DHT YCbCr repair");
    assert_eq!(repaired_mat.data(), blue_mat.data());

    let rgb_jpeg = build_solid_jpeg(8, 8, b"RGB", &[240, 120, 16]);
    let rgb_mat = Frame::from_slice(&rgb_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("RGB JPEG");
    assert_eq!(
        (rgb_mat.cols(), rgb_mat.rows(), rgb_mat.channels()),
        (8, 8, 3)
    );
    for px in rgb_mat.data().as_chunks::<3>().0 {
        assert_pixel_near(px, [16, 120, 240], 1, "RGB->BGR");
    }

    let gray_jpeg = build_solid_jpeg(8, 8, &[1], &[200]);
    let gray_mat = Frame::from_slice(&gray_jpeg, 8, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("Grayscale JPEG");
    assert_eq!(
        (gray_mat.cols(), gray_mat.rows(), gray_mat.channels()),
        (8, 8, 3)
    );
    for px in gray_mat.data().as_chunks::<3>().0 {
        assert_pixel_near(px, [200, 200, 200], 1, "Grayscale->BGR");
    }

    // 5. UVC trailing padding (0x00, 0xFF, arbitrary garbage after EOI) + 0xFF fill bytes before SOS.
    let uvc_base = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255]);
    let uvc_expected = Frame::from_slice(&uvc_base, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("UVC baseline");

    for pad_len in [1usize, 64, 4096] {
        let mut padded = uvc_base.clone();
        padded.extend(std::iter::repeat_n(0x00u8, pad_len));
        let m = Frame::from_slice(&padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
            .decode_bgr()
            .unwrap_or_else(|e| panic!("UVC 0x00 pad_len={pad_len} failed: {e}"));
        assert_eq!(m.data(), uvc_expected.data(), "0x00 pad_len={pad_len}");
    }

    let mut ff_padded = uvc_base.clone();
    ff_padded.extend_from_slice(&[0xFFu8; 64]);
    let ff_mat = Frame::from_slice(&ff_padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("UVC 0xFF trailing pad");
    assert_eq!(ff_mat.data(), uvc_expected.data());

    let mut garbage_padded = uvc_base.clone();
    garbage_padded.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0xFF, 0xD8]);
    let garbage_mat = Frame::from_slice(&garbage_padded, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("UVC trailing ring-buffer garbage after EOI");
    assert_eq!(garbage_mat.data(), uvc_expected.data());

    let with_ff_fill = build_solid_jpeg_with_options(
        16,
        8,
        &[1, 2, 3],
        &[76, 85, 255],
        JpegBuildOptions {
            extra_ff_before_sos: true,
            ..Default::default()
        },
    );
    let fill_mat = Frame::from_slice(&with_ff_fill, 16, 8, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("0xFF fill bytes before SOS");
    assert_eq!(fill_mat.data(), uvc_expected.data());
}

#[test]
fn progressive_scan_count_dos_rejected_without_corrupting_mat() {
    let _scope = AllocScope::new();

    // Warm up sentinel 16x8 Mat.
    let valid_16x8 = build_solid_jpeg(16, 8, &[1, 2, 3], &[76, 85, 255]);
    let mut mat = Mat::new();
    Frame::from_slice(&valid_16x8, 16, 8, 0, PixelFormat::Mjpeg, 1, 0)
        .decode_into(&mut mat)
        .expect("warmup valid 16x8");
    let saved_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());
    let saved_ptr = mat.data().as_ptr();
    let saved_bytes = mat.data().to_vec();

    // Build a valid-structured progressive (SOF2) 8x8 grayscale JPEG with 80 SOS scans (> 64 cap):
    // 1 DC scan (Ah=0, Al=2) + 2 DC refinement scans + 63 AC scans (1..=63, Al=1) + 14 AC refinement scans.
    let mut prog_80_scans = Vec::new();
    prog_80_scans.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00]);
    prog_80_scans.extend_from_slice(&[1u8; 64]);
    prog_80_scans.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0x00]);
    prog_80_scans.extend_from_slice(&ANNEX_K_DC0_AC0_DHT);

    // Scan 1: DC Ah=0, Al=2, diff=0.
    prog_80_scans.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 0x00, 0x02]);
    let mut dc_bw = BitWriter::new();
    dc_bw.encode_dc_diff(0);
    prog_80_scans.extend_from_slice(&dc_bw.flush());

    // Scans 2..=3: DC refinement (Ah=2, Al=1 and Ah=1, Al=0).
    for (ah, al) in [(2u8, 1u8), (1u8, 0u8)] {
        prog_80_scans.extend_from_slice(&[
            0xFF,
            0xDA,
            0x00,
            8,
            1,
            1,
            0x00,
            0x00,
            0x00,
            (ah << 4) | al,
            0x00,
        ]);
    }

    // Scans 4..=66: AC Ss=k, Se=k, Ah=0, Al=1 (k = 1..=63) with EOB.
    let mut eob_bw = BitWriter::new();
    eob_bw.push(AC0_EOB.0, AC0_EOB.1);
    let eob_bytes = eob_bw.flush();
    for k in 1..=63u8 {
        prog_80_scans.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, k, k, 0x01]);
        prog_80_scans.extend_from_slice(&eob_bytes);
    }

    // Scans 67..=80: AC refinement Ss=k, Se=k, Ah=1, Al=0 (k = 1..=14).
    for k in 1..=14u8 {
        prog_80_scans.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, k, k, 0x10]);
        prog_80_scans.extend_from_slice(&eob_bytes);
    }
    prog_80_scans.extend_from_slice(&[0xFF, 0xD9]);

    let sos_count = prog_80_scans
        .windows(2)
        .filter(|w| *w == [0xFF, 0xDA])
        .count();
    assert_eq!(sos_count, 80);

    let t0 = Instant::now();
    let err =
        Frame::from_slice(&prog_80_scans, 8, 8, 0, PixelFormat::Mjpeg, 2, 0).decode_into(&mut mat);
    let elapsed = t0.elapsed();

    assert!(
        matches!(err, Err(CameraError::DecodeError(_))),
        "expected progressive >64 scan-count DoS rejection, got {err:?}"
    );
    assert!(
        elapsed.as_secs() < 2,
        "scan-count DoS check took too long: {elapsed:?}"
    );
    assert_eq!(
        (mat.rows(), mat.cols(), mat.channels(), mat.step()),
        saved_dims
    );
    assert_eq!(mat.data().as_ptr(), saved_ptr);
    assert_eq!(mat.data(), saved_bytes.as_slice());
}

#[test]
fn steady_state_zero_alloc_and_camera_read_decoded_under_turbojpeg() {
    let scope = AllocScope::new();
    let (w, h) = (128u16, 96u16);
    let expected_len = w as usize * h as usize * 3; // 36_864 > 2 * LARGE_ALLOC_THRESHOLD

    let ycbcr_red = build_solid_jpeg(w, h, &[1, 2, 3], &[76, 85, 255]);
    let ycbcr_blue = build_solid_jpeg(w, h, &[1, 2, 3], &[29, 255, 107]);
    let rgb_solid = build_solid_jpeg(w, h, b"RGB", &[240, 120, 16]);
    let gray_solid = build_solid_jpeg(w, h, &[1], &[200]);

    // 1. Frame::decode_into(&mut mat) steady-state YCbCr reuse.
    let mut mat = Mat::new();
    Frame::from_slice(&ycbcr_red, w as u32, h as u32, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut mat)
        .expect("warmup YCbCr decode");
    assert_eq!(
        (mat.cols(), mat.rows(), mat.channels(), mat.data().len()),
        (w as u32, h as u32, 3, expected_len)
    );
    let steady_ptr = mat.data().as_ptr();

    scope.reset_and_enable();
    for i in 2..=30u64 {
        let payload = if i % 2 == 0 { &ycbcr_blue } else { &ycbcr_red };
        Frame::from_slice(payload, w as u32, h as u32, 0, PixelFormat::Mjpeg, i, 0)
            .decode_into(&mut mat)
            .expect("steady-state YCbCr decode_into");
        assert_eq!(mat.data().as_ptr(), steady_ptr);
        assert_eq!(mat.data().len(), expected_len);
    }
    let (allocs, reallocs, bytes) = scope.stop_and_read();
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state YCbCr Frame::decode_into allocated: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );

    // Non-YCbCr (RGB / Grayscale) reuse on the same Mat.
    Frame::from_slice(&rgb_solid, w as u32, h as u32, 0, PixelFormat::Mjpeg, 31, 0)
        .decode_into(&mut mat)
        .expect("warmup RGB decode");
    assert_eq!(mat.data().as_ptr(), steady_ptr);

    scope.reset_and_enable();
    for i in 32..=45u64 {
        let payload = if i % 2 == 0 { &gray_solid } else { &rgb_solid };
        Frame::from_slice(payload, w as u32, h as u32, 0, PixelFormat::Mjpeg, i, 0)
            .decode_into(&mut mat)
            .expect("steady-state RGB/Gray decode_into");
        assert_eq!(mat.data().as_ptr(), steady_ptr);
    }
    let (allocs, reallocs, bytes) = scope.stop_and_read();
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state RGB/Gray Frame::decode_into allocated: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );

    // 2. Camera::read_decoded(&mut mat) steady-state reuse.
    let frames_a: Vec<Vec<u8>> = (0..20)
        .map(|i| {
            if i % 2 == 0 {
                ycbcr_red.clone()
            } else {
                ycbcr_blue.clone()
            }
        })
        .collect();
    let backend_a = MockMjpegBackend::new(w as u32, h as u32, frames_a);
    let mut cam_a = Camera::from_backend(
        backend_a,
        "mock-tj-a",
        CameraConfig::new()
            .resolution(w as u32, h as u32)
            .pixel_format(PixelFormat::Mjpeg),
    )
    .expect("open mock camera A");

    let mut cam_mat = Mat::new();
    assert!(cam_a
        .read_decoded(&mut cam_mat)
        .expect("warmup read_decoded"));
    let cam_ptr = cam_mat.data().as_ptr();

    scope.reset_and_enable();
    for i in 1..20 {
        assert!(cam_a
            .read_decoded(&mut cam_mat)
            .expect("steady read_decoded"));
        assert_eq!(
            cam_mat.data().as_ptr(),
            cam_ptr,
            "iteration {i}: Camera::read_decoded changed mat.data().as_ptr()"
        );
    }
    let (allocs, reallocs, bytes) = scope.stop_and_read();
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "Camera::read_decoded(&mut Mat) steady state allocated: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );
    assert!(!cam_a
        .read_decoded(&mut cam_mat)
        .expect("EOS returns Ok(false)"));

    // 3. Camera::read_decoded with fresh Mat::from_buf(take(&mut backing_vec)) per frame.
    let frames_b: Vec<Vec<u8>> = (0..20)
        .map(|i| {
            if i % 2 == 0 {
                ycbcr_red.clone()
            } else {
                ycbcr_blue.clone()
            }
        })
        .collect();
    let backend_b = MockMjpegBackend::new(w as u32, h as u32, frames_b);
    let mut cam_b = Camera::from_backend(
        backend_b,
        "mock-tj-b",
        CameraConfig::new()
            .resolution(w as u32, h as u32)
            .pixel_format(PixelFormat::Mjpeg),
    )
    .expect("open mock camera B");

    let mut backing_vec: Vec<u8> = Vec::new();
    {
        let mut temp_mat = Mat::from_buf(std::mem::take(&mut backing_vec));
        assert!(cam_b.read_decoded(&mut temp_mat).expect("warmup from_buf"));
        backing_vec = temp_mat.into_vec();
    }
    let backing_ptr = backing_vec.as_ptr();

    scope.reset_and_enable();
    for i in 1..20 {
        let mut temp_mat = Mat::from_buf(std::mem::take(&mut backing_vec));
        let ok = cam_b.read_decoded(&mut temp_mat).expect("steady from_buf");
        let px = [temp_mat.data()[0], temp_mat.data()[1], temp_mat.data()[2]];
        backing_vec = temp_mat.into_vec();

        assert!(ok);
        assert_eq!(
            backing_vec.as_ptr(),
            backing_ptr,
            "iteration {i}: backing_vec.as_ptr() changed across Mat::from_buf + Camera::read_decoded"
        );
        if i % 2 == 1 {
            assert!(
                px[0] > 235 && px[1] < 20 && px[2] < 20,
                "expected blue, got {px:?}"
            );
        } else {
            assert!(
                px[0] < 20 && px[1] < 20 && px[2] > 235,
                "expected red, got {px:?}"
            );
        }
    }
    let (allocs, reallocs, bytes) = scope.stop_and_read();
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "Mat::from_buf + Camera::read_decoded steady state allocated: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );
}
