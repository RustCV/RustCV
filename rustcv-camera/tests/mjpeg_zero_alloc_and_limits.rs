//! Black-box acceptance and regression tests for Issue #22:
//! steady-state zero-allocation MJPEG `Mat` reuse, strong exception safety on
//! corrupt/truncated frames, and progressive (`SOF2`) working-set `FrameDecodeLimits`.

#![cfg(not(feature = "turbojpeg"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraError, ClockDomain, ColorRange, ColorSpace, Frame,
    FrameDecodeLimits, Mat, PixelFormat, RawFrame, ResolvedConfig, Result,
};

/// Minimum allocation size tracked as a "large" frame/buffer allocation.
/// Chosen well below `128 * 96 * 3 = 36_864` bytes (and below `frame_bytes / 2`)
/// while ignoring tiny internal decoder structs/tables.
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

/// Serialize tests that observe the global `CountingAllocator` so concurrent
/// test threads never pollute each other's allocation counts.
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

// ─── Minimal Deterministic Baseline (`SOF0`) and Progressive (`SOF2`) Builders ─

/// Standard Annex K Huffman table (DC0 + AC0) used in valid baseline & progressive JPEGs.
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

fn build_solid_jpeg(
    width: u16,
    height: u16,
    comp_ids: &[u8],
    comp_values: &[u8],
    progressive: bool,
) -> Vec<u8> {
    assert_eq!(comp_ids.len(), comp_values.len());
    let n = comp_ids.len();

    let mut jpeg = Vec::new();
    // SOI + DQT (unit quantization table 0)
    jpeg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00]);
    jpeg.extend_from_slice(&[1u8; 64]);

    // SOF0 (0xC0 baseline) or SOF2 (0xC2 progressive)
    let sof_len = (8 + 3 * n) as u16;
    jpeg.extend_from_slice(&[0xFF, if progressive { 0xC2 } else { 0xC0 }]);
    jpeg.extend_from_slice(&sof_len.to_be_bytes());
    jpeg.push(8); // precision
    jpeg.extend_from_slice(&height.to_be_bytes());
    jpeg.extend_from_slice(&width.to_be_bytes());
    jpeg.push(n as u8);
    for &id in comp_ids {
        jpeg.extend_from_slice(&[id, 0x11, 0x00]); // 1x1 sampling, quant table 0
    }

    // DHT (DC0 + AC0)
    jpeg.extend_from_slice(&ANNEX_K_DC0_AC0_DHT);

    // SOS: baseline uses Ss=0, Se=63; progressive DC-only scan uses Ss=0, Se=0.
    let sos_len = (6 + 2 * n) as u16;
    jpeg.extend_from_slice(&[0xFF, 0xDA]);
    jpeg.extend_from_slice(&sos_len.to_be_bytes());
    jpeg.push(n as u8);
    for &id in comp_ids {
        jpeg.extend_from_slice(&[id, 0x00]);
    }
    if progressive {
        jpeg.extend_from_slice(&[0x00, 0x00, 0x00]); // Ss=0, Se=0, Ah=0, Al=0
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
            if !progressive {
                bw.push(AC0_EOB.0, AC0_EOB.1);
            }
        }
    }
    jpeg.extend_from_slice(&bw.flush());
    jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI
    jpeg
}

// ─── Mock MJPEG CameraBackend ────────────────────────────────────────────────

struct MockMjpegBackend {
    frames: Vec<Vec<u8>>,
    width: u32,
    height: u32,
    cursor: usize,
    started: bool,
}

impl MockMjpegBackend {
    fn new(width: u32, height: u32, frames: Vec<Vec<u8>>) -> Self {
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
        Ok(RawFrame {
            index: 0,
            data: &self.frames[idx],
            width: self.width,
            height: self.height,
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
fn steady_state_frame_decode_into_preserves_mat_ptr_and_avoids_large_allocs() {
    let scope = AllocScope::new();

    // 128x96 => 36_864 decoded BGR24 bytes (> 2 * LARGE_ALLOC_THRESHOLD).
    let (w, h) = (128u16, 96u16);
    let expected_len = w as usize * h as usize * 3;

    // Alternating YCbCr red and blue frames so every frame performs real decoding.
    let ycbcr_red = build_solid_jpeg(w, h, &[1, 2, 3], &[76, 85, 255], false);
    let ycbcr_blue = build_solid_jpeg(w, h, &[1, 2, 3], &[29, 255, 107], false);
    let rgb_solid = build_solid_jpeg(w, h, b"RGB", &[240, 120, 16], false);
    let gray_solid = build_solid_jpeg(w, h, &[1], &[200], false);

    // 1a. YCbCr direct-BGR path across 30 frames reusing the same Mat.
    let mut mat = Mat::new();
    Frame::from_slice(&ycbcr_red, w as u32, h as u32, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_into(&mut mat)
        .expect("warmup YCbCr decode");
    assert_eq!(
        (mat.cols(), mat.rows(), mat.channels(), mat.data().len()),
        (w as u32, h as u32, 3, expected_len)
    );
    let steady_ptr = mat.data().as_ptr();
    assert_eq!(mat.data().len(), expected_len);

    scope.reset_and_enable();
    for i in 2..=30u64 {
        let payload = if i % 2 == 0 { &ycbcr_blue } else { &ycbcr_red };
        Frame::from_slice(payload, w as u32, h as u32, 0, PixelFormat::Mjpeg, i, 0)
            .decode_into(&mut mat)
            .expect("steady-state YCbCr decode");

        assert_eq!(
            mat.data().as_ptr(),
            steady_ptr,
            "frame {i}: mat.data().as_ptr() changed during steady-state YCbCr decode_into"
        );
        assert_eq!(mat.data().len(), expected_len);
        assert_eq!((mat.cols(), mat.rows()), (w as u32, h as u32));

        let px = &mat.data()[..3];
        if i % 2 == 0 {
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
        "steady-state YCbCr Frame::decode_into performed large allocations: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );

    // 1b. Non-YCbCr RGB & grayscale path reusing the same Mat (must also preserve ptr & do 0 large allocs).
    Frame::from_slice(&rgb_solid, w as u32, h as u32, 0, PixelFormat::Mjpeg, 31, 0)
        .decode_into(&mut mat)
        .expect("warmup non-YCbCr RGB decode");
    assert_eq!(mat.data().as_ptr(), steady_ptr);

    scope.reset_and_enable();
    for i in 32..=45u64 {
        let payload = if i % 2 == 0 { &gray_solid } else { &rgb_solid };
        Frame::from_slice(payload, w as u32, h as u32, 0, PixelFormat::Mjpeg, i, 0)
            .decode_into(&mut mat)
            .expect("steady-state non-YCbCr decode");

        assert_eq!(
            mat.data().as_ptr(),
            steady_ptr,
            "frame {i}: mat.data().as_ptr() changed during steady-state non-YCbCr decode_into"
        );
        let px = &mat.data()[..3];
        if i % 2 == 0 {
            assert_eq!(px, &[200, 200, 200], "expected grayscale 200");
        } else {
            assert_eq!(px, &[16, 120, 240], "expected RGB->BGR swapped pixel");
        }
    }
    let (allocs, reallocs, bytes) = scope.stop_and_read();
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state non-YCbCr Frame::decode_into performed large allocations: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );
}

#[test]
fn steady_state_camera_read_decoded_reuses_mat_and_from_buf_without_large_allocs() {
    let scope = AllocScope::new();
    let (w, h) = (128u16, 96u16);
    let ycbcr_red = build_solid_jpeg(w, h, &[1, 2, 3], &[76, 85, 255], false);
    let ycbcr_blue = build_solid_jpeg(w, h, &[1, 2, 3], &[29, 255, 107], false);

    // 2a. Reusing the exact same Mat across Camera::read_decoded.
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
        "mock-mjpeg-a",
        CameraConfig::new()
            .resolution(w as u32, h as u32)
            .pixel_format(PixelFormat::Mjpeg),
    )
    .expect("open mock camera A");

    let mut mat = Mat::new();
    assert!(cam_a.read_decoded(&mut mat).expect("warmup read_decoded"));
    let saved_ptr = mat.data().as_ptr();

    scope.reset_and_enable();
    for i in 1..20 {
        assert!(cam_a.read_decoded(&mut mat).expect("steady read_decoded"));
        assert_eq!(
            mat.data().as_ptr(),
            saved_ptr,
            "iteration {i}: Camera::read_decoded changed mat.data().as_ptr()"
        );
    }
    let (allocs, reallocs, bytes) = scope.stop_and_read();
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "Camera::read_decoded steady state performed large allocations: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );
    assert!(!cam_a.read_decoded(&mut mat).expect("EOS returns Ok(false)"));

    // 2b. Simulating `rustcv::VideoCapture::read`: fresh `Mat::from_buf(take(&mut backing_vec))` per frame.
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
        "mock-mjpeg-b",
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
        "Mat::from_buf + Camera::read_decoded steady state performed large allocations: allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );
}

#[test]
fn corrupt_and_truncated_mjpeg_preserves_mat_ptr_dims_and_pixels() {
    let _scope = AllocScope::new();

    let (w, h) = (128u16, 96u16);
    let valid_128x96 = build_solid_jpeg(w, h, &[1, 2, 3], &[76, 85, 255], false);
    let mut mat = Mat::new();
    Frame::from_slice(
        &valid_128x96,
        w as u32,
        h as u32,
        0,
        PixelFormat::Mjpeg,
        1,
        0,
    )
    .decode_into(&mut mat)
    .expect("warmup valid frame");

    let saved_bytes = mat.data().to_vec();
    let saved_ptr = mat.data().as_ptr();
    let saved_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());

    // 3a. Truncated 128x96 scan (cut right before EOI and cut at midpoint).
    let truncated_before_eoi = &valid_128x96[..valid_128x96.len() - 3];
    let truncated_midpoint = &valid_128x96[..valid_128x96.len() / 2];

    // 3b. Corrupt entropy scan bytes (invalid Huffman / truncated bit-stream inside SOS payload).
    let sos_pos = valid_128x96
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .expect("SOS marker");
    let mut corrupt_scan = valid_128x96.clone();
    // Corrupt scan payload right after SOS header (14 bytes for 3-component SOS).
    let scan_data_start = sos_pos + 14;
    let scan_data_end = corrupt_scan.len() - 2;
    for byte in &mut corrupt_scan[scan_data_start..scan_data_end] {
        *byte = 0xFF; // Invalid unescaped 0xFF markers in scan data
    }

    // 3c. Dimension-changing truncated JPEGs (64x64 and 256x192 truncated mid-scan).
    let valid_64x64 = build_solid_jpeg(64, 64, &[1, 2, 3], &[29, 255, 107], false);
    let trunc_64x64 = &valid_64x64[..valid_64x64.len() - 5];
    let valid_256x192 = build_solid_jpeg(256, 192, &[1, 2, 3], &[29, 255, 107], false);
    let trunc_256x192 = &valid_256x192[..valid_256x192.len() - 8];

    let bad_cases: [(&str, &[u8], u32, u32); 5] = [
        ("truncated_before_eoi", truncated_before_eoi, 128, 96),
        ("truncated_midpoint", truncated_midpoint, 128, 96),
        ("corrupt_scan_bytes", &corrupt_scan, 128, 96),
        ("dim_change_64x64_truncated", trunc_64x64, 64, 64),
        ("dim_change_256x192_truncated", trunc_256x192, 256, 192),
    ];

    for (label, payload, fw, fh) in bad_cases {
        let err = Frame::from_slice(payload, fw, fh, 0, PixelFormat::Mjpeg, 2, 0)
            .decode_into(&mut mat)
            .unwrap_err();
        assert!(
            matches!(err, CameraError::DecodeError(_)),
            "{label}: expected DecodeError, got {err:?}"
        );
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            saved_dims,
            "{label}: mat dimensions/step mutated on error"
        );
        assert_eq!(
            mat.data().as_ptr(),
            saved_ptr,
            "{label}: mat.data().as_ptr() mutated on error"
        );
        assert_eq!(
            mat.data(),
            saved_bytes.as_slice(),
            "{label}: mat pixel contents mutated on error"
        );
    }
}

#[test]
fn progressive_sof2_working_set_and_decode_limits_enforced() {
    let _scope = AllocScope::new();

    let (w, h) = (64u16, 64u16);
    let out_bytes = w as usize * h as usize * 3; // 12_288
    let baseline_ycbcr = build_solid_jpeg(w, h, &[1, 2, 3], &[76, 85, 255], false);
    let progressive_ycbcr = build_solid_jpeg(w, h, &[1, 2, 3], &[76, 85, 255], true);
    let progressive_gray = build_solid_jpeg(w, h, &[1], &[180], true);

    // Progressive working-set formula: out_bytes + sum(blocks * (64 * size_of::<i16>() + size_of::<u64>())).
    // For 64x64 4:4:4 3-component (192 blocks): 12_288 + 192 * 136 = 38_400.
    // For 64x64 1-component grayscale (64 blocks): 12_288 + 64 * 136 = 20_992.
    let blocks_per_plane = (w as usize).div_ceil(8) * (h as usize).div_ceil(8);
    let bytes_per_prog_block = 64 * std::mem::size_of::<i16>() + std::mem::size_of::<u64>();
    let ycbcr_coeff_bytes = 3 * blocks_per_plane * bytes_per_prog_block;
    let gray_coeff_bytes = blocks_per_plane * bytes_per_prog_block;

    // Verify both progressive JPEGs decode cleanly under generous limits.
    let generous_mat = Frame::from_slice(&progressive_ycbcr, 64, 64, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("progressive 3-comp SOF2 decodes under generous limits");
    assert_eq!(generous_mat.data().len(), out_bytes);
    assert!(
        generous_mat.data()[0] < 20 && generous_mat.data()[1] < 20 && generous_mat.data()[2] > 235,
        "unexpected progressive YCbCr red pixel: {:?}",
        &generous_mat.data()[..3]
    );

    let generous_gray = Frame::from_slice(&progressive_gray, 64, 64, 0, PixelFormat::Mjpeg, 0, 0)
        .decode_bgr()
        .expect("progressive gray SOF2 decodes under generous limits");
    assert_eq!(generous_gray.data(), &[180u8; 64 * 64 * 3]);

    // 4a. Baseline 64x64 succeeds when max_output_bytes == 64 * 64 * 3.
    let exact_out_limit = FrameDecodeLimits::default().with_max_output_bytes(out_bytes);
    let mut mat = Mat::new();
    Frame::from_slice(&baseline_ycbcr, 64, 64, 0, PixelFormat::Mjpeg, 1, 0)
        .decode_into_with_limits(&mut mat, exact_out_limit)
        .expect("baseline 64x64 succeeds at exact out_bytes limit");
    let sentinel_bytes = mat.data().to_vec();
    let sentinel_ptr = mat.data().as_ptr();
    let sentinel_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());

    // 4b. Progressive SOF2 64x64 MUST be rejected when max_output_bytes == 64 * 64 * 3
    // (because out_bytes + coeff_bytes > max_output_bytes), leaving `mat` intact.
    for (label, payload) in [
        ("progressive_ycbcr", &progressive_ycbcr),
        ("progressive_gray", &progressive_gray),
    ] {
        let err = Frame::from_slice(payload, 64, 64, 0, PixelFormat::Mjpeg, 2, 0)
            .decode_into_with_limits(&mut mat, exact_out_limit)
            .unwrap_err();
        assert!(
            matches!(err, CameraError::DecodeError(_)),
            "{label}: expected DecodeError at exact out_bytes limit, got {err:?}"
        );
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            sentinel_dims,
            "{label}: mat dims mutated on limit rejection"
        );
        assert_eq!(
            mat.data().as_ptr(),
            sentinel_ptr,
            "{label}: mat ptr mutated on limit rejection"
        );
        assert_eq!(
            mat.data(),
            sentinel_bytes.as_slice(),
            "{label}: mat pixels mutated on limit rejection"
        );
    }

    // 4c. Progressive SOF2 succeeds when max_output_bytes covers out_bytes + coeff_bytes.
    let ycbcr_working_set_limit =
        FrameDecodeLimits::default().with_max_output_bytes(out_bytes + ycbcr_coeff_bytes);
    Frame::from_slice(&progressive_ycbcr, 64, 64, 0, PixelFormat::Mjpeg, 3, 0)
        .decode_into_with_limits(&mut mat, ycbcr_working_set_limit)
        .expect("progressive YCbCr succeeds when limit covers out_bytes + coeff_bytes");
    assert_eq!(mat.data(), generous_mat.data());

    let gray_working_set_limit =
        FrameDecodeLimits::default().with_max_output_bytes(out_bytes + gray_coeff_bytes);
    Frame::from_slice(&progressive_gray, 64, 64, 0, PixelFormat::Mjpeg, 4, 0)
        .decode_into_with_limits(&mut mat, gray_working_set_limit)
        .expect("progressive gray succeeds when limit covers out_bytes + coeff_bytes");
    assert_eq!(mat.data(), &[180u8; 64 * 64 * 3]);

    // 4d. Dimension limits (max_width, max_height) and zero-length / non-JPEG payloads preserve Mat.
    let snap_bytes = mat.data().to_vec();
    let snap_ptr = mat.data().as_ptr();
    let snap_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());

    for (label, limits) in [
        (
            "max_width_63",
            FrameDecodeLimits::default().with_max_dimensions(63, 64),
        ),
        (
            "max_height_63",
            FrameDecodeLimits::default().with_max_dimensions(64, 63),
        ),
    ] {
        let err = Frame::from_slice(&baseline_ycbcr, 64, 64, 0, PixelFormat::Mjpeg, 5, 0)
            .decode_into_with_limits(&mut mat, limits)
            .unwrap_err();
        assert!(matches!(err, CameraError::DecodeError(_)), "{label}");
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            snap_dims
        );
        assert_eq!(mat.data().as_ptr(), snap_ptr);
        assert_eq!(mat.data(), snap_bytes.as_slice());
    }

    for (label, payload) in [
        ("empty", &[][..]),
        ("non_jpeg_png", &b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"[..]),
        ("soi_only", &[0xFF, 0xD8][..]),
    ] {
        let err = Frame::from_slice(payload, 64, 64, 0, PixelFormat::Mjpeg, 6, 0)
            .decode_into(&mut mat)
            .unwrap_err();
        assert!(matches!(err, CameraError::DecodeError(_)), "{label}");
        assert_eq!(
            (mat.rows(), mat.cols(), mat.channels(), mat.step()),
            snap_dims
        );
        assert_eq!(mat.data().as_ptr(), snap_ptr);
        assert_eq!(mat.data(), snap_bytes.as_slice());
    }
}

#[test]
fn oversized_dht_less_mjpeg_rejected_before_huffman_repair_without_alloc() {
    let scope = AllocScope::new();

    // Warm up Mat with a valid frame and verify it remains completely intact on rejection.
    let valid_64 = build_solid_jpeg(64, 64, &[1, 2, 3], &[76, 85, 255], false);
    let mut mat = Mat::new();
    Frame::from_slice(&valid_64, 64, 64, 0, PixelFormat::Mjpeg, 1, 0)
        .decode_into(&mut mat)
        .expect("warmup valid frame");
    let snap_bytes = mat.data().to_vec();
    let snap_ptr = mat.data().as_ptr();
    let snap_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());
    let snap_color = (mat.color_space(), mat.color_range());

    // Build a DHT-less MJPEG whose raw payload exceeds limits.max_output_bytes + 64 KiB.
    let max_output_bytes = 64 * 1024;
    let limits = FrameDecodeLimits::default().with_max_output_bytes(max_output_bytes);
    let mut oversized_no_dht = Vec::with_capacity(max_output_bytes + 64 * 1024 + 512);
    // SOI followed by three 60 KiB APP0 segments (> max_output_bytes + 64 KiB) without DHT.
    oversized_no_dht.extend_from_slice(&[0xFF, 0xD8]);
    for _ in 0..3 {
        let seg_payload = 60 * 1024usize;
        let seg_len = (seg_payload + 2) as u16;
        oversized_no_dht.extend_from_slice(&[0xFF, 0xE0]);
        oversized_no_dht.extend_from_slice(&seg_len.to_be_bytes());
        oversized_no_dht.resize(oversized_no_dht.len() + seg_payload, 0x00);
    }
    oversized_no_dht.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02, 0x00, 0xFF, 0xD9]); // SOS + EOI
    assert!(oversized_no_dht.len() > max_output_bytes + 64 * 1024);

    let frame = Frame::from_slice(&oversized_no_dht, 64, 64, 0, PixelFormat::Mjpeg, 2, 0);

    scope.reset_and_enable();
    let res = rustcv_camera::decode::decode_frame_with_limits(&frame, &mut mat, limits, None);
    let (large_allocs, large_reallocs, alloc_bytes) = scope.stop_and_read();

    assert!(
        matches!(res, Err(CameraError::DecodeError(_))),
        "expected DecodeError for oversized DHT-less MJPEG, got {res:?}"
    );
    assert_eq!(
        (large_allocs, large_reallocs, alloc_bytes),
        (0, 0, 0),
        "oversized DHT-less MJPEG allocated before early rejection: allocs={large_allocs}, reallocs={large_reallocs}, bytes={alloc_bytes}"
    );
    assert_eq!(
        (mat.rows(), mat.cols(), mat.channels(), mat.step()),
        snap_dims
    );
    assert_eq!(mat.data().as_ptr(), snap_ptr);
    assert_eq!(mat.data(), snap_bytes.as_slice());
    assert_eq!((mat.color_space(), mat.color_range()), snap_color);
}

#[test]
fn truncated_large_header_mjpeg_without_eoi_allocates_zero_staging_bytes() {
    let scope = AllocScope::new();

    // Pre-warm a 64x64 Mat so we also confirm existing pixels/pointer stay untouched.
    let small_jpeg = build_solid_jpeg(64, 64, &[1, 2, 3], &[76, 85, 255], true);
    let mut mat = Mat::new();
    Frame::from_slice(&small_jpeg, 64, 64, 0, PixelFormat::Mjpeg, 1, 0)
        .decode_into(&mut mat)
        .expect("warmup decode");
    let snap_ptr = mat.data().as_ptr();
    let snap_dims = (mat.rows(), mat.cols(), mat.channels(), mat.step());
    let snap_bytes = mat.data().to_vec();

    // Construct a tiny ~150-byte truncated JPEG declaring 8192x8192 (~192 MiB, within default
    // 256 MiB FrameDecodeLimits) with SOS + 1 byte and NO trailing EOI.
    let mut stub_no_eoi = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    stub_no_eoi.extend_from_slice(&[1u8; 64]);
    stub_no_eoi.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 17, 8, 0x20, 0x00, 0x20, 0x00, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
    ]);
    stub_no_eoi.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,    // SOS
        0x00, // truncated scan, no EOI
    ]);
    let bad_frame = Frame::from_slice(&stub_no_eoi, 8192, 8192, 0, PixelFormat::Mjpeg, 2, 0);

    scope.reset_and_enable();
    let res = bad_frame.decode_into(&mut mat);
    let (large_allocs, large_reallocs, alloc_bytes) = scope.stop_and_read();

    assert!(
        matches!(res, Err(CameraError::DecodeError(_))),
        "expected DecodeError for truncated 8192x8192 MJPEG without EOI, got {res:?}"
    );
    assert_eq!(
        (large_allocs, large_reallocs, alloc_bytes),
        (0, 0, 0),
        "truncated 8192x8192 MJPEG without EOI must not allocate 192 MiB staging buffer: allocs={large_allocs}, reallocs={large_reallocs}, bytes={alloc_bytes}"
    );
    assert_eq!(
        (mat.rows(), mat.cols(), mat.channels(), mat.step()),
        snap_dims
    );
    assert_eq!(mat.data().as_ptr(), snap_ptr);
    assert_eq!(mat.data(), snap_bytes.as_slice());
}

#[test]
fn soi_sos_garbage_and_oversized_sof_do_not_allocate_huffman_repair_buffer() {
    let scope = AllocScope::new();
    let mut mat = Mat::new();

    // 1. 1 MiB garbage buffer starting with SOI + SOS, lacking both SOF and EOI.
    let mut garbage_no_eoi = vec![0u8; 1024 * 1024];
    garbage_no_eoi[..6].copy_from_slice(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]);

    // 2. 1 MiB garbage buffer starting with SOI + SOS and trailing EOI, still lacking SOF.
    let mut garbage_with_eoi = garbage_no_eoi.clone();
    let len = garbage_with_eoi.len();
    garbage_with_eoi[len - 2..].copy_from_slice(&[0xFF, 0xD9]);

    // 3. 1 MiB DHT-less buffer with SOF0 declaring 4096x4096 + SOS + EOI, exceeding 640x480 limits.
    let mut oversized_sof = vec![0u8; 1024 * 1024];
    let header: &[u8] = &[
        0xFF, 0xD8, // SOI
        0xFF, 0xC0, 0x00, 17, 8, 0x10, 0x00, 0x10, 0x00, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0, // SOS
    ];
    oversized_sof[..header.len()].copy_from_slice(header);
    oversized_sof[len - 2..].copy_from_slice(&[0xFF, 0xD9]);

    let strict_limits = FrameDecodeLimits::default().with_max_dimensions(640, 480);

    for (payload, limits, label) in [
        (
            &garbage_no_eoi,
            FrameDecodeLimits::default(),
            "SOI+SOS without SOF/EOI",
        ),
        (
            &garbage_with_eoi,
            FrameDecodeLimits::default(),
            "SOI+SOS+EOI without SOF",
        ),
        (
            &oversized_sof,
            strict_limits,
            "SOF exceeding max_dimensions",
        ),
    ] {
        let frame = Frame::from_slice(payload, 640, 480, 0, PixelFormat::Mjpeg, 1, 0);
        scope.reset_and_enable();
        let res = frame.decode_into_with_limits(&mut mat, limits);
        let (large_allocs, large_reallocs, alloc_bytes) = scope.stop_and_read();

        assert!(
            matches!(res, Err(CameraError::DecodeError(_))),
            "{label}: expected DecodeError, got {res:?}"
        );
        assert_eq!(
            (large_allocs, large_reallocs, alloc_bytes),
            (0, 0, 0),
            "{label}: must not allocate 1 MiB Huffman repair copy: allocs={large_allocs}, reallocs={large_reallocs}, bytes={alloc_bytes}"
        );
    }
}
