//! Integration test proving steady-state zero heap allocations across `*_into` operators,
//! drawing primitives, and [`ScratchBuf`] reuse using a custom `#[global_allocator]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::imgproc::{
    circle, cvt_color_into, flip_into, line, polylines, put_text, rectangle, rotate_into,
    ColorConversionCode, FlipCode, Point, Rect, RotateCode, Scalar,
};

struct CountingAllocator;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while atomically incrementing a counter
// when `COUNTING_ENABLED` is active on this single-threaded integration test binary.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);
    f();
    COUNTING_ENABLED.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

#[test]
fn steady_state_into_operators_and_drawing_perform_zero_heap_allocations() {
    let mut bgr = Mat::try_new(64, 96, 3).unwrap();
    for (i, b) in bgr.data.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let gray = Mat::try_new(64, 96, 1).unwrap();
    let bgra = Mat::try_new(64, 96, 4).unwrap();

    // Warm up destination buffers and scratch workspace to peak byte capacity (64 * 96 * 4).
    let mut dst = Mat::try_new(64, 96, 4).unwrap();
    let mut scratch = ScratchBuf::with_capacity(64 * 96 * 4);
    let _ = scratch.as_zeroed_slice(64 * 96 * 4);

    // Warm up one call of each family before measuring steady-state allocations.
    cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToBgra).unwrap();
    flip_into(&bgr, &mut dst, FlipCode::Horizontal).unwrap();
    rotate_into(&bgr, &mut dst, RotateCode::Rotate90Cw).unwrap();

    let allocs = measure_allocs(|| {
        // All 7 color conversions into reused destination `Mat`
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToRgb).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::RgbToBgr).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToGray).unwrap();
        cvt_color_into(&gray, &mut dst, ColorConversionCode::GrayToBgr).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToHsv).unwrap();
        cvt_color_into(&bgra, &mut dst, ColorConversionCode::BgraToBgr).unwrap();
        cvt_color_into(&bgr, &mut dst, ColorConversionCode::BgrToBgra).unwrap();

        // All flip & rotation variants (including dimension-swapping 90° CW/CCW)
        flip_into(&bgr, &mut dst, FlipCode::Horizontal).unwrap();
        flip_into(&bgr, &mut dst, FlipCode::Vertical).unwrap();
        flip_into(&bgr, &mut dst, FlipCode::Both).unwrap();
        rotate_into(&bgr, &mut dst, RotateCode::Rotate90Cw).unwrap();
        rotate_into(&bgr, &mut dst, RotateCode::Rotate180).unwrap();
        rotate_into(&bgr, &mut dst, RotateCode::Rotate90Ccw).unwrap();

        // Reusable ScratchBuf slices within warmed capacity
        let s1 = scratch.as_mut_slice(64 * 96 * 3);
        s1[0] = 42;
        let s2 = scratch.as_zeroed_slice(64 * 96 * 4);
        assert_eq!(s2[0], 0);

        // In-place drawing primitives + 5x7 bitmap text rendering
        let poly = [Point::new(4, 4), Point::new(40, 4), Point::new(20, 40)];
        rectangle(&mut bgr, Rect::new(8, 8, 32, 24), Scalar::new(0, 255, 0), 2);
        rectangle(
            &mut bgr,
            Rect::new(44, 8, 16, 16),
            Scalar::new(255, 0, 0),
            -1,
        );
        line(
            &mut bgr,
            Point::new(0, 0),
            Point::new(95, 63),
            Scalar::new(0, 0, 255),
            2,
        );
        circle(
            &mut bgr,
            Point::new(48, 32),
            14,
            Scalar::new(255, 255, 0),
            2,
        );
        circle(
            &mut bgr,
            Point::new(16, 48),
            6,
            Scalar::new(0, 255, 255),
            -1,
        );
        polylines(&mut bgr, &poly, true, Scalar::all(200), 1);
        put_text(
            &mut bgr,
            "ZERO ALLOC 60.0 FPS!",
            Point::new(4, 56),
            0.5,
            Scalar::all(255),
        );

        // Verify `ensure_size` switching element types within capacity also allocates 0 bytes
        dst.ensure_size(64, 96, 1, ElementType::F32).unwrap();
        dst.ensure_size(64, 96, 1, ElementType::U16).unwrap();
    });

    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in steady-state hot loop, observed {allocs}"
    );
}
