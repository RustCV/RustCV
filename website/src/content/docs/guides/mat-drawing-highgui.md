---
title: Mat, Imgproc, Codecs & HighGUI
description: Multi-type Mat, zero-copy MatView ROI, 18+ zero-allocation imgproc operators, hardened imgcodecs, and minifb HighGUI windows.
---

## Multi-Type `Mat`, Zero-Copy ROI & `ScratchBuf`

`rustcv::Mat` is an owned, stride-aware image and tensor matrix supporting `1`, `3`, or `4` channels across `ElementType::{U8, U16, I16, F16, F32}`, explicit `TensorLayout::{Hwc, Chw}` layout metadata, 64-byte SIMD alignment (`AlignedBuf`, `Mat::try_new_aligned`), best-fit frame recycling (`MatPool`), and `ColorSpace` (`Srgb`, `Bt601`, `Bt709`, `Bt2020`) / `ColorRange` (`Full`, `Limited`) metadata.

All fallible constructors (`try_new`, `try_new_with_type`, `from_raw_parts`, `ensure_size`) use overflow-checked arithmetic, enforce Rust's `isize::MAX` slice bound, and allocate via `try_reserve_exact` so invalid or malicious dimensions return structured `RustCvError` instead of panicking or aborting.

```rust
use rustcv::core::mat::{ColorRange, ColorSpace, ElementType, Mat, ScratchBuf};
use rustcv::{Rect, Result};

fn inspect_mat() -> Result<()> {
    // Overflow & OOM-safe constructors for U8, U16 (e.g. Z16 depth), and F32 tensors
    let mut bgr = Mat::try_new(480, 640, 3)?;
    let _depth = Mat::try_new_with_type(480, 640, 1, ElementType::U16)?;
    let _tensor = Mat::try_new_with_type(480, 640, 3, ElementType::F32)?;

    bgr.color_space = ColorSpace::Bt709;
    bgr.color_range = ColorRange::Full;

    // Zero-copy, bounds-checked ROI views inheriting parent row stride
    let view = bgr.roi(Rect::new(100, 80, 200, 150))?;
    assert_eq!((view.cols(), view.rows(), view.step()), (200, 150, bgr.step));

    let mut roi_mut = bgr.roi_mut(Rect::new(100, 80, 200, 150))?;
    roi_mut.row_bytes_mut(0).fill(255);

    // Steady-state buffer reuse (zero heap allocation once capacity suffices)
    let mut dst = Mat::empty();
    dst.ensure_size(480, 640, 1, ElementType::U8)?;
    let _scratch = ScratchBuf::new();
    Ok(())
}
```

## Pure-Rust `imgproc` Suite (`*_into` Zero-Allocation Contract)

`rustcv::imgproc` ships 15+ pure-Rust, stride-aware computer vision operators. Every operator pairs a convenient allocating helper with a zero-allocation `*_into` counterpart (borrowing `&mut ScratchBuf` when intermediate workspace is needed) — verified at **0 heap allocations** in steady state by RustCV's `CountingAllocator` CI tests:

| Category | Operators (`*_into` counterparts included) | Notes |
| :--- | :--- | :--- |
| **Color & Transform** | `cvt_color`, `flip`, `rotate` | 7 `ColorConversionCode`s (`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra`); element-type-agnostic `flip`/`rotate` (`U8`/`U16`/`F32`) |
| **Geometry & Warping** | `resize`, `letterbox`, `get_rotation_matrix_2d`, `warp_affine`, `warp_perspective`, `remap` | `Interpolation::{Nearest, Bilinear}`, `LetterboxInfo` (`map_point_to_src` / `map_rect_to_src`), `BorderMode::{Constant, Replicate}`, per-pixel `F32` LUT `remap` |
| **Filtering & Edges** | `gaussian_blur`, `box_blur`, `sharpen`, `sobel`, `canny`, `threshold`, `clahe`, `apply_color_map` | `BlurKernel::{Size3, Size5}`, `ThresholdType::{Binary, Mean, Otsu}`, `ColorMap::{Jet, Inferno}`, tile-based CLAHE |
| **In-Place Drawing** | `rectangle`, `line`, `circle`, `polylines`, `put_text` (+ optional `put_text_with_font`) | Filled (`thickness < 0`) and stroked (`thickness > 0`) primitives on both 1-channel grayscale and 3-channel BGR `U8` images |

### Zero-Allocation Pipeline Example

```rust
use rustcv::core::mat::{Mat, ScratchBuf};
use rustcv::imgproc::{
    self, BlurKernel, ColorConversionCode, Interpolation, Rect, Scalar,
};
use rustcv::Result;

fn run_pipeline(frame: &Mat) -> Result<()> {
    let mut gray = Mat::empty();
    let mut edges = Mat::empty();
    let mut blurred = Mat::empty();
    let mut letterboxed = Mat::empty();
    let mut scratch = ScratchBuf::new();

    // Steady-state calls reuse `Mat` and `ScratchBuf` with 0 heap allocations
    imgproc::cvt_color_into(frame, &mut gray, ColorConversionCode::BgrToGray)?;
    imgproc::gaussian_blur_into(frame, &mut blurred, BlurKernel::Size5, &mut scratch)?;
    imgproc::canny_into(&gray, &mut edges, 50, 150, &mut scratch)?;

    // Aspect-ratio-preserving YOLO/VLA preprocessing + inverse bbox projection
    let info = imgproc::letterbox_into(
        frame,
        &mut letterboxed,
        640,
        640,
        Scalar::all(114),
        Interpolation::Bilinear,
    )?;
    let _src_box = info.map_rect_to_src(Rect::new(120, 100, 160, 160));
    Ok(())
}
```

### Drawing & Text Rendering (`put_text` vs `ttf-font`)

All drawing primitives mutate `Mat` **in-place** without extra frame copies:

```rust
use rustcv::imgproc::{self, Point, Rect, Scalar};

imgproc::rectangle(&mut mat, Rect::new(50, 50, 200, 120), Scalar::new(0, 255, 0), 2);
imgproc::circle(&mut mat, Point::new(150, 110), 32, Scalar::new(22, 115, 249), -1);
imgproc::line(&mut mat, Point::new(10, 10), Point::new(200, 10), Scalar::new(255, 255, 0), 2);
imgproc::polylines(
    &mut mat,
    &[Point::new(20, 200), Point::new(80, 160), Point::new(140, 200)],
    true,
    Scalar::new(0, 200, 255),
    2,
);
imgproc::put_text(&mut mat, "RustCV 0.4", Point::new(50, 40), 1.0, Scalar::new(0, 0, 255));
```

- **Default (`put_text`)**: Uses a built-in 95-character printable ASCII 5×7 bitmap renderer with **zero bundled font payload** (keeps the `rustcv` crate `< 200 KiB` and `+simd128` WASM builds `~45.1 KiB`).
- **Optional TrueType (`features = ["ttf-font"]`)**: Load your own `.ttf`/`.otf` font via `imgproc::Font::from_file` or `imgproc::Font::from_bytes` and render anti-aliased glyphs with `imgproc::put_text_with_font`:

```rust
#[cfg(feature = "ttf-font")]
{
    let font = imgproc::Font::from_file("path/to/font.ttf")?;
    imgproc::put_text_with_font(
        &mut mat,
        "Anti-aliased RustCV",
        Point::new(20, 40),
        1.2,
        Scalar::new(255, 255, 255),
        &font,
    );
}
```

## Hardened Image Codecs (`imgcodecs`)

Backed by pure-Rust `image` `0.25` (PNG, JPEG, BMP) with four-stage decompression-bomb defense (`ImageDecodeLimits`), automatic EXIF orientation (`1..=8`), and stride-aware 1/3/4-channel encoding:

```rust
use rustcv::imgcodecs::{self, ImageDecodeLimits, ImageFormat, ImreadMode};
use rustcv::Result;

fn codec_roundtrip() -> Result<()> {
    // Defaults: max 16,384 x 16,384 px and 512 MiB buffer ceiling
    let limits = ImageDecodeLimits::default()
        .with_max_dimensions(4096, 4096)
        .with_max_alloc_bytes(64 * 1024 * 1024);

    // Automatic magic-byte format sniffing + EXIF Orientation (1..=8) normalization
    let img = imgcodecs::imread_with_limits("photo.jpg", ImreadMode::Color, &limits)?;

    // In-memory encode/decode (handles 1ch gray, 3ch BGR, 4ch BGRA, including padded strides)
    let png_bytes = imgcodecs::imencode(ImageFormat::Png, &img)?;
    let gray = imgcodecs::imdecode(&png_bytes, ImreadMode::Grayscale)?;
    imgcodecs::imwrite("output.png", &gray)?;
    Ok(())
}
```

## Hardened HighGUI (`highgui`, desktop only)

Powered by `minifb` `0.28` with stride-aware 1/3/4-channel rendering, per-window `u32` framebuffer reuse across frames and resizes, no double-throttling (`set_target_fps(0)`), OpenCV-compatible blocking `wait_key(0)` (use `wait_key(1)` for live polling loops), and edge-triggered keyboard input:

```rust
use rustcv::highgui::{self, KEY_ESCAPE, KEY_SPACE};
use rustcv::Result;

fn show_preview(mat: &rustcv::Mat) -> Result<()> {
    highgui::imshow("Preview", mat)?;

    if highgui::is_window_open("Preview")? {
        let key = highgui::wait_key(1)?;
        // Closing the last open window also returns KEY_ESCAPE (27) so loops exit cleanly.
        // Mapped keys: KEY_ESCAPE (27), KEY_SPACE (32), KEY_ENTER (13), KEY_TAB (9),
        // KEY_BACKSPACE (8), arrows KEY_LEFT/UP/RIGHT/DOWN (81..=84), '0'..'9', 'a'..'z', '+'/'-'.
        if key == KEY_ESCAPE || key == i32::from(b'q') {
            highgui::destroy_all_windows()?;
        } else if key == KEY_SPACE {
            // Handle edge-triggered spacebar press
        }
    }
    Ok(())
}
```

> **Main-thread contract**: Call all `highgui` functions (`imshow`, `wait_key`, `is_window_open`, `destroy_window`, `destroy_all_windows`) from the process main thread (required by macOS AppKit / Cocoa).
