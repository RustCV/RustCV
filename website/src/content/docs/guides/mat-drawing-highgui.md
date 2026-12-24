---
title: Mat, Drawing & HighGUI
description: Working with Mat buffers, imgproc drawing primitives, image codecs, and minifb windows.
---

## `Mat`

`rustcv::Mat` is an owned, stride-aware image buffer (`BGR24` by default):

```rust
use rustcv::Mat;

let mat = Mat::new(480, 640, 3);
assert!(!mat.is_empty());
let first_row: &[u8] = mat.row_bytes(0);
```

## Drawing (`imgproc`)

All drawing primitives modify `Mat` **in-place**:

```rust
use rustcv::imgproc::{self, Point, Rect, Scalar};

imgproc::rectangle(&mut mat, Rect::new(50, 50, 200, 120), Scalar::new(0, 255, 0), 2);
imgproc::put_text(&mut mat, "RustCV", Point::new(50, 40), 1.0, Scalar::new(0, 0, 255));
```

- By default (`embedded-font` feature), `put_text` renders anti-aliased glyphs using `rusttype`.
- With `default-features = false` (recommended for `wasm32`), `put_text` uses a built-in 5×7 ASCII bitmap renderer with zero font payload.

## Image Codecs (`imgcodecs`)

```rust
use rustcv::imgcodecs;

let img = imgcodecs::imread("input.png")?;
imgcodecs::imwrite("output.jpg", &img)?;
```

## HighGUI (`highgui`, desktop only)

Powered by `minifb` with stride-aware BGR24 → `u32` packing:

```rust
use rustcv::highgui;

highgui::imshow("Preview", &mat)?;
let key = highgui::wait_key(1)?; // 27 = ESC, 32 = Space, 13 = Enter, 113 = 'q'
highgui::destroy_all_windows()?;
```
