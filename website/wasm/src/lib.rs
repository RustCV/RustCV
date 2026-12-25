//! Browser WebAssembly demo powered directly by `rustcv` (`Mat` + `ScratchBuf` + `imgproc`).
//!
//! Receives RGBA pixel buffers from a browser `<canvas>` (captured via `getUserMedia`
//! or synthesized in-WASM), converts to `rustcv::Mat` (BGR24), and dispatches all
//! real-time CV operators (Grayscale, 3x3 Sobel Edges, 5x5 Separable Gaussian Blur,
//! 3x3 Sharpen, Mean Binary Threshold, Thermal Jet Colormap) plus drawing overlays
//! directly to `rustcv::imgproc::*_into`. Internal `Mat` and `ScratchBuf` buffers are
//! reused with zero steady-state heap allocations after warmup (while `wasm-bindgen`
//! copies the JS RGBA slice across the WASM FFI boundary on each call).

use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::imgproc::{
    self, BlurKernel, ColorConversionCode, ColorMap, Point, Rect, Scalar, ThresholdType,
};
use wasm_bindgen::prelude::*;

// Use `lol_alloc`'s compact ~1 KiB free-list allocator instead of `std`'s ~11 KiB `dlmalloc`
// on single-threaded `wasm32` targets, saving ~10 KiB raw WASM while supporting full `dealloc`
// reuse across 480p <-> 720p resolution switches and `wasm-bindgen` slice handoffs.
#[cfg(target_arch = "wasm32")]
#[global_allocator]
// SAFETY: `wasm32-unknown-unknown` without the `atomics` target feature executes strictly on a
// single thread; no concurrent access to the global allocator is possible.
static ALLOCATOR: lol_alloc::AssumeSingleThreaded<lol_alloc::FreeListAllocator> =
    unsafe { lol_alloc::AssumeSingleThreaded::new(lol_alloc::FreeListAllocator::new()) };

#[wasm_bindgen]
pub struct RustCvProcessor {
    mat: Mat,
    gray: Mat,
    tmp_mat: Mat,
    scratch: ScratchBuf,
}

#[wasm_bindgen]
impl RustCvProcessor {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            mat: Mat::empty(),
            gray: Mat::empty(),
            tmp_mat: Mat::empty(),
            scratch: ScratchBuf::new(),
        }
    }

    fn ensure_mat(&mut self, width: u32, height: u32) -> bool {
        let (Ok(w), Ok(h)) = (i32::try_from(width), i32::try_from(height)) else {
            return false;
        };
        if w <= 0 || h <= 0 {
            return false;
        }
        self.mat.ensure_size(h, w, 3, ElementType::U8).is_ok()
    }

    /// Process a live RGBA frame from `<canvas>` through `rustcv::Mat` + `rustcv::imgproc`.
    ///
    /// `mode`:
    /// - `0`: Passthrough (Color)
    /// - `1`: Grayscale (BT.601)
    /// - `2`: Sobel Edge Detection (3x3)
    /// - `3`: Separable Gaussian Blur (5x5)
    /// - `4`: Sharpen (3x3 kernel)
    /// - `5`: Mean Threshold (Binary)
    /// - `6`: Thermal / Jet Colormap
    #[allow(clippy::too_many_arguments)]
    pub fn process_rgba(
        &mut self,
        rgba: &mut [u8],
        width: u32,
        height: u32,
        fps: f32,
        draw_box: bool,
        draw_hud: bool,
        mode: u8,
    ) {
        let Some(pixels) = (width as usize).checked_mul(height as usize) else {
            return;
        };
        let Some(rgba_len) = pixels.checked_mul(4) else {
            return;
        };
        if pixels == 0 || rgba.len() < rgba_len || !self.ensure_mat(width, height) {
            return;
        }

        // 1. Canvas RGBA -> Mat (BGR24)
        let (rgba_px, _) = rgba[..rgba_len].as_chunks::<4>();
        let (bgr_px, _) = self.mat.data.as_chunks_mut::<3>();
        for (src, dst) in rgba_px.iter().zip(bgr_px.iter_mut()) {
            *dst = [src[2], src[1], src[0]];
        }

        // 2. Apply selected `rustcv::imgproc` vision operator + overlays
        self.apply_pipeline(width, height, fps, draw_box, draw_hud, mode, "LIVE");

        // 3. Mat (BGR24) -> Canvas RGBA
        write_bgr_to_rgba(&self.mat.data, &mut rgba[..rgba_len]);
    }

    /// Generate an animated synthetic frame in WASM (no camera required) and run
    /// the exact same `rustcv::Mat` + `rustcv::imgproc` pipeline.
    #[allow(clippy::too_many_arguments)]
    pub fn render_simulated(
        &mut self,
        rgba: &mut [u8],
        width: u32,
        height: u32,
        frame_idx: u32,
        fps: f32,
        draw_box: bool,
        draw_hud: bool,
        mode: u8,
    ) {
        let w = width as usize;
        let h = height as usize;
        let Some(pixels) = w.checked_mul(h) else {
            return;
        };
        let Some(rgba_len) = pixels.checked_mul(4) else {
            return;
        };
        if pixels == 0 || rgba.len() < rgba_len || !self.ensure_mat(width, height) {
            return;
        }

        // Synthesize scrolling color bars on row 0 and replicate across all rows.
        let shift_mod = (frame_idx.wrapping_mul(3) as usize) % w;
        let row_bytes = w * 3;
        {
            let (first_row_px, _) = self.mat.data[..row_bytes].as_chunks_mut::<3>();
            for (x, px) in first_row_px.iter_mut().enumerate() {
                let stripe = ((((x as u64) + (shift_mod as u64)) * 6 / (w as u64)) % 6) as usize;
                *px = match stripe {
                    0 => [32, 22, 16],
                    1 => [64, 42, 28],
                    2 => [56, 78, 34],
                    3 => [110, 74, 40],
                    4 => [72, 48, 96],
                    _ => [44, 88, 76],
                };
            }
        }
        let (first_row, rest) = self.mat.data.split_at_mut(row_bytes);
        for row in rest.chunks_exact_mut(row_bytes) {
            row.copy_from_slice(first_row);
        }

        // Draw moving Rust-orange target disk via `rustcv::imgproc::circle`.
        let cx = (frame_idx.wrapping_mul(4) % width) as i32;
        let phase = ((frame_idx as f64) * 0.08).rem_euclid(std::f64::consts::TAU) as f32;
        let cy =
            (height as i32 / 2).saturating_add((fast_sin(phase) * (height as f32 * 0.25)) as i32);
        let radius = (height as i32 / 10).max(24);
        imgproc::circle(
            &mut self.mat,
            Point::new(cx, cy),
            radius,
            Scalar::new(22, 115, 249),
            -1,
        );

        self.apply_pipeline(width, height, fps, draw_box, draw_hud, mode, "SIM");

        write_bgr_to_rgba(&self.mat.data, &mut rgba[..rgba_len]);
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_pipeline(
        &mut self,
        width: u32,
        height: u32,
        fps: f32,
        draw_box: bool,
        draw_hud: bool,
        mode: u8,
        source_tag: &str,
    ) {
        let mode_tag = match mode {
            1 => {
                // Grayscale (BT.601 luma)
                if imgproc::cvt_color_into(
                    &self.mat,
                    &mut self.gray,
                    ColorConversionCode::BgrToGray,
                )
                .is_ok()
                    && imgproc::cvt_color_into(
                        &self.gray,
                        &mut self.mat,
                        ColorConversionCode::GrayToBgr,
                    )
                    .is_ok()
                {
                    "GRAY"
                } else {
                    "COLOR"
                }
            }
            2 => {
                // 3x3 Sobel edge gradient magnitude with high-contrast cyan tint
                if imgproc::cvt_color_into(
                    &self.mat,
                    &mut self.gray,
                    ColorConversionCode::BgrToGray,
                )
                .is_ok()
                    && imgproc::sobel_into(&self.gray, &mut self.tmp_mat).is_ok()
                {
                    let (dst_px, _) = self.mat.data.as_chunks_mut::<3>();
                    for (&mag, px) in self.tmp_mat.data.iter().zip(dst_px.iter_mut()) {
                        *px = [mag, mag, mag / 3];
                    }
                    "SOBEL"
                } else {
                    "COLOR"
                }
            }
            3 => {
                // Separable 5x5 Gaussian blur
                if imgproc::gaussian_blur_into(
                    &self.mat,
                    &mut self.tmp_mat,
                    BlurKernel::Size5,
                    &mut self.scratch,
                )
                .is_ok()
                {
                    std::mem::swap(&mut self.mat, &mut self.tmp_mat);
                    "BLUR5X5"
                } else {
                    "COLOR"
                }
            }
            4 => {
                // 3x3 Laplacian sharpen
                if imgproc::sharpen_into(&self.mat, &mut self.tmp_mat).is_ok() {
                    std::mem::swap(&mut self.mat, &mut self.tmp_mat);
                    "SHARPEN"
                } else {
                    "COLOR"
                }
            }
            5 => {
                // Global mean binary threshold
                if imgproc::cvt_color_into(
                    &self.mat,
                    &mut self.gray,
                    ColorConversionCode::BgrToGray,
                )
                .is_ok()
                    && imgproc::threshold_into(&self.gray, &mut self.tmp_mat, ThresholdType::Mean)
                        .is_ok()
                    && imgproc::cvt_color_into(
                        &self.tmp_mat,
                        &mut self.mat,
                        ColorConversionCode::GrayToBgr,
                    )
                    .is_ok()
                {
                    "THRESH"
                } else {
                    "COLOR"
                }
            }
            6 => {
                // Thermal / Jet false-color colormap
                if imgproc::cvt_color_into(
                    &self.mat,
                    &mut self.gray,
                    ColorConversionCode::BgrToGray,
                )
                .is_ok()
                    && imgproc::apply_color_map_into(&self.gray, &mut self.mat, ColorMap::Jet)
                        .is_ok()
                {
                    "THERMAL"
                } else {
                    "COLOR"
                }
            }
            _ => "COLOR",
        };

        if draw_box {
            let bw = ((i64::from(width as i32) * 3) / 8) as i32;
            let bh = ((i64::from(height as i32) * 3) / 8) as i32;
            let bx = (width as i32 - bw) / 2;
            let by = (height as i32 - bh) / 2;
            imgproc::rectangle(
                &mut self.mat,
                Rect::new(bx, by, bw, bh),
                Scalar::new(129, 185, 16), // Emerald green (BGR)
                2,
            );
        }

        if draw_hud {
            let mut hud = HudBuf::new();
            hud.push_str("RUSTCV [");
            hud.push_str(source_tag);
            hud.push_byte(b'|');
            hud.push_str(mode_tag);
            hud.push_str("] FPS:");
            let fps_tenths = if fps.is_finite() && fps > 0.0 {
                (fps.min(9999.9) * 10.0 + 0.5) as u32
            } else {
                0
            };
            hud.push_u32(fps_tenths / 10);
            hud.push_byte(b'.');
            hud.push_byte(b'0' + (fps_tenths % 10) as u8);
            hud.push_byte(b' ');
            hud.push_u32(width);
            hud.push_byte(b'X');
            hud.push_u32(height);

            imgproc::put_text(
                &mut self.mat,
                hud.as_str(),
                Point::new(14, 28),
                0.9,
                Scalar::new(22, 115, 249), // Rust orange (BGR)
            );
        }
    }
}

/// Fixed-capacity stack ASCII formatter for the HUD string (zero per-frame heap allocation
/// and avoids pulling `core::fmt::float` into the WASM binary).
struct HudBuf {
    buf: [u8; 64],
    len: usize,
}

impl HudBuf {
    fn new() -> Self {
        Self {
            buf: [0; 64],
            len: 0,
        }
    }

    fn push_byte(&mut self, b: u8) {
        if self.len < self.buf.len() {
            self.buf[self.len] = b;
            self.len += 1;
        }
    }

    fn push_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let avail = self.buf.len() - self.len;
        let n = bytes.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
    }

    fn push_u32(&mut self, mut v: u32) {
        let mut digits = [0u8; 10];
        let mut count = 0usize;
        loop {
            digits[count] = b'0' + (v % 10) as u8;
            count += 1;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        while count > 0 {
            count -= 1;
            self.push_byte(digits[count]);
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

/// Lightweight parabolic sine approximation (max error ~0.001) using only native WASM
/// float ops, avoiding pulling `libm::sinf` + `rem_pio2_large` (~5.8 KB) into the bundle.
#[inline]
fn fast_sin(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let turns = angle * (0.5 / core::f32::consts::PI);
    let t = ((turns - turns.round_ties_even()) * 2.0).clamp(-1.0, 1.0);
    let y = 4.0 * t * (1.0 - t.abs());
    0.225 * (y * y.abs() - y) + y
}

#[inline]
fn write_bgr_to_rgba(bgr: &[u8], rgba: &mut [u8]) {
    let (src_px, _) = bgr.as_chunks::<3>();
    let (dst_px, _) = rgba.as_chunks_mut::<4>();
    for (src, dst) in src_px.iter().zip(dst_px.iter_mut()) {
        *dst = [src[2], src[1], src[0], 255];
    }
}

impl Default for RustCvProcessor {
    fn default() -> Self {
        Self::new()
    }
}
