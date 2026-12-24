//! Browser WebAssembly demo powered by real `rustcv` (`Mat` + `imgproc`).
//!
//! Receives RGBA pixel buffers from a browser `<canvas>` (captured via `getUserMedia`
//! or synthesized in-WASM), converts to `rustcv::Mat` (BGR24), runs `rustcv::imgproc`
//! drawing and real-time image filters in-place, and writes RGBA back to the canvas.

use rustcv::core::mat::Mat;
use rustcv::imgproc::{self, Point, Rect, Scalar};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct RustCvProcessor {
    mat: Mat,
    scratch: Vec<u8>,
}

#[wasm_bindgen]
impl RustCvProcessor {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            mat: Mat::empty(),
            scratch: Vec::new(),
        }
    }

    fn ensure_mat(&mut self, width: u32, height: u32) {
        let w = width as i32;
        let h = height as i32;
        let step = (width as usize) * 3;
        let needed = (height as usize) * step;
        if self.mat.data.len() != needed {
            self.mat.data.resize(needed, 0);
        }
        self.mat.cols = w;
        self.mat.rows = h;
        self.mat.channels = 3;
        self.mat.step = step;
    }

    /// Process a live RGBA frame from `<canvas>` through `rustcv::Mat` + `rustcv::imgproc`.
    ///
    /// `mode`:
    /// - `0`: Passthrough (Color)
    /// - `1`: Grayscale
    /// - `2`: Sobel Edge Detection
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
        let pixels = (width as usize) * (height as usize);
        if rgba.len() < pixels * 4 || pixels == 0 {
            return;
        }
        self.ensure_mat(width, height);

        // 1. RGBA -> Mat (BGR24)
        for (src, dst) in rgba[..pixels * 4]
            .chunks_exact(4)
            .zip(self.mat.data.chunks_exact_mut(3))
        {
            dst[0] = src[2]; // B
            dst[1] = src[1]; // G
            dst[2] = src[0]; // R
        }

        // 2. Apply selected vision filter + RustCV imgproc overlays
        self.apply_pipeline(width, height, fps, draw_box, draw_hud, mode, "LIVE");

        // 3. Mat (BGR24) -> RGBA
        for (src, dst) in self.mat.data
            .chunks_exact(3)
            .zip(rgba[..pixels * 4].chunks_exact_mut(4))
        {
            dst[0] = src[2]; // R
            dst[1] = src[1]; // G
            dst[2] = src[0]; // B
            dst[3] = 255;
        }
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
        let pixels = w * h;
        if rgba.len() < pixels * 4 || pixels == 0 {
            return;
        }
        self.ensure_mat(width, height);

        // Animated gradient + moving geometric target (in BGR24)
        let shift = (frame_idx * 3) as usize;
        let cx = ((frame_idx * 4) % width.max(1)) as i32;
        let cy = (height as i32 / 2) + (((frame_idx as f32) * 0.08).sin() * (height as f32 * 0.25)) as i32;
        let radius_sq = 48 * 48;

        for y in 0..h {
            let row_off = y * w * 3;
            for x in 0..w {
                let dx = x as i32 - cx;
                let dy = y as i32 - cy;
                let off = row_off + x * 3;
                if dx * dx + dy * dy <= radius_sq {
                    // Rust orange target circle in BGR
                    self.mat.data[off] = 22;
                    self.mat.data[off + 1] = 115;
                    self.mat.data[off + 2] = 249;
                } else {
                    let stripe = ((x + shift) * 6 / w.max(1)) % 6;
                    let (b, g, r) = match stripe {
                        0 => (32, 22, 16),
                        1 => (48, 30, 22),
                        2 => (42, 46, 20),
                        3 => (60, 40, 24),
                        4 => (36, 28, 44),
                        _ => (24, 38, 34),
                    };
                    self.mat.data[off] = b;
                    self.mat.data[off + 1] = g;
                    self.mat.data[off + 2] = r;
                }
            }
        }

        self.apply_pipeline(width, height, fps, draw_box, draw_hud, mode, "SIM");

        for (src, dst) in self.mat.data
            .chunks_exact(3)
            .zip(rgba[..pixels * 4].chunks_exact_mut(4))
        {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }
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
        let w = width as usize;
        let h = height as usize;

        match mode {
            1 => {
                // Grayscale (BT.601 luma)
                for px in self.mat.data.chunks_exact_mut(3) {
                    let y = ((29 * px[0] as u32 + 150 * px[1] as u32 + 77 * px[2] as u32) >> 8) as u8;
                    px[0] = y;
                    px[1] = y;
                    px[2] = y;
                }
            }
            2 => {
                // Sobel edge detection
                self.scratch.resize(w * h, 0);
                for (i, px) in self.mat.data.chunks_exact(3).enumerate() {
                    self.scratch[i] =
                        ((29 * px[0] as u32 + 150 * px[1] as u32 + 77 * px[2] as u32) >> 8) as u8;
                }
                self.mat.data.fill(0);
                if w >= 3 && h >= 3 {
                    for y in 1..(h - 1) {
                        for x in 1..(w - 1) {
                            let tl = self.scratch[(y - 1) * w + (x - 1)] as i32;
                            let tc = self.scratch[(y - 1) * w + x] as i32;
                            let tr = self.scratch[(y - 1) * w + (x + 1)] as i32;
                            let ml = self.scratch[y * w + (x - 1)] as i32;
                            let mr = self.scratch[y * w + (x + 1)] as i32;
                            let bl = self.scratch[(y + 1) * w + (x - 1)] as i32;
                            let bc = self.scratch[(y + 1) * w + x] as i32;
                            let br = self.scratch[(y + 1) * w + (x + 1)] as i32;

                            let gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
                            let gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
                            let mag = (gx.abs() + gy.abs()).min(255) as u8;

                            let off = (y * w + x) * 3;
                            // Cyan-tinted edges in BGR
                            self.mat.data[off] = mag;
                            self.mat.data[off + 1] = mag;
                            self.mat.data[off + 2] = mag / 3;
                        }
                    }
                }
            }
            _ => {}
        }

        if draw_box {
            let bw = (width as i32) * 3 / 8;
            let bh = (height as i32) * 3 / 8;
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
            let hud = format!("RustCV WASM [{}]  FPS: {:.1}  {}x{}", source_tag, fps, width, height);
            imgproc::put_text(
                &mut self.mat,
                &hud,
                Point::new(14, 28),
                0.9,
                Scalar::new(22, 115, 249), // Rust orange (BGR)
            );
        }
    }
}

impl Default for RustCvProcessor {
    fn default() -> Self {
        Self::new()
    }
}
