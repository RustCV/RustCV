//! Browser WebAssembly demo powered by real `rustcv` (`Mat` + `imgproc`).
//!
//! Receives RGBA pixel buffers from a browser `<canvas>` (captured via `getUserMedia`
//! or synthesized in-WASM), converts to `rustcv::Mat` (BGR24), runs real-time CV
//! operators (Grayscale, Sobel Edges, 5x5 Gaussian Blur, 3x3 Sharpen, Adaptive
//! Threshold, Thermal Jet Colormap) + `rustcv::imgproc` overlays in-place with
//! reusable scratch buffers (zero per-frame heap allocation after warmup).

use rustcv::core::mat::Mat;
use rustcv::imgproc::{self, Point, Rect, Scalar};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct RustCvProcessor {
    mat: Mat,
    gray: Vec<u8>,
    tmp: Vec<u8>,
}

#[wasm_bindgen]
impl RustCvProcessor {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            mat: Mat::empty(),
            gray: Vec::new(),
            tmp: Vec::new(),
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

        // 2. Apply selected vision operator + RustCV imgproc overlays
        self.apply_pipeline(width, height, fps, draw_box, draw_hud, mode, "LIVE");

        // 3. Mat (BGR24) -> RGBA
        for (src, dst) in self
            .mat
            .data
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

        let shift = (frame_idx * 3) as usize;
        let cx = ((frame_idx * 4) % width.max(1)) as i32;
        let cy = (height as i32 / 2)
            + (((frame_idx as f32) * 0.08).sin() * (height as f32 * 0.25)) as i32;
        let radius = (height as i32 / 10).max(24);
        let radius_sq = radius * radius;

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
                        1 => (64, 42, 28),
                        2 => (56, 78, 34),
                        3 => (110, 74, 40),
                        4 => (72, 48, 96),
                        _ => (44, 88, 76),
                    };
                    self.mat.data[off] = b;
                    self.mat.data[off + 1] = g;
                    self.mat.data[off + 2] = r;
                }
            }
        }

        self.apply_pipeline(width, height, fps, draw_box, draw_hud, mode, "SIM");

        for (src, dst) in self
            .mat
            .data
            .chunks_exact(3)
            .zip(rgba[..pixels * 4].chunks_exact_mut(4))
        {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }
    }

    fn fill_gray(&mut self, pixels: usize) {
        if self.gray.len() != pixels {
            self.gray.resize(pixels, 0);
        }
        for (dst, px) in self.gray.iter_mut().zip(self.mat.data.chunks_exact(3)) {
            *dst = ((29 * px[0] as u32 + 150 * px[1] as u32 + 77 * px[2] as u32) >> 8) as u8;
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
        let pixels = w * h;

        let mode_tag = match mode {
            1 => {
                // Grayscale (BT.601 luma)
                for px in self.mat.data.chunks_exact_mut(3) {
                    let y =
                        ((29 * px[0] as u32 + 150 * px[1] as u32 + 77 * px[2] as u32) >> 8) as u8;
                    px[0] = y;
                    px[1] = y;
                    px[2] = y;
                }
                "GRAY"
            }
            2 => {
                // Sobel 3x3 edge detection
                self.fill_gray(pixels);
                self.mat.data.fill(0);
                if w >= 3 && h >= 3 {
                    for y in 1..(h - 1) {
                        for x in 1..(w - 1) {
                            let tl = self.gray[(y - 1) * w + (x - 1)] as i32;
                            let tc = self.gray[(y - 1) * w + x] as i32;
                            let tr = self.gray[(y - 1) * w + (x + 1)] as i32;
                            let ml = self.gray[y * w + (x - 1)] as i32;
                            let mr = self.gray[y * w + (x + 1)] as i32;
                            let bl = self.gray[(y + 1) * w + (x - 1)] as i32;
                            let bc = self.gray[(y + 1) * w + x] as i32;
                            let br = self.gray[(y + 1) * w + (x + 1)] as i32;

                            let gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
                            let gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
                            let mag = (gx.abs() + gy.abs()).min(255) as u8;

                            let off = (y * w + x) * 3;
                            self.mat.data[off] = mag;
                            self.mat.data[off + 1] = mag;
                            self.mat.data[off + 2] = mag / 3;
                        }
                    }
                }
                "SOBEL"
            }
            3 => {
                // Separable 5x5 Gaussian Blur: [1, 4, 6, 4, 1] / 16
                if w >= 5 && h >= 5 {
                    let len = self.mat.data.len();
                    if self.tmp.len() != len {
                        self.tmp.resize(len, 0);
                    }
                    // Horizontal pass: mat -> tmp
                    for y in 0..h {
                        let row = y * w * 3;
                        self.tmp[row..row + 6].copy_from_slice(&self.mat.data[row..row + 6]);
                        self.tmp[row + (w - 2) * 3..row + w * 3]
                            .copy_from_slice(&self.mat.data[row + (w - 2) * 3..row + w * 3]);
                        for x in 2..(w - 2) {
                            let i = row + x * 3;
                            for c in 0..3 {
                                let sum = self.mat.data[i - 6 + c] as u32
                                    + 4 * self.mat.data[i - 3 + c] as u32
                                    + 6 * self.mat.data[i + c] as u32
                                    + 4 * self.mat.data[i + 3 + c] as u32
                                    + self.mat.data[i + 6 + c] as u32;
                                self.tmp[i + c] = (sum >> 4) as u8;
                            }
                        }
                    }
                    // Vertical pass: tmp -> mat
                    let stride = w * 3;
                    for y in 2..(h - 2) {
                        let row = y * stride;
                        for x in 0..stride {
                            let i = row + x;
                            let sum = self.tmp[i - 2 * stride] as u32
                                + 4 * self.tmp[i - stride] as u32
                                + 6 * self.tmp[i] as u32
                                + 4 * self.tmp[i + stride] as u32
                                + self.tmp[i + 2 * stride] as u32;
                            self.mat.data[i] = (sum >> 4) as u8;
                        }
                    }
                }
                "BLUR5X5"
            }
            4 => {
                // 3x3 Sharpen kernel: [0, -1, 0; -1, 5, -1; 0, -1, 0]
                if w >= 3 && h >= 3 {
                    let len = self.mat.data.len();
                    if self.tmp.len() != len {
                        self.tmp.resize(len, 0);
                    }
                    self.tmp.copy_from_slice(&self.mat.data);
                    let stride = w * 3;
                    for y in 1..(h - 1) {
                        let row = y * stride;
                        for x in 3..(stride - 3) {
                            let i = row + x;
                            let val = 5 * self.tmp[i] as i32
                                - self.tmp[i - 3] as i32
                                - self.tmp[i + 3] as i32
                                - self.tmp[i - stride] as i32
                                - self.tmp[i + stride] as i32;
                            self.mat.data[i] = val.clamp(0, 255) as u8;
                        }
                    }
                }
                "SHARPEN"
            }
            5 => {
                // Global mean binary threshold
                self.fill_gray(pixels);
                let sum: u64 = self.gray.iter().map(|&v| v as u64).sum();
                let thresh = (sum / (pixels.max(1) as u64)) as u8;
                for (&g, px) in self.gray.iter().zip(self.mat.data.chunks_exact_mut(3)) {
                    let v = if g >= thresh { 255 } else { 0 };
                    px[0] = v;
                    px[1] = v;
                    px[2] = v;
                }
                "THRESH"
            }
            6 => {
                // Thermal / Jet Colormap (OpenCV COLORMAP_JET style)
                self.fill_gray(pixels);
                for (&g, px) in self.gray.iter().zip(self.mat.data.chunks_exact_mut(3)) {
                    let (b, gr, r) = jet_colormap_bgr(g);
                    px[0] = b;
                    px[1] = gr;
                    px[2] = r;
                }
                "THERMAL"
            }
            _ => "COLOR",
        };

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
            let hud = format!(
                "RUSTCV [{}|{}] FPS:{:.1} {}X{}",
                source_tag, mode_tag, fps, width, height
            );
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

/// Fast piecewise-linear Jet colormap returning `(B, G, R)`.
#[inline]
fn jet_colormap_bgr(v: u8) -> (u8, u8, u8) {
    let x = v as i32;
    let r = (1.5 * 255.0 - ((x - 192).abs() as f32) * 4.0).clamp(0.0, 255.0) as u8;
    let g = (1.5 * 255.0 - ((x - 128).abs() as f32) * 4.0).clamp(0.0, 255.0) as u8;
    let b = (1.5 * 255.0 - ((x - 64).abs() as f32) * 4.0).clamp(0.0, 255.0) as u8;
    (b, g, r)
}

impl Default for RustCvProcessor {
    fn default() -> Self {
        Self::new()
    }
}
