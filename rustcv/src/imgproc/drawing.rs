use crate::core::mat::Mat;
#[cfg(feature = "embedded-font")]
use rusttype::{point, Font, PositionedGlyph, Scale};
#[cfg(feature = "embedded-font")]
use std::sync::OnceLock;

// --- 基础结构 ---

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Rect {
    pub fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Scalar {
    pub v0: u8, // Blue
    pub v1: u8, // Green
    pub v2: u8, // Red
}

impl Scalar {
    pub fn new(b: u8, g: u8, r: u8) -> Self {
        Self {
            v0: b,
            v1: g,
            v2: r,
        }
    }
    pub fn all(v: u8) -> Self {
        Self {
            v0: v,
            v1: v,
            v2: v,
        }
    }
}

// --- 绘图函数 ---

/// 在 Mat 上绘制矩形 (In-place)
///
/// 这是一个手动实现的高性能版本，直接操作 Vec<u8>，避免了任何类型转换。
pub fn rectangle(mat: &mut Mat, rect: Rect, color: Scalar, thickness: i32) {
    let x_min = rect.x.max(0);
    let y_min = rect.y.max(0);
    let x_max = (rect.x + rect.width).min(mat.cols);
    let y_max = (rect.y + rect.height).min(mat.rows);

    if x_min >= x_max || y_min >= y_max {
        return;
    }

    // 辅助闭包：设置像素
    // 注意：Rust 借用检查器可能不喜欢我们在循环里多次借用 mat.data，所以我们用 raw slice 或 index
    // 为了代码清晰，这里用 safe index，release 模式下会被优化
    let set_pixel = |data: &mut Vec<u8>, step: usize, r: i32, c: i32, color: Scalar| {
        let idx = (r as usize) * step + (c as usize) * 3;
        if idx + 2 < data.len() {
            data[idx] = color.v0;
            data[idx + 1] = color.v1;
            data[idx + 2] = color.v2;
        }
    };

    let step = mat.step;

    // 绘制上下边
    for c in x_min..x_max {
        for t in 0..thickness {
            set_pixel(&mut mat.data, step, y_min + t, c, color); // Top
            set_pixel(&mut mat.data, step, y_max - 1 - t, c, color); // Bottom
        }
    }

    // 绘制左右边
    for r in y_min..y_max {
        for t in 0..thickness {
            set_pixel(&mut mat.data, step, r, x_min + t, color); // Left
            set_pixel(&mut mat.data, step, r, x_max - 1 - t, color); // Right
        }
    }
}

// --- 文本渲染 ---

#[cfg(feature = "embedded-font")]
static FONT_DATA: &[u8] = include_bytes!("../assets/font.ttf");
#[cfg(feature = "embedded-font")]
static FONT: OnceLock<Font> = OnceLock::new();

#[cfg(feature = "embedded-font")]
fn get_font() -> &'static Font<'static> {
    FONT.get_or_init(|| Font::try_from_bytes(FONT_DATA).expect("Error constructing Font"))
}

/// 在图像上绘制文字
#[cfg(feature = "embedded-font")]
pub fn put_text(mat: &mut Mat, text: &str, org: Point, font_scale: f32, color: Scalar) {
    let font = get_font();
    let scale = Scale::uniform(font_scale * 20.0); // 调整倍率以匹配 OpenCV 手感
    let start = point(org.x as f32, org.y as f32);
    let glyphs: Vec<PositionedGlyph> = font.layout(text, scale, start).collect();

    let step = mat.step;
    let rows = mat.rows;
    let cols = mat.cols;
    let channels = 3;

    for glyph in glyphs {
        if let Some(bounding_box) = glyph.pixel_bounding_box() {
            // 栅格化每个字符
            glyph.draw(|x, y, v| {
                // v 是覆盖率 (0.0 - 1.0)，用于抗锯齿混合
                let px = x as i32 + bounding_box.min.x;
                let py = y as i32 + bounding_box.min.y;

                if px >= 0 && px < cols && py >= 0 && py < rows {
                    let idx = (py as usize) * step + (px as usize) * channels;

                    // 简单的 Alpha Blending
                    let b_old = mat.data[idx] as f32;
                    let g_old = mat.data[idx + 1] as f32;
                    let r_old = mat.data[idx + 2] as f32;

                    let alpha = v;
                    let b_new = (color.v0 as f32 * alpha) + (b_old * (1.0 - alpha));
                    let g_new = (color.v1 as f32 * alpha) + (g_old * (1.0 - alpha));
                    let r_new = (color.v2 as f32 * alpha) + (r_old * (1.0 - alpha));

                    mat.data[idx] = b_new as u8;
                    mat.data[idx + 1] = g_new as u8;
                    mat.data[idx + 2] = r_new as u8;
                }
            });
        }
    }
}

/// Lightweight 5x7 ASCII bitmap text renderer used when `embedded-font` is disabled
/// (ideal for ultra-compact WASM builds without embedding an 8MB TTF font).
#[cfg(not(feature = "embedded-font"))]
pub fn put_text(mat: &mut Mat, text: &str, org: Point, font_scale: f32, color: Scalar) {
    let scale = (font_scale * 2.0).round().max(1.0) as i32;
    let step = mat.step;
    let rows = mat.rows;
    let cols = mat.cols;

    let mut cursor_x = org.x;
    let base_y = org.y - 7 * scale;

    for ch in text.chars() {
        let glyph = bitmap_5x7(ch.to_ascii_uppercase());
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..5 {
                if (bits >> (4 - col_idx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cursor_x + col_idx * scale + sx;
                            let py = base_y + (row_idx as i32) * scale + sy;
                            if px >= 0 && px < cols && py >= 0 && py < rows {
                                let idx = (py as usize) * step + (px as usize) * 3;
                                if idx + 2 < mat.data.len() {
                                    mat.data[idx] = color.v0;
                                    mat.data[idx + 1] = color.v1;
                                    mat.data[idx + 2] = color.v2;
                                }
                            }
                        }
                    }
                }
            }
        }
        cursor_x += 6 * scale;
    }
}

#[cfg(not(feature = "embedded-font"))]
fn bitmap_5x7(c: char) -> [u8; 7] {
    match c {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}
