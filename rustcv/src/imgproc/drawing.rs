//! 2D raster drawing primitives and text rendering ([`rectangle`], [`line()`], [`circle`],
//! [`polylines`], [`put_text`], plus optional `ttf-font` rendering via `Font` and
//! `put_text_with_font`).
//!
//! All drawing functions mutate an 8-bit ([`ElementType::U8`]) 1-channel grayscale or
//! 3-channel BGR [`Mat`] in-place, respecting padded row strides (`mat.step`). Intermediate
//! geometry uses `i64` / `i128` / `u128` arithmetic and explicit canvas clipping so extreme
//! coordinates (`i32::MIN`..=`i32::MAX`), huge thicknesses, or non-drawable matrices never
//! panic or stall.

use crate::core::mat::{ElementType, Mat, TensorLayout};
#[cfg(feature = "ttf-font")]
use crate::error::{Result, RustCvError};

// Re-export geometric/color primitives for backwards compatibility.
pub use crate::core::types::{Point, Rect, Scalar};

/// 64-bit integer point used internally to prevent `i32` overflow during coordinate
/// differences, rectangle extents, and clip-box expansion.
#[derive(Clone, Copy)]
struct Point64 {
    x: i64,
    y: i64,
}

/// Inclusive 64-bit axis-aligned clipping bounds `[x_min, x_max] × [y_min, y_max]`.
#[derive(Clone, Copy)]
struct Bounds64 {
    x_min: i64,
    y_min: i64,
    x_max: i64,
    y_max: i64,
}

/// Returns `true` if `mat` is a non-empty 8-bit 1-channel (grayscale) or 3-channel (BGR)
/// interleaved ([`TensorLayout::Hwc`]) image with valid row stride and backing buffer bounds.
#[inline]
fn is_drawable(mat: &Mat) -> bool {
    !mat.is_empty()
        && mat.layout == TensorLayout::Hwc
        && mat.elem_type == ElementType::U8
        && matches!(mat.channels, 1 | 3)
        && mat.try_row_bytes(mat.rows - 1).is_ok()
}

/// Writes a single pixel at `(x, y)` with bounds and checked-offset guards, respecting `mat.step`.
#[inline]
fn set_pixel(mat: &mut Mat, x: i32, y: i32, color: Scalar) {
    if mat.layout != TensorLayout::Hwc || x < 0 || x >= mat.cols || y < 0 || y >= mat.rows {
        return;
    }
    let ch = mat.channels as usize;
    let Some(row_off) = (y as usize).checked_mul(mat.step) else {
        return;
    };
    let Some(col_off) = (x as usize).checked_mul(ch) else {
        return;
    };
    let Some(idx) = row_off.checked_add(col_off) else {
        return;
    };
    match ch {
        1 => {
            if let Some(px) = mat.data.get_mut(idx) {
                *px = color.v0;
            }
        }
        3 => {
            if let Some(px) = idx
                .checked_add(3)
                .and_then(|end| mat.data.get_mut(idx..end))
            {
                px[0] = color.v0;
                px[1] = color.v1;
                px[2] = color.v2;
            }
        }
        _ => {}
    }
}

/// Clipped `i64`-coordinate wrapper around [`set_pixel`] for wide intermediate geometry.
#[inline]
fn set_pixel_i64(mat: &mut Mat, x: i64, y: i64, color: Scalar) {
    if x < 0 || x >= i64::from(mat.cols) || y < 0 || y >= i64::from(mat.rows) {
        return;
    }
    set_pixel(mat, x as i32, y as i32, color);
}

/// Fills the half-open horizontal scanline span `[x0, x1)` on row `y`, clipped to `[0, mat.cols)`.
///
/// Uses `slice::fill` for 1-channel grayscale and `as_chunks_mut::<3>()` for 3-channel BGR so
/// hot scanline loops avoid per-pixel stride multiplications and bounds checks.
fn fill_hline(mat: &mut Mat, x0: i32, x1: i32, y: i32, color: Scalar) {
    if y < 0 || y >= mat.rows {
        return;
    }
    let start_x = x0.max(0);
    let end_x = x1.min(mat.cols);
    if start_x >= end_x {
        return;
    }
    let ch = mat.channels as usize;
    let Ok(row) = mat.try_row_bytes_mut(y) else {
        return;
    };
    let start_byte = (start_x as usize).saturating_mul(ch);
    let end_byte = (end_x as usize).saturating_mul(ch);
    let Some(span) = row.get_mut(start_byte..end_byte) else {
        return;
    };
    match ch {
        1 => span.fill(color.v0),
        3 => {
            let (pixels, _) = span.as_chunks_mut::<3>();
            for px in pixels {
                *px = [color.v0, color.v1, color.v2];
            }
        }
        _ => {}
    }
}

/// Draw a rectangle on `mat` in-place (supports 1-channel grayscale and 3-channel BGR `U8` images).
///
/// Follows the OpenCV thickness convention:
/// - `thickness < 0`: draws a filled rectangle (e.g., `-1`).
/// - `thickness == 0`: no-op.
/// - `thickness > 0`: draws an inward stroked border of width `thickness` (collapsing to a
///   solid fill when `2 * thickness >= width` or `2 * thickness >= height`).
///
/// Each border band is computed in unclipped `i64` coordinates before clamping to the canvas,
/// ensuring edges outside the image are clipped away rather than drawn falsely along the frame
/// boundary.
pub fn rectangle(mat: &mut Mat, rect: Rect, color: Scalar, thickness: i32) {
    if !is_drawable(mat) || thickness == 0 || rect.width <= 0 || rect.height <= 0 {
        return;
    }

    let cols = i64::from(mat.cols);
    let rows = i64::from(mat.rows);
    let rx0 = i64::from(rect.x);
    let ry0 = i64::from(rect.y);
    let rx1 = rx0 + i64::from(rect.width);
    let ry1 = ry0 + i64::from(rect.height);

    let cx0 = rx0.clamp(0, cols) as i32;
    let cx1 = rx1.clamp(0, cols) as i32;
    let cy0 = ry0.clamp(0, rows) as i32;
    let cy1 = ry1.clamp(0, rows) as i32;

    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }

    let t = i64::from(thickness);
    // Negative thickness (filled) or inward borders thick enough to meet in the middle both
    // paint the entire visible rectangle in one scanline pass.
    if thickness < 0 || 2 * t >= i64::from(rect.width) || 2 * t >= i64::from(rect.height) {
        for y in cy0..cy1 {
            fill_hline(mat, cx0, cx1, y, color);
        }
        return;
    }

    let cy0_64 = i64::from(cy0);
    let cy1_64 = i64::from(cy1);
    let cx0_64 = i64::from(cx0);
    let cx1_64 = i64::from(cx1);

    // Top border band: [ry0, ry0 + t)
    let top_start = ry0.clamp(cy0_64, cy1_64) as i32;
    let top_end = (ry0 + t).clamp(cy0_64, cy1_64) as i32;
    for y in top_start..top_end {
        fill_hline(mat, cx0, cx1, y, color);
    }

    // Bottom border band: [ry1 - t, ry1)
    let bot_start = (ry1 - t).clamp(cy0_64, cy1_64) as i32;
    let bot_end = ry1.clamp(cy0_64, cy1_64) as i32;
    for y in bot_start..bot_end {
        fill_hline(mat, cx0, cx1, y, color);
    }

    // Left and right border bands across middle rows: [ry0 + t, ry1 - t)
    let mid_start = (ry0 + t).clamp(cy0_64, cy1_64) as i32;
    let mid_end = (ry1 - t).clamp(cy0_64, cy1_64) as i32;
    let left_start = rx0.clamp(cx0_64, cx1_64) as i32;
    let left_end = (rx0 + t).clamp(cx0_64, cx1_64) as i32;
    let right_start = (rx1 - t).clamp(cx0_64, cx1_64) as i32;
    let right_end = rx1.clamp(cx0_64, cx1_64) as i32;

    for y in mid_start..mid_end {
        if left_start < left_end {
            fill_hline(mat, left_start, left_end, y, color);
        }
        if right_start < right_end {
            fill_hline(mat, right_start, right_end, y, color);
        }
    }
}

/// Stamps a circular brush of diameter `thickness` centered on `(cx, cy)` using exact integer
/// scanline spans.
///
/// ## Half-Pixel Centering for Even vs. Odd Diameters
///
/// Let `shift = (t - 1) & 1`:
/// - For odd `t` (`shift = 0`), the disk is centered on the integer pixel `(cx, cy)`,
///   spanning `[-(t - 1) / 2, t / 2]` symmetrically.
/// - For even `t` (`shift = 1`), the disk is centered at the half-pixel `(cx + 0.5, cy + 0.5)`
///   so its footprint still spans exactly `t` pixels along both axes.
///
/// Multiplying the Euclidean disk test `(dx - shift/2)^2 + (dy - shift/2)^2 <= (t/2)^2` by 4
/// yields the exact integer inequality `(2*dx - shift)^2 + (2*dy - shift)^2 <= t^2`. For each
/// visible row `py`, solving for `dx` via `u128::isqrt` gives a single contiguous horizontal
/// span painted with [`fill_hline`].
fn stamp_brush(mat: &mut Mat, cx: i64, cy: i64, thickness: i32, color: Scalar) {
    if thickness <= 1 {
        set_pixel_i64(mat, cx, cy, color);
        return;
    }

    let t = i64::from(thickness);
    let shift = (t - 1) & 1;
    let min_d = -((t - 1) / 2);
    let max_d = t / 2;
    let t_sq = (t as u128) * (t as u128);

    let y_start = (cy + min_d).max(0);
    let y_end = (cy + max_d).min(i64::from(mat.rows) - 1);
    if y_start > y_end {
        return;
    }

    let cols_i128 = i128::from(mat.cols);
    let cx_i128 = i128::from(cx);
    let shift_i128 = i128::from(shift);

    for py in y_start..=y_end {
        let dy = py - cy;
        let v = (2 * dy - shift).unsigned_abs() as u128;
        let v_sq = v * v;
        if v_sq > t_sq {
            continue;
        }
        // Solve |2*dx - shift| <= isqrt(t^2 - v^2) using Euclidean ceil/floor division by 2.
        let max_u = (t_sq - v_sq).isqrt() as i128;
        let lo_num = -max_u + shift_i128;
        let hi_num = max_u + shift_i128;
        let dx_min = (lo_num + 1).div_euclid(2);
        let dx_max = hi_num.div_euclid(2);

        let x_start = (cx_i128 + dx_min).clamp(0, cols_i128) as i32;
        let x_end = (cx_i128 + dx_max + 1).clamp(0, cols_i128) as i32;
        if x_start < x_end {
            fill_hline(mat, x_start, x_end, py as i32, color);
        }
    }
}

/// Clips the line segment `p1 -> p2` against `bounds` using the Liang-Barsky parametric algorithm.
///
/// ## Parametric Formulation (`p_k * t <= q_k` on `[0, 1]`)
///
/// Parameterize the segment as `P(t) = p1 + t * (p2 - p1)` for `t ∈ [0, 1]`, with
/// `dx = p2.x - p1.x` and `dy = p2.y - p1.y`. The four box boundaries rewrite as linear
/// inequalities `p_k * t <= q_k`:
/// - Left   (`x >= x_min`): `(-dx) * t <= p1.x - x_min`
/// - Right  (`x <= x_max`): `(+dx) * t <= x_max - p1.x`
/// - Top    (`y >= y_min`): `(-dy) * t <= p1.y - y_min`
/// - Bottom (`y <= y_max`): `(+dy) * t <= y_max - p1.y`
///
/// Maintaining the feasible parameter interval `[t0, t1]` initialized to `[0.0, 1.0]`:
/// - `p_k == 0.0`: segment is parallel to edge `k`; reject immediately if `q_k < 0.0`.
/// - `p_k < 0.0`: entering edge — tightens the lower bound `t0 = max(t0, q_k / p_k)`.
/// - `p_k > 0.0`: leaving edge — tightens the upper bound `t1 = min(t1, q_k / p_k)`.
///
/// If `t0 > t1` at any step, the segment lies entirely outside `bounds` and `None` is returned.
/// Segments already completely inside `bounds` bypass floating-point arithmetic via a fast path.
fn clip_segment(p1: Point64, p2: Point64, bounds: Bounds64) -> Option<(Point64, Point64)> {
    // Fast path: skip parametric clipping when both endpoints already lie within `bounds`.
    if p1.x >= bounds.x_min
        && p1.x <= bounds.x_max
        && p1.y >= bounds.y_min
        && p1.y <= bounds.y_max
        && p2.x >= bounds.x_min
        && p2.x <= bounds.x_max
        && p2.y >= bounds.y_min
        && p2.y <= bounds.y_max
    {
        return Some((p1, p2));
    }

    let dx = (p2.x - p1.x) as f64;
    let dy = (p2.y - p1.y) as f64;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    // Four `(p_k, q_k)` half-space inequalities: left, right, top, bottom.
    let checks = [
        (-dx, (p1.x - bounds.x_min) as f64),
        (dx, (bounds.x_max - p1.x) as f64),
        (-dy, (p1.y - bounds.y_min) as f64),
        (dy, (bounds.y_max - p1.y) as f64),
    ];

    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }

    let c1 = Point64 {
        x: (p1.x as f64 + t0 * dx).round() as i64,
        y: (p1.y as f64 + t0 * dy).round() as i64,
    };
    let c2 = Point64 {
        x: (p1.x as f64 + t1 * dx).round() as i64,
        y: (p1.y as f64 + t1 * dy).round() as i64,
    };
    Some((c1, c2))
}

/// Bounded image-space scan fallback for thick lines whose Bresenham brush stamping cost would
/// exceed a single canvas scan.
///
/// Stamping a disk brush along every centerline pixel of a clipped segment of length `L`
/// performs up to `O(L * thickness^2)` pixel writes (and expanding the clip box by `thickness / 2`
/// makes `L` itself scale with `thickness`, which would stall on thick 1080p lines or
/// `thickness = i32::MAX`). Scanning only the clamped segment bounding box within the canvas
/// bounds work strictly to `O(cols * rows)`, testing each pixel's exact squared distance to the
/// closest projected point on segment `pt1 -> pt2` against `(thickness / 2)^2`.
fn draw_thick_line_scan(mat: &mut Mat, pt1: Point, pt2: Point, thickness: i32, color: Scalar) {
    let r_pad = i64::from(thickness / 2).saturating_add(1);
    let cols = i64::from(mat.cols);
    let rows = i64::from(mat.rows);

    let x_min = i64::from(pt1.x)
        .min(i64::from(pt2.x))
        .saturating_sub(r_pad)
        .clamp(0, cols) as i32;
    let x_max = i64::from(pt1.x)
        .max(i64::from(pt2.x))
        .saturating_add(r_pad)
        .saturating_add(1)
        .clamp(0, cols) as i32;
    let y_min = i64::from(pt1.y)
        .min(i64::from(pt2.y))
        .saturating_sub(r_pad)
        .clamp(0, rows) as i32;
    let y_max = i64::from(pt1.y)
        .max(i64::from(pt2.y))
        .saturating_add(r_pad)
        .saturating_add(1)
        .clamp(0, rows) as i32;
    if x_min >= x_max || y_min >= y_max {
        return;
    }

    // Match `stamp_brush`'s half-pixel centering for even thicknesses (`2k`) so stroke width
    // remains consistent (`2k` pixels rather than `2k + 1`) across the Bresenham/scan boundary.
    let half_shift = if thickness % 2 == 0 { 0.5 } else { 0.0 };
    let ax = f64::from(pt1.x) + half_shift;
    let ay = f64::from(pt1.y) + half_shift;
    let dx = f64::from(pt2.x) + half_shift - ax;
    let dy = f64::from(pt2.y) + half_shift - ay;
    let len_sq = dx * dx + dy * dy;
    let radius = f64::from(thickness) * 0.5;
    let radius_sq = radius * radius;

    for y in y_min..y_max {
        let py = f64::from(y);
        for x in x_min..x_max {
            let px = f64::from(x);
            // Clamped orthogonal projection parameter `t ∈ [0, 1]` onto the segment.
            let t = if len_sq > 0.0 {
                (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = ax + t * dx;
            let cy = ay + t * dy;
            let dist_sq = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if dist_sq <= radius_sq {
                set_pixel(mat, x, y, color);
            }
        }
    }
}

/// Draw a line segment between `pt1` and `pt2` using Liang-Barsky clipping and Bresenham's
/// integer stepping algorithm with a circular brush.
///
/// Supports 1-channel grayscale and 3-channel BGR `U8` images. Safe no-op if `thickness <= 0`
/// or `mat` is not drawable; clips cleanly without panicking for out-of-bounds endpoints and
/// switches to a bounded `O(cols * rows)` canvas scan whenever brush stamping work would exceed
/// the canvas scan budget.
pub fn line(mat: &mut Mat, pt1: Point, pt2: Point, color: Scalar, thickness: i32) {
    if !is_drawable(mat) || thickness <= 0 {
        return;
    }

    let t64 = i64::from(thickness);
    // Guard against huge thickness inflating clip-box padding before Liang-Barsky clipping.
    let max_normal_thickness = (i64::from(mat.cols) + i64::from(mat.rows)) * 2;
    if t64 > max_normal_thickness {
        draw_thick_line_scan(mat, pt1, pt2, thickness, color);
        return;
    }

    // Expand clipping bounds by the brush radius (`thickness / 2 + 1`) so strokes whose
    // centerline passes just outside the canvas still paint their visible overlap.
    let pad = i64::from(thickness / 2) + 1;
    let bounds = Bounds64 {
        x_min: -pad,
        y_min: -pad,
        x_max: i64::from(mat.cols) - 1 + pad,
        y_max: i64::from(mat.rows) - 1 + pad,
    };

    let p1 = Point64 {
        x: i64::from(pt1.x),
        y: i64::from(pt1.y),
    };
    let p2 = Point64 {
        x: i64::from(pt2.x),
        y: i64::from(pt2.y),
    };

    let Some((c1, c2)) = clip_segment(p1, p2, bounds) else {
        return;
    };

    // Switch to bounded image-space scan whenever estimated Bresenham disk-stamping pixel writes
    // `O(L * thickness^2)` exceed full-canvas scan cost (avoiding billions of redundant writes
    // on thick high-resolution lines).
    let len_est = (c2.x - c1.x)
        .abs()
        .max((c2.y - c1.y).abs())
        .saturating_add(1);
    let canvas_budget = i64::from(mat.cols)
        .saturating_mul(i64::from(mat.rows))
        .saturating_mul(2);
    if t64 > 2 && len_est.saturating_mul(t64).saturating_mul(t64) > canvas_budget {
        draw_thick_line_scan(mat, pt1, pt2, thickness, color);
        return;
    }

    // Generalized all-octant integer Bresenham line algorithm:
    // `dx >= 0`, `dy <= 0`, unit step signs `sx, sy ∈ {-1, +1}`, and combined decision variable
    // `err = dx + dy`. Comparing `e2 = 2 * err` against `dy` and `dx` selects horizontal,
    // vertical, or diagonal steps using only exact integer additions.
    let dx = (c2.x - c1.x).abs();
    let dy = -(c2.y - c1.y).abs();
    let sx: i64 = if c1.x < c2.x { 1 } else { -1 };
    let sy: i64 = if c1.y < c2.y { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = c1.x;
    let mut y = c1.y;

    loop {
        stamp_brush(mat, x, y, thickness, color);
        if x == c2.x && y == c2.y {
            break;
        }
        let e2 = 2 * err;
        // `2 * err >= -|dy|`: advancing in `x` reduces residual vertical error.
        if e2 >= dy {
            if x == c2.x {
                break;
            }
            err += dy;
            x += sx;
        }
        // `2 * err <= |dx|`: advancing in `y` reduces residual horizontal error.
        if e2 <= dx {
            if y == c2.y {
                break;
            }
            err += dx;
            y += sy;
        }
    }
}

/// Fills a solid integer disk `dx^2 + dy^2 <= radius^2` via canvas-clamped scanline spans.
///
/// Clamping `py` to `[0, mat.rows - 1]` bounds work to `O(rows)` scanlines even for gigantic
/// radii (such as `i32::MAX`), while `u128` squared-distance arithmetic prevents overflow.
fn fill_disk(mat: &mut Mat, cx: i64, cy: i64, radius: i64, color: Scalar) {
    if radius < 0 {
        return;
    }
    let y_start = (cy - radius).max(0);
    let y_end = (cy + radius).min(i64::from(mat.rows) - 1);
    if y_start > y_end {
        return;
    }

    let r_sq = (radius as u128) * (radius as u128);
    let cx_i128 = i128::from(cx);
    let cols_i128 = i128::from(mat.cols);

    for py in y_start..=y_end {
        let dy = (py - cy).unsigned_abs() as u128;
        let dy_sq = dy * dy;
        if dy_sq > r_sq {
            continue;
        }
        let dx = (r_sq - dy_sq).isqrt() as i128;
        let x_start = (cx_i128 - dx).clamp(0, cols_i128) as i32;
        let x_end = (cx_i128 + dx + 1).clamp(0, cols_i128) as i32;
        if x_start < x_end {
            fill_hline(mat, x_start, x_end, py as i32, color);
        }
    }
}

/// Draws a 1-pixel circle outline using the integer midpoint circle algorithm with 8-way octant
/// symmetry.
///
/// ## Midpoint Stepping and 8-Way Symmetry
///
/// Only the first octant (`x >= y >= 0`, starting at `(radius, 0)`) is traced; each step emits
/// all 8 symmetric reflections `(cx ± x, cy ± y)` and `(cx ± y, cy ± x)`.
///
/// The integer decision variable `err` (initialized to `1 - radius`) tracks the sign of the
/// implicit circle function at the next midpoint `(x - 0.5, y + 1)`:
/// - Increment `y += 1`.
/// - If `err < 0`, the midpoint lies inside the circle, so `x` stays fixed and
///   `err += 2 * y + 1`.
/// - If `err >= 0`, the midpoint lies on or outside the circle, so `x -= 1` and
///   `err += 2 * (y - x) + 1`.
fn draw_circle_midpoint(mat: &mut Mat, cx: i64, cy: i64, radius: i64, color: Scalar) {
    let mut x = radius;
    let mut y = 0i64;
    let mut err = 1 - x;

    while x >= y {
        // 8-way octant symmetry around `(cx, cy)`.
        let pts = [
            (cx + x, cy + y),
            (cx + y, cy + x),
            (cx - y, cy + x),
            (cx - x, cy + y),
            (cx - x, cy - y),
            (cx - y, cy - x),
            (cx + y, cy - x),
            (cx + x, cy - y),
        ];
        for (px, py) in pts {
            set_pixel_i64(mat, px, py, color);
        }
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

/// Draws a thick circular ring (annulus) by scanline-filling pixels satisfying the distance
/// bounds `r_hole^2 < dx^2 + dy^2 <= r_outer^2` (where `r_hole = r_inner - 1`, covering
/// `r_inner^2 <= dx^2 + dy^2 <= r_outer^2` without diagonal pinholes).
///
/// When `r_hole < 0` (the stroke width consumes the entire interior), this collapses directly to
/// [`fill_disk`] of radius `r_outer`. Otherwise, for every visible row `py` clamped to
/// `[0, mat.rows - 1]`:
/// - If `dy^2 > r_hole^2`, the row lies entirely in the top/bottom cap and paints one continuous
///   horizontal span `[cx - dx_out, cx + dx_out]`.
/// - If `dy^2 <= r_hole^2`, the interior hole splits the row into two disjoint spans:
///   left arc `[cx - dx_out, cx - dx_hole)` and right arc `[cx + dx_hole + 1, cx + dx_out + 1)`.
///
/// All squared distances are evaluated in `u128` and row iteration is bounded by `O(rows)`,
/// avoiding both integer overflow and `O(radius)` stalls on extreme radii.
fn draw_circle_annulus(mat: &mut Mat, cx: i64, cy: i64, r_outer: i64, r_hole: i64, color: Scalar) {
    if r_hole < 0 {
        fill_disk(mat, cx, cy, r_outer, color);
        return;
    }

    let y_start = (cy - r_outer).max(0);
    let y_end = (cy + r_outer).min(i64::from(mat.rows) - 1);
    if y_start > y_end {
        return;
    }

    let r_out_sq = (r_outer as u128) * (r_outer as u128);
    let r_hole_sq = (r_hole as u128) * (r_hole as u128);
    let cx_i128 = i128::from(cx);
    let cols_i128 = i128::from(mat.cols);

    for py in y_start..=y_end {
        let dy = (py - cy).unsigned_abs() as u128;
        let dy_sq = dy * dy;
        if dy_sq > r_out_sq {
            continue;
        }
        let dx_out = (r_out_sq - dy_sq).isqrt() as i128;
        if dy_sq > r_hole_sq {
            // Top or bottom cap: no interior hole on this scanline.
            let x_start = (cx_i128 - dx_out).clamp(0, cols_i128) as i32;
            let x_end = (cx_i128 + dx_out + 1).clamp(0, cols_i128) as i32;
            if x_start < x_end {
                fill_hline(mat, x_start, x_end, py as i32, color);
            }
        } else {
            // Side arcs flanking the interior hole `|dx| <= dx_hole`.
            let dx_hole = (r_hole_sq - dy_sq).isqrt() as i128;
            let left_start = (cx_i128 - dx_out).clamp(0, cols_i128) as i32;
            let left_end = (cx_i128 - dx_hole).clamp(0, cols_i128) as i32;
            if left_start < left_end {
                fill_hline(mat, left_start, left_end, py as i32, color);
            }
            let right_start = (cx_i128 + dx_hole + 1).clamp(0, cols_i128) as i32;
            let right_end = (cx_i128 + dx_out + 1).clamp(0, cols_i128) as i32;
            if right_start < right_end {
                fill_hline(mat, right_start, right_end, py as i32, color);
            }
        }
    }
}

/// Draw a circle centered at `center` with the given `radius`.
///
/// - `thickness < 0`: draws a filled disk (OpenCV `FILLED = -1` convention) via bounded scanline
///   fills.
/// - `thickness == 0` or `radius < 0`: no-op.
/// - `thickness == 1`: draws a crisp 1-pixel ring via the 8-way midpoint circle algorithm (or
///   falls back to the bounded scanline annulus if `radius` greatly exceeds the canvas size).
/// - `thickness > 1`: draws an annulus of width `thickness` centered on `radius` spanning
///   `r_inner = radius - (thickness - 1) / 2` to `r_outer = radius + thickness / 2`.
pub fn circle(mat: &mut Mat, center: Point, radius: i32, color: Scalar, thickness: i32) {
    if !is_drawable(mat) || radius < 0 || thickness == 0 {
        return;
    }

    let cx = i64::from(center.x);
    let cy = i64::from(center.y);
    let r = i64::from(radius);

    if thickness < 0 {
        fill_disk(mat, cx, cy, r, color);
        return;
    }

    // Use the O(radius) midpoint stepper for normal 1-px circles, but switch to the O(rows)
    // scanline annulus when `r` dwarfs the canvas (e.g., `radius = i32::MAX`).
    let max_midpoint_radius = i64::from(mat.cols.max(mat.rows)) * 4;
    if thickness == 1 && r <= max_midpoint_radius {
        draw_circle_midpoint(mat, cx, cy, r, color);
        return;
    }

    // Centered annulus bounds: `r_inner <= d <= r_outer` implemented via exclusive `r_hole = r_inner - 1`.
    let r_outer = r + i64::from(thickness / 2);
    let r_inner = r - i64::from((thickness - 1) / 2);
    draw_circle_annulus(mat, cx, cy, r_outer, r_inner - 1, color);
}

/// Draw connected line segments through `pts` using [`line()`].
///
/// When `is_closed` is `true` and `pts.len() >= 2`, also connects the last point back to `pts[0]`.
/// Safe no-op if `mat` is not drawable, `thickness <= 0`, or fewer than two vertices are given.
pub fn polylines(mat: &mut Mat, pts: &[Point], is_closed: bool, color: Scalar, thickness: i32) {
    if !is_drawable(mat) || thickness <= 0 || pts.len() < 2 {
        return;
    }

    for pair in pts.windows(2) {
        line(mat, pair[0], pair[1], color, thickness);
    }
    if let (true, Some(&first), Some(&last)) = (is_closed, pts.first(), pts.last()) {
        line(mat, last, first, color, thickness);
    }
}

/// Render text onto `mat` using the lightweight built-in 5×7 printable ASCII bitmap font.
///
/// ## Baseline Alignment and Metrics
///
/// Following OpenCV's `putText` convention, `org` specifies the **bottom-left baseline** of
/// the first character. Each glyph is scaled by an integer pixel factor
/// `scale = round(font_scale * 2.0)` (clamped to `[1, max(cols, rows, 1)]`), occupying a
/// `5 * scale` by `7 * scale` bitmap cell with `1 * scale` horizontal spacing (`advance = 6 * scale`).
/// The top row of every glyph therefore starts at `base_y = org.y - 7 * scale`, aligning the
/// bottom edge of row 6 directly onto `org.y`.
///
/// Supports both 1-channel grayscale and 3-channel BGR `U8` images and works identically
/// across native and `wasm32` targets without requiring external font files. Non-ASCII or
/// control characters render as blank cells.
pub fn put_text(mat: &mut Mat, text: &str, org: Point, font_scale: f32, color: Scalar) {
    if !is_drawable(mat) || text.is_empty() || !font_scale.is_finite() || font_scale <= 0.0 {
        return;
    }

    // Cap integer pixel magnification to canvas extent to prevent runaway fills on huge scales.
    let max_scale = mat.cols.max(mat.rows).max(1) as f32;
    let scale = (font_scale * 2.0).round().clamp(1.0, max_scale) as i64;
    let cols = i64::from(mat.cols);
    let rows = i64::from(mat.rows);

    // Baseline alignment: place the 7-row glyph box directly above `org.y` (`base_y = org.y - 7 * scale`).
    let mut cursor_x = i64::from(org.x);
    let base_y = i64::from(org.y) - 7 * scale;
    let glyph_w = 5 * scale;
    let advance = 6 * scale;

    for ch in text.chars() {
        if cursor_x >= cols {
            break;
        }
        if cursor_x + glyph_w > 0 {
            let glyph = bitmap_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let py0 = base_y + (row_idx as i64) * scale;
                let y_start = py0.clamp(0, rows);
                let y_end = (py0 + scale).clamp(0, rows);
                if y_start >= y_end {
                    continue;
                }
                // Decode 5-bit MSB-first row: bit 4 is leftmost column (0), bit 0 is rightmost (4).
                for col_idx in 0..5i64 {
                    if (bits >> (4 - col_idx)) & 1 == 1 {
                        let px0 = cursor_x + col_idx * scale;
                        let x_start = px0.clamp(0, cols) as i32;
                        let x_end = (px0 + scale).clamp(0, cols) as i32;
                        if x_start < x_end {
                            for py in y_start..y_end {
                                fill_hline(mat, x_start, x_end, py as i32, color);
                            }
                        }
                    }
                }
            }
        }
        cursor_x = cursor_x.saturating_add(advance);
    }
}

/// Optional TrueType/OpenType font loaded from memory or disk (requires the `ttf-font` feature).
#[cfg(feature = "ttf-font")]
#[derive(Clone)]
pub struct Font {
    inner: std::sync::Arc<ab_glyph::FontVec>,
}

#[cfg(feature = "ttf-font")]
impl std::fmt::Debug for Font {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Font").finish_non_exhaustive()
    }
}

/// Maximum per-axis pixel dimension (8,192 px) permitted for a single outlined TTF glyph.
const MAX_GLYPH_RASTER_DIM: u64 = 8_192;

/// Maximum total pixel area (`16 Mi` pixels = `64 MiB` of `f32` rasterizer coverage storage)
/// permitted for a single outlined TTF glyph.
///
/// Prevents crafted TTF metrics or extreme `font_scale` values from triggering terabyte OOM
/// aborts or 32-bit/`wasm32` `usize` overflows inside `ab_glyph_rasterizer::Rasterizer::new`.
const MAX_GLYPH_RASTER_PIXELS: u64 = 16 * 1024 * 1024;

/// Validate vertical font metrics (`height_unscaled = ascender - descender` and `units_per_em`)
/// to reject degenerate or crafted TTFs whose tiny/zero/negative `height_unscaled` would explode
/// `ab_glyph`'s `scale / height_unscaled` factor into `inf`/`NaN` or gigantic glyph bounding boxes.
#[cfg_attr(not(feature = "ttf-font"), allow(dead_code))]
fn validate_font_metrics(
    height_unscaled: f32,
    units_per_em: Option<f32>,
) -> crate::error::Result<()> {
    if !height_unscaled.is_finite() || height_unscaled < 1.0 {
        return Err(crate::error::RustCvError::UnsupportedFormat(format!(
            "font has invalid vertical metrics (height_unscaled={height_unscaled})"
        )));
    }
    if let Some(upem) = units_per_em {
        if !upem.is_finite() || upem <= 0.0 || height_unscaled < upem * 0.1 {
            return Err(crate::error::RustCvError::UnsupportedFormat(format!(
                "font has degenerate vertical metrics (height_unscaled={height_unscaled}, units_per_em={upem})"
            )));
        }
    }
    Ok(())
}

/// Verify that an outlined glyph's pixel bounding box is finite, overlaps `[0, cols) × [0, rows)`,
/// and fits within [`MAX_GLYPH_RASTER_DIM`], [`MAX_GLYPH_RASTER_PIXELS`], and `isize::MAX` bytes
/// before invoking `ab_glyph::OutlinedGlyph::draw` (which allocates `vec![0.0f32; w * h + 4]`).
#[cfg_attr(not(feature = "ttf-font"), allow(dead_code))]
fn glyph_raster_bounds_safe(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    canvas_cols: i32,
    canvas_rows: i32,
) -> bool {
    if !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
        || max_x <= min_x
        || max_y <= min_y
        || max_x <= 0.0
        || min_x >= canvas_cols as f32
        || max_y <= 0.0
        || min_y >= canvas_rows as f32
    {
        return false;
    }

    let gw_f = max_x.ceil() - min_x.floor();
    let gh_f = max_y.ceil() - min_y.floor();
    if !gw_f.is_finite()
        || !gh_f.is_finite()
        || gw_f <= 0.0
        || gh_f <= 0.0
        || gw_f > MAX_GLYPH_RASTER_DIM as f32
        || gh_f > MAX_GLYPH_RASTER_DIM as f32
    {
        return false;
    }

    let gw = gw_f as u64;
    let gh = gh_f as u64;
    if gw == 0 || gh == 0 || gw > MAX_GLYPH_RASTER_DIM || gh > MAX_GLYPH_RASTER_DIM {
        return false;
    }

    let Some(pixels) = gw.checked_mul(gh) else {
        return false;
    };
    if pixels > MAX_GLYPH_RASTER_PIXELS {
        return false;
    }

    // `ab_glyph_rasterizer::Rasterizer::new(w, h)` allocates `vec![0.0f32; w * h + 4]`.
    pixels
        .checked_add(4)
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>() as u64))
        .is_some_and(|bytes| bytes <= isize::MAX as u64)
}

#[cfg(feature = "ttf-font")]
impl Font {
    /// Parse a TrueType/OpenType font from owned bytes.
    ///
    /// Validates vertical font metrics (`height_unscaled` and `units_per_em`) so degenerate or
    /// crafted fonts cannot trigger unbounded glyph rasterizer allocations during rendering.
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::UnsupportedFormat`] if `bytes` is not a valid TrueType/OpenType font
    /// or has degenerate vertical metrics.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        use ab_glyph::Font as _;

        let inner = ab_glyph::FontVec::try_from_vec(bytes).map_err(|_| {
            RustCvError::UnsupportedFormat(
                "failed to parse TrueType/OpenType font bytes".to_string(),
            )
        })?;
        validate_font_metrics(inner.height_unscaled(), inner.units_per_em())?;
        Ok(Self {
            inner: std::sync::Arc::new(inner),
        })
    }

    /// Load a TrueType/OpenType font from a file on disk.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if reading `path` fails, or [`RustCvError::UnsupportedFormat`] if the
    /// file contents cannot be parsed as a TrueType/OpenType font.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(bytes)
    }
}

/// Render anti-aliased text onto `mat` using a user-supplied TrueType/OpenType [`Font`].
///
/// Anchors the text baseline at `org` with pixel height `font_scale * 20.0` (clamped to
/// `4 * max(cols, rows, 1)`). Supports both 1-channel grayscale and 3-channel BGR `U8` images,
/// compositing each glyph coverage sample `alpha ∈ [0.0, 1.0]` onto the opaque destination via
/// Porter-Duff source-over alpha blending:
///
/// `out = round(fg * alpha + bg * (1 - alpha))`
#[cfg(feature = "ttf-font")]
pub fn put_text_with_font(
    mat: &mut Mat,
    text: &str,
    org: Point,
    font_scale: f32,
    color: Scalar,
    font: &Font,
) {
    use ab_glyph::{Font as _, PxScale, ScaleFont as _};

    if !is_drawable(mat) || text.is_empty() || !font_scale.is_finite() || font_scale <= 0.0 {
        return;
    }

    // Clamp rasterized pixel height relative to canvas size and `MAX_GLYPH_RASTER_DIM`
    // to prevent excessive glyph rasterizer allocations on very large canvases.
    let max_px = ((mat.cols.max(mat.rows).max(1) as f32) * 4.0).min(MAX_GLYPH_RASTER_DIM as f32);
    let scale = PxScale::from((font_scale * 20.0).min(max_px));
    let scaled_font = font.inner.as_scaled(scale);
    let cols = mat.cols;
    let rows = mat.rows;
    let step = mat.step;
    let channels = mat.channels as usize;

    let mut caret_x = org.x as f32;
    let baseline_y = org.y as f32;
    let mut prev_glyph: Option<ab_glyph::GlyphId> = None;

    for ch in text.chars() {
        if ch.is_control() {
            continue;
        }
        if !caret_x.is_finite() {
            break;
        }
        let glyph_id = scaled_font.glyph_id(ch);
        if let Some(prev) = prev_glyph {
            caret_x += scaled_font.kern(prev, glyph_id);
        }
        let advance = scaled_font.h_advance(glyph_id);
        if !caret_x.is_finite() || !advance.is_finite() {
            break;
        }
        // Conservative right-edge early exit when advancing rightward well past the canvas,
        // avoiding unnecessary outline heap allocations on long off-screen strings.
        if advance >= 0.0 && caret_x > (cols as f32) + max_px {
            break;
        }
        let glyph = glyph_id.with_scale_and_position(scale, ab_glyph::point(caret_x, baseline_y));
        caret_x += advance;
        prev_glyph = Some(glyph_id);

        if let Some(outlined) = font.inner.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            if !glyph_raster_bounds_safe(
                bounds.min.x,
                bounds.min.y,
                bounds.max.x,
                bounds.max.y,
                cols,
                rows,
            ) {
                continue;
            }
            let base_x = bounds.min.x.floor() as i64;
            let base_y = bounds.min.y.floor() as i64;

            outlined.draw(|x, y, v| {
                // Skip non-positive or NaN coverage values cleanly; cap upper bound at 1.0.
                if v.is_nan() || v <= 0.0 {
                    return;
                }
                let alpha = v.min(1.0);
                let px = base_x + i64::from(x);
                let py = base_y + i64::from(y);
                if px < 0 || px >= i64::from(cols) || py < 0 || py >= i64::from(rows) {
                    return;
                }
                let Some(idx) = (py as usize)
                    .checked_mul(step)
                    .and_then(|row_off| (px as usize).checked_mul(channels)?.checked_add(row_off))
                else {
                    return;
                };
                // Porter-Duff source-over compositing onto an opaque destination (`alpha_bg = 1`):
                // `out = fg * alpha + bg * (1 - alpha)`, rounded to nearest `u8`.
                let inv_alpha = 1.0 - alpha;
                match channels {
                    1 => {
                        if let Some(dst) = mat.data.get_mut(idx) {
                            let blended = (f32::from(color.v0) * alpha
                                + f32::from(*dst) * inv_alpha)
                                .round()
                                .clamp(0.0, 255.0);
                            *dst = blended as u8;
                        }
                    }
                    3 => {
                        if let Some(dst) = idx
                            .checked_add(3)
                            .and_then(|end| mat.data.get_mut(idx..end))
                        {
                            dst[0] = (f32::from(color.v0) * alpha + f32::from(dst[0]) * inv_alpha)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            dst[1] = (f32::from(color.v1) * alpha + f32::from(dst[1]) * inv_alpha)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            dst[2] = (f32::from(color.v2) * alpha + f32::from(dst[2]) * inv_alpha)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        }
                    }
                    _ => {}
                }
            });
        }
    }
}

/// Complete 5×7 bitmap glyph table for printable ASCII characters `32..=126` (`' '` through `'~'`).
///
/// ## Bit-Packing Layout
///
/// Each entry holds 7 row bytes from top (`row 0`) to bottom (`row 6`). Within every row byte,
/// the 5 horizontal pixels occupy bits `4..=0` in **MSB-first** order (`bit 4` = leftmost column
/// `0x10`, `bit 0` = rightmost column `0x01`); upper bits `7..=5` are always `0`.
const BITMAP_5X7_ASCII: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 32 ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // 33 '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // 34 '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // 35 '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // 36 '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // 37 '%'
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // 38 '&'
    [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // 39 '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // 40 '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // 41 ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // 42 '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // 43 '+'
    [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08], // 44 ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // 45 '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C], // 46 '.'
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00], // 47 '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // 48 '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // 49 '1'
    [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F], // 50 '2'
    [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E], // 51 '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // 52 '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // 53 '5'
    [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E], // 54 '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 55 '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // 56 '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // 57 '9'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00], // 58 ':'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08], // 59 ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // 60 '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // 61 '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // 62 '>'
    [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04], // 63 '?'
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // 64 '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 65 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 66 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 67 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 68 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 69 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 70 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 71 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 72 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 73 'I'
    [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C], // 74 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 75 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 76 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 77 'M'
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // 78 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 79 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 80 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 81 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 82 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 83 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 84 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 85 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 86 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // 87 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 88 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 89 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 90 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // 91 '['
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00], // 92 '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // 93 ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // 94 '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // 95 '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // 96 '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 97 'a'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // 98 'b'
    [0x00, 0x00, 0x0F, 0x10, 0x10, 0x10, 0x0F], // 99 'c'
    [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F], // 100 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 101 'e'
    [0x06, 0x09, 0x08, 0x1E, 0x08, 0x08, 0x08], // 102 'f'
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 103 'g'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11], // 104 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 105 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 106 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 107 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 108 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15], // 109 'm'
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11], // 110 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 111 'o'
    [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10], // 112 'p'
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01], // 113 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 114 'r'
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // 115 's'
    [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06], // 116 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 117 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 118 'v'
    [0x00, 0x00, 0x11, 0x15, 0x15, 0x15, 0x0A], // 119 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 120 'x'
    [0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 121 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 122 'z'
    [0x06, 0x08, 0x08, 0x10, 0x08, 0x08, 0x06], // 123 '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 124 '|'
    [0x0C, 0x02, 0x02, 0x01, 0x02, 0x02, 0x0C], // 125 '}'
    [0x00, 0x00, 0x0D, 0x12, 0x00, 0x00, 0x00], // 126 '~'
];

/// Looks up the 5×7 MSB-first bitmap rows for printable ASCII `32..=126`, returning a blank
/// glyph (`[0x00; 7]`) for control or non-ASCII code points.
fn bitmap_5x7(c: char) -> [u8; 7] {
    let code = c as u32;
    if (32..=126).contains(&code) {
        BITMAP_5X7_ASCII[(code - 32) as usize]
    } else {
        [0x00; 7]
    }
}

// Public-API drawing tests live in `rustcv/tests/drawing_unit.rs`; only private-helper tests remain here.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmap_5x7_covers_printable_ascii() {
        for code in 33u8..=126 {
            let glyph = bitmap_5x7(code as char);
            assert!(
                glyph.iter().any(|&row| row != 0),
                "printable ASCII {} ('{}') has empty glyph",
                code,
                code as char
            );
        }
        assert_eq!(bitmap_5x7(' '), [0x00; 7]);
        assert_eq!(bitmap_5x7('\n'), [0x00; 7]);
        assert_ne!(bitmap_5x7('a'), bitmap_5x7('A'));
        assert_ne!(bitmap_5x7('g'), bitmap_5x7('G'));
    }

    #[test]
    fn set_pixel_ignores_chw_matrices() {
        let color = Scalar::new(255, 128, 64);
        for channels in [1u8, 3u8] {
            let mut chw =
                Mat::try_new_with_layout(8, 8, channels, ElementType::U8, TensorLayout::Chw)
                    .unwrap();
            chw.data.fill(0x5A);
            let before = chw.data.clone();
            set_pixel(&mut chw, 3, 3, color);
            assert_eq!(chw.data, before);
        }
    }

    #[test]
    fn validate_font_metrics_rejects_degenerate_and_crafted_heights() {
        use crate::error::RustCvError;

        for bad_h in [
            0.0f32,
            -100.0,
            0.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(
                matches!(
                    validate_font_metrics(bad_h, Some(1000.0)),
                    Err(RustCvError::UnsupportedFormat(_))
                ),
                "expected rejection for height_unscaled={bad_h}"
            );
        }
        // Crafted TTF: ascender=1, descender=0 with units_per_em=1000 (ratio 0.001 < 0.1).
        assert!(matches!(
            validate_font_metrics(1.0, Some(1000.0)),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            validate_font_metrics(100.0, Some(0.0)),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        // Normal fonts pass cleanly.
        assert!(validate_font_metrics(1200.0, Some(1000.0)).is_ok());
        assert!(validate_font_metrics(2048.0, Some(2048.0)).is_ok());
        assert!(validate_font_metrics(1000.0, None).is_ok());
    }

    #[test]
    fn glyph_raster_bounds_safe_caps_huge_and_non_finite_glyphs() {
        // Normal visible glyph passes.
        assert!(glyph_raster_bounds_safe(10.2, 20.5, 30.8, 50.1, 640, 480));
        // Exact max area (4096 x 4096 = 16 Mi pixels) passes.
        assert!(glyph_raster_bounds_safe(0.0, 0.0, 4096.0, 4096.0, 64, 64));

        // Non-finite or inverted or off-screen rejected.
        assert!(!glyph_raster_bounds_safe(f32::NAN, 0.0, 10.0, 10.0, 64, 64));
        assert!(!glyph_raster_bounds_safe(
            0.0,
            0.0,
            f32::INFINITY,
            10.0,
            64,
            64
        ));
        assert!(!glyph_raster_bounds_safe(10.0, 0.0, 5.0, 10.0, 64, 64));
        assert!(!glyph_raster_bounds_safe(64.0, 0.0, 80.0, 10.0, 64, 64));
        assert!(!glyph_raster_bounds_safe(-20.0, 0.0, 0.0, 10.0, 64, 64));

        // Crafted 655,340 x 655,340 glyph overlapping a 64x64 canvas (1.72 TB OOM) rejected.
        assert!(!glyph_raster_bounds_safe(
            0.0, 0.0, 655_340.0, 655_340.0, 64, 64
        ));
        // Exceeds per-axis dim cap (8193 x 10) rejected.
        assert!(!glyph_raster_bounds_safe(0.0, 0.0, 8193.0, 10.0, 64, 64));
        // Exceeds total pixel cap (8192 x 8192 = 67M > 16M) rejected.
        assert!(!glyph_raster_bounds_safe(0.0, 0.0, 8192.0, 8192.0, 64, 64));
    }
}
