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
/// interleaved ([`TensorLayout::Hwc`]) image.
#[inline]
fn is_drawable(mat: &Mat) -> bool {
    !mat.is_empty()
        && mat.layout == TensorLayout::Hwc
        && mat.elem_type == ElementType::U8
        && matches!(mat.channels, 1 | 3)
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

#[cfg(feature = "ttf-font")]
impl Font {
    /// Parse a TrueType/OpenType font from owned bytes.
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::UnsupportedFormat`] if `bytes` is not a valid TrueType/OpenType font.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let inner = ab_glyph::FontVec::try_from_vec(bytes).map_err(|_| {
            RustCvError::UnsupportedFormat(
                "failed to parse TrueType/OpenType font bytes".to_string(),
            )
        })?;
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

    // Clamp rasterized pixel height relative to canvas size to prevent excessive glyph buffers.
    let max_px = (mat.cols.max(mat.rows).max(1) as f32) * 4.0;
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
        let glyph = glyph_id.with_scale_and_position(scale, ab_glyph::point(caret_x, baseline_y));
        caret_x += scaled_font.h_advance(glyph_id);
        prev_glyph = Some(glyph_id);

        if let Some(outlined) = font.inner.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            if !bounds.min.x.is_finite()
                || !bounds.min.y.is_finite()
                || !bounds.max.x.is_finite()
                || !bounds.max.y.is_finite()
                || bounds.max.x <= 0.0
                || bounds.min.x >= cols as f32
                || bounds.max.y <= 0.0
                || bounds.min.y >= rows as f32
            {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn gray_px(mat: &Mat, r: i32, c: i32) -> u8 {
        mat.row_bytes(r)[c as usize]
    }

    #[test]
    fn rectangle_stroked_and_filled_bgr_and_gray() {
        let color = Scalar::new(10, 20, 30);

        // Stroked 3ch rectangle
        let mut bgr = Mat::try_new(10, 10, 3).unwrap();
        rectangle(&mut bgr, Rect::new(2, 2, 5, 5), color, 1);
        assert_eq!(bgr.at_bgr(2, 2), Some([10, 20, 30]));
        assert_eq!(bgr.at_bgr(6, 6), Some([10, 20, 30]));
        assert_eq!(bgr.at_bgr(4, 4), Some([0, 0, 0])); // hollow interior
        assert_eq!(bgr.at_bgr(1, 2), Some([0, 0, 0])); // outside

        // Filled 3ch rectangle (thickness = -1)
        let mut bgr_fill = Mat::try_new(10, 10, 3).unwrap();
        rectangle(&mut bgr_fill, Rect::new(2, 3, 4, 3), color, -1);
        for y in 0..10 {
            for x in 0..10 {
                let expected = if (2..6).contains(&x) && (3..6).contains(&y) {
                    [10, 20, 30]
                } else {
                    [0, 0, 0]
                };
                assert_eq!(bgr_fill.at_bgr(y, x), Some(expected));
            }
        }

        // 1ch grayscale filled & stroked
        let mut gray = Mat::try_new(8, 8, 1).unwrap();
        rectangle(&mut gray, Rect::new(1, 1, 5, 5), Scalar::all(200), 1);
        assert_eq!(gray_px(&gray, 1, 1), 200);
        assert_eq!(gray_px(&gray, 3, 3), 0);
        rectangle(&mut gray, Rect::new(2, 2, 3, 3), Scalar::all(128), -1);
        assert_eq!(gray_px(&gray, 3, 3), 128);

        // thickness == 0 is a no-op
        let mut zero = Mat::try_new(6, 6, 1).unwrap();
        rectangle(&mut zero, Rect::new(1, 1, 4, 4), Scalar::all(255), 0);
        assert!(zero.data.iter().all(|&b| b == 0));
    }

    #[test]
    fn line_horizontal_vertical_diagonal_and_thick() {
        let mut gray = Mat::try_new(12, 12, 1).unwrap();

        // Horizontal
        line(
            &mut gray,
            Point::new(1, 2),
            Point::new(8, 2),
            Scalar::all(100),
            1,
        );
        for x in 1..=8 {
            assert_eq!(gray_px(&gray, 2, x), 100);
        }
        assert_eq!(gray_px(&gray, 2, 0), 0);
        assert_eq!(gray_px(&gray, 2, 9), 0);

        // Vertical
        line(
            &mut gray,
            Point::new(10, 1),
            Point::new(10, 9),
            Scalar::all(150),
            1,
        );
        for y in 1..=9 {
            assert_eq!(gray_px(&gray, y, 10), 150);
        }

        // Diagonal
        let mut bgr = Mat::try_new(10, 10, 3).unwrap();
        line(
            &mut bgr,
            Point::new(1, 1),
            Point::new(7, 7),
            Scalar::new(5, 6, 7),
            1,
        );
        for i in 1..=7 {
            assert_eq!(bgr.at_bgr(i, i), Some([5, 6, 7]));
        }
        assert_eq!(bgr.at_bgr(1, 2), Some([0, 0, 0]));

        // Thick line widens stroke around centerline
        let mut thick = Mat::try_new(11, 11, 1).unwrap();
        line(
            &mut thick,
            Point::new(2, 5),
            Point::new(8, 5),
            Scalar::all(255),
            3,
        );
        assert_eq!(gray_px(&thick, 4, 5), 255);
        assert_eq!(gray_px(&thick, 5, 5), 255);
        assert_eq!(gray_px(&thick, 6, 5), 255);
        assert_eq!(gray_px(&thick, 3, 5), 0);

        // Moderately thick long line switches to bounded canvas scan (L * t^2 > 2 * cols * rows)
        // and renders exact capsule geometry without redundant brush-stamping blowup.
        let mut large_thick = Mat::try_new(200, 200, 1).unwrap();
        line(
            &mut large_thick,
            Point::new(20, 100),
            Point::new(180, 100),
            Scalar::all(222),
            41,
        );
        assert_eq!(gray_px(&large_thick, 100, 100), 222);
        assert_eq!(gray_px(&large_thick, 80, 100), 222); // dy = -20 <= 20.5
        assert_eq!(gray_px(&large_thick, 120, 100), 222); // dy = +20 <= 20.5
        assert_eq!(gray_px(&large_thick, 79, 100), 0); // dy = -21 > 20.5
        assert_eq!(gray_px(&large_thick, 121, 100), 0); // dy = +21 > 20.5
        assert_eq!(gray_px(&large_thick, 0, 0), 0);
    }

    #[test]
    fn circle_filled_and_stroked_gray_and_bgr() {
        // Filled circle (1ch)
        let mut filled = Mat::try_new(21, 21, 1).unwrap();
        circle(&mut filled, Point::new(10, 10), 5, Scalar::all(200), -1);
        assert_eq!(gray_px(&filled, 10, 10), 200);
        assert_eq!(gray_px(&filled, 10, 15), 200);
        assert_eq!(gray_px(&filled, 10, 5), 200);
        assert_eq!(gray_px(&filled, 15, 10), 200);
        assert_eq!(gray_px(&filled, 5, 10), 200);
        assert_eq!(gray_px(&filled, 10, 16), 0);
        assert_eq!(gray_px(&filled, 14, 14), 0); // 4^2 + 4^2 = 32 > 25

        // Stroked 1px circle (3ch)
        let mut ring = Mat::try_new(21, 21, 3).unwrap();
        let c = Scalar::new(1, 2, 3);
        circle(&mut ring, Point::new(10, 10), 5, c, 1);
        assert_eq!(ring.at_bgr(10, 10), Some([0, 0, 0])); // hollow center
        assert_eq!(ring.at_bgr(10, 15), Some([1, 2, 3]));
        assert_eq!(ring.at_bgr(10, 5), Some([1, 2, 3]));
        assert_eq!(ring.at_bgr(15, 10), Some([1, 2, 3]));
        assert_eq!(ring.at_bgr(5, 10), Some([1, 2, 3]));
        assert_eq!(ring.at_bgr(10, 16), Some([0, 0, 0]));

        // Thick stroked ring (thickness = 3)
        let mut thick_ring = Mat::try_new(25, 25, 1).unwrap();
        circle(&mut thick_ring, Point::new(12, 12), 6, Scalar::all(255), 3);
        assert_eq!(gray_px(&thick_ring, 12, 12), 0); // hollow center
        assert_eq!(gray_px(&thick_ring, 12, 17), 255); // d = 5
        assert_eq!(gray_px(&thick_ring, 12, 18), 255); // d = 6
        assert_eq!(gray_px(&thick_ring, 12, 19), 255); // d = 7
        assert_eq!(gray_px(&thick_ring, 12, 20), 0); // d = 8
    }

    #[test]
    fn polylines_open_and_closed() {
        let pts = [Point::new(2, 2), Point::new(8, 2), Point::new(8, 8)];

        // Open polyline: top edge and right edge drawn, diagonal (8,8)->(2,2) NOT drawn.
        let mut open = Mat::try_new(11, 11, 1).unwrap();
        polylines(&mut open, &pts, false, Scalar::all(180), 1);
        assert_eq!(gray_px(&open, 2, 5), 180);
        assert_eq!(gray_px(&open, 5, 8), 180);
        assert_eq!(gray_px(&open, 5, 5), 0);

        // Closed polyline: also draws closing segment (8,8)->(2,2) through (5,5).
        let mut closed = Mat::try_new(11, 11, 1).unwrap();
        polylines(&mut closed, &pts, true, Scalar::all(180), 1);
        assert_eq!(gray_px(&closed, 2, 5), 180);
        assert_eq!(gray_px(&closed, 5, 8), 180);
        assert_eq!(gray_px(&closed, 5, 5), 180);
    }

    #[test]
    fn put_text_full_ascii_bgr_and_gray() {
        // Every non-space printable ASCII glyph 33..=126 must contain at least one lit pixel.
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

        // Lowercase and uppercase produce distinct glyphs.
        assert_ne!(bitmap_5x7('a'), bitmap_5x7('A'));
        assert_ne!(bitmap_5x7('g'), bitmap_5x7('G'));

        // Render mixed-case + symbols on 3ch BGR
        let mut bgr = Mat::try_new(30, 120, 3).unwrap();
        put_text(
            &mut bgr,
            "RustCV v0.3!",
            Point::new(4, 20),
            0.5,
            Scalar::new(10, 200, 50),
        );
        let lit_bgr = bgr
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| **px == [10, 200, 50])
            .count();
        assert!(lit_bgr > 50);

        // Render on 1ch grayscale
        let mut gray = Mat::try_new(30, 120, 1).unwrap();
        put_text(
            &mut gray,
            "hello_123?",
            Point::new(4, 20),
            1.0,
            Scalar::all(240),
        );
        let lit_gray = gray.data.iter().filter(|&&b| b == 240).count();
        assert!(lit_gray > 100);
    }

    #[test]
    fn out_of_bounds_huge_thickness_and_non_drawable_never_panic() {
        let mut bgr = Mat::try_new(16, 16, 3).unwrap();
        let c = Scalar::new(255, 128, 64);

        // Extreme coordinates and huge thickness must clip cleanly without panic or hang.
        rectangle(&mut bgr, Rect::new(-100, -100, 50, 50), c, 3);
        assert!(bgr.data.iter().all(|&b| b == 0));

        // Partial off-screen stroked rect draws visible right/bottom edges, not fake edges at x=0/y=0.
        rectangle(&mut bgr, Rect::new(-5, -5, 10, 10), c, 1);
        assert_eq!(bgr.at_bgr(0, 0), Some([0, 0, 0]));
        assert_eq!(bgr.at_bgr(4, 4), Some([255, 128, 64]));
        assert_eq!(bgr.at_bgr(4, 0), Some([255, 128, 64]));
        assert_eq!(bgr.at_bgr(0, 4), Some([255, 128, 64]));

        rectangle(&mut bgr, Rect::new(0, 0, 10, 10), c, i32::MAX);
        rectangle(
            &mut bgr,
            Rect::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX),
            c,
            -1,
        );

        line(
            &mut bgr,
            Point::new(-1000, -1000),
            Point::new(-500, -500),
            c,
            1,
        );
        line(
            &mut bgr,
            Point::new(i32::MIN, 8),
            Point::new(i32::MAX, 8),
            c,
            1,
        );
        line(
            &mut bgr,
            Point::new(-1000, 8),
            Point::new(1000, 8),
            c,
            i32::MAX,
        );

        circle(&mut bgr, Point::new(-100, -100), 10, c, -1);
        circle(&mut bgr, Point::new(8, 8), i32::MAX, c, 1);
        circle(&mut bgr, Point::new(8, 8), 5, c, i32::MAX);
        circle(&mut bgr, Point::new(8, 8), -5, c, -1);

        polylines(&mut bgr, &[], true, c, 1);
        polylines(&mut bgr, &[Point::new(5, 5)], true, c, 1);

        put_text(&mut bgr, "clip!", Point::new(-50, -50), 1.0, c);
        put_text(&mut bgr, "huge", Point::new(0, 10), 1e12, c);
        put_text(&mut bgr, "nan", Point::new(0, 10), f32::NAN, c);
        put_text(&mut bgr, "neg", Point::new(0, 10), -2.0, c);

        // Empty and non-U8 Mats are safe no-ops.
        let mut empty = Mat::empty();
        rectangle(&mut empty, Rect::new(0, 0, 5, 5), c, -1);
        line(&mut empty, Point::new(0, 0), Point::new(5, 5), c, 1);
        circle(&mut empty, Point::new(2, 2), 2, c, -1);
        put_text(&mut empty, "hi", Point::new(0, 5), 1.0, c);

        let mut f32_mat = Mat::try_new_with_type(8, 8, 3, ElementType::F32).unwrap();
        rectangle(&mut f32_mat, Rect::new(0, 0, 4, 4), c, -1);
        assert!(f32_mat.data.iter().all(|&b| b == 0));
    }

    #[cfg(feature = "ttf-font")]
    #[test]
    fn ttf_font_rejects_invalid_bytes_and_missing_file() {
        assert!(Font::from_bytes(vec![0, 1, 2, 3]).is_err());
        assert!(Font::from_file("/nonexistent/path/to/font.ttf").is_err());
    }

    #[test]
    fn drawing_on_strided_mats_preserves_trailing_padding_bytes() {
        const SENTINEL: u8 = 0xA5;

        fn make_strided_canvas(rows: i32, cols: i32, step: usize, channels: u8) -> Mat {
            let raw = vec![SENTINEL; (rows as usize) * step];
            let mut mat =
                Mat::from_raw_parts(raw, rows, cols, step, channels, ElementType::U8).unwrap();
            assert!(!mat.is_continuous());
            for r in 0..rows {
                mat.row_bytes_mut(r).fill(0);
            }
            mat
        }

        fn assert_padding_intact(mat: &Mat) {
            let row_w = mat.row_byte_width();
            assert!(mat.step > row_w);
            for r in 0..mat.rows {
                let start = (r as usize) * mat.step + row_w;
                let end = (r as usize + 1) * mat.step;
                let pad = &mat.data[start..end];
                assert!(
                    pad.iter().all(|&b| b == SENTINEL),
                    "trailing padding corrupted on row {r} ({}ch): {pad:?}",
                    mat.channels
                );
            }
        }

        fn assert_px(mat: &Mat, r: i32, c: i32, expected: Scalar) {
            match mat.channels {
                1 => assert_eq!(gray_px(mat, r, c), expected.v0, "1ch pixel ({r}, {c})"),
                3 => assert_eq!(
                    mat.at_bgr(r, c),
                    Some([expected.v0, expected.v1, expected.v2]),
                    "3ch pixel ({r}, {c})"
                ),
                other => panic!("unexpected channels: {other}"),
            }
        }

        let zero = Scalar::all(0);
        let c_rect_fill = Scalar::new(10, 20, 30);
        let c_rect_stroke = Scalar::new(40, 50, 60);
        let c_line_diag = Scalar::new(70, 80, 90);
        let c_line_thick = Scalar::new(100, 110, 120);
        let c_circ_fill = Scalar::new(130, 140, 150);
        let c_circ_stroke = Scalar::new(160, 170, 180);
        let c_poly = Scalar::new(190, 200, 210);
        let c_text = Scalar::new(220, 230, 240);

        for (channels, step) in [(1u8, 32usize), (3u8, 80usize)] {
            let mut mat = make_strided_canvas(24, 24, step, channels);
            assert_padding_intact(&mat);

            // Filled rectangle: x in [1, 6), y in [1, 5).
            rectangle(&mut mat, Rect::new(1, 1, 5, 4), c_rect_fill, -1);
            assert_px(&mat, 2, 3, c_rect_fill);
            assert_px(&mat, 0, 0, zero);
            assert_padding_intact(&mat);

            // Stroked rectangle flush with the rightmost column (x = 23).
            rectangle(&mut mat, Rect::new(18, 1, 6, 5), c_rect_stroke, 1);
            assert_px(&mat, 1, 23, c_rect_stroke);
            assert_px(&mat, 5, 18, c_rect_stroke);
            assert_px(&mat, 3, 20, zero);
            assert_padding_intact(&mat);

            // Diagonal 1px line and thick line extending to the right boundary.
            line(
                &mut mat,
                Point::new(1, 8),
                Point::new(6, 13),
                c_line_diag,
                1,
            );
            assert_px(&mat, 8, 1, c_line_diag);
            assert_px(&mat, 10, 3, c_line_diag);
            assert_px(&mat, 13, 6, c_line_diag);

            line(
                &mut mat,
                Point::new(16, 9),
                Point::new(23, 9),
                c_line_thick,
                3,
            );
            assert_px(&mat, 8, 23, c_line_thick);
            assert_px(&mat, 9, 23, c_line_thick);
            assert_px(&mat, 10, 23, c_line_thick);
            assert_padding_intact(&mat);

            // Filled circle and stroked circle touching the right and bottom borders.
            circle(&mut mat, Point::new(4, 19), 3, c_circ_fill, -1);
            assert_px(&mat, 19, 4, c_circ_fill);
            assert_px(&mat, 19, 1, c_circ_fill);
            assert_px(&mat, 16, 4, c_circ_fill);

            circle(&mut mat, Point::new(19, 19), 4, c_circ_stroke, 1);
            assert_px(&mat, 19, 19, zero);
            assert_px(&mat, 19, 23, c_circ_stroke);
            assert_px(&mat, 23, 19, c_circ_stroke);
            assert_px(&mat, 15, 19, c_circ_stroke);
            assert_padding_intact(&mat);

            // Closed polyline triangle: top, right, and closing diagonal through (12, 4).
            let tri = [Point::new(9, 1), Point::new(15, 1), Point::new(15, 7)];
            polylines(&mut mat, &tri, true, c_poly, 1);
            assert_px(&mat, 1, 12, c_poly);
            assert_px(&mat, 4, 15, c_poly);
            assert_px(&mat, 4, 12, c_poly);
            assert_padding_intact(&mat);

            // Bitmap text: 'A' at baseline (9, 18), scale = 1 -> rows 11..18, cols 9..14.
            put_text(&mut mat, "A", Point::new(9, 18), 0.5, c_text);
            assert_px(&mat, 11, 11, c_text);
            assert_px(&mat, 14, 9, c_text);
            assert_px(&mat, 14, 13, c_text);
            assert_px(&mat, 17, 11, zero);
            assert_padding_intact(&mat);

            // Clip text across the right boundary to confirm padding stays untouched.
            put_text(&mut mat, "Z", Point::new(22, 18), 0.5, c_text);
            assert_px(&mat, 11, 22, c_text);
            assert_px(&mat, 11, 23, c_text);
            assert_padding_intact(&mat);
        }
    }

    #[test]
    fn line_steep_reverse_and_1x1_canvas() {
        let color = Scalar::all(200);
        let segments = [
            (Point::new(2, 1), Point::new(5, 11)), // steep positive (|dy| > |dx|)
            (Point::new(1, 9), Point::new(11, 4)), // shallow negative slope
            (Point::new(8, 1), Point::new(5, 11)), // steep negative slope (|dy| > |dx|)
            (Point::new(11, 10), Point::new(2, 3)), // right-to-left and bottom-to-top
            (Point::new(10, 6), Point::new(2, 6)), // pure right-to-left
            (Point::new(6, 11), Point::new(6, 1)), // pure bottom-to-top
        ];

        for (a, b) in segments {
            let mut fwd = Mat::try_new(14, 14, 1).unwrap();
            let mut rev = Mat::try_new(14, 14, 1).unwrap();
            line(&mut fwd, a, b, color, 1);
            line(&mut rev, b, a, color, 1);

            // Both endpoints must be lit in both traversal directions.
            assert_eq!(
                gray_px(&fwd, a.y, a.x),
                200,
                "fwd start missing for {a:?}->{b:?}"
            );
            assert_eq!(
                gray_px(&fwd, b.y, b.x),
                200,
                "fwd end missing for {a:?}->{b:?}"
            );
            assert_eq!(
                gray_px(&rev, a.y, a.x),
                200,
                "rev end missing for {b:?}->{a:?}"
            );
            assert_eq!(
                gray_px(&rev, b.y, b.x),
                200,
                "rev start missing for {b:?}->{a:?}"
            );

            // 1px Bresenham draws exactly max(|dx|, |dy|) + 1 pixels inside the segment's AABB.
            let expected_count = ((b.x - a.x).abs().max((b.y - a.y).abs()) + 1) as usize;
            let fwd_count = fwd.data.iter().filter(|&&v| v == 200).count();
            let rev_count = rev.data.iter().filter(|&&v| v == 200).count();
            assert_eq!(fwd_count, expected_count, "fwd count for {a:?}->{b:?}");
            assert_eq!(rev_count, expected_count, "rev count for {b:?}->{a:?}");

            let x_min = a.x.min(b.x);
            let x_max = a.x.max(b.x);
            let y_min = a.y.min(b.y);
            let y_max = a.y.max(b.y);
            for y in 0..14 {
                for x in 0..14 {
                    if !(x_min..=x_max).contains(&x) || !(y_min..=y_max).contains(&y) {
                        assert_eq!(gray_px(&fwd, y, x), 0);
                        assert_eq!(gray_px(&rev, y, x), 0);
                    }
                }
            }

            // Axis-aligned segments produce identical rasters in both directions.
            if a.x == b.x || a.y == b.y {
                assert_eq!(fwd.data, rev.data);
            }
        }

        // Drawing on a 1x1 canvas: point segment, crossing diagonal, thick scan fallback, and miss.
        let mut tiny_gray = Mat::try_new(1, 1, 1).unwrap();
        line(
            &mut tiny_gray,
            Point::new(0, 0),
            Point::new(0, 0),
            Scalar::all(99),
            1,
        );
        assert_eq!(gray_px(&tiny_gray, 0, 0), 99);

        let mut tiny_bgr = Mat::try_new(1, 1, 3).unwrap();
        line(
            &mut tiny_bgr,
            Point::new(-5, -5),
            Point::new(5, 5),
            Scalar::new(11, 22, 33),
            1,
        );
        assert_eq!(tiny_bgr.at_bgr(0, 0), Some([11, 22, 33]));

        let mut tiny_thick = Mat::try_new(1, 1, 1).unwrap();
        line(
            &mut tiny_thick,
            Point::new(0, 0),
            Point::new(0, 0),
            Scalar::all(77),
            5,
        );
        assert_eq!(gray_px(&tiny_thick, 0, 0), 77);

        let mut tiny_miss = Mat::try_new(1, 1, 1).unwrap();
        line(
            &mut tiny_miss,
            Point::new(3, 3),
            Point::new(8, 8),
            Scalar::all(255),
            1,
        );
        assert_eq!(gray_px(&tiny_miss, 0, 0), 0);
    }

    #[test]
    fn circle_small_radii_and_symmetry() {
        let color = Scalar::all(200);
        let center = Point::new(5, 5);

        // radius = 0: both stroked (thickness = 1) and filled (thickness = -1) set only center.
        for thickness in [1, -1] {
            let mut m = Mat::try_new(11, 11, 1).unwrap();
            circle(&mut m, center, 0, color, thickness);
            for y in 0..11 {
                for x in 0..11 {
                    let expected = if x == center.x && y == center.y {
                        200
                    } else {
                        0
                    };
                    assert_eq!(
                        gray_px(&m, y, x),
                        expected,
                        "radius=0 thickness={thickness} mismatch at ({y}, {x})"
                    );
                }
            }
        }

        // radius = 1: stroked lights 4 cardinal neighbors; filled lights center + 4 cardinal neighbors.
        let mut r1_stroked = Mat::try_new(11, 11, 1).unwrap();
        circle(&mut r1_stroked, center, 1, color, 1);
        for y in 0..11 {
            for x in 0..11 {
                let d2 = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y);
                let expected = if d2 == 1 { 200 } else { 0 };
                assert_eq!(gray_px(&r1_stroked, y, x), expected);
            }
        }

        let mut r1_filled = Mat::try_new(11, 11, 1).unwrap();
        circle(&mut r1_filled, center, 1, color, -1);
        for y in 0..11 {
            for x in 0..11 {
                let d2 = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y);
                let expected = if d2 <= 1 { 200 } else { 0 };
                assert_eq!(gray_px(&r1_filled, y, x), expected);
            }
        }

        // radius = 2: stroked midpoint ring (12 pixels, hollow 3x3 interior);
        // filled disk lights exact integer lattice points with dx^2 + dy^2 <= 4 (13 pixels).
        let mut r2_stroked = Mat::try_new(11, 11, 1).unwrap();
        circle(&mut r2_stroked, center, 2, color, 1);
        assert_eq!(r2_stroked.data.iter().filter(|&&v| v == 200).count(), 12);
        for dy in -1..=1 {
            for dx in -1..=1 {
                assert_eq!(gray_px(&r2_stroked, center.y + dy, center.x + dx), 0);
            }
        }
        for (dx, dy) in [
            (2, 0),
            (-2, 0),
            (0, 2),
            (0, -2),
            (2, 1),
            (-2, -1),
            (1, -2),
            (-1, 2),
        ] {
            assert_eq!(gray_px(&r2_stroked, center.y + dy, center.x + dx), 200);
        }

        let mut r2_filled = Mat::try_new(11, 11, 1).unwrap();
        circle(&mut r2_filled, center, 2, color, -1);
        assert_eq!(r2_filled.data.iter().filter(|&&v| v == 200).count(), 13);
        for y in 0..11 {
            for x in 0..11 {
                let d2 = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y);
                let expected = if d2 <= 4 { 200 } else { 0 };
                assert_eq!(gray_px(&r2_filled, y, x), expected);
            }
        }

        // radius = 7: verify 4-way horizontal/vertical mirror symmetry around center
        // for stroked (thickness = 1 and thickness = 3) and filled (thickness = -1) circles.
        let c7 = Point::new(10, 10);
        for thickness in [1, 3, -1] {
            let mut m = Mat::try_new(21, 21, 1).unwrap();
            circle(&mut m, c7, 7, color, thickness);

            let expected_center = if thickness < 0 { 200 } else { 0 };
            assert_eq!(gray_px(&m, c7.y, c7.x), expected_center);
            assert_eq!(gray_px(&m, c7.y, c7.x + 7), 200);
            assert_eq!(gray_px(&m, c7.y, c7.x - 7), 200);
            assert_eq!(gray_px(&m, c7.y + 7, c7.x), 200);
            assert_eq!(gray_px(&m, c7.y - 7, c7.x), 200);

            for dy in 0..=10 {
                for dx in 0..=10 {
                    let q1 = gray_px(&m, c7.y + dy, c7.x + dx);
                    let q2 = gray_px(&m, c7.y + dy, c7.x - dx);
                    let q3 = gray_px(&m, c7.y - dy, c7.x + dx);
                    let q4 = gray_px(&m, c7.y - dy, c7.x - dx);
                    assert_eq!(
                        (q1, q1, q1),
                        (q2, q3, q4),
                        "4-way symmetry failed for radius=7 thickness={thickness} at offset ({dx}, {dy})"
                    );
                }
            }
        }
    }

    #[test]
    fn drawing_ignores_chw_matrices_without_mutation() {
        let color = Scalar::new(255, 128, 64);
        for channels in [1u8, 3u8] {
            let mut chw =
                Mat::try_new_with_layout(16, 16, channels, ElementType::U8, TensorLayout::Chw)
                    .unwrap();
            chw.data.fill(0x5A);
            let before = chw.data.clone();

            rectangle(&mut chw, Rect::new(1, 1, 10, 10), color, -1);
            rectangle(&mut chw, Rect::new(2, 2, 8, 8), color, 2);
            line(&mut chw, Point::new(0, 0), Point::new(15, 15), color, 2);
            circle(&mut chw, Point::new(8, 8), 4, color, -1);
            circle(&mut chw, Point::new(8, 8), 5, color, 1);
            polylines(
                &mut chw,
                &[Point::new(1, 1), Point::new(14, 1), Point::new(8, 14)],
                true,
                color,
                1,
            );
            put_text(&mut chw, "CHW", Point::new(1, 10), 1.0, color);
            set_pixel(&mut chw, 3, 3, color);

            assert_eq!(
                chw.data, before,
                "drawing mutated a {channels}-channel CHW Mat"
            );
        }
    }
}
