//! Topological contour extraction and 2D contour geometry utilities
//! ([`find_contours`], [`find_contours_into`], [`contour_area`], [`contour_area_signed`],
//! [`arc_length`], [`bounding_rect`], [`approx_poly_dp`], [`convex_hull`], [`draw_contours`]).
//!
//! ## Suzuki-Abe (1985) Border Following
//!
//! [`find_contours`] and [`find_contours_into`] implement the classical Suzuki & Abe (1985)
//! topological structural analysis algorithm on a 1-pixel zero-padded `i32` grid carved out of
//! `&mut ScratchBuf`:
//! - Supports arbitrary padded row strides (`step >= cols`) on 1-channel `U8` `Hwc` masks
//!   (non-zero pixels are foreground).
//! - Accurately handles 1-pixel isolated dots, shapes touching image boundaries, thin 1-pixel
//!   walls shared by outer and hole borders, and deeply nested concentric outer/hole hierarchies.
//! - Matches OpenCV [`ContourHierarchy`] `[next, prev, first_child, parent]` semantics (`-1` =
//!   none) across [`RetrievalMode::External`], [`RetrievalMode::List`], and
//!   [`RetrievalMode::Tree`], and supports both [`ContourApprox::None`] and
//!   [`ContourApprox::Simple`] chain-code collinear compression.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::core::types::{Point, Rect, Scalar};
use crate::error::{Result, RustCvError};
use crate::imgproc::drawing::{line, polylines};

/// Contour retrieval hierarchy mode for [`find_contours`] and [`find_contours_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalMode {
    /// Retrieve only the extreme outer contours (`parent == -1`, excluding holes and any islands
    /// nested inside holes), arranged in a flat top-level sibling list.
    External,
    /// Retrieve all outer and hole contours in a flat sibling list without parent/child links.
    List,
    /// Retrieve all outer and hole contours and reconstruct the full nested parent/child/sibling
    /// hierarchy tree matching OpenCV `RETR_TREE`.
    Tree,
}

/// Contour point compression mode for [`find_contours`] and [`find_contours_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourApprox {
    /// Store every boundary pixel along the 8-connected Freeman chain (`CHAIN_APPROX_NONE`).
    None,
    /// Compress consecutive horizontal, vertical, and diagonal segments to keep only turn
    /// endpoints (`CHAIN_APPROX_SIMPLE`).
    Simple,
}

/// OpenCV-compatible contour hierarchy entry (`-1` indicates no linked contour).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContourHierarchy {
    /// Index of the next sibling contour at the same hierarchy level, or `-1`.
    pub next: i32,
    /// Index of the previous sibling contour at the same hierarchy level, or `-1`.
    pub prev: i32,
    /// Index of the first child contour nested directly inside this contour, or `-1`.
    pub first_child: i32,
    /// Index of the enclosing parent contour, or `-1` for top-level contours.
    pub parent: i32,
}

/// Output container returned by [`find_contours`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContoursResult {
    /// Extracted contours as ordered sequences of image coordinates `(x, y)`.
    pub contours: Vec<Vec<Point>>,
    /// Per-contour hierarchy links (`hierarchy.len() == contours.len()`).
    pub hierarchy: Vec<ContourHierarchy>,
}

/// Extract contours and their topological hierarchy from a 1-channel `U8` binary mask (`src != 0`
/// is foreground).
///
/// Prefer [`find_contours_into`] in frame loops to reuse `contours`, `hierarchy`, and `scratch`.
///
/// # Errors
///
/// Returns an error if `src` is empty, non-`U8`, non-`Hwc`, not 1-channel, has truncated storage,
/// or exceeds addressing/memory limits.
pub fn find_contours(
    src: &Mat,
    mode: RetrievalMode,
    approx: ContourApprox,
) -> Result<ContoursResult> {
    let mut contours = Vec::new();
    let mut hierarchy = Vec::new();
    let mut scratch = ScratchBuf::new();
    find_contours_into(
        src,
        mode,
        approx,
        &mut contours,
        &mut hierarchy,
        &mut scratch,
    )?;
    Ok(ContoursResult {
        contours,
        hierarchy,
    })
}

/// Extract contours and hierarchy into caller-owned buffers, reusing `scratch` for the padded
/// Suzuki-Abe working grid and border-metadata tables.
///
/// Existing inner `Vec<Point>` allocations inside `contours` are cleared and reused in place so
/// steady-state calls on frames with stable contour counts perform zero heap allocations.
///
/// # Errors
///
/// Validates `src` and reserves scratch workspace before mutating `contours` or `hierarchy`,
/// preserving strong exception safety on validation or memory-limit errors.
pub fn find_contours_into(
    src: &Mat,
    mode: RetrievalMode,
    approx: ContourApprox,
    contours: &mut Vec<Vec<Point>>,
    hierarchy: &mut Vec<ContourHierarchy>,
    scratch: &mut ScratchBuf,
) -> Result<()> {
    validate_binary_u8_src(src, "find_contours")?;

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let total_pixels = rows.checked_mul(cols).ok_or_else(|| {
        RustCvError::InvalidDimensions("find_contours: pixel count overflow".to_string())
    })?;
    let gh = rows.checked_add(2).ok_or_else(|| {
        RustCvError::InvalidDimensions("find_contours: padded height overflow".to_string())
    })?;
    let gw = cols.checked_add(2).ok_or_else(|| {
        RustCvError::InvalidDimensions("find_contours: padded width overflow".to_string())
    })?;
    let grid_len = gh.checked_mul(gw).ok_or_else(|| {
        RustCvError::InvalidDimensions("find_contours: padded grid overflow".to_string())
    })?;

    // Each pixel is visited at most once during the raster scan and can start at most one border
    // (`nbd` starts at 1 for the outer frame), so `max_borders = total_pixels + 2` is an exact
    // upper bound on border IDs (`0..max_borders`).
    let max_borders = total_pixels.checked_add(2).ok_or_else(|| {
        RustCvError::InvalidDimensions("find_contours: border bound overflow".to_string())
    })?;
    if max_borders > i32::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "find_contours: maximum border bound {max_borders} exceeds i32::MAX"
        )));
    }

    // Reserve all working tables inside `scratch` upfront before mutating caller outputs:
    // - `grid: [i32; (rows + 2) * (cols + 2)]` (1-pixel zero-padded working raster)
    // - `parent_nbd: [i32; max_borders]`
    // - `out_idx: [i32; max_borders]`
    // - `last_child: [i32; max_borders]`
    // - `is_hole: [u8; max_borders]`
    let b_grid = bytes_for_aligned::<i32>(grid_len)?;
    let b_meta_i32 = bytes_for_aligned::<i32>(max_borders)?;
    let need_bytes = b_grid
        .checked_add(b_meta_i32)
        .and_then(|s| s.checked_add(b_meta_i32))
        .and_then(|s| s.checked_add(b_meta_i32))
        .and_then(|s| s.checked_add(max_borders))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("find_contours: scratch size overflow".to_string())
        })?;

    let scratch_buf = scratch.try_as_mut_slice(need_bytes)?;
    let (grid, rest) = take_aligned_slice_mut::<i32>(scratch_buf, grid_len);
    let (parent_nbd, rest) = take_aligned_slice_mut::<i32>(rest, max_borders);
    let (out_idx, rest) = take_aligned_slice_mut::<i32>(rest, max_borders);
    let (last_child, rest) = take_aligned_slice_mut::<i32>(rest, max_borders);
    let is_hole = &mut rest[..max_borders];

    // Initialize 1-pixel zero-padded grid (`1` = foreground, `0` = background/border).
    grid[..gw].fill(0);
    grid[(gh - 1) * gw..].fill(0);
    let src_data = src.data.as_slice();
    let src_step = src.step;
    for r in 0..rows {
        let s_row = &src_data[r * src_step..r * src_step + cols];
        let g_row = &mut grid[(r + 1) * gw..(r + 2) * gw];
        g_row[0] = 0;
        for c in 0..cols {
            g_row[c + 1] = i32::from(s_row[c] != 0);
        }
        g_row[cols + 1] = 0;
    }

    // Frame root `nbd = 1` behaves as a virtual enclosing hole border so Suzuki-Abe's unified
    // parent rule automatically assigns `parent_nbd = 1` to every top-level outer contour.
    parent_nbd[0] = 0;
    parent_nbd[1] = 0;
    is_hole[0] = 0;
    is_hole[1] = 1;
    out_idx[0] = -1;
    out_idx[1] = -1;
    last_child[1] = -1;

    hierarchy.clear();
    let mut nbd: i32 = 1;
    let mut emitted_count: usize = 0;

    for r in 1..=rows {
        let mut lnbd: i32 = 1;
        for c in 1..=cols {
            let val = grid[r * gw + c];
            let (is_new_hole, start_dir) = if val == 1 && grid[r * gw + (c - 1)] == 0 {
                // Step (1)(a): Outer border start; zero neighbor is West (`dir = 4`).
                (false, 4usize)
            } else if val >= 1 && grid[r * gw + (c + 1)] == 0 {
                // Step (1)(b): Hole border start; zero neighbor is East (`dir = 0`).
                // Per Suzuki-Abe (1985), if this pixel already belongs to an outer border
                // (`val > 1`), update `lnbd` before computing the hole's parent!
                if val > 1 {
                    lnbd = val;
                }
                (true, 0usize)
            } else {
                // Step (4): Update `lnbd` whenever passing a previously marked border pixel.
                if val != 0 && val != 1 {
                    lnbd = val.abs();
                }
                continue;
            };

            nbd += 1;
            let nbd_u = nbd as usize;

            // Step (2): Suzuki-Abe Table 1 parent determination.
            let lnbd_is_hole = is_hole[lnbd as usize] != 0;
            let p_nbd = if is_new_hole == lnbd_is_hole {
                parent_nbd[lnbd as usize]
            } else {
                lnbd
            };
            parent_nbd[nbd_u] = p_nbd;
            is_hole[nbd_u] = u8::from(is_new_hole);
            out_idx[nbd_u] = -1;
            last_child[nbd_u] = -1;

            let emit = match mode {
                RetrievalMode::External => !is_new_hole && p_nbd == 1,
                RetrievalMode::List | RetrievalMode::Tree => true,
            };

            if emit {
                let slot = if emitted_count < contours.len() {
                    let existing = &mut contours[emitted_count];
                    existing.clear();
                    existing
                } else {
                    contours.push(Vec::new());
                    contours.last_mut().expect("just pushed contour slot")
                };

                border_follow(grid, gw, r, c, start_dir, nbd, approx, Some(slot));

                let cur_out = emitted_count as i32;
                out_idx[nbd_u] = cur_out;
                emitted_count += 1;

                match mode {
                    RetrievalMode::Tree => {
                        let parent_out = if p_nbd <= 1 {
                            -1
                        } else {
                            out_idx[p_nbd as usize]
                        };
                        let prev_sib = last_child[p_nbd as usize];
                        hierarchy.push(ContourHierarchy {
                            next: -1,
                            prev: prev_sib,
                            first_child: -1,
                            parent: parent_out,
                        });
                        if prev_sib >= 0 {
                            hierarchy[prev_sib as usize].next = cur_out;
                        } else if parent_out >= 0 {
                            hierarchy[parent_out as usize].first_child = cur_out;
                        }
                        last_child[p_nbd as usize] = cur_out;
                    }
                    RetrievalMode::External | RetrievalMode::List => {
                        let prev_sib = if cur_out > 0 { cur_out - 1 } else { -1 };
                        hierarchy.push(ContourHierarchy {
                            next: -1,
                            prev: prev_sib,
                            first_child: -1,
                            parent: -1,
                        });
                        if prev_sib >= 0 {
                            hierarchy[prev_sib as usize].next = cur_out;
                        }
                    }
                }
            } else {
                // Still trace and mark skipped holes/nested borders in `External` mode so `lnbd`
                // accurately excludes inner islands nested inside holes!
                border_follow(grid, gw, r, c, start_dir, nbd, approx, None);
            }

            // Step (4): Update `lnbd` from the newly marked pixel `(r, c)`.
            let updated = grid[r * gw + c];
            if updated != 0 && updated != 1 {
                lnbd = updated.abs();
            }
        }
    }

    contours.truncate(emitted_count);
    Ok(())
}

/// Compute the unsigned area enclosed by a closed 2D polygon using the exact shoelace formula.
///
/// Returns `0.0` for contours with fewer than 3 vertices.
pub fn contour_area(contour: &[Point]) -> f64 {
    contour_area_signed(contour).abs()
}

/// Compute the signed area enclosed by a closed 2D polygon using the exact `i128` shoelace sum:
/// `0.5 * sum_i (x_i * y_{i+1} - x_{i+1} * y_i)`.
///
/// Returns `0.0` for contours with fewer than 3 vertices.
pub fn contour_area_signed(contour: &[Point]) -> f64 {
    let n = contour.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum: i128 = 0;
    for i in 0..n {
        let p = contour[i];
        let q = contour[(i + 1) % n];
        sum += i128::from(p.x) * i128::from(q.y) - i128::from(q.x) * i128::from(p.y);
    }
    0.5 * (sum as f64)
}

/// Compute the Euclidean perimeter (when `closed == true`) or open curve length (`closed == false`)
/// of a 2D point sequence.
///
/// Returns `0.0` for contours with fewer than 2 vertices.
pub fn arc_length(contour: &[Point], closed: bool) -> f64 {
    let n = contour.len();
    if n < 2 {
        return 0.0;
    }
    let mut len = 0.0f64;
    for pair in contour.windows(2) {
        let dx = f64::from(pair[1].x) - f64::from(pair[0].x);
        let dy = f64::from(pair[1].y) - f64::from(pair[0].y);
        len += dx.hypot(dy);
    }
    if closed {
        let dx = f64::from(contour[0].x) - f64::from(contour[n - 1].x);
        let dy = f64::from(contour[0].y) - f64::from(contour[n - 1].y);
        len += dx.hypot(dy);
    }
    len
}

/// Compute the minimal axis-aligned inclusive pixel bounding box covering `contour`, matching
/// OpenCV `cv::boundingRect` (`width = max_x - min_x + 1`, `height = max_y - min_y + 1`).
///
/// Returns `None` if `contour` is empty.
pub fn bounding_rect(contour: &[Point]) -> Option<Rect> {
    let first = *contour.first()?;
    let mut min_x = i64::from(first.x);
    let mut max_x = min_x;
    let mut min_y = i64::from(first.y);
    let mut max_y = min_y;
    for &p in &contour[1..] {
        let px = i64::from(p.x);
        let py = i64::from(p.y);
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let width = (max_x - min_x + 1).clamp(1, i64::from(i32::MAX)) as i32;
    let height = (max_y - min_y + 1).clamp(1, i64::from(i32::MAX)) as i32;
    Some(Rect::new(min_x as i32, min_y as i32, width, height))
}

/// Approximate a polygonal curve with specified maximum perpendicular deviation `epsilon` using
/// the iterative Ramer-Douglas-Peucker algorithm.
///
/// - When `closed == true`, splits the closed contour along an approximate diameter `(i1, i2)`
///   matching OpenCV `cv::approxPolyDP` before running RDP on both arcs.
/// - Returns a copy of `contour` unchanged if `contour.len() <= 2`, `epsilon <= 0.0`, or
///   `!epsilon.is_finite()`.
pub fn approx_poly_dp(contour: &[Point], epsilon: f64, closed: bool) -> Vec<Point> {
    let n = contour.len();
    if n <= 2 || !epsilon.is_finite() || epsilon <= 0.0 {
        return contour.to_vec();
    }

    let eps_sq = epsilon * epsilon;

    if !closed {
        return rdp_open_slice(contour, eps_sq);
    }

    // Closed polygon: find approximate diameter endpoints `(i1, i2)` so the simplification does
    // not depend arbitrarily on starting in the middle of a straight edge.
    let i1 = farthest_point_idx(contour, contour[0]);
    let i2 = farthest_point_idx(contour, contour[i1]);
    if dist_sq_pts(contour[i1], contour[i2]) == 0.0 {
        return vec![contour[0]];
    }

    // Build the two arcs `i1 -> ... -> i2` and `i2 -> ... -> i1` wrapping around `contour`.
    let mut arc1 = Vec::new();
    let mut idx = i1;
    loop {
        arc1.push(contour[idx]);
        if idx == i2 {
            break;
        }
        idx = (idx + 1) % n;
    }

    let mut arc2 = Vec::new();
    idx = i2;
    loop {
        arc2.push(contour[idx]);
        if idx == i1 {
            break;
        }
        idx = (idx + 1) % n;
    }

    let simp1 = rdp_open_slice(&arc1, eps_sq);
    let simp2 = rdp_open_slice(&arc2, eps_sq);

    // Concatenate both arcs without duplicating shared endpoints `i1` and `i2`.
    let mut out = simp1;
    if simp2.len() > 2 {
        out.extend_from_slice(&simp2[1..simp2.len() - 1]);
    }

    // Prune collinear split endpoints if the closed polygon reduces cleanly.
    while out.len() > 2 {
        let len = out.len();
        if point_line_dist_sq(out[0], out[len - 1], out[1]) <= eps_sq {
            out.remove(0);
        } else if point_line_dist_sq(out[len - 1], out[len - 2], out[0]) <= eps_sq {
            out.pop();
        } else {
            break;
        }
    }

    out
}

/// Compute the minimal convex hull of a 2D point set using Andrew's monotone chain algorithm.
///
/// Deduplicates repeated points and strips strictly collinear intermediate vertices along hull
/// edges. Returns hull vertices in counter-clockwise order (in standard `(x, y)` coordinates),
/// or at most 2 endpoints if all input points are collinear.
pub fn convex_hull(points: &[Point]) -> Vec<Point> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut pts = points.to_vec();
    pts.sort_unstable_by(|a, b| a.x.cmp(&b.x).then_with(|| a.y.cmp(&b.y)));
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    let mut lower: Vec<Point> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross_i128(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<Point> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_i128(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0
        {
            upper.pop();
        }
        upper.push(p);
    }

    // Remove the duplicate start/end vertices shared between lower and upper chains.
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Draw contour outlines (`thickness > 0`) or filled contour interiors (`thickness < 0`) onto an
/// 8-bit 1-channel grayscale or 3-channel BGR [`Mat`].
///
/// - `contour_idx == None` draws every contour in `contours`.
/// - `contour_idx == Some(i)` draws only `contours[i]`.
/// - `thickness == 0` performs validation only and leaves `img` unchanged.
///
/// # Errors
///
/// Returns an error if `img` is empty, non-`U8`, non-`Hwc`, not 1- or 3-channel, has truncated
/// storage, or if `contour_idx` is out of bounds (`>= contours.len()`).
pub fn draw_contours(
    img: &mut Mat,
    contours: &[Vec<Point>],
    contour_idx: Option<usize>,
    color: Scalar,
    thickness: i32,
) -> Result<()> {
    if img.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "draw_contours: destination Mat is empty".to_string(),
        ));
    }
    img.validate_hwc("draw_contours")?;
    if img.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "draw_contours requires ElementType::U8 image, got {:?}",
            img.elem_type
        )));
    }
    if !matches!(img.channels, 1 | 3) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1 or 3".to_string(),
            actual: img.channels,
        });
    }
    let _ = img.try_row_bytes(img.rows - 1)?;

    let range = match contour_idx {
        Some(idx) => {
            if idx >= contours.len() {
                return Err(RustCvError::InvalidDimensions(format!(
                    "draw_contours: contour_idx {idx} out of bounds for {} contours",
                    contours.len()
                )));
            }
            idx..(idx + 1)
        }
        None => 0..contours.len(),
    };

    if thickness == 0 {
        return Ok(());
    }

    let mut xs_buf: Vec<i64> = Vec::new();
    for contour in &contours[range] {
        if contour.is_empty() {
            continue;
        }
        if thickness > 0 {
            if contour.len() == 1 {
                line(img, contour[0], contour[0], color, thickness);
            } else {
                polylines(img, contour, true, color, thickness);
            }
        } else {
            // Filled polygon (`thickness < 0`): paint boundary + scanline even-odd interior.
            if contour.len() == 1 {
                line(img, contour[0], contour[0], color, 1);
            } else {
                polylines(img, contour, true, color, 1);
                if contour.len() >= 3 {
                    fill_polygon_scanline(img, contour, color, &mut xs_buf);
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// Private Implementation: Suzuki-Abe Border Follower & Geometry Helpers
// ============================================================================

/// 8-neighbor clockwise direction table `(dr, dc)` starting from East (`0`).
const DIRS_CW: [(isize, isize); 8] = [
    (0, 1),   // 0: E
    (1, 1),   // 1: SE
    (1, 0),   // 2: S
    (1, -1),  // 3: SW
    (0, -1),  // 4: W
    (-1, -1), // 5: NW
    (-1, 0),  // 6: N
    (-1, 1),  // 7: NE
];

/// Suzuki-Abe (1985) Step (3) border-following loop starting from `(r0, c0)` with initial zero
/// neighbor at `start_dir` (`4` = West for outer borders, `0` = East for hole borders).
#[allow(clippy::too_many_arguments)]
fn border_follow(
    grid: &mut [i32],
    gw: usize,
    r0: usize,
    c0: usize,
    start_dir: usize,
    nbd: i32,
    approx: ContourApprox,
    mut out_pts: Option<&mut Vec<Point>>,
) {
    // Step (3.1): Search clockwise from `start_dir` for the first non-zero 8-neighbor `(r1, c1)`.
    let mut found = None;
    for step in 0..8usize {
        let d = (start_dir + step) & 7;
        let nr = (r0 as isize + DIRS_CW[d].0) as usize;
        let nc = (c0 as isize + DIRS_CW[d].1) as usize;
        if grid[nr * gw + nc] != 0 {
            found = Some((nr, nc, d));
            break;
        }
    }

    let Some((r1, c1, d1)) = found else {
        // Isolated 1-pixel component: mark `-nbd` and emit single point.
        grid[r0 * gw + c0] = -nbd;
        if let Some(pts) = out_pts {
            pts.push(Point::new((c0 - 1) as i32, (r0 - 1) as i32));
        }
        return;
    };

    // Step (3.2): Initialize `(r3, c3) = (r0, c0)` and previous reference `(r2, c2) = (r1, c1)`.
    let mut r3 = r0;
    let mut c3 = c0;
    // Direction from `(r3, c3)` to `(r2, c2)` is `d1`; incoming step direction from `(r1, c1)`
    // into `(r0, c0)` is `(d1 + 4) & 7` (used for `ContourApprox::Simple` wrap-around check).
    let mut dir_to_prev = d1;
    let mut incoming_dir = (d1 + 4) & 7;

    // Steps (3.3) – (3.5): Follow border counter-clockwise until returning to `(r0, c0)` via `(r1, c1)`.
    loop {
        let mut d = (dir_to_prev + 7) & 7;
        let mut east_zero_examined = false;
        let (r4, c4, d4) = loop {
            let nr = (r3 as isize + DIRS_CW[d].0) as usize;
            let nc = (c3 as isize + DIRS_CW[d].1) as usize;
            if grid[nr * gw + nc] != 0 {
                break (nr, nc, d);
            }
            if d == 0 {
                east_zero_examined = true;
            }
            d = (d + 7) & 7;
        };

        // Emit `(r3, c3)` in unpadded image coordinates `(c3 - 1, r3 - 1)`.
        if let Some(pts) = out_pts.as_deref_mut() {
            let keep = match approx {
                ContourApprox::None => true,
                ContourApprox::Simple => d4 != incoming_dir,
            };
            if keep {
                pts.push(Point::new((c3 - 1) as i32, (r3 - 1) as i32));
            }
        }

        // Step (3.4): Mark `(r3, c3)` with `-nbd` if East zero was examined, else `+nbd` if unmarked.
        let cell = &mut grid[r3 * gw + c3];
        if east_zero_examined {
            *cell = -nbd;
        } else if *cell == 1 {
            *cell = nbd;
        }

        // Step (3.5): Terminate when returning to `(r0, c0)` from `(r1, c1)`.
        if r4 == r0 && c4 == c0 && r3 == r1 && c3 == c1 {
            break;
        }

        r3 = r4;
        c3 = c4;
        dir_to_prev = (d4 + 4) & 7;
        incoming_dir = d4;
    }

    // Defensive guard (cannot trigger on a closed 2D loop, but ensures non-empty output).
    if let Some(pts) = out_pts {
        if pts.is_empty() {
            pts.push(Point::new((c0 - 1) as i32, (r0 - 1) as i32));
        }
    }
}

/// Iterative Ramer-Douglas-Peucker simplification on an open polyline slice.
fn rdp_open_slice(pts: &[Point], eps_sq: f64) -> Vec<Point> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack = vec![(0usize, n - 1)];
    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = pts[start];
        let b = pts[end];
        let mut max_d2 = -1.0f64;
        let mut split = start;
        for (i, &p) in pts.iter().enumerate().take(end).skip(start + 1) {
            let d2 = point_line_dist_sq(p, a, b);
            if d2 > max_d2 {
                max_d2 = d2;
                split = i;
            }
        }
        if max_d2 > eps_sq {
            keep[split] = true;
            stack.push((start, split));
            stack.push((split, end));
        }
    }

    pts.iter()
        .zip(keep)
        .filter_map(|(&p, k)| k.then_some(p))
        .collect()
}

/// Squared Euclidean distance between two integer points.
#[inline]
fn dist_sq_pts(a: Point, b: Point) -> f64 {
    let dx = f64::from(a.x) - f64::from(b.x);
    let dy = f64::from(a.y) - f64::from(b.y);
    dx * dx + dy * dy
}

/// Index of the point in `pts` maximizing Euclidean distance from `origin`.
#[inline]
fn farthest_point_idx(pts: &[Point], origin: Point) -> usize {
    let mut best_idx = 0usize;
    let mut best_d2 = -1.0f64;
    for (i, &p) in pts.iter().enumerate() {
        let d2 = dist_sq_pts(p, origin);
        if d2 > best_d2 {
            best_d2 = d2;
            best_idx = i;
        }
    }
    best_idx
}

/// Squared perpendicular distance from `p` to the line through `(a, b)` (or to `a` if `a == b`).
#[inline]
fn point_line_dist_sq(p: Point, a: Point, b: Point) -> f64 {
    let dx = f64::from(b.x) - f64::from(a.x);
    let dy = f64::from(b.y) - f64::from(a.y);
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return dist_sq_pts(p, a);
    }
    let cross = dx * (f64::from(p.y) - f64::from(a.y)) - dy * (f64::from(p.x) - f64::from(a.x));
    (cross * cross) / len_sq
}

/// Exact 2D orientation cross product `(a - o) × (b - o)` in `i128` (overflow-free for all `i32`).
#[inline]
fn cross_i128(o: Point, a: Point, b: Point) -> i128 {
    (i128::from(a.x) - i128::from(o.x)) * (i128::from(b.y) - i128::from(o.y))
        - (i128::from(a.y) - i128::from(o.y)) * (i128::from(b.x) - i128::from(o.x))
}

/// Even-odd scanline polygon interior rasterizer clipped safely to `[0, img.rows) × [0, img.cols)`.
fn fill_polygon_scanline(img: &mut Mat, pts: &[Point], color: Scalar, xs: &mut Vec<i64>) {
    let mut min_y = i64::from(pts[0].y);
    let mut max_y = min_y;
    for &p in &pts[1..] {
        let py = i64::from(p.y);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let y_start = min_y.max(0);
    let y_end = max_y.min(i64::from(img.rows) - 1);
    if y_start > y_end {
        return;
    }

    let n = pts.len();
    let max_x_bound = i64::from(img.cols) - 1;
    let ch = usize::from(img.channels);

    for y in y_start..=y_end {
        xs.clear();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let y0 = i64::from(a.y);
            let y1 = i64::from(b.y);
            if y0 == y1 {
                continue;
            }
            if (y0 <= y && y < y1) || (y1 <= y && y < y0) {
                let x0 = f64::from(a.x);
                let x1 = f64::from(b.x);
                let x_hit = x0 + ((y - y0) as f64) * (x1 - x0) / ((y1 - y0) as f64);
                xs.push(x_hit.round() as i64);
            }
        }
        xs.sort_unstable();
        let Ok(row) = img.try_row_bytes_mut(y as i32) else {
            continue;
        };
        for pair in xs.as_chunks::<2>().0 {
            let x_lo = pair[0].max(0);
            let x_hi = pair[1].min(max_x_bound);
            if x_lo > x_hi {
                continue;
            }
            let b0 = (x_lo as usize) * ch;
            let b1 = ((x_hi + 1) as usize) * ch;
            let span = &mut row[b0..b1];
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
    }
}

/// Validates that `src` is a non-empty 1-channel `U8` `Hwc` matrix with intact backing storage.
fn validate_binary_u8_src(src: &Mat, op_name: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op_name}: source Mat is empty"
        )));
    }
    src.validate_hwc(op_name)?;
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op_name} requires ElementType::U8 source, got {:?}",
            src.elem_type
        )));
    }
    if src.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;
    Ok(())
}

/// Sealed marker trait for plain numeric primitives carved out of `ScratchBuf`.
trait PlainPod: Copy {}
impl PlainPod for i32 {}

/// Computes worst-case byte length to carve an aligned `&mut [T]` of `count` elements from `&mut [u8]`.
#[inline]
fn bytes_for_aligned<T: PlainPod>(count: usize) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }
    count
        .checked_mul(core::mem::size_of::<T>())
        .and_then(|b| b.checked_add(core::mem::align_of::<T>() - 1))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("contours: aligned scratch size overflow".to_string())
        })
}

/// Carves a properly aligned `&mut [T]` of length `count` from `buf`, returning `(typed, tail)`.
#[inline]
fn take_aligned_slice_mut<T: PlainPod>(buf: &mut [u8], count: usize) -> (&mut [T], &mut [u8]) {
    if count == 0 {
        return (&mut [], buf);
    }
    let align = core::mem::align_of::<T>();
    let offset = buf.as_ptr().align_offset(align);
    debug_assert!(offset < align);
    let byte_len = count * core::mem::size_of::<T>();
    let (_, aligned) = buf.split_at_mut(offset);
    let (head, tail) = aligned.split_at_mut(byte_len);
    // SAFETY:
    // - `head` is an exclusive `&mut [u8]` slice of initialized bytes of length `count * size_of::<T>()`.
    // - `head.as_mut_ptr()` is aligned to `align_of::<T>()` via `align_offset(align)`.
    // - `T: PlainPod` guarantees all initialized bit patterns are valid without padding/niches.
    // - `head` and `tail` are disjoint sub-slices from `split_at_mut` inheriting `buf`'s lifetime.
    let typed = unsafe { core::slice::from_raw_parts_mut(head.as_mut_ptr().cast::<T>(), count) };
    (typed, tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_strided_mask(rows: i32, cols: i32, extra_pad: usize, pixels: &[u8]) -> Mat {
        assert_eq!(pixels.len(), (rows * cols) as usize);
        let step = cols as usize + extra_pad;
        let mut data = vec![0xA5u8; rows as usize * step];
        for r in 0..rows as usize {
            data[r * step..r * step + cols as usize]
                .copy_from_slice(&pixels[r * cols as usize..(r + 1) * cols as usize]);
        }
        Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8).unwrap()
    }

    #[test]
    fn suzuki_abe_thin_ring_nested_island_and_border_touch() {
        // 1-pixel-thick 7x7 ring (tests Condition (b) when `val > 1` on shared left wall!)
        // with a 1-pixel island centered at (3, 3), touching row 0 & col 0.
        #[rustfmt::skip]
        let mask = [
            1, 1, 1, 1, 1, 1, 1,
            1, 0, 0, 0, 0, 0, 1,
            1, 0, 0, 0, 0, 0, 1,
            1, 0, 0, 1, 0, 0, 1,
            1, 0, 0, 0, 0, 0, 1,
            1, 0, 0, 0, 0, 0, 1,
            1, 1, 1, 1, 1, 1, 1,
        ];
        let mat = make_strided_mask(7, 7, 3, &mask);

        let tree = find_contours(&mat, RetrievalMode::Tree, ContourApprox::Simple).unwrap();
        assert_eq!(tree.contours.len(), 3);
        // 0: outer ring -> parent=-1, first_child=1
        // 1: inner hole -> parent=0, first_child=2
        // 2: center dot -> parent=1, first_child=-1
        assert_eq!(tree.hierarchy[0].parent, -1);
        assert_eq!(tree.hierarchy[0].first_child, 1);
        assert_eq!(tree.hierarchy[1].parent, 0);
        assert_eq!(tree.hierarchy[1].first_child, 2);
        assert_eq!(tree.hierarchy[2].parent, 1);
        assert_eq!(tree.contours[2], vec![Point::new(3, 3)]);

        // External mode must return ONLY the outer ring (NOT the hole or inner island!).
        let ext = find_contours(&mat, RetrievalMode::External, ContourApprox::Simple).unwrap();
        assert_eq!(ext.contours.len(), 1);
        assert_eq!(ext.contours[0].len(), 4);
        assert!((contour_area(&ext.contours[0]) - 36.0).abs() < 1e-9);
        assert_eq!(bounding_rect(&ext.contours[0]), Some(Rect::new(0, 0, 7, 7)));

        // All-zero image produces 0 contours.
        let zero = make_strided_mask(4, 5, 2, &[0; 20]);
        let zc = find_contours(&zero, RetrievalMode::Tree, ContourApprox::None).unwrap();
        assert!(zc.contours.is_empty());
        assert!(zc.hierarchy.is_empty());
    }

    #[test]
    fn geometry_helpers_and_draw_contours_edge_cases() {
        assert_eq!(contour_area(&[]), 0.0);
        assert_eq!(contour_area(&[Point::new(0, 0), Point::new(5, 5)]), 0.0);
        assert_eq!(arc_length(&[Point::new(1, 1)], true), 0.0);
        assert_eq!(bounding_rect(&[]), None);
        assert_eq!(convex_hull(&[]), Vec::<Point>::new());
        assert_eq!(
            convex_hull(&[Point::new(3, 4), Point::new(3, 4)]),
            vec![Point::new(3, 4)]
        );

        let diamond = [
            Point::new(4, 1),
            Point::new(7, 4),
            Point::new(4, 7),
            Point::new(1, 4),
        ];
        assert!((contour_area(&diamond) - 18.0).abs() < 1e-12);
        let approx = approx_poly_dp(&diamond, 0.1, true);
        assert_eq!(approx.len(), 4);

        // Draw filled & outlined onto a strided 3-channel BGR Mat
        let mut bgr =
            Mat::from_raw_parts(vec![0u8; 10 * (10 * 3 + 5)], 10, 10, 35, 3, ElementType::U8)
                .unwrap();
        let contours = vec![diamond.to_vec()];
        draw_contours(&mut bgr, &contours, None, Scalar::new(10, 20, 30), -1).unwrap();
        // Center (4, 4) must be filled; corner (0, 0) untouched.
        assert_eq!(&bgr.row_bytes(4)[4 * 3..4 * 3 + 3], &[10, 20, 30]);
        assert_eq!(&bgr.row_bytes(0)[0..3], &[0, 0, 0]);
        // `thickness = 0` validates and returns Ok without error.
        draw_contours(&mut bgr, &contours, Some(0), Scalar::all(255), 0).unwrap();
    }
}
