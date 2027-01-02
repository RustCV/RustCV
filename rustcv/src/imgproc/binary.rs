//! Binary image analysis operators: connected-component labeling with statistics
//! ([`connected_components`], [`connected_components_with_stats`],
//! [`connected_components_with_stats_into`]) and exact linear-time distance transforms
//! ([`distance_transform`], [`distance_transform_into`]).
//!
//! ## Algorithms & Guarantees
//!
//! - **Connected Components (`Connectivity::Four` / `Connectivity::Eight`)**: Two-pass scanline
//!   union-find with path compression and an optimal causal decision tree (Wu-Otoo-Suzuki /
//!   Rosenfeld). Union links always point from larger provisional label to smaller provisional
//!   label, guaranteeing strictly canonical row-major label numbering (`0` = background,
//!   `1..num_labels` = foreground components ordered by their lexicographically first pixel),
//!   matching OpenCV `cv::connectedComponentsWithStats` semantics.
//! - **Exact Distance Transform (`DistanceType::{L1, L2, C}`)**:
//!   - [`DistanceType::L2`] computes the **exact** `O(W * H)` Euclidean distance transform via a
//!     cache-friendly row-major vertical 1D distance pass followed by the Felzenszwalb-Huttenlocher
//!     1D lower-envelope parabola sweep in exact `u64`/`i128` squared-distance arithmetic, taking
//!     `sqrt` only on final conversion to `F32`.
//!   - [`DistanceType::L1`] (Manhattan) and [`DistanceType::C`] (Chessboard / Chebyshev) compute
//!     **exact** linear-time `O(W * H)` integer distances via two-pass Rosenfeld-Pfaltz scans.
//!   - **All-zero** inputs yield `0.0` everywhere. **All-nonzero** inputs (containing no background
//!     pixel) yield `+inf` (`f32::INFINITY`) everywhere with no NaN or integer overflow.
//! - **Zero-allocation steady-state pipelines**: Both `*_into` entry points carve all temporary
//!   typed buffers out of `&mut ScratchBuf` with strict alignment handling, performing **0 heap
//!   allocations** once output and scratch capacities are warmed up.
//! - **Strong exception safety & strided inputs**: Source matrices (`ElementType::U8`, 1-channel,
//!   `Hwc`) may have arbitrary padded row strides (`step >= cols`) and are fully validated before
//!   mutating any caller output buffers.

use crate::core::mat::{ElementType, Mat, ScratchBuf};
use crate::error::{Result, RustCvError};

/// Pixel neighborhood connectivity for connected-component labeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Connectivity {
    /// 4-way connectivity (up, down, left, right orthogonal neighbors).
    Four,
    /// 8-way connectivity (4 orthogonal plus 4 diagonal neighbors).
    Eight,
}

/// Per-component bounding box, area, and centroid statistics returned by
/// [`connected_components_with_stats`] and [`connected_components_with_stats_into`].
///
/// Matches OpenCV `cv::connectedComponentsWithStats` conventions: index `0` corresponds to the
/// background label (`src == 0`), and indices `1..num_labels` correspond to foreground components.
/// If a label has zero pixels (e.g., background label `0` in an all-foreground image), all fields
/// are `0` / `0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComponentStats {
    /// Leftmost column (`x`) coordinate of the axis-aligned bounding box (`0` if `area == 0`).
    pub left: i32,
    /// Topmost row (`y`) coordinate of the axis-aligned bounding box (`0` if `area == 0`).
    pub top: i32,
    /// Bounding-box width in pixels (`max_x - left + 1`, or `0` if `area == 0`).
    pub width: i32,
    /// Bounding-box height in pixels (`max_y - top + 1`, or `0` if `area == 0`).
    pub height: i32,
    /// Total pixel count belonging to this label.
    pub area: u64,
    /// Horizontal centroid (`sum_x / area`, or `0.0` if `area == 0`).
    pub centroid_x: f64,
    /// Vertical centroid (`sum_y / area`, or `0.0` if `area == 0`).
    pub centroid_y: f64,
}

/// Result of [`connected_components`] or [`connected_components_with_stats`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectedComponents {
    /// Tightly packed row-major `rows * cols` label map (`0` = background, `1..num_labels` =
    /// foreground components ordered by first row-major appearance).
    pub labels: Vec<u32>,
    /// Image height in pixels.
    pub rows: i32,
    /// Image width in pixels.
    pub cols: i32,
    /// Total label count including background label `0` (`num_labels >= 1`).
    pub num_labels: u32,
    /// Per-label statistics indexed by `0..num_labels` when computed via
    /// [`connected_components_with_stats`], or empty when computed via [`connected_components`].
    pub stats: Vec<ComponentStats>,
}

impl ConnectedComponents {
    /// Return the component label at `(r, c)`, or `None` if `(r, c)` is outside
    /// `[0, rows) × [0, cols)`.
    #[inline]
    pub fn label_at(&self, r: i32, c: i32) -> Option<u32> {
        if r < 0 || c < 0 || r >= self.rows || c >= self.cols {
            return None;
        }
        let idx = (r as usize)
            .checked_mul(self.cols as usize)?
            .checked_add(c as usize)?;
        self.labels.get(idx).copied()
    }
}

/// Distance metric computed by [`distance_transform`] and [`distance_transform_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceType {
    /// Exact Manhattan (`L1`) distance: `|r - r0| + |c - c0|`.
    L1,
    /// Exact Euclidean (`L2`) distance: `sqrt((r - r0)^2 + (c - c0)^2)`.
    L2,
    /// Exact Chessboard / Chebyshev (`L_inf`) distance: `max(|r - r0|, |c - c0|)`.
    C,
}

/// Label connected foreground (`src != 0`) components in a 1-channel `U8` image without computing
/// per-component statistics.
///
/// The returned [`ConnectedComponents::stats`] vector is empty; use
/// [`connected_components_with_stats`] or [`connected_components_with_stats_into`] to also obtain
/// bounding boxes, areas, and centroids.
///
/// # Errors
///
/// Returns an error if `src` is empty, non-`U8`, non-`Hwc`, not 1-channel, has truncated storage,
/// or exceeds addressing/memory limits.
pub fn connected_components(src: &Mat, connectivity: Connectivity) -> Result<ConnectedComponents> {
    let mut labels = Vec::new();
    let mut scratch = ScratchBuf::new();
    let num_labels = connected_components_impl(src, connectivity, &mut labels, None, &mut scratch)?;
    Ok(ConnectedComponents {
        labels,
        rows: src.rows,
        cols: src.cols,
        num_labels,
        stats: Vec::new(),
    })
}

/// Label connected foreground (`src != 0`) components in a 1-channel `U8` image and compute
/// bounding-box, area, and centroid statistics for every label `0..num_labels`.
///
/// Prefer [`connected_components_with_stats_into`] inside frame loops to reuse `labels`, `stats`,
/// and `scratch` with zero steady-state heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty, non-`U8`, non-`Hwc`, not 1-channel, has truncated storage,
/// or exceeds addressing/memory limits.
pub fn connected_components_with_stats(
    src: &Mat,
    connectivity: Connectivity,
) -> Result<ConnectedComponents> {
    let mut labels = Vec::new();
    let mut stats = Vec::new();
    let mut scratch = ScratchBuf::new();
    let num_labels = connected_components_with_stats_into(
        src,
        connectivity,
        &mut labels,
        &mut stats,
        &mut scratch,
    )?;
    Ok(ConnectedComponents {
        labels,
        rows: src.rows,
        cols: src.cols,
        num_labels,
        stats,
    })
}

/// Label connected foreground (`src != 0`) components and compute per-label statistics into
/// caller-owned buffers with zero steady-state heap allocations.
///
/// On success:
/// - `labels` is resized to `src.rows * src.cols` in row-major order (`0` = background,
///   `1..num_labels` = canonical row-major foreground labels).
/// - `stats` is resized to `num_labels` entries matching OpenCV `cv::connectedComponentsWithStats`.
/// - Returns `num_labels` (`>= 1`).
///
/// # Errors
///
/// Validates `src` and reserves scratch/output memory before mutating `labels` or `stats`,
/// preserving strong exception safety on validation or allocation failures.
pub fn connected_components_with_stats_into(
    src: &Mat,
    connectivity: Connectivity,
    labels: &mut Vec<u32>,
    stats: &mut Vec<ComponentStats>,
    scratch: &mut ScratchBuf,
) -> Result<u32> {
    connected_components_impl(src, connectivity, labels, Some(stats), scratch)
}

/// Compute the exact distance from every foreground pixel (`src != 0`) to its nearest background
/// pixel (`src == 0`), returning a tightly packed 1-channel `F32` [`Mat`].
///
/// - Background pixels (`src == 0`) always receive `0.0`.
/// - If `src` contains no background pixels (all non-zero), every output pixel receives
///   `f32::INFINITY`.
///
/// Prefer [`distance_transform_into`] inside frame loops to reuse `dst` and `scratch` with zero
/// steady-state heap allocations.
///
/// # Errors
///
/// Returns an error if `src` is empty, non-`U8`, non-`Hwc`, not 1-channel, has truncated storage,
/// or exceeds addressing/memory limits.
pub fn distance_transform(src: &Mat, dist_type: DistanceType) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();
    distance_transform_into(src, &mut dst, dist_type, &mut scratch)?;
    Ok(dst)
}

/// Compute the exact distance transform of a 1-channel `U8` binary image into `dst`
/// (`ElementType::F32`, 1-channel) with zero steady-state heap allocations.
///
/// - Background pixels (`src == 0`) always receive `0.0`.
/// - If `src` contains no background pixels (all non-zero), every output pixel receives
///   `f32::INFINITY`.
///
/// # Errors
///
/// Validates `src` and allocates scratch workspace before mutating `dst`, preserving strong
/// exception safety on failure.
pub fn distance_transform_into(
    src: &Mat,
    dst: &mut Mat,
    dist_type: DistanceType,
    scratch: &mut ScratchBuf,
) -> Result<()> {
    validate_binary_u8_src(src, "distance_transform")?;

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let total_pixels = rows.checked_mul(cols).ok_or_else(|| {
        RustCvError::InvalidDimensions("distance_transform: pixel count overflow".to_string())
    })?;

    // Compute exact scratch byte requirement upfront before mutating `dst`.
    let need_bytes = match dist_type {
        DistanceType::L1 | DistanceType::C => bytes_for_aligned::<u32>(total_pixels)?,
        DistanceType::L2 => {
            let b_g = bytes_for_aligned::<u32>(total_pixels)?;
            let b_f = bytes_for_aligned::<u64>(cols)?;
            let b_v = bytes_for_aligned::<usize>(cols)?;
            let cols_plus_1 = cols.checked_add(1).ok_or_else(|| {
                RustCvError::InvalidDimensions("distance_transform: cols overflow".to_string())
            })?;
            let b_z = bytes_for_aligned::<f64>(cols_plus_1)?;
            b_g.checked_add(b_f)
                .and_then(|s| s.checked_add(b_v))
                .and_then(|s| s.checked_add(b_z))
                .ok_or_else(|| {
                    RustCvError::MemoryLimitExceeded(
                        "distance_transform: scratch size overflow".to_string(),
                    )
                })?
        }
    };

    let scratch_buf = scratch.try_as_mut_slice(need_bytes)?;
    dst.ensure_size(src.rows, src.cols, 1, ElementType::F32)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let src_data = src.data.as_slice();
    let src_step = src.step;

    match dist_type {
        DistanceType::L1 => {
            let (dist, _) = take_aligned_slice_mut::<u32>(scratch_buf, total_pixels);
            distance_transform_l1(src_data, src_step, rows, cols, dist, &mut dst.data);
        }
        DistanceType::C => {
            let (dist, _) = take_aligned_slice_mut::<u32>(scratch_buf, total_pixels);
            distance_transform_chessboard(src_data, src_step, rows, cols, dist, &mut dst.data);
        }
        DistanceType::L2 => {
            let (g_col, rest) = take_aligned_slice_mut::<u32>(scratch_buf, total_pixels);
            let (f_row, rest) = take_aligned_slice_mut::<u64>(rest, cols);
            let (v_env, rest) = take_aligned_slice_mut::<usize>(rest, cols);
            let (z_env, _) = take_aligned_slice_mut::<f64>(rest, cols + 1);
            distance_transform_l2(
                src_data,
                src_step,
                rows,
                cols,
                g_col,
                f_row,
                v_env,
                z_env,
                &mut dst.data,
            );
        }
    }

    Ok(())
}

// ============================================================================
// Private Implementation: Connected Components
// ============================================================================

/// Shared implementation for `connected_components` and `connected_components_with_stats_into`.
fn connected_components_impl(
    src: &Mat,
    connectivity: Connectivity,
    labels: &mut Vec<u32>,
    stats_opt: Option<&mut Vec<ComponentStats>>,
    scratch: &mut ScratchBuf,
) -> Result<u32> {
    validate_binary_u8_src(src, "connected_components")?;

    let rows = src.rows as usize;
    let cols = src.cols as usize;
    let total_pixels = rows.checked_mul(cols).ok_or_else(|| {
        RustCvError::InvalidDimensions("connected_components: pixel count overflow".to_string())
    })?;

    // Graph-theoretic tight upper bound on provisional labels:
    // Every pixel creating a fresh provisional label has neither a West nor a North foreground
    // neighbor, forming an independent set on the bipartite `rows × cols` grid graph.
    // Its maximum cardinality is `ceil(rows * cols / 2)`, plus 1 slot for background label `0`.
    let max_labels = total_pixels.div_ceil(2).checked_add(1).ok_or_else(|| {
        RustCvError::InvalidDimensions("connected_components: label bound overflow".to_string())
    })?;
    if max_labels > u32::MAX as usize {
        return Err(RustCvError::InvalidDimensions(format!(
            "connected_components: maximum provisional label count {max_labels} exceeds u32::MAX"
        )));
    }

    // Scratch layout:
    // - `remap: [u32; max_labels]` stays live across flatten and Pass 2.
    // - Trailing region is reused across disjoint phases:
    //   - Pass 1 + flatten: `parent: [u32; max_labels]`
    //   - Pass 2 (when `stats_opt.is_some()`): `sum_x: [u64; num_labels]` + `sum_y: [u64; num_labels]`
    let b_remap = bytes_for_aligned::<u32>(max_labels)?;
    let b_parent = bytes_for_aligned::<u32>(max_labels)?;
    let b_sums = if stats_opt.is_some() {
        let b_one = bytes_for_aligned::<u64>(max_labels)?;
        b_one.checked_mul(2).ok_or_else(|| {
            RustCvError::MemoryLimitExceeded(
                "connected_components: scratch size overflow".to_string(),
            )
        })?
    } else {
        0
    };
    let need_bytes = b_remap.checked_add(b_parent.max(b_sums)).ok_or_else(|| {
        RustCvError::MemoryLimitExceeded("connected_components: scratch size overflow".to_string())
    })?;

    // Reserve scratch and `labels` BEFORE mutating any caller-owned buffers (strong exception safety).
    let scratch_buf = scratch.try_as_mut_slice(need_bytes)?;
    if labels.capacity() < total_pixels {
        let additional = total_pixels - labels.len();
        labels.try_reserve(additional).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "connected_components: failed to reserve {total_pixels} u32 labels"
            ))
        })?;
    }

    let (remap, phase_tail) = take_aligned_slice_mut::<u32>(scratch_buf, max_labels);
    let src_data = src.data.as_slice();
    let src_step = src.step;

    // Resize `labels` without reallocating (capacity already guaranteed >= total_pixels).
    labels.resize(total_pixels, 0);

    // ---- Pass 1: Scanline provisional labeling + DSU union (always linking higher -> lower) ----
    let num_labels: u32 = {
        let (parent, _) = take_aligned_slice_mut::<u32>(phase_tail, max_labels);
        parent[0] = 0;
        let mut next_label = 1u32;

        match connectivity {
            Connectivity::Four => {
                // Row 0 has no North neighbor.
                {
                    let s_row = &src_data[..cols];
                    let l_row = &mut labels[..cols];
                    let mut lw = 0u32;
                    for c in 0..cols {
                        if s_row[c] == 0 {
                            l_row[c] = 0;
                            lw = 0;
                        } else if lw != 0 {
                            l_row[c] = lw;
                        } else {
                            let lbl = next_label;
                            next_label += 1;
                            parent[lbl as usize] = lbl;
                            l_row[c] = lbl;
                            lw = lbl;
                        }
                    }
                }

                for r in 1..rows {
                    let s_off = r * src_step;
                    let s_row = &src_data[s_off..s_off + cols];
                    let (prev_all, curr_all) = labels.split_at_mut(r * cols);
                    let prev_row = &prev_all[(r - 1) * cols..];
                    let curr_row = &mut curr_all[..cols];

                    let mut lw = 0u32;
                    for c in 0..cols {
                        if s_row[c] == 0 {
                            curr_row[c] = 0;
                            lw = 0;
                            continue;
                        }
                        let ln = prev_row[c];
                        let assigned = match (lw != 0, ln != 0) {
                            (false, false) => {
                                let lbl = next_label;
                                next_label += 1;
                                parent[lbl as usize] = lbl;
                                lbl
                            }
                            (true, false) => lw,
                            (false, true) => ln,
                            (true, true) => {
                                if lw == ln {
                                    lw
                                } else {
                                    union_roots(parent, lw, ln)
                                }
                            }
                        };
                        curr_row[c] = assigned;
                        lw = assigned;
                    }
                }
            }
            Connectivity::Eight => {
                // Row 0 has no North neighbors (identical to 4-connectivity on row 0).
                {
                    let s_row = &src_data[..cols];
                    let l_row = &mut labels[..cols];
                    let mut lw = 0u32;
                    for c in 0..cols {
                        if s_row[c] == 0 {
                            l_row[c] = 0;
                            lw = 0;
                        } else if lw != 0 {
                            l_row[c] = lw;
                        } else {
                            let lbl = next_label;
                            next_label += 1;
                            parent[lbl as usize] = lbl;
                            l_row[c] = lbl;
                            lw = lbl;
                        }
                    }
                }

                // Rows 1..rows: Wu-Otoo-Suzuki / Rosenfeld optimal decision tree:
                // - If `N != 0`, `{NW, NE, W}` are all 8-adjacent to `N` and already merged with `N`.
                // - Else if `W != 0`, `NW` is directly North of `W` (already merged); only check `NE`.
                // - Else check `NW` and `NE` (which are distance 2 apart and not adjacent to each other).
                for r in 1..rows {
                    let s_off = r * src_step;
                    let s_row = &src_data[s_off..s_off + cols];
                    let (prev_all, curr_all) = labels.split_at_mut(r * cols);
                    let prev_row = &prev_all[(r - 1) * cols..];
                    let curr_row = &mut curr_all[..cols];

                    let mut lw = 0u32;
                    for c in 0..cols {
                        if s_row[c] == 0 {
                            curr_row[c] = 0;
                            lw = 0;
                            continue;
                        }
                        let ln = prev_row[c];
                        let assigned = if ln != 0 {
                            ln
                        } else {
                            let lne = if c + 1 < cols { prev_row[c + 1] } else { 0 };
                            if lw != 0 {
                                if lne != 0 && lne != lw {
                                    union_roots(parent, lw, lne)
                                } else {
                                    lw
                                }
                            } else {
                                let lnw = if c > 0 { prev_row[c - 1] } else { 0 };
                                match (lnw != 0, lne != 0) {
                                    (false, false) => {
                                        let lbl = next_label;
                                        next_label += 1;
                                        parent[lbl as usize] = lbl;
                                        lbl
                                    }
                                    (true, false) => lnw,
                                    (false, true) => lne,
                                    (true, true) => {
                                        if lnw == lne {
                                            lnw
                                        } else {
                                            union_roots(parent, lnw, lne)
                                        }
                                    }
                                }
                            }
                        };
                        curr_row[c] = assigned;
                        lw = assigned;
                    }
                }
            }
        }

        // ---- Flatten DSU forest & assign strictly canonical row-major labels ----
        // Invariant: `parent[lbl] <= lbl` for all `lbl in 1..next_label` (maintained by
        // `union_roots` always linking higher -> lower and path compression only pointing to
        // ancestors <= node). Therefore visiting `lbl` in ascending order visits every root
        // strictly before any non-root pointing to it, producing canonical row-major IDs.
        remap[0] = 0;
        let mut canonical = 1u32;
        for lbl in 1..next_label as usize {
            let p = parent[lbl] as usize;
            if p == lbl {
                remap[lbl] = canonical;
                canonical += 1;
            } else {
                remap[lbl] = remap[p];
            }
        }
        canonical
    };

    // ---- Pass 2: Remap provisional labels to canonical IDs (and optionally accumulate stats) ----
    if let Some(stats) = stats_opt {
        let nl = num_labels as usize;
        if stats.capacity() < nl {
            let additional = nl - stats.len();
            stats.try_reserve(additional).map_err(|_| {
                RustCvError::MemoryLimitExceeded(format!(
                    "connected_components: failed to reserve {nl} ComponentStats entries"
                ))
            })?;
        }
        // Initialize `width`/`height` temporarily as `max_x`/`max_y` sentinels (`i32::MIN`)
        // to avoid extra scratch arrays; converted to `max - min + 1` in the finalize loop.
        stats.clear();
        stats.resize(
            nl,
            ComponentStats {
                left: i32::MAX,
                top: i32::MAX,
                width: i32::MIN,
                height: i32::MIN,
                area: 0,
                centroid_x: 0.0,
                centroid_y: 0.0,
            },
        );

        let (sum_x, rest) = take_aligned_slice_mut::<u64>(phase_tail, nl);
        let (sum_y, _) = take_aligned_slice_mut::<u64>(rest, nl);
        sum_x.fill(0);
        sum_y.fill(0);

        for r in 0..rows {
            let r_i32 = r as i32;
            let r_u64 = r as u64;
            let row_labels = &mut labels[r * cols..(r + 1) * cols];
            for (c, slot) in row_labels.iter_mut().enumerate() {
                let lbl = remap[*slot as usize];
                *slot = lbl;
                let li = lbl as usize;
                let c_i32 = c as i32;
                let st = &mut stats[li];
                if c_i32 < st.left {
                    st.left = c_i32;
                }
                if r_i32 < st.top {
                    st.top = r_i32;
                }
                if c_i32 > st.width {
                    st.width = c_i32;
                }
                if r_i32 > st.height {
                    st.height = r_i32;
                }
                st.area += 1;
                sum_x[li] += c as u64;
                sum_y[li] += r_u64;
            }
        }

        for (li, st) in stats.iter_mut().enumerate() {
            if st.area == 0 {
                st.left = 0;
                st.top = 0;
                st.width = 0;
                st.height = 0;
                st.centroid_x = 0.0;
                st.centroid_y = 0.0;
            } else {
                st.width = st.width - st.left + 1;
                st.height = st.height - st.top + 1;
                let inv_area = 1.0 / (st.area as f64);
                st.centroid_x = (sum_x[li] as f64) * inv_area;
                st.centroid_y = (sum_y[li] as f64) * inv_area;
            }
        }
    } else {
        for slot in labels.iter_mut() {
            *slot = remap[*slot as usize];
        }
    }

    Ok(num_labels)
}

/// Find the DSU root of `x` with full path compression (strictly preserving `parent[i] <= i`).
#[inline]
fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
    let mut root = x;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while x != root {
        let next = parent[x as usize];
        parent[x as usize] = root;
        x = next;
    }
    root
}

/// Merge equivalence classes of `a` and `b`, always linking the higher root to the lower root
/// so the earliest row-major provisional label remains the canonical representative.
#[inline]
fn union_roots(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra == rb {
        return ra;
    }
    if ra < rb {
        parent[rb as usize] = ra;
        ra
    } else {
        parent[ra as usize] = rb;
        rb
    }
}

// ============================================================================
// Private Implementation: Exact Distance Transform (L1, C, L2)
// ============================================================================

/// Sentinel representing `+infinity` in `u32` integer distance planes.
/// Strictly larger than any finite distance on any valid `i32 × i32` image (`<= 2*(i32::MAX-1)`).
const INF_U32: u32 = u32::MAX;

/// Sentinel representing `+infinity` in `u64` squared Euclidean distance sweeps.
const INF_SQ: u64 = u64::MAX;

/// Exact two-pass Rosenfeld-Pfaltz `L1` (Manhattan) distance transform.
fn distance_transform_l1(
    src_data: &[u8],
    src_step: usize,
    rows: usize,
    cols: usize,
    dist: &mut [u32],
    dst_bytes: &mut [u8],
) {
    // Forward pass (top-left -> bottom-right): propagates North and West.
    for r in 0..rows {
        let s_row = &src_data[r * src_step..r * src_step + cols];
        let row_off = r * cols;
        for c in 0..cols {
            if s_row[c] == 0 {
                dist[row_off + c] = 0;
            } else {
                let mut best = INF_U32;
                if r > 0 {
                    best = best.min(dist[row_off - cols + c].saturating_add(1));
                }
                if c > 0 {
                    best = best.min(dist[row_off + c - 1].saturating_add(1));
                }
                dist[row_off + c] = best;
            }
        }
    }

    // Backward pass (bottom-right -> top-left): propagates South and East.
    for r in (0..rows).rev() {
        let row_off = r * cols;
        for c in (0..cols).rev() {
            let mut best = dist[row_off + c];
            if best == 0 {
                continue;
            }
            if r + 1 < rows {
                best = best.min(dist[row_off + cols + c].saturating_add(1));
            }
            if c + 1 < cols {
                best = best.min(dist[row_off + c + 1].saturating_add(1));
            }
            dist[row_off + c] = best;
        }
    }

    write_u32_dist_as_f32(dist, dst_bytes);
}

/// Exact two-pass Rosenfeld-Pfaltz `C` (Chessboard / Chebyshev) distance transform.
fn distance_transform_chessboard(
    src_data: &[u8],
    src_step: usize,
    rows: usize,
    cols: usize,
    dist: &mut [u32],
    dst_bytes: &mut [u8],
) {
    // Forward pass (top-left -> bottom-right): propagates NW, N, NE, W.
    for r in 0..rows {
        let s_row = &src_data[r * src_step..r * src_step + cols];
        let row_off = r * cols;
        for c in 0..cols {
            if s_row[c] == 0 {
                dist[row_off + c] = 0;
            } else {
                let mut best = INF_U32;
                if r > 0 {
                    let prev_off = row_off - cols;
                    best = best.min(dist[prev_off + c].saturating_add(1));
                    if c > 0 {
                        best = best.min(dist[prev_off + c - 1].saturating_add(1));
                    }
                    if c + 1 < cols {
                        best = best.min(dist[prev_off + c + 1].saturating_add(1));
                    }
                }
                if c > 0 {
                    best = best.min(dist[row_off + c - 1].saturating_add(1));
                }
                dist[row_off + c] = best;
            }
        }
    }

    // Backward pass (bottom-right -> top-left): propagates SE, S, SW, E.
    for r in (0..rows).rev() {
        let row_off = r * cols;
        for c in (0..cols).rev() {
            let mut best = dist[row_off + c];
            if best == 0 {
                continue;
            }
            if r + 1 < rows {
                let next_off = row_off + cols;
                best = best.min(dist[next_off + c].saturating_add(1));
                if c > 0 {
                    best = best.min(dist[next_off + c - 1].saturating_add(1));
                }
                if c + 1 < cols {
                    best = best.min(dist[next_off + c + 1].saturating_add(1));
                }
            }
            if c + 1 < cols {
                best = best.min(dist[row_off + c + 1].saturating_add(1));
            }
            dist[row_off + c] = best;
        }
    }

    write_u32_dist_as_f32(dist, dst_bytes);
}

/// Exact `O(W * H)` Euclidean (`L2`) distance transform:
/// 1. Row-major vertical 1D binary distance pass computing `g[r, c] = min_{r0: src(r0,c)==0} |r-r0|`.
/// 2. Row-by-row Felzenszwalb-Huttenlocher 1D squared Euclidean lower-envelope sweep on
///    `f[c] = g[r, c]^2`, taking `sqrt` directly into tightly packed `F32` bytes.
#[allow(clippy::too_many_arguments)]
fn distance_transform_l2(
    src_data: &[u8],
    src_step: usize,
    rows: usize,
    cols: usize,
    g_col: &mut [u32],
    f_row: &mut [u64],
    v_env: &mut [usize],
    z_env: &mut [f64],
    dst_bytes: &mut [u8],
) {
    // Stage 1a: Vertical forward sweep (purely row-major for L1/L2 cache locality).
    {
        let s0 = &src_data[..cols];
        for c in 0..cols {
            g_col[c] = if s0[c] == 0 { 0 } else { INF_U32 };
        }
    }
    for r in 1..rows {
        let s_row = &src_data[r * src_step..r * src_step + cols];
        let (prev_all, curr_all) = g_col.split_at_mut(r * cols);
        let prev_row = &prev_all[(r - 1) * cols..];
        let curr_row = &mut curr_all[..cols];
        for c in 0..cols {
            curr_row[c] = if s_row[c] == 0 {
                0
            } else {
                prev_row[c].saturating_add(1)
            };
        }
    }

    // Stage 1b: Vertical backward sweep (row-major bottom-to-top).
    for r in (0..rows.saturating_sub(1)).rev() {
        let (curr_all, next_all) = g_col.split_at_mut((r + 1) * cols);
        let curr_row = &mut curr_all[r * cols..];
        let next_row = &next_all[..cols];
        for c in 0..cols {
            let cand = next_row[c].saturating_add(1);
            if cand < curr_row[c] {
                curr_row[c] = cand;
            }
        }
    }

    // Stage 2: Horizontal 1D Felzenszwalb-Huttenlocher lower-envelope sweep per row.
    let (dst_chunks, rem) = dst_bytes.as_chunks_mut::<4>();
    debug_assert!(rem.is_empty());

    for r in 0..rows {
        let g_row = &g_col[r * cols..(r + 1) * cols];
        let out_row = &mut dst_chunks[r * cols..(r + 1) * cols];

        // Convert vertical distances to exact `u64` squared distances and find the first finite site.
        let mut first_finite = None;
        for c in 0..cols {
            let g = g_row[c];
            if g == INF_U32 {
                f_row[c] = INF_SQ;
            } else {
                let gu = u64::from(g);
                f_row[c] = gu * gu;
                if first_finite.is_none() {
                    first_finite = Some(c);
                }
            }
        }

        let Some(q0) = first_finite else {
            // No background pixel anywhere in this image (every column was `INF_U32`).
            let inf_bytes = f32::INFINITY.to_ne_bytes();
            for slot in out_row.iter_mut() {
                *slot = inf_bytes;
            }
            continue;
        };

        // Construct the lower envelope of parabolas `y_q(x) = (x - q)^2 + f_row[q]`.
        let mut k = 0usize;
        v_env[0] = q0;
        z_env[0] = f64::NEG_INFINITY;
        z_env[1] = f64::INFINITY;

        for (q, &fq) in f_row.iter().enumerate().skip(q0 + 1) {
            if fq == INF_SQ {
                continue;
            }
            // Intersection of `y_q(x)` and `y_r(x)` (`q > r`):
            //   x = ((f[q] - f[r]) + (q^2 - r^2)) / (2 * (q - r))
            // Evaluated in exact `i128` numerator to avoid cancellation or overflow.
            loop {
                let r_idx = v_env[k];
                let num = (i128::from(fq) - i128::from(f_row[r_idx]))
                    + (q as i128 - r_idx as i128) * (q as i128 + r_idx as i128);
                let s = (num as f64) / (2.0 * (q - r_idx) as f64);
                if s <= z_env[k] {
                    // `s` is always finite while `z_env[0] == -inf`, so `k > 0` holds here.
                    k -= 1;
                } else {
                    k += 1;
                    v_env[k] = q;
                    z_env[k] = s;
                    z_env[k + 1] = f64::INFINITY;
                    break;
                }
            }
        }

        // Evaluate the lower envelope monotonically across `p = 0..cols`.
        let mut env_idx = 0usize;
        for (p, slot) in out_row.iter_mut().enumerate() {
            let pf = p as f64;
            while z_env[env_idx + 1] < pf {
                env_idx += 1;
            }
            let q = v_env[env_idx];
            let dx = p.abs_diff(q) as u64;
            let dist_sq = dx * dx + f_row[q];
            let dist_f32 = (dist_sq as f64).sqrt() as f32;
            *slot = dist_f32.to_ne_bytes();
        }
    }
}

/// Convert `u32` exact integer distances (`INF_U32` -> `+inf`) into tightly packed `F32` bytes.
#[inline]
fn write_u32_dist_as_f32(dist: &[u32], dst_bytes: &mut [u8]) {
    let (dst_chunks, rem) = dst_bytes.as_chunks_mut::<4>();
    debug_assert!(rem.is_empty());
    for (slot, &d) in dst_chunks.iter_mut().zip(dist) {
        let v = if d == INF_U32 {
            f32::INFINITY
        } else {
            d as f32
        };
        *slot = v.to_ne_bytes();
    }
}

// ============================================================================
// Private Helpers: Validation & Aligned Scratch Carving
// ============================================================================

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

/// Sealed marker trait for plain numeric primitives where every initialized bit pattern is valid.
trait PlainPod: Copy {}
impl PlainPod for u32 {}
impl PlainPod for u64 {}
impl PlainPod for usize {}
impl PlainPod for f64 {}

/// Computes the byte count needed to carve an aligned `&mut [T]` of length `count` from an
/// arbitrarily aligned `&mut [u8]` buffer (includes `align_of::<T>() - 1` worst-case padding).
#[inline]
fn bytes_for_aligned<T: PlainPod>(count: usize) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }
    count
        .checked_mul(core::mem::size_of::<T>())
        .and_then(|b| b.checked_add(core::mem::align_of::<T>() - 1))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("binary: aligned scratch size overflow".to_string())
        })
}

/// Carves a properly aligned `&mut [T]` of length `count` from the front of `buf`, returning
/// `(typed_slice, remaining_tail)`.
///
/// Callers must guarantee `buf.len() >= bytes_for_aligned::<T>(count)`.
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
    // - `head` is an exclusive `&mut [u8]` of initialized bytes of length `count * size_of::<T>()`.
    // - `head.as_mut_ptr()` is aligned to `align_of::<T>()` by `align_offset(align)`.
    // - `T: PlainPod` guarantees every initialized bit pattern is valid with no padding/niches.
    // - `head` and `tail` are disjoint slices from `split_at_mut` inheriting `buf`'s lifetime.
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
    fn ccl_4_and_8_connectivity_u_shape_checkerboard_and_edge_cases() {
        // U-shape + inner island: U-shape starts at (0,0) so it MUST receive label 1 even though
        // its right arm merges at row 3; the island at (1,2) must receive label 2.
        #[rustfmt::skip]
        let u_mask = [
            1, 0, 0, 0, 1,
            1, 0, 9, 0, 1,
            1, 0, 0, 0, 1,
            1, 1, 1, 1, 1,
        ];
        let u_mat = make_strided_mask(4, 5, 3, &u_mask);

        let cc4 = connected_components_with_stats(&u_mat, Connectivity::Four).unwrap();
        assert_eq!(cc4.num_labels, 3);
        assert_eq!(cc4.label_at(0, 0), Some(1));
        assert_eq!(cc4.label_at(0, 4), Some(1));
        assert_eq!(cc4.label_at(1, 2), Some(2));
        assert_eq!(cc4.label_at(0, 1), Some(0));
        assert_eq!(cc4.label_at(-1, 0), None);
        assert_eq!(cc4.label_at(4, 0), None);
        assert_eq!(cc4.label_at(0, 5), None);
        assert_eq!(cc4.stats[1].left, 0);
        assert_eq!(cc4.stats[1].top, 0);
        assert_eq!(cc4.stats[1].width, 5);
        assert_eq!(cc4.stats[1].height, 4);
        assert_eq!(cc4.stats[1].area, 11);
        assert_eq!(cc4.stats[2].left, 2);
        assert_eq!(cc4.stats[2].top, 1);
        assert_eq!(cc4.stats[2].width, 1);
        assert_eq!(cc4.stats[2].height, 1);
        assert_eq!(cc4.stats[2].area, 1);
        assert!((cc4.stats[2].centroid_x - 2.0).abs() < 1e-12);
        assert!((cc4.stats[2].centroid_y - 1.0).abs() < 1e-12);

        // 3x3 checkerboard: 5 components under 4-conn, 1 component under 8-conn.
        #[rustfmt::skip]
        let cb = [
            1, 0, 1,
            0, 1, 0,
            1, 0, 1,
        ];
        let cb_mat = make_strided_mask(3, 3, 5, &cb);
        let cb4 = connected_components(&cb_mat, Connectivity::Four).unwrap();
        let cb8 = connected_components(&cb_mat, Connectivity::Eight).unwrap();
        assert_eq!(cb4.num_labels, 6);
        assert!(cb4.stats.is_empty());
        assert_eq!(cb8.num_labels, 2);
        assert_eq!(cb8.label_at(2, 2), Some(1));

        // All-zero and all-foreground edge cases (verifying background stats[0] semantics).
        let all_zero = make_strided_mask(2, 3, 2, &[0; 6]);
        let z_cc = connected_components_with_stats(&all_zero, Connectivity::Eight).unwrap();
        assert_eq!(z_cc.num_labels, 1);
        assert_eq!(z_cc.stats[0].area, 6);
        assert_eq!(z_cc.stats[0].width, 3);
        assert_eq!(z_cc.stats[0].height, 2);

        let all_fg = make_strided_mask(2, 3, 2, &[255; 6]);
        let f_cc = connected_components_with_stats(&all_fg, Connectivity::Four).unwrap();
        assert_eq!(f_cc.num_labels, 2);
        assert_eq!(f_cc.stats[0].area, 0);
        assert_eq!(f_cc.stats[0].width, 0);
        assert_eq!(f_cc.stats[0].height, 0);
        assert_eq!(f_cc.stats[1].area, 6);

        // Reuse `_into` across images + strong exception safety on invalid input.
        let mut labels = Vec::new();
        let mut stats = Vec::new();
        let mut scratch = ScratchBuf::new();
        assert_eq!(
            connected_components_with_stats_into(
                &cb_mat,
                Connectivity::Four,
                &mut labels,
                &mut stats,
                &mut scratch,
            )
            .unwrap(),
            6
        );
        let snap_labels = labels.clone();
        let snap_stats = stats.clone();
        assert!(connected_components_with_stats_into(
            &Mat::empty(),
            Connectivity::Four,
            &mut labels,
            &mut stats,
            &mut scratch,
        )
        .is_err());
        assert_eq!(labels, snap_labels);
        assert_eq!(stats, snap_stats);
    }

    #[test]
    fn distance_transform_l1_l2_c_exact_and_edge_cases() {
        // Non-square 4x5 binary grid with columns containing NO zeros (columns 1, 2, 3) to
        // exercise the `INF_U32 -> INF_SQ` empty-column handling in Felzenszwalb-Huttenlocher.
        #[rustfmt::skip]
        let mask = [
            0, 1, 1, 1, 1,
            1, 1, 1, 1, 1,
            1, 1, 1, 1, 1,
            1, 1, 1, 1, 0,
        ];
        let mat = make_strided_mask(4, 5, 3, &mask);

        // Reuse `dst` and `scratch` pre-filled with garbage bytes to verify no stale reads.
        let mut dst = Mat::empty();
        let mut scratch = ScratchBuf::new();
        scratch.as_mut_slice(1024).fill(0xFE);

        // Check L1, C, and L2 against closed-form min to {(0,0), (3,4)}.
        for (dt, name) in [
            (DistanceType::L1, "L1"),
            (DistanceType::C, "C"),
            (DistanceType::L2, "L2"),
        ] {
            distance_transform_into(&mat, &mut dst, dt, &mut scratch).unwrap();
            let alloc_out = distance_transform(&mat, dt).unwrap();
            assert_eq!(dst.data, alloc_out.data, "{name} into vs alloc mismatch");
            for r in 0..4i32 {
                for c in 0..5i32 {
                    let got = dst.at_f32(r, c).unwrap();
                    let d0 = match dt {
                        DistanceType::L1 => (r + c) as f32,
                        DistanceType::C => r.max(c) as f32,
                        DistanceType::L2 => ((r * r + c * c) as f64).sqrt() as f32,
                    };
                    let dr1 = (3 - r).abs();
                    let dc1 = (4 - c).abs();
                    let d1 = match dt {
                        DistanceType::L1 => (dr1 + dc1) as f32,
                        DistanceType::C => dr1.max(dc1) as f32,
                        DistanceType::L2 => ((dr1 * dr1 + dc1 * dc1) as f64).sqrt() as f32,
                    };
                    let exp = d0.min(d1);
                    assert!(
                        (got - exp).abs() <= 1e-6,
                        "{name} ({r},{c}): got {got}, expected {exp}"
                    );
                }
            }
        }

        // All-zero -> 0.0 everywhere; all-foreground -> +inf everywhere.
        let all_zero = make_strided_mask(2, 3, 2, &[0; 6]);
        let all_fg = make_strided_mask(2, 3, 2, &[1; 6]);
        for dt in [DistanceType::L1, DistanceType::L2, DistanceType::C] {
            let z = distance_transform(&all_zero, dt).unwrap();
            for r in 0..2 {
                for c in 0..3 {
                    assert_eq!(z.at_f32(r, c), Some(0.0));
                }
            }
            let f = distance_transform(&all_fg, dt).unwrap();
            for r in 0..2 {
                for c in 0..3 {
                    let v = f.at_f32(r, c).unwrap();
                    assert!(v.is_infinite() && v.is_sign_positive());
                }
            }
        }

        // Strong exception safety on invalid inputs.
        let snap = dst.data.clone();
        let ch3 = Mat::try_new(3, 3, 3).unwrap();
        assert!(distance_transform_into(&ch3, &mut dst, DistanceType::L2, &mut scratch).is_err());
        assert_eq!(dst.data, snap);
    }

    #[test]
    fn scratch_aligned_slice_handles_all_misalignments() {
        let mut backing = vec![0x5Au8; 256];
        for shift in 0..8usize {
            let sub = &mut backing[shift..];
            let (u32s, rest) = take_aligned_slice_mut::<u32>(sub, 5);
            assert_eq!(u32s.len(), 5);
            for (i, v) in u32s.iter_mut().enumerate() {
                *v = (i as u32) + 10;
            }
            let (f64s, rest) = take_aligned_slice_mut::<f64>(rest, 4);
            assert_eq!(f64s.len(), 4);
            for (i, v) in f64s.iter_mut().enumerate() {
                *v = (i as f64) * 1.5;
            }
            let (empty, _) = take_aligned_slice_mut::<u64>(rest, 0);
            assert!(empty.is_empty());
            assert_eq!(u32s[4], 14);
            assert_eq!(f64s[3], 4.5);
        }
    }
}
