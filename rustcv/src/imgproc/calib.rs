//! Camera calibration, planar homography estimation ([`find_homography`]), and Brown-Conrady
//! lens undistortion ([`init_undistort_rectify_map`], [`init_undistort_rectify_map_into`],
//! [`undistort`], [`undistort_into`]).
//!
//! ## Zero-Dependency Numerical Linear Algebra
//!
//! [`find_homography`] estimates a 3×3 planar projective transformation `H` mapping `src_pts` to
//! `dst_pts` with zero external linear-algebra crates:
//! 1. **Hartley Isotropic Normalization**: Translates centroids to `(0, 0)` and scales mean radius
//!    to `sqrt(2)` for optimal conditioning of the Direct Linear Transform (DLT).
//! 2. **Normalized DLT via Symmetric `9×9` Jacobi Eigendecomposition**: Forms the positive
//!    semi-definite Gram matrix `M = A^T A` on the stack (`[f64; 9]; 9`) and extracts its smallest
//!    eigenvector via classical Rutishauser Jacobi rotations.
//! 3. **Deterministic SplitMix64 RANSAC + Final Polish**: Samples non-degenerate 4-point quads,
//!    adapts the iteration limit via Hartley & Zisserman Eq. 4.18, and polishes the winning model
//!    over all inliers via normalized DLT. The output `[f64; 9]` plugs directly into
//!    [`crate::imgproc::warp_perspective`] and [`crate::imgproc::warp_perspective_into`].
//!
//! ## Brown-Conrady Lens Undistortion
//!
//! [`init_undistort_rectify_map_into`] evaluates the exact 5-parameter radial (`k1, k2, k3`) +
//! tangential (`p1, p2`) distortion model in `f64` precision across uniform parallel row stripes
//! (`for_each_uniform_row_stripe_pair_mut`) to produce `F32` lookup maps directly consumable by
//! [`crate::imgproc::remap_into`] with **0 steady-state heap allocations** and `0 LSB` parallel
//! determinism.

use crate::core::mat::{ElementType, Mat};
use crate::core::parallel::for_each_uniform_row_stripe_pair_mut;
use crate::error::{Result, RustCvError};
use crate::imgproc::resize::Interpolation;
use crate::imgproc::warp::{remap_into, BorderMode};

/// Configuration for RANSAC planar homography estimation in [`find_homography`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HomographyConfig {
    /// Maximum Euclidean reprojection error (in destination pixels) for a correspondence to be
    /// classified as an inlier (default: `3.0`).
    pub ransac_reproj_threshold: f64,
    /// Maximum number of RANSAC minimal 4-point iterations (`0` runs direct DLT on all points;
    /// default: `2000`).
    pub max_iters: usize,
    /// Target probability in `(0.0, 1.0)` that at least one minimal sample is outlier-free
    /// (default: `0.995`).
    pub confidence: f64,
    /// Deterministic PRNG seed for SplitMix64 RANSAC sampling (default: `0x5255_5354_4356_3036`).
    pub seed: u64,
}

impl Default for HomographyConfig {
    fn default() -> Self {
        Self {
            ransac_reproj_threshold: 3.0,
            max_iters: 2000,
            confidence: 0.995,
            seed: 0x5255_5354_4356_3036,
        }
    }
}

/// Estimated planar homography and RANSAC inlier classification returned by [`find_homography`].
#[derive(Debug, Clone, PartialEq)]
pub struct HomographyResult {
    /// Row-major 3×3 forward homography `[h00, h01, h02, h10, h11, h12, h20, h21, h22]` mapping
    /// `src_pts -> dst_pts`, normalized so `matrix[8] == 1.0` when `|matrix[8]| > 1e-12`.
    pub matrix: [f64; 9],
    /// Per-correspondence inlier mask (`inlier_mask.len() == src_pts.len()`).
    pub inlier_mask: Vec<bool>,
    /// Total number of inliers (`inlier_mask.iter().filter(|&&b| b).count()`).
    pub inliers: usize,
}

/// Pinhole camera intrinsic matrix parameters `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraIntrinsics {
    /// Horizontal focal length in pixels (`fx > 0`).
    pub fx: f64,
    /// Vertical focal length in pixels (`fy > 0`).
    pub fy: f64,
    /// Horizontal optical center (principal point) in pixels.
    pub cx: f64,
    /// Vertical optical center (principal point) in pixels.
    pub cy: f64,
}

/// 5-parameter OpenCV / Brown-Conrady radial (`k1, k2, k3`) and tangential (`p1, p2`) lens
/// distortion coefficients.
///
/// `Default::default()` produces all zeros (ideal distortion-free pinhole camera).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DistortionCoeffs {
    /// First radial distortion coefficient (`r^2` term).
    pub k1: f64,
    /// Second radial distortion coefficient (`r^4` term).
    pub k2: f64,
    /// First tangential (decentering) distortion coefficient.
    pub p1: f64,
    /// Second tangential (decentering) distortion coefficient.
    pub p2: f64,
    /// Third radial distortion coefficient (`r^6` term).
    pub k3: f64,
}

/// Estimate a 3×3 forward planar homography mapping `src_pts` to `dst_pts` using Hartley-normalized
/// DLT and deterministic SplitMix64 RANSAC.
///
/// Passing `config == None` uses [`HomographyConfig::default()`]. When `src_pts.len() == 4` or
/// `config.max_iters == 0`, solves directly via normalized DLT without RANSAC sampling.
///
/// # Errors
///
/// Returns [`RustCvError::InvalidDimensions`] if:
/// - `src_pts.len() != dst_pts.len()` or fewer than 4 correspondences are provided,
/// - any coordinate or config parameter is non-finite or out of range, or
/// - no non-degenerate, non-singular homography with at least 4 inliers exists (e.g., collinear
///   or coincident points).
pub fn find_homography(
    src_pts: &[(f64, f64)],
    dst_pts: &[(f64, f64)],
    config: Option<HomographyConfig>,
) -> Result<HomographyResult> {
    let n = src_pts.len();
    if n != dst_pts.len() {
        return Err(RustCvError::InvalidDimensions(format!(
            "find_homography: point count mismatch (src={}, dst={})",
            src_pts.len(),
            dst_pts.len()
        )));
    }
    if n < 4 {
        return Err(RustCvError::InvalidDimensions(format!(
            "find_homography requires at least 4 point correspondences, got {n}"
        )));
    }
    for (i, (&(sx, sy), &(dx, dy))) in src_pts.iter().zip(dst_pts).enumerate() {
        if !sx.is_finite() || !sy.is_finite() || !dx.is_finite() || !dy.is_finite() {
            return Err(RustCvError::InvalidDimensions(format!(
                "find_homography: non-finite coordinate at index {i}"
            )));
        }
    }

    let cfg = config.unwrap_or_default();
    if !cfg.ransac_reproj_threshold.is_finite() || cfg.ransac_reproj_threshold <= 0.0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "find_homography: ransac_reproj_threshold must be positive and finite, got {}",
            cfg.ransac_reproj_threshold
        )));
    }
    if !cfg.confidence.is_finite() || cfg.confidence <= 0.0 || cfg.confidence >= 1.0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "find_homography: confidence must be in (0, 1), got {}",
            cfg.confidence
        )));
    }

    let thresh2 = cfg.ransac_reproj_threshold * cfg.ransac_reproj_threshold;

    // Direct normalized DLT path when exactly 4 points or RANSAC disabled (`max_iters == 0`).
    if n == 4 || cfg.max_iters == 0 {
        if n == 4 {
            let s4 = [src_pts[0], src_pts[1], src_pts[2], src_pts[3]];
            let d4 = [dst_pts[0], dst_pts[1], dst_pts[2], dst_pts[3]];
            if !is_quad_non_degenerate(&s4) || !is_quad_non_degenerate(&d4) {
                return Err(RustCvError::InvalidDimensions(
                    "find_homography: degenerate or collinear 4-point configuration".to_string(),
                ));
            }
        }
        let matrix = solve_dlt_normalized(src_pts, dst_pts).ok_or_else(|| {
            RustCvError::InvalidDimensions(
                "find_homography: failed to solve non-singular homography (collinear/degenerate points)".to_string(),
            )
        })?;
        let (inlier_mask, inliers, _) = evaluate_inliers(&matrix, src_pts, dst_pts, thresh2);
        return Ok(HomographyResult {
            matrix,
            inlier_mask,
            inliers,
        });
    }

    // Deterministic SplitMix64 RANSAC loop with Hartley-Zisserman adaptive iteration cap.
    let mut rng = SplitMix64::new(cfg.seed);
    let mut best_h: Option<[f64; 9]> = None;
    let mut best_inliers: usize = 0;
    let mut best_err_sum: f64 = f64::INFINITY;
    let mut max_iters = cfg.max_iters;
    let mut iter = 0usize;

    while iter < max_iters {
        iter += 1;
        let sample = sample_4_distinct(&mut rng, n);
        let s4 = [
            src_pts[sample[0]],
            src_pts[sample[1]],
            src_pts[sample[2]],
            src_pts[sample[3]],
        ];
        let d4 = [
            dst_pts[sample[0]],
            dst_pts[sample[1]],
            dst_pts[sample[2]],
            dst_pts[sample[3]],
        ];
        if !is_quad_non_degenerate(&s4) || !is_quad_non_degenerate(&d4) {
            continue;
        }
        let Some(candidate) = solve_dlt_normalized(&s4, &d4) else {
            continue;
        };

        let (count, err_sum) = score_homography(&candidate, src_pts, dst_pts, thresh2);
        if count > best_inliers || (count == best_inliers && err_sum < best_err_sum) {
            best_inliers = count;
            best_err_sum = err_sum;
            best_h = Some(candidate);

            if best_inliers == n {
                break;
            }
            if best_inliers >= 4 {
                let ratio = (best_inliers as f64) / (n as f64);
                let p_all_inliers = ratio * ratio * ratio * ratio;
                if p_all_inliers > 1e-12 && p_all_inliers < 1.0 {
                    let denom = (1.0 - p_all_inliers).ln();
                    if denom < 0.0 {
                        let needed = ((1.0 - cfg.confidence).ln() / denom).ceil() as usize;
                        max_iters = max_iters.min(needed.max(1));
                    }
                }
            }
        }
    }

    let initial_h = best_h.filter(|_| best_inliers >= 4).ok_or_else(|| {
        RustCvError::InvalidDimensions(
            "find_homography: RANSAC could not find a non-degenerate homography with >= 4 inliers"
                .to_string(),
        )
    })?;

    let (initial_mask, initial_count, initial_err) =
        evaluate_inliers(&initial_h, src_pts, dst_pts, thresh2);

    // Final normalized DLT polish over all RANSAC inliers; retain polish iff it matches or
    // improves inlier count and residual error.
    let mut inlier_src = Vec::with_capacity(initial_count);
    let mut inlier_dst = Vec::with_capacity(initial_count);
    for (i, &is_in) in initial_mask.iter().enumerate() {
        if is_in {
            inlier_src.push(src_pts[i]);
            inlier_dst.push(dst_pts[i]);
        }
    }

    if let Some(polished) = solve_dlt_normalized(&inlier_src, &inlier_dst) {
        let (pol_mask, pol_count, pol_err) = evaluate_inliers(&polished, src_pts, dst_pts, thresh2);
        if pol_count > initial_count || (pol_count == initial_count && pol_err <= initial_err) {
            return Ok(HomographyResult {
                matrix: polished,
                inlier_mask: pol_mask,
                inliers: pol_count,
            });
        }
    }

    Ok(HomographyResult {
        matrix: initial_h,
        inlier_mask: initial_mask,
        inliers: initial_count,
    })
}

/// Build single-channel `F32` `(map_x, map_y)` remapping tables for Brown-Conrady lens
/// undistortion, returning newly allocated tightly packed [`Mat`] planes directly usable by
/// [`crate::imgproc::remap`] / [`crate::imgproc::remap_into`].
///
/// Passing `new_intrinsics == None` reuses `intrinsics` for the undistorted output view.
///
/// # Errors
///
/// Returns [`RustCvError::InvalidDimensions`] if `width <= 0`, `height <= 0`, `fx <= 0`,
/// `fy <= 0`, or any intrinsic/distortion parameter is non-finite.
pub fn init_undistort_rectify_map(
    intrinsics: CameraIntrinsics,
    dist: DistortionCoeffs,
    new_intrinsics: Option<CameraIntrinsics>,
    width: i32,
    height: i32,
) -> Result<(Mat, Mat)> {
    let mut map_x = Mat::empty();
    let mut map_y = Mat::empty();
    init_undistort_rectify_map_into(
        intrinsics,
        dist,
        new_intrinsics,
        width,
        height,
        &mut map_x,
        &mut map_y,
    )?;
    Ok((map_x, map_y))
}

/// Build single-channel `F32` `(map_x, map_y)` Brown-Conrady lens undistortion lookup tables into
/// caller-owned matrices with zero steady-state heap allocations and deterministic parallelism.
///
/// Validates all parameters and target dimensions before mutating `map_x` or `map_y` (strong
/// exception safety).
///
/// # Errors
///
/// Returns an error if dimensions are non-positive, intrinsics/distortion coefficients are
/// invalid/non-finite, or allocation fails.
pub fn init_undistort_rectify_map_into(
    intrinsics: CameraIntrinsics,
    dist: DistortionCoeffs,
    new_intrinsics: Option<CameraIntrinsics>,
    width: i32,
    height: i32,
    map_x: &mut Mat,
    map_y: &mut Mat,
) -> Result<()> {
    validate_camera_params(intrinsics, dist, new_intrinsics)?;
    if width <= 0 || height <= 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "init_undistort_rectify_map requires positive dimensions, got {width}x{height}"
        )));
    }

    let rows = height as usize;
    let cols = width as usize;
    let row_bytes = cols.checked_mul(4).ok_or_else(|| {
        RustCvError::InvalidDimensions("init_undistort_rectify_map: row byte overflow".to_string())
    })?;
    let total_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
        RustCvError::MemoryLimitExceeded(
            "init_undistort_rectify_map: map byte size overflow".to_string(),
        )
    })?;
    if total_bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(
            "init_undistort_rectify_map: map exceeds address space".to_string(),
        ));
    }

    map_x.ensure_size(height, width, 1, ElementType::F32)?;
    map_y.ensure_size(height, width, 1, ElementType::F32)?;

    let new_k = new_intrinsics.unwrap_or(intrinsics);
    let inv_fx = 1.0 / new_k.fx;
    let inv_fy = 1.0 / new_k.fy;
    let zero_dist =
        dist.k1 == 0.0 && dist.k2 == 0.0 && dist.p1 == 0.0 && dist.p2 == 0.0 && dist.k3 == 0.0;
    let exact_identity = zero_dist && new_k == intrinsics;

    for_each_uniform_row_stripe_pair_mut(
        &mut map_x.data,
        row_bytes,
        &mut map_y.data,
        row_bytes,
        rows,
        cols,
        |y_start, chunk_x, chunk_y| {
            for (local_y, (row_x, row_y)) in chunk_x
                .chunks_exact_mut(row_bytes)
                .zip(chunk_y.chunks_exact_mut(row_bytes))
                .enumerate()
            {
                let v = (y_start + local_y) as f64;
                let (cells_x, _) = row_x.as_chunks_mut::<4>();
                let (cells_y, _) = row_y.as_chunks_mut::<4>();

                if exact_identity {
                    let vf = (v as f32).to_ne_bytes();
                    for (u, (cx_cell, cy_cell)) in
                        cells_x.iter_mut().zip(cells_y.iter_mut()).enumerate()
                    {
                        *cx_cell = (u as f32).to_ne_bytes();
                        *cy_cell = vf;
                    }
                    continue;
                }

                let y = (v - new_k.cy) * inv_fy;
                let y2 = y * y;
                let two_y = 2.0 * y;

                for (u, (cx_cell, cy_cell)) in
                    cells_x.iter_mut().zip(cells_y.iter_mut()).enumerate()
                {
                    let x = (u as f64 - new_k.cx) * inv_fx;
                    let (xd, yd) = if zero_dist {
                        (x, y)
                    } else {
                        let x2 = x * x;
                        let r2 = x2 + y2;
                        let r4 = r2 * r2;
                        let r6 = r4 * r2;
                        let radial = 1.0 + dist.k1 * r2 + dist.k2 * r4 + dist.k3 * r6;
                        let two_xy = two_y * x;
                        let xd = x * radial + dist.p1 * two_xy + dist.p2 * (r2 + 2.0 * x2);
                        let yd = y * radial + dist.p1 * (r2 + 2.0 * y2) + dist.p2 * two_xy;
                        (xd, yd)
                    };
                    let src_u = (intrinsics.fx * xd + intrinsics.cx) as f32;
                    let src_v = (intrinsics.fy * yd + intrinsics.cy) as f32;
                    *cx_cell = src_u.to_ne_bytes();
                    *cy_cell = src_v.to_ne_bytes();
                }
            }
        },
    );

    Ok(())
}

/// Remove Brown-Conrady radial and tangential lens distortion from `src` (`U8`, 1/3/4ch `Hwc`),
/// returning a newly allocated tightly packed [`Mat`].
///
/// Prefer [`undistort_into`] (or precomputing maps once with [`init_undistort_rectify_map_into`]
/// and calling [`crate::imgproc::remap_into`]) inside frame loops for zero steady-state heap
/// allocations.
///
/// # Errors
///
/// Returns an error if `src` or camera parameters fail validation.
pub fn undistort(
    src: &Mat,
    intrinsics: CameraIntrinsics,
    dist: DistortionCoeffs,
    new_intrinsics: Option<CameraIntrinsics>,
    interp: Interpolation,
    border: BorderMode,
) -> Result<Mat> {
    let mut dst = Mat::empty();
    let mut map_x = Mat::empty();
    let mut map_y = Mat::empty();
    undistort_into(
        src,
        &mut dst,
        intrinsics,
        dist,
        new_intrinsics,
        interp,
        border,
        &mut map_x,
        &mut map_y,
    )?;
    Ok(dst)
}

/// Remove Brown-Conrady lens distortion from `src` into `dst`, reusing `map_x`, `map_y`, and `dst`
/// with zero steady-state heap allocations.
///
/// Validates `src` and camera parameters completely before mutating `dst`, `map_x`, or `map_y`.
///
/// # Errors
///
/// Returns an error if `src` is empty, non-`U8`, non-`Hwc`, unsupported channel count, has
/// truncated storage, or camera parameters are invalid.
#[allow(clippy::too_many_arguments)]
pub fn undistort_into(
    src: &Mat,
    dst: &mut Mat,
    intrinsics: CameraIntrinsics,
    dist: DistortionCoeffs,
    new_intrinsics: Option<CameraIntrinsics>,
    interp: Interpolation,
    border: BorderMode,
    map_x: &mut Mat,
    map_y: &mut Mat,
) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "undistort: source Mat is empty".to_string(),
        ));
    }
    src.validate_hwc("undistort")?;
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "undistort requires ElementType::U8 source, got {:?}",
            src.elem_type
        )));
    }
    if !matches!(src.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: src.channels,
        });
    }
    let _ = src.try_row_bytes(src.rows - 1)?;
    validate_camera_params(intrinsics, dist, new_intrinsics)?;

    init_undistort_rectify_map_into(
        intrinsics,
        dist,
        new_intrinsics,
        src.cols,
        src.rows,
        map_x,
        map_y,
    )?;
    remap_into(src, dst, map_x, map_y, interp, border)
}

// ============================================================================
// Private Helpers: Validation, Hartley Normalization, 9x9 Jacobi DLT, RANSAC
// ============================================================================

/// Validates camera intrinsic and distortion parameters for finiteness and positive focal lengths.
fn validate_camera_params(
    intrinsics: CameraIntrinsics,
    dist: DistortionCoeffs,
    new_intrinsics: Option<CameraIntrinsics>,
) -> Result<()> {
    let check_k = |k: CameraIntrinsics, label: &str| -> Result<()> {
        if !k.fx.is_finite()
            || !k.fy.is_finite()
            || !k.cx.is_finite()
            || !k.cy.is_finite()
            || k.fx <= 0.0
            || k.fy <= 0.0
        {
            return Err(RustCvError::InvalidDimensions(format!(
                "{label} must have finite parameters with fx > 0 and fy > 0, got {k:?}"
            )));
        }
        Ok(())
    };
    check_k(intrinsics, "CameraIntrinsics")?;
    if let Some(nk) = new_intrinsics {
        check_k(nk, "new_intrinsics")?;
    }
    if !dist.k1.is_finite()
        || !dist.k2.is_finite()
        || !dist.p1.is_finite()
        || !dist.p2.is_finite()
        || !dist.k3.is_finite()
    {
        return Err(RustCvError::InvalidDimensions(format!(
            "DistortionCoeffs must be finite, got {dist:?}"
        )));
    }
    Ok(())
}

/// Deterministic SplitMix64 PRNG for reproducible zero-dependency RANSAC sampling.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Samples 4 distinct indices from `0..n` without replacement (`n >= 4`).
#[inline]
fn sample_4_distinct(rng: &mut SplitMix64, n: usize) -> [usize; 4] {
    let mut out = [0usize; 4];
    for i in 0..4 {
        loop {
            let cand = rng.gen_range(n);
            if !out[..i].contains(&cand) {
                out[i] = cand;
                break;
            }
        }
    }
    out
}

/// Returns `true` iff no 3 points in a 4-point quad are collinear or coincident (scale-invariant).
fn is_quad_non_degenerate(pts: &[(f64, f64); 4]) -> bool {
    const TRIPLES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    for &(i, j, k) in &TRIPLES {
        let a = pts[i];
        let b = pts[j];
        let c = pts[k];
        let abx = b.0 - a.0;
        let aby = b.1 - a.1;
        let acx = c.0 - a.0;
        let acy = c.1 - a.1;
        let bcx = c.0 - b.0;
        let bcy = c.1 - b.1;
        let max_edge_sq = (abx * abx + aby * aby)
            .max(acx * acx + acy * acy)
            .max(bcx * bcx + bcy * bcy);
        if max_edge_sq <= 1e-18 {
            return false;
        }
        let cross = (abx * acy - aby * acx).abs();
        if cross <= 1e-9 * max_edge_sq {
            return false;
        }
    }
    true
}

/// Computes Hartley isotropic normalization parameters `(mean_x, mean_y, scale)` such that
/// normalized points `((x - mx) * s, (y - my) * s)` have zero mean and mean radius `sqrt(2)`.
fn hartley_params(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = pts.len() as f64;
    let mut mx = 0.0;
    let mut my = 0.0;
    for &(x, y) in pts {
        mx += x;
        my += y;
    }
    mx /= n;
    my /= n;

    let mut mean_dist = 0.0;
    for &(x, y) in pts {
        mean_dist += (x - mx).hypot(y - my);
    }
    mean_dist /= n;
    if !mean_dist.is_finite() || mean_dist <= 1e-12 {
        return None;
    }
    let scale = core::f64::consts::SQRT_2 / mean_dist;
    Some((mx, my, scale))
}

/// Solves the Hartley-normalized Direct Linear Transform (`min ||A h||_2` s.t. `||h||_2 = 1`)
/// via stack-resident symmetric `9×9` Gram matrix `M = A^T A` and Jacobi eigendecomposition.
fn solve_dlt_normalized(src_pts: &[(f64, f64)], dst_pts: &[(f64, f64)]) -> Option<[f64; 9]> {
    debug_assert_eq!(src_pts.len(), dst_pts.len());
    if src_pts.len() < 4 {
        return None;
    }

    let (smx, smy, s_scale) = hartley_params(src_pts)?;
    let (dmx, dmy, d_scale) = hartley_params(dst_pts)?;

    // Accumulate symmetric 9×9 normal matrix `M = A^T A` directly on the stack.
    let mut ata = [[0.0f64; 9]; 9];
    for (&(sx, sy), &(dx, dy)) in src_pts.iter().zip(dst_pts) {
        let x = (sx - smx) * s_scale;
        let y = (sy - smy) * s_scale;
        let u = (dx - dmx) * d_scale;
        let v = (dy - dmy) * d_scale;

        let r1 = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        let r2 = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];

        for i in 0..9 {
            let r1i = r1[i];
            let r2i = r2[i];
            for j in i..9 {
                ata[i][j] += r1i * r1[j] + r2i * r2[j];
            }
        }
    }
    for i in 0..9 {
        for j in 0..i {
            ata[i][j] = ata[j][i];
        }
    }

    let h_norm = jacobi_smallest_eigenvector_9x9(ata);

    // Denormalize: `H = T_dst^{-1} * H_norm * T_src`.
    let t_src = [
        s_scale,
        0.0,
        -s_scale * smx,
        0.0,
        s_scale,
        -s_scale * smy,
        0.0,
        0.0,
        1.0,
    ];
    let inv_d_scale = 1.0 / d_scale;
    let t_dst_inv = [inv_d_scale, 0.0, dmx, 0.0, inv_d_scale, dmy, 0.0, 0.0, 1.0];

    let tmp = mat3_mul(&h_norm, &t_src);
    let mut h = mat3_mul(&t_dst_inv, &tmp);

    // Reject singular / rank-deficient homographies via scale-invariant determinant test.
    let frob_sq: f64 = h.iter().map(|&v| v * v).sum();
    if !frob_sq.is_finite() || frob_sq <= 1e-30 {
        return None;
    }
    let frob = frob_sq.sqrt();
    let det = mat3_det(&h);
    if !det.is_finite() || det.abs() <= 1e-15 * frob * frob * frob {
        return None;
    }

    // Normalize `H[8] == 1.0` when well-conditioned, otherwise unit Frobenius norm.
    if h[8].abs() > 1e-12 {
        let inv_h8 = 1.0 / h[8];
        for v in &mut h {
            *v *= inv_h8;
        }
        h[8] = 1.0;
    } else {
        let inv_frob = 1.0 / frob;
        for v in &mut h {
            *v *= inv_frob;
        }
    }

    if h.iter().all(|v| v.is_finite()) {
        Some(h)
    } else {
        None
    }
}

/// Classical cyclic Rutishauser Jacobi eigendecomposition of a symmetric `9×9` matrix, returning
/// the unit eigenvector corresponding to the algebraically smallest eigenvalue.
fn jacobi_smallest_eigenvector_9x9(mut a: [[f64; 9]; 9]) -> [f64; 9] {
    let mut v = [[0.0f64; 9]; 9];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let scale: f64 = (0..9).map(|i| a[i][i].abs()).sum::<f64>().max(1.0);
    let tol = 1e-15 * scale;

    for _sweep in 0..100 {
        let mut max_off = 0.0f64;
        for p in 0..9 {
            for q in (p + 1)..9 {
                let apq = a[p][q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-16 * scale {
                    continue;
                }

                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..9 {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r][p] = new_rp;
                    a[p][r] = new_rp;
                    a[r][q] = new_rq;
                    a[q][r] = new_rq;
                }

                for row in &mut v {
                    let vrp = row[p];
                    let vrq = row[q];
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut min_col = 0usize;
    let mut min_eig = a[0][0];
    for (k, row) in a.iter().enumerate().skip(1) {
        if row[k] < min_eig {
            min_eig = row[k];
            min_col = k;
        }
    }

    let mut eigvec = [0.0f64; 9];
    for r in 0..9 {
        eigvec[r] = v[r][min_col];
    }
    eigvec
}

/// 3×3 row-major matrix multiplication `A * B`.
#[inline]
fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

/// Determinant of a 3×3 row-major matrix.
#[inline]
fn mat3_det(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Squared forward reprojection error of `(sx, sy) -> (dx, dy)` under `h`.
#[inline]
fn reproj_err_sq(h: &[f64; 9], (sx, sy): (f64, f64), (dx, dy): (f64, f64)) -> f64 {
    let w = h[6] * sx + h[7] * sy + h[8];
    if w.abs() <= 1e-12 {
        return f64::INFINITY;
    }
    let px = (h[0] * sx + h[1] * sy + h[2]) / w;
    let py = (h[3] * sx + h[4] * sy + h[5]) / w;
    let ex = px - dx;
    let ey = py - dy;
    ex * ex + ey * ey
}

/// Counts inliers and sums truncated squared reprojection errors (MSAC tie-breaker) without
/// allocating a mask vector during inner RANSAC iterations.
#[inline]
fn score_homography(
    h: &[f64; 9],
    src_pts: &[(f64, f64)],
    dst_pts: &[(f64, f64)],
    thresh2: f64,
) -> (usize, f64) {
    let mut inliers = 0usize;
    let mut err_sum = 0.0f64;
    for (&s, &d) in src_pts.iter().zip(dst_pts) {
        let e2 = reproj_err_sq(h, s, d);
        if e2 <= thresh2 {
            inliers += 1;
            err_sum += e2;
        }
    }
    (inliers, err_sum)
}

/// Computes the full inlier mask, inlier count, and inlier squared-error sum for `h`.
fn evaluate_inliers(
    h: &[f64; 9],
    src_pts: &[(f64, f64)],
    dst_pts: &[(f64, f64)],
    thresh2: f64,
) -> (Vec<bool>, usize, f64) {
    let mut mask = Vec::with_capacity(src_pts.len());
    let mut count = 0usize;
    let mut err_sum = 0.0f64;
    for (&s, &d) in src_pts.iter().zip(dst_pts) {
        let e2 = reproj_err_sq(h, s, d);
        let is_in = e2 <= thresh2;
        mask.push(is_in);
        if is_in {
            count += 1;
            err_sum += e2;
        }
    }
    (mask, count, err_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::Scalar;

    #[test]
    fn find_homography_exact_4pt_and_ransac_with_outliers() {
        let h_gt = [0.95, 0.25, -12.0, -0.15, 1.05, 8.5, 0.0002, 0.0001, 1.0];
        let project = |(x, y): (f64, f64)| -> (f64, f64) {
            let w = h_gt[6] * x + h_gt[7] * y + h_gt[8];
            (
                (h_gt[0] * x + h_gt[1] * y + h_gt[2]) / w,
                (h_gt[3] * x + h_gt[4] * y + h_gt[5]) / w,
            )
        };

        // Exact 4-point projective transform
        let s4 = [(0.0, 0.0), (50.0, 0.0), (50.0, 40.0), (0.0, 40.0)];
        let d4: Vec<_> = s4.iter().map(|&p| project(p)).collect();
        let res = find_homography(&s4, &d4, None).unwrap();
        assert_eq!(res.inliers, 4);
        for (a, b) in res.matrix.iter().zip(&h_gt) {
            assert!((a - b).abs() < 1e-7);
        }

        // 12 correspondences: 9 inliers + 3 gross outliers (25%)
        let mut s12 = Vec::new();
        let mut d12 = Vec::new();
        for i in 0..12usize {
            let p = ((i % 4) as f64 * 18.0 + 3.0, (i / 4) as f64 * 21.0 + 5.0);
            s12.push(p);
            let q = project(p);
            if matches!(i, 1 | 6 | 10) {
                d12.push((q.0 + 60.0, q.1 - 75.0));
            } else {
                d12.push(q);
            }
        }
        let r_res = find_homography(&s12, &d12, None).unwrap();
        assert_eq!(r_res.inliers, 9);
        for (i, &inlier) in r_res.inlier_mask.iter().enumerate() {
            assert_eq!(inlier, !matches!(i, 1 | 6 | 10));
        }

        // Degenerate / invalid configs rejected cleanly
        assert!(find_homography(&s4[..3], &d4[..3], None).is_err());
        assert!(find_homography(
            &s4,
            &d4,
            Some(HomographyConfig {
                confidence: 1.0,
                ..Default::default()
            })
        )
        .is_err());
    }

    #[test]
    fn undistort_identity_and_brown_conrady_map_values() {
        let k = CameraIntrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 4.0,
            cy: 3.0,
        };
        let zero = DistortionCoeffs::default();
        let (mx, my) = init_undistort_rectify_map(k, zero, None, 8, 6).unwrap();
        for r in 0..6 {
            for c in 0..8 {
                assert_eq!(mx.at_f32(r, c), Some(c as f32));
                assert_eq!(my.at_f32(r, c), Some(r as f32));
            }
        }

        // Principal point `(cx, cy)` must map to itself under ANY radial/tangential distortion!
        let dist = DistortionCoeffs {
            k1: -0.3,
            k2: 0.1,
            p1: 0.02,
            p2: -0.02,
            k3: -0.05,
        };
        let (dmx, dmy) = init_undistort_rectify_map(k, dist, None, 8, 6).unwrap();
        assert_eq!(dmx.at_f32(3, 4), Some(4.0));
        assert_eq!(dmy.at_f32(3, 4), Some(3.0));

        // Zero-distortion `undistort` preserves strided 1ch Mat bit-exact
        let src =
            Mat::from_raw_parts(vec![42u8; 6 * (8 + 3)], 6, 8, 11, 1, ElementType::U8).unwrap();
        let out = undistort(
            &src,
            k,
            zero,
            None,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::all(0)),
        )
        .unwrap();
        assert!(out.data.iter().all(|&b| b == 42));
    }
}
