//! Geometric image warping and lookup-table remapping operators
//! ([`warp_affine`], [`warp_perspective`], [`remap`], and their zero-allocation `*_into` variants).
//!
//! ## Mathematical Conventions
//!
//! All geometric warping operators accept OpenCV-standard **forward** transform matrices mapping
//! source coordinates `(x, y)` to destination coordinates `(x', y')` in top-left raster space
//! (`+x` rightward, `+y` downward). Internally, each operator computes the exact analytical
//! inverse transform and performs **backward sampling**: for every destination pixel `(dx, dy)`,
//! it evaluates the corresponding source coordinates `(sx, sy)` and interpolates the source
//! image, guaranteeing hole-free output without forward-splatting artifacts.
//!
//! - **Affine transform** ([`warp_affine`], [`warp_affine_into`]): a `2×3` row-major matrix
//!   `[m00, m01, m02, m10, m11, m12]` inverted via the closed-form `2×2` adjugate.
//! - **Perspective homography** ([`warp_perspective`], [`warp_perspective_into`]): a `3×3`
//!   row-major projective matrix `[h00..h22]` inverted via exact `3×3` cofactors/adjugate,
//!   followed by homogeneous division `(x / w, y / w)` with singularity guards near `w = 0`.
//! - **General lookup remapping** ([`remap`], [`remap_into`]): reads arbitrary per-pixel `F32`
//!   source coordinate tables `(map_x, map_y)`, forming the foundation for lens undistortion,
//!   stereo rectification, and custom non-linear warps.
//!
//! ## Stride Safety & Zero-Allocation Execution
//!
//! All operators support 8-bit ([`ElementType::U8`]) matrices with `1`, `3`, or `4` channels,
//! respect arbitrary padded source and lookup-map row strides (`step`), validate all inputs
//! before mutating `dst` (strong exception safety), and perform zero heap allocations in
//! steady-state `*_into` loops once `dst` has sufficient capacity.

use crate::core::mat::{ElementType, Mat};
use crate::core::types::Scalar;
use crate::error::{Result, RustCvError};
use crate::imgproc::resize::Interpolation;

/// Singularity threshold for matrix determinants and projective homogeneous divisors `w`.
const SINGULAR_EPS: f64 = 1e-12;

/// Out-of-bounds pixel sampling policy for geometric warping and remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderMode {
    /// Fill out-of-bounds samples with a constant pixel value.
    ///
    /// Uses `v0` for 1-channel grayscale, `[v0, v1, v2]` for 3-channel BGR, and
    /// `[v0, v1, v2, 255]` (opaque alpha) for 4-channel BGRA images.
    Constant(Scalar),
    /// Clamp out-of-bounds coordinates to the nearest edge pixel (`aaaaaa|abcdefgh|hhhhhhh`).
    ///
    /// Non-finite coordinates (`NaN`/`Inf`) or projective horizon singularities (`|w| < 1e-12`)
    /// have no valid clamping direction and fall back cleanly to zero.
    Replicate,
}

impl Default for BorderMode {
    fn default() -> Self {
        Self::Constant(Scalar::all(0))
    }
}

/// Construct a 2×3 row-major affine matrix `[m00, m01, m02, m10, m11, m12]` for counter-clockwise
/// rotation by `angle_deg` degrees around `(center_x, center_y)` combined with isotropic `scale`.
///
/// Matches OpenCV's `getRotationMatrix2D` sign convention (positive `angle_deg` rotates
/// counter-clockwise in standard top-left image coordinates):
///
/// ```text
/// alpha = scale * cos(angle_deg * pi / 180)
/// beta  = scale * sin(angle_deg * pi / 180)
/// M = [ alpha,  beta,  (1 - alpha) * center_x - beta * center_y ]
///     [ -beta,  alpha,  beta * center_x + (1 - alpha) * center_y ]
/// ```
pub fn get_rotation_matrix_2d(
    center_x: f64,
    center_y: f64,
    angle_deg: f64,
    scale: f64,
) -> [f64; 6] {
    let rad = angle_deg.to_radians();
    let alpha = scale * rad.cos();
    let beta = scale * rad.sin();
    [
        alpha,
        beta,
        (1.0 - alpha) * center_x - beta * center_y,
        -beta,
        alpha,
        beta * center_x + (1.0 - alpha) * center_y,
    ]
}

/// Apply a 2×3 forward affine transformation `matrix` (`[m00, m01, m02, m10, m11, m12]`) to `src`,
/// returning a newly allocated `dst_width × dst_height` [`Mat`].
///
/// # Errors
///
/// Returns an error if `src` is empty, target dimensions are non-positive, or `matrix` is
/// singular/non-finite ([`RustCvError::InvalidDimensions`]); if `src` is not `U8`
/// ([`RustCvError::UnsupportedFormat`]); or if `src.channels` is not `1`, `3`, or `4`
/// ([`RustCvError::UnsupportedChannels`]).
pub fn warp_affine(
    src: &Mat,
    matrix: &[f64; 6],
    dst_width: i32,
    dst_height: i32,
    interpolation: Interpolation,
    border: BorderMode,
) -> Result<Mat> {
    let mut dst = Mat::empty();
    warp_affine_into(
        src,
        &mut dst,
        matrix,
        dst_width,
        dst_height,
        interpolation,
        border,
    )?;
    Ok(dst)
}

/// Apply a 2×3 forward affine transformation `matrix` into `dst`, reusing `dst`'s backing buffer
/// with zero heap allocations once capacity suffices.
///
/// Validates all source, dimension, and matrix preconditions before mutating `dst` so failures
/// leave `dst` completely untouched.
///
/// # Errors
///
/// Returns an error on invalid source/destination dimensions, singular or non-finite `matrix`,
/// unsupported element type or channel count, or allocation failure.
pub fn warp_affine_into(
    src: &Mat,
    dst: &mut Mat,
    matrix: &[f64; 6],
    dst_width: i32,
    dst_height: i32,
    interpolation: Interpolation,
    border: BorderMode,
) -> Result<()> {
    validate_src(src, "warp_affine")?;
    validate_dst_dims(dst_width, dst_height)?;
    let inv = invert_affine(matrix)?;

    dst.ensure_size(dst_height, dst_width, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    match src.channels {
        1 => warp_affine_dispatch::<1>(src, dst, &inv, interpolation, border),
        3 => warp_affine_dispatch::<3>(src, dst, &inv, interpolation, border),
        4 => warp_affine_dispatch::<4>(src, dst, &inv, interpolation, border),
        _ => unreachable!("source channels pre-validated to 1, 3, or 4"),
    }

    Ok(())
}

/// Apply a 3×3 forward homography `matrix` (row-major `[h00..h22]`) to `src`, returning a newly
/// allocated `dst_width × dst_height` [`Mat`].
///
/// # Errors
///
/// Returns an error if `src` is empty, target dimensions are non-positive, or `matrix` is
/// singular/non-finite ([`RustCvError::InvalidDimensions`]); if `src` is not `U8`
/// ([`RustCvError::UnsupportedFormat`]); or if `src.channels` is unsupported
/// ([`RustCvError::UnsupportedChannels`]).
pub fn warp_perspective(
    src: &Mat,
    matrix: &[f64; 9],
    dst_width: i32,
    dst_height: i32,
    interpolation: Interpolation,
    border: BorderMode,
) -> Result<Mat> {
    let mut dst = Mat::empty();
    warp_perspective_into(
        src,
        &mut dst,
        matrix,
        dst_width,
        dst_height,
        interpolation,
        border,
    )?;
    Ok(dst)
}

/// Apply a 3×3 forward homography `matrix` into `dst`, reusing `dst`'s backing buffer with zero
/// heap allocations once capacity suffices.
///
/// Validates all source, dimension, and homography preconditions before mutating `dst` so
/// failures leave `dst` completely untouched.
///
/// # Errors
///
/// Returns an error on invalid source/destination dimensions, singular or non-finite `matrix`,
/// unsupported element type or channel count, or allocation failure.
pub fn warp_perspective_into(
    src: &Mat,
    dst: &mut Mat,
    matrix: &[f64; 9],
    dst_width: i32,
    dst_height: i32,
    interpolation: Interpolation,
    border: BorderMode,
) -> Result<()> {
    validate_src(src, "warp_perspective")?;
    validate_dst_dims(dst_width, dst_height)?;
    let inv = invert_homography(matrix)?;

    dst.ensure_size(dst_height, dst_width, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    match src.channels {
        1 => warp_perspective_dispatch::<1>(src, dst, &inv, interpolation, border),
        3 => warp_perspective_dispatch::<3>(src, dst, &inv, interpolation, border),
        4 => warp_perspective_dispatch::<4>(src, dst, &inv, interpolation, border),
        _ => unreachable!("source channels pre-validated to 1, 3, or 4"),
    }

    Ok(())
}

/// Remap `src` using per-pixel floating-point coordinate lookup tables `map_x` and `map_y`,
/// returning a newly allocated [`Mat`] matching the dimensions of `map_x`/`map_y`.
///
/// Both `map_x` and `map_y` must be single-channel [`ElementType::F32`] matrices of identical
/// non-empty dimensions. Non-finite map entries (`NaN`/`Inf`) safely fall back to `border`.
///
/// # Errors
///
/// Returns an error if `src`, `map_x`, or `map_y` is empty or map dimensions mismatch
/// ([`RustCvError::InvalidDimensions`]); if `src` is not `U8` or either map is not `F32`
/// ([`RustCvError::UnsupportedFormat`]); or if channel counts are unsupported
/// ([`RustCvError::UnsupportedChannels`]).
pub fn remap(
    src: &Mat,
    map_x: &Mat,
    map_y: &Mat,
    interpolation: Interpolation,
    border: BorderMode,
) -> Result<Mat> {
    let mut dst = Mat::empty();
    remap_into(src, &mut dst, map_x, map_y, interpolation, border)?;
    Ok(dst)
}

/// Remap `src` into `dst` using per-pixel `F32` lookup maps `map_x` and `map_y`, reusing `dst`'s
/// backing buffer with zero heap allocations once capacity suffices.
///
/// Respects arbitrary padded row strides (`step`) on `src`, `map_x`, and `map_y`, and validates
/// all inputs before mutating `dst`.
///
/// # Errors
///
/// Returns the same validation and allocation errors as [`remap`].
pub fn remap_into(
    src: &Mat,
    dst: &mut Mat,
    map_x: &Mat,
    map_y: &Mat,
    interpolation: Interpolation,
    border: BorderMode,
) -> Result<()> {
    validate_src(src, "remap")?;
    validate_remap_maps(map_x, map_y)?;

    dst.ensure_size(map_x.rows, map_x.cols, src.channels, ElementType::U8)?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    match src.channels {
        1 => remap_dispatch::<1>(src, dst, map_x, map_y, interpolation, border),
        3 => remap_dispatch::<3>(src, dst, map_x, map_y, interpolation, border),
        4 => remap_dispatch::<4>(src, dst, map_x, map_y, interpolation, border),
        _ => unreachable!("source channels pre-validated to 1, 3, or 4"),
    }

    Ok(())
}

// ============================================================================
// Input Validation & Analytical Matrix Inversion
// ============================================================================

/// Validates that `src` is a non-empty `U8` matrix with `1`, `3`, or `4` channels and that its
/// backing byte slice covers the final active row (`src.rows - 1`), guaranteeing every valid
/// `(row, col, ch)` byte offset lies in bounds of `src.data`.
fn validate_src(src: &Mat, op_name: &str) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(format!(
            "{op_name}: source Mat is empty"
        )));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{op_name} requires ElementType::U8, got {:?}",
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
    Ok(())
}

/// Validates that requested destination dimensions are strictly positive.
fn validate_dst_dims(dst_width: i32, dst_height: i32) -> Result<()> {
    if dst_width <= 0 || dst_height <= 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "destination dimensions must be positive: {}x{}",
            dst_width, dst_height
        )));
    }
    Ok(())
}

/// Validates that `map_x` and `map_y` are non-empty, single-channel `F32` matrices of matching
/// dimensions whose backing buffers cover their respective final active rows.
fn validate_remap_maps(map_x: &Mat, map_y: &Mat) -> Result<()> {
    if map_x.is_empty() || map_y.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "remap coordinate maps must be non-empty".to_string(),
        ));
    }
    if map_x.elem_type != ElementType::F32 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "remap map_x requires ElementType::F32, got {:?}",
            map_x.elem_type
        )));
    }
    if map_y.elem_type != ElementType::F32 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "remap map_y requires ElementType::F32, got {:?}",
            map_y.elem_type
        )));
    }
    if map_x.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: map_x.channels,
        });
    }
    if map_y.channels != 1 {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1".to_string(),
            actual: map_y.channels,
        });
    }
    if map_x.rows != map_y.rows || map_x.cols != map_y.cols {
        return Err(RustCvError::InvalidDimensions(format!(
            "remap map dimension mismatch: map_x is {}x{}, map_y is {}x{}",
            map_x.cols, map_x.rows, map_y.cols, map_y.rows
        )));
    }
    let _ = map_x.try_row_bytes(map_x.rows - 1)?;
    let _ = map_y.try_row_bytes(map_y.rows - 1)?;
    Ok(())
}

/// Analytically inverts a `2×3` forward affine matrix `M = [m00, m01, m02, m10, m11, m12]` into
/// its backward sampling form `[inv00, inv01, inv_tx, inv10, inv11, inv_ty]`.
///
/// For linear part `A = [[m00, m01], [m10, m11]]` and translation `t = [m02, m12]^T`:
///
/// ```text
/// det    = m00 * m11 - m01 * m10
/// A^{-1} = (1 / det) * [[m11, -m01], [-m10, m00]]
/// t_inv  = -A^{-1} * t
/// ```
fn invert_affine(m: &[f64; 6]) -> Result<[f64; 6]> {
    if !m.iter().all(|v| v.is_finite()) {
        return Err(RustCvError::InvalidDimensions(
            "affine matrix contains non-finite entries".to_string(),
        ));
    }

    let [m00, m01, m02, m10, m11, m12] = *m;
    let linear_max_abs = m00.abs().max(m01.abs()).max(m10.abs()).max(m11.abs());
    if linear_max_abs == 0.0 {
        return Err(RustCvError::InvalidDimensions(
            "affine matrix is singular or ill-conditioned (zero linear part)".to_string(),
        ));
    }

    let (a00, a01, a10, a11) = (
        m00 / linear_max_abs,
        m01 / linear_max_abs,
        m10 / linear_max_abs,
        m11 / linear_max_abs,
    );
    let det = a00 * a11 - a01 * a10;
    let adj_max_abs = a00.abs().max(a01.abs()).max(a10.abs()).max(a11.abs());
    if !det.is_finite() || det.abs() < SINGULAR_EPS * adj_max_abs {
        return Err(RustCvError::InvalidDimensions(format!(
            "affine matrix is singular or ill-conditioned (det = {det})"
        )));
    }

    let inv00 = (a11 / det) / linear_max_abs;
    let inv01 = (-a01 / det) / linear_max_abs;
    let inv10 = (-a10 / det) / linear_max_abs;
    let inv11 = (a00 / det) / linear_max_abs;
    let inv_tx = -(inv00 * m02 + inv01 * m12);
    let inv_ty = -(inv10 * m02 + inv11 * m12);

    let inv = [inv00, inv01, inv_tx, inv10, inv11, inv_ty];
    if !inv.iter().all(|v| v.is_finite()) {
        return Err(RustCvError::InvalidDimensions(
            "inverted affine matrix overflowed to non-finite entries".to_string(),
        ));
    }
    Ok(inv)
}

/// Analytically inverts a `3×3` forward homography `H = [h00..h22]` using scale-normalized
/// cofactor/adjugate expansion (`H^{-1} = adj(H) / det(H)`).
///
/// Both `H` and its resulting inverse are normalized by their respective maximum absolute element
/// so inversion and per-pixel homogeneous division are exactly projective-scale-invariant
/// (`H ~ λH` for any non-zero finite scalar `λ`, including unit-Frobenius DLT homographies).
fn invert_homography(h: &[f64; 9]) -> Result<[f64; 9]> {
    if !h.iter().all(|v| v.is_finite()) {
        return Err(RustCvError::InvalidDimensions(
            "homography matrix contains non-finite entries".to_string(),
        ));
    }

    let max_abs = h.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return Err(RustCvError::InvalidDimensions(
            "homography matrix is zero or non-finite".to_string(),
        ));
    }

    let [h00, h01, h02, h10, h11, h12, h20, h21, h22] = h.map(|v| v / max_abs);

    // Cofactor matrix C where C_{i,j} = (-1)^(i+j) * det(minor(i, j)).
    let c00 = h11 * h22 - h12 * h21;
    let c01 = h12 * h20 - h10 * h22;
    let c02 = h10 * h21 - h11 * h20;

    let c10 = h02 * h21 - h01 * h22;
    let c11 = h00 * h22 - h02 * h20;
    let c12 = h01 * h20 - h00 * h21;

    let c20 = h01 * h12 - h02 * h11;
    let c21 = h02 * h10 - h00 * h12;
    let c22 = h00 * h11 - h01 * h10;

    let det = h00 * c00 + h01 * c01 + h02 * c02;

    // Adjugate is the transpose of the cofactor matrix: adj(H)_{i,j} = C_{j,i}.
    let adj = [c00, c10, c20, c01, c11, c21, c02, c12, c22];
    let adj_max_abs = adj.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    // Check the true max-norm condition number `κ_max(H_norm) = adj_max_abs / |det|` rather than
    // raw `|det(H_norm)|`: normalizing `H` by pixel-scale translations `O(W)` scales `det`
    // cubically as `1 / W^3`, which would otherwise falsely reject well-conditioned 4K/8K
    // small-scale or large-translation homographies.
    if !det.is_finite()
        || !adj_max_abs.is_finite()
        || det == 0.0
        || adj_max_abs == 0.0
        || det.abs() < SINGULAR_EPS * adj_max_abs
    {
        return Err(RustCvError::InvalidDimensions(format!(
            "homography matrix is singular or ill-conditioned (det = {det}, adj_max = {adj_max_abs})"
        )));
    }

    // Normalize the inverse directly by `adj_max_abs * sign(det)` to preserve projective sign
    // and avoid intermediate `c_ij / det` overflow while keeping `max_abs(inv) == 1.0`.
    let norm_scale = adj_max_abs * det.signum();
    let inv = adj.map(|v| v / norm_scale);
    if !inv.iter().all(|v| v.is_finite()) {
        return Err(RustCvError::InvalidDimensions(
            "inverted homography matrix contains non-finite entries".to_string(),
        ));
    }
    Ok(inv)
}

// ============================================================================
// Const-Generic Sampling & Dispatch Kernels
// ============================================================================

/// Materializes the 4-byte fallback pixel for `border`:
/// - `BorderMode::Constant(s)` -> `[s.v0, s.v1, s.v2, 255]` (opaque alpha for BGRA).
/// - `BorderMode::Replicate` -> `[0, 0, 0, 0]` (used only for non-finite / singular fallback).
#[inline]
const fn border_pixel(border: BorderMode) -> [u8; 4] {
    match border {
        BorderMode::Constant(s) => [s.v0, s.v1, s.v2, 255],
        BorderMode::Replicate => [0, 0, 0, 0],
    }
}

/// Pure-integer Q16 (`1.0 == 65_536`) interior bilinear sampler for `CH`-channel pixels where
/// `(sx, sy)` is guaranteed to satisfy `0.0 <= sx < src_cols - 1` and `0.0 <= sy < src_rows - 1`.
///
/// Computes the four bilinear weights in `u64` (`w00 + w01 + w10 + w11 == 2^32`, peak weighted
/// sum `255 * 2^32 << u64::MAX`), eliminating per-channel `u8 -> f64 -> round -> clamp -> u8`
/// conversions while staying within `< 0.002 LSB` of exact `f64` bilinear arithmetic.
#[inline(always)]
fn sample_interior_bilinear_u64<const CH: usize>(
    src_data: &[u8],
    src_step: usize,
    sx: f64,
    sy: f64,
    dst_px: &mut [u8; CH],
) {
    let x0 = sx as usize;
    let y0 = sy as usize;
    let wx = ((sx - (x0 as f64)) * 65_536.0 + 0.5) as u64;
    let wy = ((sy - (y0 as f64)) * 65_536.0 + 0.5) as u64;
    let iwx = 65_536u64 - wx;
    let iwy = 65_536u64 - wy;
    let w00 = iwx * iwy;
    let w01 = wx * iwy;
    let w10 = iwx * wy;
    let w11 = wx * wy;

    let r0 = y0 * src_step + x0 * CH;
    let r1 = r0 + src_step;
    for (c, out) in dst_px.iter_mut().enumerate() {
        let acc = u64::from(src_data[r0 + c]) * w00
            + u64::from(src_data[r0 + CH + c]) * w01
            + u64::from(src_data[r1 + c]) * w10
            + u64::from(src_data[r1 + CH + c]) * w11;
        *out = ((acc + (1u64 << 31)) >> 32) as u8;
    }
}

/// Fills a contiguous destination pixel slice with `border_px[..CH]` without per-pixel coordinate
/// arithmetic (used for analytically clipped pure-outside spans in `BorderMode::Constant`).
#[inline]
fn fill_pixel_span<const CH: usize>(dst_pixels: &mut [[u8; CH]], border_px: &[u8; 4]) {
    if dst_pixels.is_empty() {
        return;
    }
    let mut fill = [0u8; CH];
    fill.copy_from_slice(&border_px[..CH]);
    dst_pixels.fill(fill);
}

/// Solves the 1D linear inequality `lo <= slope * x + intercept < hi` (or `<= hi` when
/// `INCLUSIVE_HI == true`) over integer indices `x ∈ 0..len` in `O(1)` time.
///
/// Exact boundary nudging eliminates IEEE-754 division rounding errors at the interval endpoints,
/// guaranteeing that the returned half-open range `(start, end)` matches brute-force evaluation
/// of `slope * (x as f64) + intercept` for every `x ∈ 0..len`.
#[inline]
fn clip_linear_span<const INCLUSIVE_HI: bool>(
    slope: f64,
    intercept: f64,
    lo: f64,
    hi: f64,
    len: usize,
) -> (usize, usize) {
    if len == 0
        || !slope.is_finite()
        || !intercept.is_finite()
        || !lo.is_finite()
        || !hi.is_finite()
        || lo > hi
        || (!INCLUSIVE_HI && lo >= hi)
    {
        return (0, 0);
    }

    let in_range = |x: usize| -> bool {
        let v = slope * (x as f64) + intercept;
        v >= lo && if INCLUSIVE_HI { v <= hi } else { v < hi }
    };

    if slope == 0.0 {
        return if in_range(0) { (0, len) } else { (0, 0) };
    }

    let t_a = (lo - intercept) / slope;
    let t_b = (hi - intercept) / slope;
    let (t_min, t_max) = if slope > 0.0 { (t_a, t_b) } else { (t_b, t_a) };
    // Preserve `±Inf` endpoints from tiny non-zero slopes (`|slope| << 1`): `(-Inf, +Inf)` or
    // `(finite, +Inf)` clamp cleanly to `[0, len]`, while `(+Inf, +Inf)` and `(-Inf, -Inf)` are
    // rejected by `t_min >= len` and `t_max < 0.0`.
    if t_min.is_nan() || t_max.is_nan() || t_max < 0.0 || t_min >= (len as f64) {
        return (0, 0);
    }

    let mut start = if t_min <= 0.0 {
        0usize
    } else {
        (t_min.floor() as usize).min(len)
    };
    let mut end = if t_max >= (len - 1) as f64 {
        len
    } else {
        (t_max.ceil() as usize).saturating_add(1).min(len)
    };
    if start > end {
        start = end;
    }

    while start > 0 && in_range(start - 1) {
        start -= 1;
    }
    while start < end && !in_range(start) {
        start += 1;
    }
    while end < len && in_range(end) {
        end += 1;
    }
    while end > start && !in_range(end - 1) {
        end -= 1;
    }

    if start < end {
        (start, end)
    } else {
        (0, 0)
    }
}

/// Intersects two half-open integer spans `[a.0, a.1)` and `[b.0, b.1)`.
#[inline]
const fn intersect_spans(a: (usize, usize), b: (usize, usize)) -> (usize, usize) {
    let s = if a.0 > b.0 { a.0 } else { b.0 };
    let e = if a.1 < b.1 { a.1 } else { b.1 };
    if s < e {
        (s, e)
    } else {
        (0, 0)
    }
}

/// Samples a `CH`-channel pixel from `src_data` at continuous coordinates `(sx, sy)` and writes
/// the result to `dst_px`.
///
/// Compile-time specialization over `CH` (`1`, `3`, `4`), `BILINEAR`, and `REPLICATE` allows
/// the compiler to unroll channel loops and eliminate interpolation/border branches from inner
/// scanline loops.
///
/// ## Bilinear Boundary Semantics
///
/// - Under `BorderMode::Replicate` (`REPLICATE == true`), `(sx, sy)` is clamped to
///   `[0, cols - 1] × [0, rows - 1]` before computing the 2×2 tap footprint, cleanly handling
///   degenerate `1×N` and `N×1` sources.
/// - Under `BorderMode::Constant` (`REPLICATE == false`), interior samples
///   `[0, cols - 1) × [0, rows - 1)` take a branchless 4-tap fast path; samples outside the
///   1-pixel bilinear support apron `(-1, cols) × (-1, rows)` immediately emit `border_px`;
///   and boundary-apron samples substitute `border_px` for any out-of-bounds tap, yielding
///   `C^0`-continuous anti-aliased borders and exact pixel values on integer coordinates.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sample_pixel<const CH: usize, const BILINEAR: bool, const REPLICATE: bool>(
    src_data: &[u8],
    src_rows: i32,
    src_cols: i32,
    src_step: usize,
    sx: f64,
    sy: f64,
    border_px: &[u8; 4],
    dst_px: &mut [u8; CH],
) {
    if !sx.is_finite() || !sy.is_finite() {
        dst_px.copy_from_slice(&border_px[..CH]);
        return;
    }

    let max_x = f64::from(src_cols - 1);
    let max_y = f64::from(src_rows - 1);

    if !BILINEAR {
        let (ix, iy) = if REPLICATE {
            let cx = sx.clamp(0.0, max_x).round() as i32;
            let cy = sy.clamp(0.0, max_y).round() as i32;
            (cx.clamp(0, src_cols - 1), cy.clamp(0, src_rows - 1))
        } else {
            // Range-check in f64 before rounding/casting to guard against extreme magnitudes.
            if sx < -0.5 || sx > max_x + 0.5 || sy < -0.5 || sy > max_y + 0.5 {
                dst_px.copy_from_slice(&border_px[..CH]);
                return;
            }
            let ix = sx.round() as i32;
            let iy = sy.round() as i32;
            if ix < 0 || ix >= src_cols || iy < 0 || iy >= src_rows {
                dst_px.copy_from_slice(&border_px[..CH]);
                return;
            }
            (ix, iy)
        };
        let off = (iy as usize) * src_step + (ix as usize) * CH;
        dst_px.copy_from_slice(&src_data[off..off + CH]);
        return;
    }

    if REPLICATE {
        if sx >= 0.0 && sx < max_x && sy >= 0.0 && sy < max_y {
            sample_interior_bilinear_u64::<CH>(src_data, src_step, sx, sy, dst_px);
            return;
        }
        let cx = sx.clamp(0.0, max_x);
        let cy = sy.clamp(0.0, max_y);
        let x0 = cx.floor() as i32;
        let y0 = cy.floor() as i32;
        let x1 = x0.saturating_add(1).min(src_cols - 1);
        let y1 = y0.saturating_add(1).min(src_rows - 1);
        let wx = cx - f64::from(x0);
        let wy = cy - f64::from(y0);

        let r0 = (y0 as usize) * src_step;
        let r1 = (y1 as usize) * src_step;
        let c0 = (x0 as usize) * CH;
        let c1 = (x1 as usize) * CH;
        let o00 = r0 + c0;
        let o01 = r0 + c1;
        let o10 = r1 + c0;
        let o11 = r1 + c1;

        for (c, out) in dst_px.iter_mut().enumerate() {
            let v00 = f64::from(src_data[o00 + c]);
            let v01 = f64::from(src_data[o01 + c]);
            let v10 = f64::from(src_data[o10 + c]);
            let v11 = f64::from(src_data[o11 + c]);
            let top = v00 + (v01 - v00) * wx;
            let bot = v10 + (v11 - v10) * wx;
            *out = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
        }
    } else {
        // Interior fast path: all 4 bilinear taps lie strictly inside [0, cols-1] x [0, rows-1].
        if sx >= 0.0 && sx < max_x && sy >= 0.0 && sy < max_y {
            sample_interior_bilinear_u64::<CH>(src_data, src_step, sx, sy, dst_px);
            return;
        }

        // Completely outside the 2x2 bilinear support apron.
        if sx <= -1.0 || sx >= f64::from(src_cols) || sy <= -1.0 || sy >= f64::from(src_rows) {
            dst_px.copy_from_slice(&border_px[..CH]);
            return;
        }

        // Boundary apron (-1, cols) x (-1, rows): substitute constant border for out-of-bounds taps.
        let x0 = sx.floor() as i32;
        let y0 = sy.floor() as i32;
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let wx = sx - f64::from(x0);
        let wy = sy - f64::from(y0);

        let x0_in = x0 >= 0 && x0 < src_cols;
        let x1_in = x1 >= 0 && x1 < src_cols;
        let y0_in = y0 >= 0 && y0 < src_rows;
        let y1_in = y1 >= 0 && y1 < src_rows;

        let r0 = if y0_in { (y0 as usize) * src_step } else { 0 };
        let r1 = if y1_in { (y1 as usize) * src_step } else { 0 };
        let c0 = if x0_in { (x0 as usize) * CH } else { 0 };
        let c1 = if x1_in { (x1 as usize) * CH } else { 0 };

        let in00 = y0_in && x0_in;
        let in01 = y0_in && x1_in;
        let in10 = y1_in && x0_in;
        let in11 = y1_in && x1_in;

        let o00 = r0 + c0;
        let o01 = r0 + c1;
        let o10 = r1 + c0;
        let o11 = r1 + c1;

        for (c, out) in dst_px.iter_mut().enumerate() {
            let b = f64::from(border_px[c]);
            let v00 = if in00 {
                f64::from(src_data[o00 + c])
            } else {
                b
            };
            let v01 = if in01 {
                f64::from(src_data[o01 + c])
            } else {
                b
            };
            let v10 = if in10 {
                f64::from(src_data[o10 + c])
            } else {
                b
            };
            let v11 = if in11 {
                f64::from(src_data[o11 + c])
            } else {
                b
            };
            let top = v00 + (v01 - v00) * wx;
            let bot = v10 + (v11 - v10) * wx;
            *out = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Dispatches affine backward sampling over `(interpolation, border)` for channel count `CH`.
fn warp_affine_dispatch<const CH: usize>(
    src: &Mat,
    dst: &mut Mat,
    inv: &[f64; 6],
    interpolation: Interpolation,
    border: BorderMode,
) {
    let bpx = border_pixel(border);
    match (interpolation, border) {
        (Interpolation::Nearest, BorderMode::Constant(_)) => {
            warp_affine_kernel::<CH, false, false>(src, dst, inv, &bpx);
        }
        (Interpolation::Nearest, BorderMode::Replicate) => {
            warp_affine_kernel::<CH, false, true>(src, dst, inv, &bpx);
        }
        (Interpolation::Bilinear, BorderMode::Constant(_)) => {
            warp_affine_kernel::<CH, true, false>(src, dst, inv, &bpx);
        }
        (Interpolation::Bilinear, BorderMode::Replicate) => {
            warp_affine_kernel::<CH, true, true>(src, dst, inv, &bpx);
        }
    }
}

/// Dispatches Q16 fixed-point SIMD bilinear interior evaluation for channel count `CH`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_warp_affine_bilinear_interior<const CH: usize>(
    src_data: &[u8],
    src_rows: usize,
    src_cols: usize,
    src_step: usize,
    dst: &mut [u8],
    fx_start: i32,
    fy_start: i32,
    step_x: i32,
    step_y: i32,
) {
    match CH {
        1 => crate::simd::warp_affine_bilinear_interior_ch1(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        ),
        3 => crate::simd::warp_affine_bilinear_interior_ch3(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        ),
        4 => crate::simd::warp_affine_bilinear_interior_ch4(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        ),
        _ => unreachable!("warp_affine only dispatches CH in {{1, 3, 4}}"),
    }
}

/// Evaluates `sx = inv00 * dx + inv01 * dy + inv_tx`, `sy = inv10 * dx + inv11 * dy + inv_ty`
/// for every destination pixel using analytical scanline interior clipping and 256-pixel
/// re-anchored Q16 fixed-point SIMD bilinear stepping across uniform parallel row stripes.
///
/// ## Scanline Partitioning & Q16 Re-Anchoring
///
/// For each scanline `dy`:
/// 1. Under `BorderMode::Constant`, `clip_linear_span` analytically solves the active support
///    apron `[act_s, act_e)` so pure-outside prefixes/suffixes fill directly via
///    [`fill_pixel_span`] with zero per-pixel coordinate math.
/// 2. Under `Interpolation::Bilinear` (when `src_cols >= 2 && src_rows >= 2`), `clip_linear_span`
///    computes the strict interior span `[in_s, in_e)` where `0 <= sx < src_cols - 1` and
///    `0 <= sy < src_rows - 1`.
/// 3. The interior span is stepped in Q16 fixed-point (`1.0 == 65_536`) in chunks of at most
///    `256` pixels, re-anchoring `(fx, fy)` from exact `f64` every chunk so accumulated step
///    error stays `<= 256 * 0.5 / 65_536 ≈ 0.002` pixels even on 8K scanlines. Both endpoints of
///    each chunk are verified in `i64` to lie strictly inside `[0, (dim - 1) << 16)` before
///    entering the SIMD kernel; any extreme-boundary pixel falls back cleanly to [`sample_pixel`].
fn warp_affine_kernel<const CH: usize, const BILINEAR: bool, const REPLICATE: bool>(
    src: &Mat,
    dst: &mut Mat,
    inv: &[f64; 6],
    border_px: &[u8; 4],
) {
    /// Re-anchor Q16 coordinates from exact `f64` every 256 pixels so accumulated quantization
    /// drift never exceeds `0.002` pixels (`< 0.5 LSB` even on `0 -> 255` step edges).
    const Q16_REANCHOR_CHUNK: usize = 256;

    let src_data = src.data.as_slice();
    let src_rows = src.rows;
    let src_cols = src.cols;
    let src_rows_u = src_rows as usize;
    let src_cols_u = src_cols as usize;
    let src_step = src.step;
    let dst_rows = dst.rows as usize;
    let dst_cols = dst.cols as usize;
    let dst_row_bytes = dst_cols * CH;
    let [inv00, inv01, inv_tx, inv10, inv11, inv_ty] = *inv;

    let max_x_f = f64::from(src_cols - 1);
    let max_y_f = f64::from(src_rows - 1);
    let step_x_f = inv00 * 65_536.0;
    let step_y_f = inv10 * 65_536.0;
    let q16_step_ok = BILINEAR
        && src_cols >= 2
        && src_rows >= 2
        && src_cols <= 32_767
        && src_rows <= 32_767
        && step_x_f.is_finite()
        && step_y_f.is_finite()
        && step_x_f.abs() < f64::from(i32::MAX)
        && step_y_f.abs() < f64::from(i32::MAX);
    let step_x_q16 = if q16_step_ok {
        step_x_f.round() as i32
    } else {
        0
    };
    let step_y_q16 = if q16_step_ok {
        step_y_f.round() as i32
    } else {
        0
    };
    let max_fx_i64 = i64::from(src_cols - 1) << 16;
    let max_fy_i64 = i64::from(src_rows - 1) << 16;

    let sample_range = |dst_pixels: &mut [[u8; CH]],
                        range_start: usize,
                        range_end: usize,
                        row_sx: f64,
                        row_sy: f64| {
        for (offset, dst_px) in dst_pixels[range_start..range_end].iter_mut().enumerate() {
            let dx_f = (range_start + offset) as f64;
            let sx = inv00 * dx_f + row_sx;
            let sy = inv10 * dx_f + row_sy;
            sample_pixel::<CH, BILINEAR, REPLICATE>(
                src_data, src_rows, src_cols, src_step, sx, sy, border_px, dst_px,
            );
        }
    };

    crate::core::parallel::for_each_uniform_row_stripe_mut(
        &mut dst.data,
        dst_rows,
        dst_cols,
        dst_row_bytes,
        |dy_start, chunk| {
            for (local_dy, dst_row) in chunk.chunks_exact_mut(dst_row_bytes).enumerate() {
                let dy_f = (dy_start + local_dy) as f64;
                let row_sx = inv01 * dy_f + inv_tx;
                let row_sy = inv11 * dy_f + inv_ty;

                // 1. Under `BorderMode::Constant`, analytically clip active support `[act_s, act_e)`
                //    and bulk-fill pure-outside spans with `border_px`.
                let (act_s, act_e) = if !REPLICATE {
                    let (lo_x, hi_x, lo_y, hi_y) = if BILINEAR {
                        (-1.0, f64::from(src_cols), -1.0, f64::from(src_rows))
                    } else {
                        (-0.5, max_x_f + 0.5, -0.5, max_y_f + 0.5)
                    };
                    let sx_span = clip_linear_span::<true>(inv00, row_sx, lo_x, hi_x, dst_cols);
                    let sy_span = clip_linear_span::<true>(inv10, row_sy, lo_y, hi_y, dst_cols);
                    intersect_spans(sx_span, sy_span)
                } else {
                    (0, dst_cols)
                };

                if !REPLICATE && act_s >= act_e {
                    let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                    fill_pixel_span::<CH>(dst_pixels, border_px);
                    continue;
                }

                if !REPLICATE {
                    let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                    fill_pixel_span::<CH>(&mut dst_pixels[..act_s], border_px);
                    fill_pixel_span::<CH>(&mut dst_pixels[act_e..], border_px);
                }

                if !q16_step_ok {
                    let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                    sample_range(dst_pixels, act_s, act_e, row_sx, row_sy);
                    continue;
                }

                // 2. Compute strict interior span `[in_s, in_e)` where `0 <= sx < src_cols - 1`
                //    and `0 <= sy < src_rows - 1`.
                let in_x = clip_linear_span::<false>(inv00, row_sx, 0.0, max_x_f, dst_cols);
                let in_y = clip_linear_span::<false>(inv10, row_sy, 0.0, max_y_f, dst_cols);
                let (in_s, in_e) = intersect_spans((act_s, act_e), intersect_spans(in_x, in_y));

                if in_s >= in_e {
                    let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                    sample_range(dst_pixels, act_s, act_e, row_sx, row_sy);
                    continue;
                }

                // Tiny left and right boundary aprons (typically 0..2 px).
                if act_s < in_s || in_e < act_e {
                    let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                    if act_s < in_s {
                        sample_range(dst_pixels, act_s, in_s, row_sx, row_sy);
                    }
                    if in_e < act_e {
                        sample_range(dst_pixels, in_e, act_e, row_sx, row_sy);
                    }
                }

                // 3. Step the strict interior span in re-anchored 256-pixel Q16 chunks through
                //    the SIMD bilinear kernel.
                let mut cur = in_s;
                while cur < in_e {
                    let chunk_end = (cur + Q16_REANCHOR_CHUNK).min(in_e);
                    let mut s = cur;
                    let mut e = chunk_end;

                    // Trim at most 1 boundary pixel on either end if rounding to Q16 pushed the
                    // quantized coordinate to `max_fx_i64` or `-1`.
                    while s < e {
                        let fx0 = ((inv00 * (s as f64) + row_sx) * 65_536.0).round() as i64;
                        let fy0 = ((inv10 * (s as f64) + row_sy) * 65_536.0).round() as i64;
                        if (0..max_fx_i64).contains(&fx0) && (0..max_fy_i64).contains(&fy0) {
                            break;
                        }
                        let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                        sample_range(dst_pixels, s, s + 1, row_sx, row_sy);
                        s += 1;
                    }

                    if s < e {
                        let fx0 = ((inv00 * (s as f64) + row_sx) * 65_536.0).round() as i64;
                        let fy0 = ((inv10 * (s as f64) + row_sy) * 65_536.0).round() as i64;

                        while e > s {
                            let last_k = (e - s - 1) as i64;
                            let fx_last = fx0 + last_k * i64::from(step_x_q16);
                            let fy_last = fy0 + last_k * i64::from(step_y_q16);
                            if (0..max_fx_i64).contains(&fx_last)
                                && (0..max_fy_i64).contains(&fy_last)
                            {
                                break;
                            }
                            e -= 1;
                            let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                            sample_range(dst_pixels, e, e + 1, row_sx, row_sy);
                        }

                        if s < e {
                            dispatch_warp_affine_bilinear_interior::<CH>(
                                src_data,
                                src_rows_u,
                                src_cols_u,
                                src_step,
                                &mut dst_row[s * CH..e * CH],
                                fx0 as i32,
                                fy0 as i32,
                                step_x_q16,
                                step_y_q16,
                            );
                        }
                    }

                    cur = chunk_end;
                }
            }
        },
    );
}

/// Dispatches perspective backward sampling over `(interpolation, border)` for channel count `CH`.
fn warp_perspective_dispatch<const CH: usize>(
    src: &Mat,
    dst: &mut Mat,
    inv: &[f64; 9],
    interpolation: Interpolation,
    border: BorderMode,
) {
    let bpx = border_pixel(border);
    match (interpolation, border) {
        (Interpolation::Nearest, BorderMode::Constant(_)) => {
            warp_perspective_kernel::<CH, false, false>(src, dst, inv, &bpx);
        }
        (Interpolation::Nearest, BorderMode::Replicate) => {
            warp_perspective_kernel::<CH, false, true>(src, dst, inv, &bpx);
        }
        (Interpolation::Bilinear, BorderMode::Constant(_)) => {
            warp_perspective_kernel::<CH, true, false>(src, dst, inv, &bpx);
        }
        (Interpolation::Bilinear, BorderMode::Replicate) => {
            warp_perspective_kernel::<CH, true, true>(src, dst, inv, &bpx);
        }
    }
}

/// Evaluates inverse projective coordinates `(sx, sy) = (x / w, y / w)` for every destination
/// pixel, guarding projective horizon singularities (`!w.is_finite() || |w| < 1e-12`).
fn warp_perspective_kernel<const CH: usize, const BILINEAR: bool, const REPLICATE: bool>(
    src: &Mat,
    dst: &mut Mat,
    inv: &[f64; 9],
    border_px: &[u8; 4],
) {
    let src_data = src.data.as_slice();
    let src_rows = src.rows;
    let src_cols = src.cols;
    let src_step = src.step;
    let dst_rows = dst.rows as usize;
    let dst_cols = dst.cols as usize;
    let dst_row_bytes = dst_cols * CH;
    let [inv00, inv01, inv02, inv10, inv11, inv12, inv20, inv21, inv22] = *inv;

    crate::core::parallel::for_each_uniform_row_stripe_mut(
        &mut dst.data,
        dst_rows,
        dst_cols,
        dst_row_bytes,
        |dy_start, chunk| {
            for (local_dy, dst_row) in chunk.chunks_exact_mut(dst_row_bytes).enumerate() {
                let dy_f = (dy_start + local_dy) as f64;
                let row_x = inv01 * dy_f + inv02;
                let row_y = inv11 * dy_f + inv12;
                let row_w = inv21 * dy_f + inv22;
                let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                for (dx, dst_px) in dst_pixels.iter_mut().enumerate() {
                    let dx_f = dx as f64;
                    let w = inv20 * dx_f + row_w;
                    if !w.is_finite() || w.abs() < SINGULAR_EPS {
                        dst_px.copy_from_slice(&border_px[..CH]);
                    } else {
                        let sx = (inv00 * dx_f + row_x) / w;
                        let sy = (inv10 * dx_f + row_y) / w;
                        sample_pixel::<CH, BILINEAR, REPLICATE>(
                            src_data, src_rows, src_cols, src_step, sx, sy, border_px, dst_px,
                        );
                    }
                }
            }
        },
    );
}

/// Dispatches coordinate-map remapping over `(interpolation, border)` for channel count `CH`.
fn remap_dispatch<const CH: usize>(
    src: &Mat,
    dst: &mut Mat,
    map_x: &Mat,
    map_y: &Mat,
    interpolation: Interpolation,
    border: BorderMode,
) {
    let bpx = border_pixel(border);
    match (interpolation, border) {
        (Interpolation::Nearest, BorderMode::Constant(_)) => {
            remap_kernel::<CH, false, false>(src, dst, map_x, map_y, &bpx);
        }
        (Interpolation::Nearest, BorderMode::Replicate) => {
            remap_kernel::<CH, false, true>(src, dst, map_x, map_y, &bpx);
        }
        (Interpolation::Bilinear, BorderMode::Constant(_)) => {
            remap_kernel::<CH, true, false>(src, dst, map_x, map_y, &bpx);
        }
        (Interpolation::Bilinear, BorderMode::Replicate) => {
            remap_kernel::<CH, true, true>(src, dst, map_x, map_y, &bpx);
        }
    }
}

/// Remaps `src` into `dst` by streaming native-endian `f32` coordinates row-by-row from
/// potentially padded `map_x` and `map_y` buffers.
fn remap_kernel<const CH: usize, const BILINEAR: bool, const REPLICATE: bool>(
    src: &Mat,
    dst: &mut Mat,
    map_x: &Mat,
    map_y: &Mat,
    border_px: &[u8; 4],
) {
    let src_data = src.data.as_slice();
    let src_rows = src.rows;
    let src_cols = src.cols;
    let src_step = src.step;
    let dst_rows = dst.rows as usize;
    let dst_cols = dst.cols as usize;
    let dst_row_bytes = dst_cols * CH;
    let map_row_bytes = dst_cols * 4;
    let mx_data = map_x.data.as_slice();
    let my_data = map_y.data.as_slice();
    let mx_step = map_x.step;
    let my_step = map_y.step;

    crate::core::parallel::for_each_uniform_row_stripe_mut(
        &mut dst.data,
        dst_rows,
        dst_cols,
        dst_row_bytes,
        |dy_start, chunk| {
            for (local_dy, dst_row) in chunk.chunks_exact_mut(dst_row_bytes).enumerate() {
                let dy = dy_start + local_dy;
                let mx_off = dy * mx_step;
                let my_off = dy * my_step;
                let (mx_chunks, _) = mx_data[mx_off..mx_off + map_row_bytes].as_chunks::<4>();
                let (my_chunks, _) = my_data[my_off..my_off + map_row_bytes].as_chunks::<4>();
                let (dst_pixels, _) = dst_row.as_chunks_mut::<CH>();
                for ((&xb, &yb), dst_px) in mx_chunks
                    .iter()
                    .zip(my_chunks.iter())
                    .zip(dst_pixels.iter_mut())
                {
                    let sx = f64::from(f32::from_ne_bytes(xb));
                    let sy = f64::from(f32::from_ne_bytes(yb));
                    sample_pixel::<CH, BILINEAR, REPLICATE>(
                        src_data, src_rows, src_cols, src_step, sx, sy, border_px, dst_px,
                    );
                }
            }
        },
    );
}

// Public-API warp/remap tests live in `rustcv/tests/warp_unit.rs`; white-box `invert_homography` tests remain here.
#[cfg(test)]
mod tests {
    use super::*;

    const PAD_SENTINEL: u8 = 0xA5;

    fn make_strided_u8(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
        let ch = usize::from(channels);
        let packed_row = (cols as usize) * ch;
        let step = packed_row + extra_pad;
        let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                for k in 0..ch {
                    data[r * step + c * ch + k] = ((r * 17 + c * 11 + k * 47 + 5) % 256) as u8;
                }
            }
        }
        Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
    }

    fn get_px(mat: &Mat, r: i32, c: i32) -> &[u8] {
        let ch = usize::from(mat.channels);
        let off = (c as usize) * ch;
        &mat.row_bytes(r)[off..off + ch]
    }

    #[test]
    fn warp_perspective_all_channels_general_homography_and_horizon_guard() {
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for &ch in &[1u8, 3, 4] {
            let src = make_strided_u8(11, 15, ch, 9);
            let out = warp_perspective(
                &src,
                &identity,
                15,
                11,
                Interpolation::Bilinear,
                BorderMode::Constant(Scalar::all(0)),
            )
            .unwrap();
            for r in 0..11 {
                assert_eq!(out.row_bytes(r), src.row_bytes(r));
            }
        }

        // General projective homography verified against exact inverse projection
        let src = make_strided_u8(20, 24, 3, 6);
        let h = [1.1, 0.08, 2.0, -0.05, 0.95, 1.5, 0.004, -0.002, 1.0];
        let out = warp_perspective(
            &src,
            &h,
            24,
            20,
            Interpolation::Nearest,
            BorderMode::Constant(Scalar::new(5, 6, 7)),
        )
        .unwrap();
        let inv = invert_homography(&h).unwrap();
        for dy in 0..20 {
            for dx in 0..24 {
                let w = inv[6] * f64::from(dx) + inv[7] * f64::from(dy) + inv[8];
                let sx = (inv[0] * f64::from(dx) + inv[1] * f64::from(dy) + inv[2]) / w;
                let sy = (inv[3] * f64::from(dx) + inv[4] * f64::from(dy) + inv[5]) / w;
                let ix = sx.round() as i32;
                let iy = sy.round() as i32;
                let expected = if (0..24).contains(&ix) && (0..20).contains(&iy) {
                    src.at_bgr(iy, ix).unwrap()
                } else {
                    [5, 6, 7]
                };
                assert_eq!(out.at_bgr(dy, dx).unwrap(), expected);
            }
        }

        // Horizon singularity: construct H whose inverse has bottom row [0.25, 0, -1.0],
        // so w == 0 exactly along column dx = 4 (0.25 * 4 - 1.0 == 0).
        // Forward H = inv(inv_h) where inv_h = [1,0,0; 0,1,0; 0.25,0,-1].
        // Note inv_h is its own inverse: inv_h * inv_h = I!
        let horizon_h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.25, 0.0, -1.0];
        let out_horizon = warp_perspective(
            &src,
            &horizon_h,
            8,
            6,
            Interpolation::Bilinear,
            BorderMode::Constant(Scalar::new(42, 43, 44)),
        )
        .unwrap();
        for dy in 0..6 {
            assert_eq!(out_horizon.at_bgr(dy, 4), Some([42, 43, 44]));
        }

        // BorderMode::Replicate on horizon singularity (w == 0) falls back cleanly to zero
        // without NaN/Inf/panic across both Nearest and Bilinear interpolation.
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            let out_horizon_rep =
                warp_perspective(&src, &horizon_h, 8, 6, interp, BorderMode::Replicate).unwrap();
            for dy in 0..6 {
                assert_eq!(out_horizon_rep.at_bgr(dy, 4), Some([0, 0, 0]));
                // Non-horizon pixel dx = 0 has w = -1.0 -> (sx, sy) = (0, -dy) -> clamped to (0, 0)
                assert_eq!(out_horizon_rep.at_bgr(dy, 0), src.at_bgr(0, 0));
            }
        }
    }

    fn ref_sample_bilinear_f64(src: &Mat, sx: f64, sy: f64, border: BorderMode) -> Vec<u8> {
        let ch = usize::from(src.channels);
        let bpx = border_pixel(border);
        if !sx.is_finite() || !sy.is_finite() {
            return bpx[..ch].to_vec();
        }
        match border {
            BorderMode::Replicate => {
                let cx = sx.clamp(0.0, f64::from(src.cols - 1));
                let cy = sy.clamp(0.0, f64::from(src.rows - 1));
                let x0 = cx.floor() as i32;
                let y0 = cy.floor() as i32;
                let x1 = (x0 + 1).min(src.cols - 1);
                let y1 = (y0 + 1).min(src.rows - 1);
                let wx = cx - f64::from(x0);
                let wy = cy - f64::from(y0);
                let p00 = get_px(src, y0, x0);
                let p01 = get_px(src, y0, x1);
                let p10 = get_px(src, y1, x0);
                let p11 = get_px(src, y1, x1);
                (0..ch)
                    .map(|c| {
                        let top = f64::from(p00[c]) + (f64::from(p01[c]) - f64::from(p00[c])) * wx;
                        let bot = f64::from(p10[c]) + (f64::from(p11[c]) - f64::from(p10[c])) * wx;
                        (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8
                    })
                    .collect()
            }
            BorderMode::Constant(_) => {
                if sx <= -1.0
                    || sx >= f64::from(src.cols)
                    || sy <= -1.0
                    || sy >= f64::from(src.rows)
                {
                    return bpx[..ch].to_vec();
                }
                let x0 = sx.floor() as i32;
                let y0 = sy.floor() as i32;
                let x1 = x0 + 1;
                let y1 = y0 + 1;
                let wx = sx - f64::from(x0);
                let wy = sy - f64::from(y0);
                let tap = |y: i32, x: i32, c: usize| -> f64 {
                    if (0..src.rows).contains(&y) && (0..src.cols).contains(&x) {
                        f64::from(get_px(src, y, x)[c])
                    } else {
                        f64::from(bpx[c])
                    }
                };
                (0..ch)
                    .map(|c| {
                        let v00 = tap(y0, x0, c);
                        let v01 = tap(y0, x1, c);
                        let v10 = tap(y1, x0, c);
                        let v11 = tap(y1, x1, c);
                        let top = v00 + (v01 - v00) * wx;
                        let bot = v10 + (v11 - v10) * wx;
                        (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8
                    })
                    .collect()
            }
        }
    }

    #[test]
    fn warp_perspective_projective_scale_invariance_and_4k_unit_frobenius() {
        let src = make_strided_u8(16, 20, 3, 5);
        let h_base = [1.1, 0.08, 2.0, -0.05, 0.95, 1.5, 0.004, -0.002, 1.0];
        let border = BorderMode::Constant(Scalar::new(9, 18, 27));

        let ref_out =
            warp_perspective(&src, &h_base, 20, 16, Interpolation::Bilinear, border).unwrap();

        // Exact projective scale invariance: H ~ lambda * H across 18 orders of magnitude & sign.
        for scale in [1e-5_f64, 1e13_f64, -3.75_f64, 1e-120_f64, 1e120_f64] {
            let scaled = h_base.map(|v| v * scale);
            let out =
                warp_perspective(&src, &scaled, 20, 16, Interpolation::Bilinear, border).unwrap();
            assert_eq!(
                out.data, ref_out.data,
                "warp_perspective broke projective scale invariance for lambda={scale:e}"
            );
        }

        // Unit-Frobenius DLT homography on 4K coordinates (3840x2160 translation scale).
        let h_4k = [1.0, 0.01, 3840.0, -0.01, 1.0, 2160.0, 1e-5, -5e-6, 1.0];
        let frob = h_4k.iter().map(|v| v * v).sum::<f64>().sqrt();
        let h_4k_unit = h_4k.map(|v| v / frob);

        let inv_raw = invert_homography(&h_4k).unwrap();
        let inv_unit = invert_homography(&h_4k_unit).unwrap();
        for (a, b) in inv_raw.iter().zip(inv_unit.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "4K unit-Frobenius inverse diverged: {a} vs {b}"
            );
        }

        // Verify the inverse maps forward-projected 4K points back to their source coordinates.
        for &(sx, sy) in &[(0.0_f64, 0.0_f64), (10.5, 7.25), (19.0, 15.0)] {
            let fw = h_4k_unit[6] * sx + h_4k_unit[7] * sy + h_4k_unit[8];
            let dx = (h_4k_unit[0] * sx + h_4k_unit[1] * sy + h_4k_unit[2]) / fw;
            let dy = (h_4k_unit[3] * sx + h_4k_unit[4] * sy + h_4k_unit[5]) / fw;

            let bw = inv_unit[6] * dx + inv_unit[7] * dy + inv_unit[8];
            assert!(
                bw.abs() >= SINGULAR_EPS,
                "normalized inverse w too small: {bw}"
            );
            let rx = (inv_unit[0] * dx + inv_unit[1] * dy + inv_unit[2]) / bw;
            let ry = (inv_unit[3] * dx + inv_unit[4] * dy + inv_unit[5]) / bw;
            assert!((rx - sx).abs() < 1e-9 && (ry - sy).abs() < 1e-9);
        }
    }

    #[test]
    fn warp_perspective_bilinear_matches_f64_reference() {
        let h = [1.1, 0.08, 2.0, -0.05, 0.95, 1.5, 0.004, -0.002, 1.0];
        let inv = invert_homography(&h).unwrap();

        for &ch in &[1u8, 3, 4] {
            let src = make_strided_u8(14, 18, ch, 7);
            for border in [
                BorderMode::Constant(Scalar::new(13, 29, 47)),
                BorderMode::Replicate,
            ] {
                let out =
                    warp_perspective(&src, &h, 18, 14, Interpolation::Bilinear, border).unwrap();
                for dy in 0..14 {
                    for dx in 0..18 {
                        let w = inv[6] * f64::from(dx) + inv[7] * f64::from(dy) + inv[8];
                        let sx = (inv[0] * f64::from(dx) + inv[1] * f64::from(dy) + inv[2]) / w;
                        let sy = (inv[3] * f64::from(dx) + inv[4] * f64::from(dy) + inv[5]) / w;
                        let expected = ref_sample_bilinear_f64(&src, sx, sy, border);
                        assert_eq!(
                            get_px(&out, dy, dx),
                            expected.as_slice(),
                            "bilinear warp_perspective mismatch ch={ch} border={border:?} at ({dy},{dx})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn warp_perspective_accepts_large_translation_and_4k_small_scale_homographies() {
        let src = make_strided_u8(8, 8, 3, 0);

        // Pure large translation (8K/panorama scale): `det(H_norm) = 1 / 10001^3 ≈ 9.997e-13`,
        // which is well-conditioned (`κ_max ≈ 1e8`) and must NOT be falsely rejected as singular.
        let big_shift = [1.0, 0.0, 10001.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let inv_big = invert_homography(&big_shift).expect("large translation must invert");
        assert!(inv_big.iter().all(|v| v.is_finite()));

        // 4K 0.05x centered scale + shift (`det(H_norm) ≈ 4.12e-13`) and 1080p 0.05x scale + shift.
        let scale_4k = [0.05, 0.0, 1824.0, 0.0, 0.05, 1026.0, 0.0, 0.0, 1.0];
        let scale_1080p = [0.05, 0.0, 1920.0, 0.0, 0.05, 1080.0, 0.0, 0.0, 1.0];
        for h in [big_shift, scale_4k, scale_1080p] {
            let out = warp_perspective(
                &src,
                &h,
                8,
                8,
                Interpolation::Bilinear,
                BorderMode::Replicate,
            )
            .expect("well-conditioned high-res homography must succeed");
            assert_eq!((out.rows, out.cols, out.channels), (8, 8, 3));
        }
    }

    #[test]
    fn clip_linear_span_exact_across_slopes_and_boundaries() {
        let len = 41usize;
        let slopes = [
            0.0_f64,
            1e-310,
            -1e-310,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0,
            -1.0,
            0.37,
            -0.37,
            2.75,
            -2.75,
            1e-9,
            -1e-9,
            100.0,
            -100.0,
        ];
        let intercepts = [-25.0_f64, -1.0, -0.5, 0.0, 0.5, 5.25, 15.0, 39.9999, 50.0];
        let intervals = [(0.0_f64, 15.0_f64), (-1.0, 16.0), (0.0, 0.0), (5.0, 5.0)];

        for &slope in &slopes {
            for &intercept in &intercepts {
                for &(lo, hi) in &intervals {
                    // Half-open `[lo, hi)`
                    let got_open = clip_linear_span::<false>(slope, intercept, lo, hi, len);
                    let mut exp_s = None;
                    let mut exp_e = 0usize;
                    for x in 0..len {
                        let v = slope * (x as f64) + intercept;
                        if v >= lo && v < hi {
                            if exp_s.is_none() {
                                exp_s = Some(x);
                            }
                            exp_e = x + 1;
                        }
                    }
                    let exp_open = exp_s.map_or((0, 0), |s| (s, exp_e));
                    assert_eq!(
                        got_open, exp_open,
                        "open span mismatch slope={slope} intercept={intercept} [{lo}, {hi})"
                    );

                    // Closed `[lo, hi]`
                    let got_closed = clip_linear_span::<true>(slope, intercept, lo, hi, len);
                    let mut exp_s = None;
                    let mut exp_e = 0usize;
                    for x in 0..len {
                        let v = slope * (x as f64) + intercept;
                        if v >= lo && v <= hi {
                            if exp_s.is_none() {
                                exp_s = Some(x);
                            }
                            exp_e = x + 1;
                        }
                    }
                    let exp_closed = exp_s.map_or((0, 0), |s| (s, exp_e));
                    assert_eq!(
                        got_closed, exp_closed,
                        "closed span mismatch slope={slope} intercept={intercept} [{lo}, {hi}]"
                    );
                }
            }
        }

        // End-to-end regression: tiny subnormal off-diagonal term (`inv10 = -1e-310`) under
        // `BorderMode::Constant` must NOT wipe valid scanlines to border color.
        let src = make_strided_u8(16, 20, 3, 5);
        let tiny_shear = [1.0, 0.0, 0.0, 1e-310, 1.0, 0.0];
        let border = BorderMode::Constant(Scalar::new(200, 100, 50));
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            let out = warp_affine(&src, &tiny_shear, 20, 16, interp, border).unwrap();
            for r in 0..16 {
                assert_eq!(
                    out.row_bytes(r),
                    src.row_bytes(r),
                    "tiny off-diagonal warp_affine wiped scanline r={r} ({interp:?})"
                );
            }
        }
    }
}
