//! Cross-architecture SIMD dispatch and backend introspection for `rustcv-camera`.
//!
//! ## Architecture & Rounding Guarantees
//!
//! - **x86_64**: Runtime `is_x86_feature_detected!("avx2")` dispatch with automatic scalar fallback.
//! - **ARM64 (`aarch64`)**: Compile-time baseline NEON (`target_feature = "neon"`).
//! - **RISC-V 64 (`riscv64`) & other targets**: Branchless fixed-width scalar fallback structured
//!   for LLVM auto-vectorization (`-C target-feature=+v` on RVV 1.0 boards; `"rvv"` backend slot
//!   reserved for future stabilized RVV intrinsics without breaking `MSRV 1.88`).
//!
//! All fixed-point YUV→BGR SIMD kernels preserve exact integer arithmetic parity
//! (`max_abs_diff <= 1 LSB`, bit-exact `0 LSB` on Q8 integer pipelines) against the scalar
//! reference across all colorimetry matrices (`BT.601`/`BT.709`/`BT.2020` × `Limited`/`Full`).

use crate::hal::{ColorRange, ColorSpace};

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;

/// Fixed-point Q8 YUV→BGR matrix coefficients shared across scalar, NEON, and AVX2 kernels.
///
/// ## Integer Matrix Formula (Q8, scale = 256)
///
/// For each pixel `(Y, U, V)` in `0..=255`:
/// ```text
/// y' = (Y - y_offset) * y_scale
/// u' = U - 128
/// v' = V - 128
/// B  = clamp((y' + u' * u_to_b                  + 128) >> 8, 0, 255)
/// G  = clamp((y' - u' * u_to_g - v' * v_to_g    + 128) >> 8, 0, 255)
/// R  = clamp((y' + v' * v_to_r                  + 128) >> 8, 0, 255)
/// ```
///
/// Note that for limited-range matrices (`y_scale = 298`, `y_offset = 16`), peak `y'` reaches
/// `(255 - 16) * 298 = 71,222 > i16::MAX (32,767)`. Both NEON and AVX2 kernels therefore widen
/// intermediate sums to `i32` lanes before arithmetic right-shifting by 8 and saturating to `u8`,
/// guaranteeing **0-LSB bit-exact parity** with the scalar path across all 6 colorimetries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YuvCoeffs {
    pub(crate) y_offset: i32,
    pub(crate) y_scale: i32,
    pub(crate) v_to_r: i32,
    pub(crate) u_to_g: i32,
    pub(crate) v_to_g: i32,
    pub(crate) u_to_b: i32,
}

impl YuvCoeffs {
    /// Select fixed-point 8-bit YUV→RGB coefficients matching `(color_space, color_range)`.
    ///
    /// Unknown colorimetry defaults to standard UVC BT.601 studio/limited range (`[16..235]`),
    /// preserving full compatibility with legacy webcams.
    pub(crate) const fn from_colorimetry(space: ColorSpace, range: ColorRange) -> Self {
        let is_full = matches!(range, ColorRange::Full);

        match (space, is_full) {
            // ITU-R BT.2020 Limited (Y: 16..235, Cb/Cr: 16..240)
            (ColorSpace::Bt2020, false) => Self {
                y_offset: 16,
                y_scale: 298,
                v_to_r: 430,
                u_to_g: 48,
                v_to_g: 167,
                u_to_b: 548,
            },
            // ITU-R BT.2020 Full (Y/Cb/Cr: 0..255)
            (ColorSpace::Bt2020, true) => Self {
                y_offset: 0,
                y_scale: 256,
                v_to_r: 377,
                u_to_g: 42,
                v_to_g: 146,
                u_to_b: 482,
            },
            // ITU-R BT.709 Limited (Y: 16..235, Cb/Cr: 16..240)
            (ColorSpace::Bt709, false) => Self {
                y_offset: 16,
                y_scale: 298,
                v_to_r: 459,
                u_to_g: 55,
                v_to_g: 136,
                u_to_b: 541,
            },
            // ITU-R BT.709 Full (Y/Cb/Cr: 0..255)
            (ColorSpace::Bt709, true) => Self {
                y_offset: 0,
                y_scale: 256,
                v_to_r: 403,
                u_to_g: 48,
                v_to_g: 120,
                u_to_b: 475,
            },
            // ITU-R BT.601 Full (Y/Cb/Cr: 0..255)
            (_, true) => Self {
                y_offset: 0,
                y_scale: 256,
                v_to_r: 359,
                u_to_g: 88,
                v_to_g: 183,
                u_to_b: 454,
            },
            // ITU-R BT.601 Limited (Y: 16..235, Cb/Cr: 16..240)
            (_, false) => Self {
                y_offset: 16,
                y_scale: 298,
                v_to_r: 409,
                u_to_g: 100,
                v_to_g: 208,
                u_to_b: 516,
            },
        }
    }
}

/// Resolves the active SIMD backend identifier from architecture and feature flags,
/// matching the YUV→BGR dispatchers (`yuyv_row_to_bgr` and `nv12_row_to_bgr`).
#[inline]
pub(crate) const fn resolve_simd_backend(
    is_x86_64: bool,
    has_avx2: bool,
    is_aarch64_neon: bool,
) -> &'static str {
    if is_x86_64 {
        if has_avx2 {
            "avx2"
        } else {
            "scalar"
        }
    } else if is_aarch64_neon {
        "neon"
    } else {
        "scalar"
    }
}

/// Returns the active SIMD backend identifier for the current CPU/target:
/// - `"avx2"` on `x86_64` when AVX2 is detected at runtime
/// - `"neon"` on `aarch64` when NEON is enabled (baseline on ARM64)
/// - `"scalar"` on all other targets (including `riscv64gc`, `wasm32`, and `x86_64` without AVX2)
///
/// The identifier `"rvv"` is reserved for future stabilized RISC-V Vector 1.0 kernels; until
/// those land, RISC-V targets report `"scalar"` and execute the auto-vectorizable scalar fallback.
#[inline]
pub fn simd_backend() -> &'static str {
    let is_x86_64 = cfg!(all(target_arch = "x86_64", not(miri)));
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let has_avx2 = false;
    let is_aarch64_neon = cfg!(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(miri)
    ));

    resolve_simd_backend(is_x86_64, has_avx2, is_aarch64_neon)
}

#[inline(always)]
fn clamp_u8(val: i32) -> u8 {
    val.clamp(0, 255) as u8
}

/// Branchless chunked scalar fallback for one YUYV scanline (`pairs` 4-byte macropixels ->
/// `pairs * 6` BGR24 bytes). Structured with `as_chunks` for auto-vectorization (including RVV).
pub(crate) fn yuyv_row_to_bgr_scalar(
    src_row: &[u8],
    dst_row: &mut [u8],
    pairs: usize,
    c: YuvCoeffs,
) {
    let safe_pairs = pairs.min(src_row.len() / 4).min(dst_row.len() / 6);
    let (src_chunks, _) = src_row[..safe_pairs * 4].as_chunks::<4>();
    let (dst_chunks, _) = dst_row[..safe_pairs * 6].as_chunks_mut::<6>();

    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let y0 = (i32::from(s[0]) - c.y_offset) * c.y_scale;
        let u = i32::from(s[1]) - 128;
        let y1 = (i32::from(s[2]) - c.y_offset) * c.y_scale;
        let v = i32::from(s[3]) - 128;

        let b_off = c.u_to_b * u + 128;
        let g_off = -c.u_to_g * u - c.v_to_g * v + 128;
        let r_off = c.v_to_r * v + 128;

        d[0] = clamp_u8((y0 + b_off) >> 8);
        d[1] = clamp_u8((y0 + g_off) >> 8);
        d[2] = clamp_u8((y0 + r_off) >> 8);
        d[3] = clamp_u8((y1 + b_off) >> 8);
        d[4] = clamp_u8((y1 + g_off) >> 8);
        d[5] = clamp_u8((y1 + r_off) >> 8);
    }
}

/// Branchless scalar fallback for one NV12 scanline (`width` luma bytes + paired chroma bytes ->
/// `width * 3` BGR24 bytes).
pub(crate) fn nv12_row_to_bgr_scalar(
    y_row: &[u8],
    uv_row: &[u8],
    dst_row: &mut [u8],
    width: usize,
    c: YuvCoeffs,
) {
    let safe_width = width.min(y_row.len()).min(dst_row.len() / 3);
    let even_pairs = (safe_width / 2).min(uv_row.len() / 2);

    let (y_pairs, _) = y_row[..even_pairs * 2].as_chunks::<2>();
    let (uv_pairs, _) = uv_row[..even_pairs * 2].as_chunks::<2>();
    let (dst_pairs, _) = dst_row[..even_pairs * 6].as_chunks_mut::<6>();

    for ((yp, uvp), dp) in y_pairs
        .iter()
        .zip(uv_pairs.iter())
        .zip(dst_pairs.iter_mut())
    {
        let y0 = (i32::from(yp[0]) - c.y_offset) * c.y_scale;
        let y1 = (i32::from(yp[1]) - c.y_offset) * c.y_scale;
        let u = i32::from(uvp[0]) - 128;
        let v = i32::from(uvp[1]) - 128;

        let b_off = c.u_to_b * u + 128;
        let g_off = -c.u_to_g * u - c.v_to_g * v + 128;
        let r_off = c.v_to_r * v + 128;

        dp[0] = clamp_u8((y0 + b_off) >> 8);
        dp[1] = clamp_u8((y0 + g_off) >> 8);
        dp[2] = clamp_u8((y0 + r_off) >> 8);
        dp[3] = clamp_u8((y1 + b_off) >> 8);
        dp[4] = clamp_u8((y1 + g_off) >> 8);
        dp[5] = clamp_u8((y1 + r_off) >> 8);
    }

    // Trailing odd pixel when `safe_width` is odd.
    let processed = even_pairs * 2;
    if processed < safe_width {
        let uv_idx = processed;
        if uv_idx + 1 < uv_row.len() {
            let y0 = (i32::from(y_row[processed]) - c.y_offset) * c.y_scale;
            let u = i32::from(uv_row[uv_idx]) - 128;
            let v = i32::from(uv_row[uv_idx + 1]) - 128;
            let di = processed * 3;
            dst_row[di] = clamp_u8((y0 + c.u_to_b * u + 128) >> 8);
            dst_row[di + 1] = clamp_u8((y0 - c.u_to_g * u - c.v_to_g * v + 128) >> 8);
            dst_row[di + 2] = clamp_u8((y0 + c.v_to_r * v + 128) >> 8);
        }
    }
}

/// Dispatch one YUYV scanline to the active SIMD kernel (`neon` / `avx2` / `scalar`).
#[inline]
pub(crate) fn yuyv_row_to_bgr(src_row: &[u8], dst_row: &mut [u8], pairs: usize, c: YuvCoeffs) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::yuyv_row_to_bgr_avx2(src_row, dst_row, pairs, c);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::yuyv_row_to_bgr_neon(src_row, dst_row, pairs, c);
    }
    #[cfg(any(miri, not(all(target_arch = "aarch64", target_feature = "neon"))))]
    {
        yuyv_row_to_bgr_scalar(src_row, dst_row, pairs, c);
    }
}

/// Dispatch one NV12 scanline to the active SIMD kernel (`neon` / `avx2` / `scalar`).
#[inline]
pub(crate) fn nv12_row_to_bgr(
    y_row: &[u8],
    uv_row: &[u8],
    dst_row: &mut [u8],
    width: usize,
    c: YuvCoeffs,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::nv12_row_to_bgr_avx2(y_row, uv_row, dst_row, width, c);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::nv12_row_to_bgr_neon(y_row, uv_row, dst_row, width, c);
    }
    #[cfg(any(miri, not(all(target_arch = "aarch64", target_feature = "neon"))))]
    {
        nv12_row_to_bgr_scalar(y_row, uv_row, dst_row, width, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_COLORIMETRIES: [(ColorSpace, ColorRange); 6] = [
        (ColorSpace::Bt601, ColorRange::Limited),
        (ColorSpace::Bt601, ColorRange::Full),
        (ColorSpace::Bt709, ColorRange::Limited),
        (ColorSpace::Bt709, ColorRange::Full),
        (ColorSpace::Bt2020, ColorRange::Limited),
        (ColorSpace::Bt2020, ColorRange::Full),
    ];

    #[test]
    fn simd_backend_reports_valid_identifier_for_current_arch() {
        let backend = simd_backend();
        assert!(
            matches!(backend, "avx2" | "neon" | "scalar"),
            "unexpected simd_backend identifier: {backend:?}"
        );

        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        assert_eq!(backend, "neon");

        #[cfg(all(target_arch = "wasm32", not(miri)))]
        assert_eq!(backend, "scalar");

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(backend, "avx2");
            } else {
                assert_eq!(backend, "scalar");
            }
        }

        #[cfg(miri)]
        assert_eq!(backend, "scalar");
    }

    #[test]
    fn resolve_simd_backend_matches_implemented_kernels() {
        const CASES: [(bool, bool, bool, &str); 8] = [
            // (is_x86_64, has_avx2, is_aarch64_neon, expected)
            (true, true, false, "avx2"),
            (true, false, false, "scalar"),
            (false, false, true, "neon"),
            (false, true, true, "neon"),
            // Covers wasm32 (+simd128 or not), riscv64, non-neon aarch64, etc.
            (false, false, false, "scalar"),
            (false, true, false, "scalar"),
            // Precedence when x86_64 flag is set alongside aarch64_neon
            (true, true, true, "avx2"),
            (true, false, true, "scalar"),
        ];

        for (is_x86_64, has_avx2, is_aarch64_neon, expected) in CASES {
            let actual = resolve_simd_backend(is_x86_64, has_avx2, is_aarch64_neon);
            assert_eq!(
                actual, expected,
                "mismatch for (is_x86_64={is_x86_64}, has_avx2={has_avx2}, is_aarch64_neon={is_aarch64_neon})"
            );
            assert!(matches!(actual, "avx2" | "neon" | "scalar"));
        }
    }

    #[test]
    fn yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths() {
        for &(space, range) in &ALL_COLORIMETRIES {
            let coeffs = YuvCoeffs::from_colorimetry(space, range);
            for pairs in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65] {
                let mut src = vec![0u8; pairs * 4];
                for (i, b) in src.iter_mut().enumerate() {
                    *b = ((i * 37 + (i / 4) * 19 + 11) & 0xFF) as u8;
                }
                // Inject boundary extremes (0, 16, 128, 235, 240, 255, and max-blue Y=255,U=255,V=0)
                if pairs >= 3 {
                    src[0..12]
                        .copy_from_slice(&[0, 0, 255, 255, 16, 240, 235, 16, 255, 255, 255, 0]);
                }

                let mut expected = vec![0xAAu8; pairs * 6];
                let mut actual = vec![0x55u8; pairs * 6];
                yuyv_row_to_bgr_scalar(&src, &mut expected, pairs, coeffs);
                yuyv_row_to_bgr(&src, &mut actual, pairs, coeffs);

                assert_eq!(
                    actual, expected,
                    "YUYV SIMD parity mismatch for {space:?}/{range:?} pairs={pairs}"
                );
            }
        }
    }

    #[test]
    fn nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths() {
        for &(space, range) in &ALL_COLORIMETRIES {
            let coeffs = YuvCoeffs::from_colorimetry(space, range);
            for width in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                let uv_len = width.div_ceil(2) * 2;
                let mut y = vec![0u8; width];
                let mut uv = vec![0u8; uv_len];
                for (i, b) in y.iter_mut().enumerate() {
                    *b = ((i * 29 + 7) & 0xFF) as u8;
                }
                for (i, b) in uv.iter_mut().enumerate() {
                    *b = ((i * 53 + 13) & 0xFF) as u8;
                }
                if width >= 6 {
                    y[0..6].copy_from_slice(&[0, 16, 235, 255, 255, 255]);
                    uv[0..6].copy_from_slice(&[0, 255, 240, 16, 255, 0]);
                }

                let mut expected = vec![0xAAu8; width * 3];
                let mut actual = vec![0x55u8; width * 3];
                nv12_row_to_bgr_scalar(&y, &uv, &mut expected, width, coeffs);
                nv12_row_to_bgr(&y, &uv, &mut actual, width, coeffs);

                assert_eq!(
                    actual, expected,
                    "NV12 SIMD parity mismatch for {space:?}/{range:?} width={width}"
                );
            }

            // Truncated `uv_row` must never panic or read out of bounds on any backend
            let y_trunc = vec![128u8; 32];
            let uv_trunc = vec![128u8; 5];
            let mut exp_t = vec![0xAAu8; 32 * 3];
            let mut act_t = vec![0xAAu8; 32 * 3];
            nv12_row_to_bgr_scalar(&y_trunc, &uv_trunc, &mut exp_t, 32, coeffs);
            nv12_row_to_bgr(&y_trunc, &uv_trunc, &mut act_t, 32, coeffs);
            assert_eq!(act_t, exp_t);
        }
    }
}
