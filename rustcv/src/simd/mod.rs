//! Cross-architecture SIMD acceleration kernels and runtime backend introspection.
//!
//! ## Target Acceleration Matrix
//!
//! - **`x86_64`**: Runtime `is_x86_feature_detected!("avx2")` dispatch with automatic scalar fallback.
//! - **`aarch64`**: Compile-time baseline ARM64 NEON (`target_feature = "neon"`).
//! - **`wasm32`**: Compile-time WebAssembly SIMD128 (`target_feature = "simd128"`).
//! - **`riscv64` & other targets**: Branchless fixed-width `slice::as_chunks` scalar kernels
//!   optimized for LLVM auto-vectorization (`-C target-feature=+v` on RVV 1.0 hardware; `"rvv"`
//!   identifier reserved for future stabilized Rust RVV intrinsics while preserving `MSRV 1.88`).
//!
//! ## Cross-Architecture Rounding Bounds
//!
//! Every SIMD kernel in `rustcv::simd` implements identical fixed-point integer rounding as its
//! scalar counterpart and is verified by `tests/simd_parity.rs` to stay within
//! `max_abs_diff <= 1 LSB` (`u8`) — and bit-exact (`0 LSB`) for all Q8/Q12/Q24 integer kernels —
//! across every architecture, channel count, odd/prime dimension, and padded row stride.

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm;

/// Returns the active SIMD backend identifier for the current CPU/target:
/// - `"avx2"` on `x86_64` when AVX2 is detected at runtime
/// - `"neon"` on `aarch64` when NEON is enabled (baseline on ARM64)
/// - `"wasm-simd128"` on `wasm32` built with `+simd128`
/// - `"scalar"` on all other targets (including `riscv64gc`, non-SIMD `wasm32`, and Miri)
///
/// The identifier `"rvv"` is reserved for future stabilized RISC-V Vector 1.0 kernels.
#[inline]
pub fn simd_backend() -> &'static str {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        "scalar"
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        "neon"
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        "wasm-simd128"
    }
    #[cfg(any(
        miri,
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        "scalar"
    }
}

/// Exact Q24 reciprocal multiplier `ceil(2^24 / k)` for integer box-blur division
/// `((sum + k / 2) / k)` across all odd `3 <= k <= 255` (`0 LSB` exact for all `sum <= 255 * k`).
///
/// ## Correctness & `u32` Non-Overflow Proof
///
/// Let `m = ceil(2^24 / k) = (2^24 + k - 1) / k`. Then `m * k = 2^24 + r` with `0 <= r < k`.
/// For any `n = sum + k / 2 <= 255 * 255 + 127 = 65_152`, the rounding error
/// `n * r / (k * 2^24) <= 65_152 / 2^24 < 0.0039 < 1 / k` (since `k <= 255` implies
/// `1 / k >= 0.00392`). Moreover, peak product `n * m <= 65_152 * 65_794 = 4_286_610_688
/// <= u32::MAX (4_294_967_295)`. Therefore 32-bit unsigned multiplication plus logical right shift
/// `(n.wrapping_mul(m)) >> 24 == floor(n / k)` holds identically across scalar, NEON, AVX2, and
/// WASM SIMD128 without widening to 64-bit lanes.
#[inline]
pub(crate) const fn box_blur_u32_recip(k: u32) -> u32 {
    (1u32 << 24).div_ceil(k)
}

// ============================================================================
// Branchless Chunked Scalar Reference Implementations (RISC-V / RVV-Friendly)
// ============================================================================

/// Scalar fallback: swap channel 0 and channel 2 across a 3-channel row (`BGR <-> RGB`).
pub(crate) fn swap_rb_row_scalar(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
}

/// Scalar fallback: 3-channel BGR -> 1-channel BT.601 luma `(29*B + 150*G + 77*R + 128) >> 8`.
pub(crate) fn bgr_to_gray_row_scalar(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    for (s, d) in src_px.iter().zip(dst_row.iter_mut()) {
        let b = u32::from(s[0]);
        let g = u32::from(s[1]);
        let r = u32::from(s[2]);
        *d = ((29 * b + 150 * g + 77 * r + 128) >> 8) as u8;
    }
}

/// Scalar fallback: 4-channel BGRA -> 3-channel BGR (drop alpha).
pub(crate) fn bgra_to_bgr_row_scalar(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<4>();
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
}

/// Scalar fallback: 3-channel BGR -> 4-channel BGRA (append alpha = 255).
pub(crate) fn bgr_to_bgra_row_scalar(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let (dst_px, _) = dst_row.as_chunks_mut::<4>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = 255;
    }
}

/// Scalar fallback: Q24 vertical bilinear blend
/// `((top[i] * inv_wy + bot[i] * wy + (1 << 23)) >> 24) as u8`.
pub(crate) fn resize_bilinear_vert_row_scalar(
    top: &[u32],
    bot: &[u32],
    dst: &mut [u8],
    inv_wy: u32,
    wy: u32,
) {
    const ROUND_BIAS: u32 = 1 << 23;
    for ((d, &t), &b) in dst.iter_mut().zip(top.iter()).zip(bot.iter()) {
        *d = ((t
            .wrapping_mul(inv_wy)
            .wrapping_add(b.wrapping_mul(wy))
            .wrapping_add(ROUND_BIAS))
            >> 24) as u8;
    }
}

/// Scalar fallback: 3-tap binomial `[1, 2, 1] / 4` row kernel `(a + 2*b + c + 2) >> 2`.
pub(crate) fn gaussian_3tap_row_scalar(s0: &[u8], s1: &[u8], s2: &[u8], dst: &mut [u8]) {
    for (((d, &a), &b), &c) in dst.iter_mut().zip(s0).zip(s1).zip(s2) {
        *d = ((u32::from(a) + 2 * u32::from(b) + u32::from(c) + 2) >> 2) as u8;
    }
}

/// Scalar fallback: 5-tap binomial `[1, 4, 6, 4, 1] / 16` row kernel
/// `(v0 + 4*v1 + 6*v2 + 4*v3 + v4 + 8) >> 4`.
pub(crate) fn gaussian_5tap_row_scalar(
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    s4: &[u8],
    dst: &mut [u8],
) {
    for (((((d, &v0), &v1), &v2), &v3), &v4) in
        dst.iter_mut().zip(s0).zip(s1).zip(s2).zip(s3).zip(s4)
    {
        let acc = u32::from(v0)
            + 4 * u32::from(v1)
            + 6 * u32::from(v2)
            + 4 * u32::from(v3)
            + u32::from(v4);
        *d = ((acc + 8) >> 4) as u8;
    }
}

/// Scalar fallback: vertical `u32` sliding-window division `((sum + k / 2) / k) as u8` for
/// `3 <= k <= 255` using exact Q24 reciprocal multiplication on native-endian 4-byte `u32` slots.
pub(crate) fn box_blur_div_u32_row_scalar(col_sums_bytes: &[u8], dst: &mut [u8], k: u32) {
    let n = dst.len().min(col_sums_bytes.len() / 4);
    if n == 0 || k == 0 {
        return;
    }
    let half_k = k / 2;
    let recip = box_blur_u32_recip(k);
    let (slots, _) = col_sums_bytes[..n * 4].as_chunks::<4>();
    for (d, slot) in dst[..n].iter_mut().zip(slots.iter()) {
        let sum = u32::from_ne_bytes(*slot);
        *d = ((sum.wrapping_add(half_k).wrapping_mul(recip)) >> 24) as u8;
    }
}

/// Scalar fallback: vertical `u32` sliding-window accumulator update
/// `col_sums[i] = col_sums[i] + in_row[i] - out_row[i]` on native-endian 4-byte `u32` slots.
pub(crate) fn box_blur_slide_u32_row_scalar(
    col_sums_bytes: &mut [u8],
    out_row: &[u8],
    in_row: &[u8],
) {
    let n = (col_sums_bytes.len() / 4)
        .min(out_row.len())
        .min(in_row.len());
    if n == 0 {
        return;
    }
    let (slots, _) = col_sums_bytes[..n * 4].as_chunks_mut::<4>();
    for ((slot, &o_val), &n_val) in slots.iter_mut().zip(&out_row[..n]).zip(&in_row[..n]) {
        let sum = u32::from_ne_bytes(*slot)
            .wrapping_add(u32::from(n_val))
            .wrapping_sub(u32::from(o_val));
        *slot = sum.to_ne_bytes();
    }
}

/// Scalar fallback: 3×3 Sobel interior row gradient magnitude `min(|Gx| + |Gy|, 255)`.
///
/// `top`, `mid`, `bot` must have length `>= dst.len() + 2`.
pub(crate) fn sobel_3x3_interior_row_scalar(top: &[u8], mid: &[u8], bot: &[u8], dst: &mut [u8]) {
    let n = dst
        .len()
        .min(top.len().saturating_sub(2))
        .min(mid.len().saturating_sub(2))
        .min(bot.len().saturating_sub(2));
    if n == 0 {
        return;
    }
    for (((d, t), m), b) in dst[..n]
        .iter_mut()
        .zip(top[..n + 2].windows(3))
        .zip(mid[..n + 2].windows(3))
        .zip(bot[..n + 2].windows(3))
    {
        let gx = (i32::from(t[2]) + 2 * i32::from(m[2]) + i32::from(b[2]))
            - (i32::from(t[0]) + 2 * i32::from(m[0]) + i32::from(b[0]));
        let gy = (i32::from(b[0]) + 2 * i32::from(b[1]) + i32::from(b[2]))
            - (i32::from(t[0]) + 2 * i32::from(t[1]) + i32::from(t[2]));
        *d = (gx.abs() + gy.abs()).min(255) as u8;
    }
}

// ============================================================================
// Unified Cross-Arch SIMD Dispatchers
// ============================================================================

#[inline]
pub(crate) fn swap_rb_row(src_row: &[u8], dst_row: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::swap_rb_row_avx2(src_row, dst_row);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::swap_rb_row_neon(src_row, dst_row);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::swap_rb_row_wasm(src_row, dst_row);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        swap_rb_row_scalar(src_row, dst_row);
    }
}

#[inline]
pub(crate) fn bgr_to_gray_row(src_row: &[u8], dst_row: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::bgr_to_gray_row_avx2(src_row, dst_row);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::bgr_to_gray_row_neon(src_row, dst_row);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::bgr_to_gray_row_wasm(src_row, dst_row);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        bgr_to_gray_row_scalar(src_row, dst_row);
    }
}

#[inline]
pub(crate) fn bgra_to_bgr_row(src_row: &[u8], dst_row: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::bgra_to_bgr_row_avx2(src_row, dst_row);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::bgra_to_bgr_row_neon(src_row, dst_row);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::bgra_to_bgr_row_wasm(src_row, dst_row);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        bgra_to_bgr_row_scalar(src_row, dst_row);
    }
}

#[inline]
pub(crate) fn bgr_to_bgra_row(src_row: &[u8], dst_row: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::bgr_to_bgra_row_avx2(src_row, dst_row);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::bgr_to_bgra_row_neon(src_row, dst_row);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::bgr_to_bgra_row_wasm(src_row, dst_row);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        bgr_to_bgra_row_scalar(src_row, dst_row);
    }
}

#[inline]
pub(crate) fn resize_bilinear_vert_row(
    top: &[u32],
    bot: &[u32],
    dst: &mut [u8],
    inv_wy: u32,
    wy: u32,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_vert_row_avx2(top, bot, dst, inv_wy, wy);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_vert_row_neon(top, bot, dst, inv_wy, wy);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_vert_row_wasm(top, bot, dst, inv_wy, wy);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_vert_row_scalar(top, bot, dst, inv_wy, wy);
    }
}

#[inline]
pub(crate) fn gaussian_3tap_row(s0: &[u8], s1: &[u8], s2: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::gaussian_3tap_row_avx2(s0, s1, s2, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::gaussian_3tap_row_neon(s0, s1, s2, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::gaussian_3tap_row_wasm(s0, s1, s2, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        gaussian_3tap_row_scalar(s0, s1, s2, dst);
    }
}

#[inline]
pub(crate) fn gaussian_5tap_row(
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    s3: &[u8],
    s4: &[u8],
    dst: &mut [u8],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::gaussian_5tap_row_avx2(s0, s1, s2, s3, s4, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::gaussian_5tap_row_neon(s0, s1, s2, s3, s4, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::gaussian_5tap_row_wasm(s0, s1, s2, s3, s4, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        gaussian_5tap_row_scalar(s0, s1, s2, s3, s4, dst);
    }
}

#[inline]
pub(crate) fn box_blur_div_u32_row(col_sums_bytes: &[u8], dst: &mut [u8], k: u32) {
    if k == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::box_blur_div_u32_row_avx2(col_sums_bytes, dst, k);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::box_blur_div_u32_row_neon(col_sums_bytes, dst, k);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::box_blur_div_u32_row_wasm(col_sums_bytes, dst, k);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        box_blur_div_u32_row_scalar(col_sums_bytes, dst, k);
    }
}

#[inline]
pub(crate) fn box_blur_slide_u32_row(col_sums_bytes: &mut [u8], out_row: &[u8], in_row: &[u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::box_blur_slide_u32_row_avx2(col_sums_bytes, out_row, in_row);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::box_blur_slide_u32_row_neon(col_sums_bytes, out_row, in_row);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::box_blur_slide_u32_row_wasm(col_sums_bytes, out_row, in_row);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        box_blur_slide_u32_row_scalar(col_sums_bytes, out_row, in_row);
    }
}

#[inline]
pub(crate) fn sobel_3x3_interior_row(top: &[u8], mid: &[u8], bot: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::sobel_3x3_interior_row_avx2(top, mid, bot, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::sobel_3x3_interior_row_neon(top, mid, bot, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::sobel_3x3_interior_row_wasm(top, mid, bot, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        sobel_3x3_interior_row_scalar(top, mid, bot, dst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_LENGTHS: &[usize] = &[
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 129,
    ];

    fn pattern_bytes(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| {
                ((i.wrapping_mul(37)
                    .wrapping_add(seed * 19)
                    .wrapping_add(i ^ seed))
                    & 0xFF) as u8
            })
            .collect()
    }

    #[test]
    fn simd_backend_reports_valid_identifier_for_current_arch() {
        let backend = simd_backend();
        assert!(
            matches!(backend, "avx2" | "neon" | "wasm-simd128" | "scalar" | "rvv"),
            "unexpected simd_backend identifier: {backend:?}"
        );

        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        assert_eq!(backend, "neon");

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        assert_eq!(backend, "wasm-simd128");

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
    fn color_simd_kernels_match_scalar_bit_exact() {
        for &px in TEST_LENGTHS {
            let src3 = pattern_bytes(px * 3, 1);
            let src4 = pattern_bytes(px * 4, 2);

            let mut exp3 = vec![0xAAu8; px * 3];
            let mut got3 = vec![0x55u8; px * 3];
            swap_rb_row_scalar(&src3, &mut exp3);
            swap_rb_row(&src3, &mut got3);
            assert_eq!(got3, exp3, "swap_rb mismatch at px={px}");

            let mut exp1 = vec![0xAAu8; px];
            let mut got1 = vec![0x55u8; px];
            bgr_to_gray_row_scalar(&src3, &mut exp1);
            bgr_to_gray_row(&src3, &mut got1);
            assert_eq!(got1, exp1, "bgr_to_gray mismatch at px={px}");

            let mut exp_bgr = vec![0xAAu8; px * 3];
            let mut got_bgr = vec![0x55u8; px * 3];
            bgra_to_bgr_row_scalar(&src4, &mut exp_bgr);
            bgra_to_bgr_row(&src4, &mut got_bgr);
            assert_eq!(got_bgr, exp_bgr, "bgra_to_bgr mismatch at px={px}");

            let mut exp4 = vec![0xAAu8; px * 4];
            let mut got4 = vec![0x55u8; px * 4];
            bgr_to_bgra_row_scalar(&src3, &mut exp4);
            bgr_to_bgra_row(&src3, &mut got4);
            assert_eq!(got4, exp4, "bgr_to_bgra mismatch at px={px}");
        }
    }

    #[test]
    fn resize_gaussian_box_and_sobel_simd_kernels_match_scalar_bit_exact() {
        for &len in TEST_LENGTHS {
            // 1. Bilinear vertical Q24 combine across extreme weights
            let top: Vec<u32> = (0..len)
                .map(|i| match i {
                    0 => 0,
                    1 => 255 * 4096,
                    _ => ((i * 7919) % (255 * 4096 + 1)) as u32,
                })
                .collect();
            let bot: Vec<u32> = (0..len)
                .map(|i| match i {
                    0 => 255 * 4096,
                    1 => 255 * 4096,
                    _ => ((i * 6151 + 17) % (255 * 4096 + 1)) as u32,
                })
                .collect();
            for wy in [0u32, 1, 2048, 4095, 4096] {
                let inv_wy = 4096 - wy;
                let mut exp = vec![0xAAu8; len];
                let mut got = vec![0x55u8; len];
                resize_bilinear_vert_row_scalar(&top, &bot, &mut exp, inv_wy, wy);
                resize_bilinear_vert_row(&top, &bot, &mut got, inv_wy, wy);
                assert_eq!(
                    got, exp,
                    "resize_bilinear_vert mismatch at len={len}, wy={wy}"
                );
            }

            // 2. Gaussian 3-tap & 5-tap
            let s0 = pattern_bytes(len, 10);
            let s1 = pattern_bytes(len, 20);
            let s2 = pattern_bytes(len, 30);
            let s3 = pattern_bytes(len, 40);
            let s4 = pattern_bytes(len, 50);

            let mut exp_g3 = vec![0xAAu8; len];
            let mut got_g3 = vec![0x55u8; len];
            gaussian_3tap_row_scalar(&s0, &s1, &s2, &mut exp_g3);
            gaussian_3tap_row(&s0, &s1, &s2, &mut got_g3);
            assert_eq!(got_g3, exp_g3, "gaussian_3tap mismatch at len={len}");

            let mut exp_g5 = vec![0xAAu8; len];
            let mut got_g5 = vec![0x55u8; len];
            gaussian_5tap_row_scalar(&s0, &s1, &s2, &s3, &s4, &mut exp_g5);
            gaussian_5tap_row(&s0, &s1, &s2, &s3, &s4, &mut got_g5);
            assert_eq!(got_g5, exp_g5, "gaussian_5tap mismatch at len={len}");

            // 3. Box blur u32 div & slide
            for k in [3u32, 5, 11, 63, 255] {
                let mut sums_a = vec![0u8; len * 4];
                for i in 0..len {
                    let val = match i {
                        0 => 0,
                        1 => 255 * k,
                        _ => ((i as u32 * 997) % (255 * k + 1)).max(u32::from(s0[i])),
                    };
                    sums_a[i * 4..(i + 1) * 4].copy_from_slice(&val.to_ne_bytes());
                }
                let mut sums_b = sums_a.clone();
                let mut exp_div = vec![0xAAu8; len];
                let mut got_div = vec![0x55u8; len];
                box_blur_div_u32_row_scalar(&sums_a, &mut exp_div, k);
                box_blur_div_u32_row(&sums_b, &mut got_div, k);
                assert_eq!(
                    got_div, exp_div,
                    "box_blur_div mismatch at len={len}, k={k}"
                );

                // Ensure slide never underflows: lift `sums` above `s0`
                for i in 0..len {
                    let v = u32::from_ne_bytes(sums_a[i * 4..(i + 1) * 4].try_into().unwrap())
                        .max(u32::from(s0[i]));
                    sums_a[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
                    sums_b[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
                }
                box_blur_slide_u32_row_scalar(&mut sums_a, &s0, &s1);
                box_blur_slide_u32_row(&mut sums_b, &s0, &s1);
                assert_eq!(sums_b, sums_a, "box_blur_slide mismatch at len={len}");
            }

            // 4. Sobel 3x3 interior row
            let t_row = pattern_bytes(len + 2, 70);
            let m_row = pattern_bytes(len + 2, 80);
            let b_row = pattern_bytes(len + 2, 90);
            let mut exp_sobel = vec![0xAAu8; len];
            let mut got_sobel = vec![0x55u8; len];
            sobel_3x3_interior_row_scalar(&t_row, &m_row, &b_row, &mut exp_sobel);
            sobel_3x3_interior_row(&t_row, &m_row, &b_row, &mut got_sobel);
            assert_eq!(got_sobel, exp_sobel, "sobel_3x3 mismatch at len={len}");
        }
    }

    #[test]
    fn box_blur_u32_recip_is_exact_for_all_odd_k_up_to_255() {
        for k in (3u32..=255).step_by(2) {
            let half_k = k / 2;
            let recip = box_blur_u32_recip(k);
            // Exhaustively verify every possible sum in 0..=255*k
            for sum in 0..=(255 * k) {
                let exact = ((sum + half_k) / k) as u8;
                let fast = (((sum + half_k).wrapping_mul(recip)) >> 24) as u8;
                assert_eq!(fast, exact, "reciprocal mismatch at k={k}, sum={sum}");
            }
        }
    }

    #[test]
    fn box_blur_div_u32_row_handles_empty_k0_and_wrapping_sums_matching_simd() {
        // 1. Empty (`n == 0`) and `k == 0` must not panic or mutate `dst`.
        box_blur_div_u32_row_scalar(&[], &mut [], 0);
        box_blur_div_u32_row(&[], &mut [], 0);
        box_blur_div_u32_row_scalar(&[], &mut [], 3);
        box_blur_div_u32_row(&[], &mut [], 3);

        let short_sums = [0x11u8, 0x22, 0x33];
        let mut sentinel_dst = [0xA5u8; 8];
        box_blur_div_u32_row_scalar(&short_sums, &mut sentinel_dst, 0);
        assert_eq!(sentinel_dst, [0xA5u8; 8]);
        box_blur_div_u32_row(&short_sums, &mut sentinel_dst, 0);
        assert_eq!(sentinel_dst, [0xA5u8; 8]);
        box_blur_div_u32_row_scalar(&short_sums, &mut sentinel_dst, 5);
        assert_eq!(sentinel_dst, [0xA5u8; 8]);
        box_blur_div_u32_row(&short_sums, &mut sentinel_dst, 5);
        assert_eq!(sentinel_dst, [0xA5u8; 8]);

        let non_empty_sums = [0xFFu8; 32];
        box_blur_div_u32_row_scalar(&non_empty_sums, &mut [], 0);
        box_blur_div_u32_row(&non_empty_sums, &mut [], 0);
        box_blur_div_u32_row_scalar(&non_empty_sums, &mut sentinel_dst, 0);
        assert_eq!(sentinel_dst, [0xA5u8; 8]);
        box_blur_div_u32_row(&non_empty_sums, &mut sentinel_dst, 0);
        assert_eq!(sentinel_dst, [0xA5u8; 8]);

        // 2. Wrapping sums near `u32::MAX` across all `TEST_LENGTHS` must match SIMD bit-for-bit.
        for &len in TEST_LENGTHS {
            for k in [3u32, 5, 11, 63, 255] {
                let half_k = k / 2;
                let candidates = [
                    u32::MAX,
                    u32::MAX - 1,
                    u32::MAX - 10,
                    u32::MAX.saturating_sub(half_k),
                    u32::MAX.saturating_sub(half_k).saturating_add(1),
                    0,
                    255 * k,
                ];
                let mut sums = vec![0u8; len * 4];
                for i in 0..len {
                    let val = candidates[i % candidates.len()];
                    sums[i * 4..(i + 1) * 4].copy_from_slice(&val.to_ne_bytes());
                }

                let mut exp = vec![0xAAu8; len];
                let mut got = vec![0x55u8; len];
                box_blur_div_u32_row_scalar(&sums, &mut exp, k);
                box_blur_div_u32_row(&sums, &mut got, k);
                assert_eq!(
                    got, exp,
                    "box_blur_div_u32_row wrapping parity mismatch at len={len}, k={k}"
                );
            }
        }
    }

    #[test]
    fn box_blur_slide_u32_row_handles_empty_and_wrapping_u32_arithmetic_matching_simd() {
        // 1. Empty (`n == 0`) and mismatched slices must not panic and must preserve trailing bytes.
        box_blur_slide_u32_row_scalar(&mut [], &[], &[]);
        box_blur_slide_u32_row(&mut [], &[], &[]);

        let mut short_sums = [0xA5u8; 3];
        box_blur_slide_u32_row_scalar(&mut short_sums, &[1, 2], &[3, 4]);
        assert_eq!(short_sums, [0xA5u8; 3]);
        box_blur_slide_u32_row(&mut short_sums, &[1, 2], &[3, 4]);
        assert_eq!(short_sums, [0xA5u8; 3]);

        let mut sums_a = vec![0xA5u8; 8 * 4];
        let mut sums_b = sums_a.clone();
        box_blur_slide_u32_row_scalar(&mut sums_a, &[], &[1, 2, 3]);
        box_blur_slide_u32_row(&mut sums_b, &[], &[1, 2, 3]);
        assert_eq!(sums_a, vec![0xA5u8; 8 * 4]);
        assert_eq!(sums_b, sums_a);

        let out_mismatched = [200u8, 10, 5, 99, 77];
        let in_mismatched = [10u8, 20, 30];
        for i in 0..8 {
            let init = if i == 0 { 0u32 } else { u32::MAX - 5 };
            sums_a[i * 4..(i + 1) * 4].copy_from_slice(&init.to_ne_bytes());
            sums_b[i * 4..(i + 1) * 4].copy_from_slice(&init.to_ne_bytes());
        }
        box_blur_slide_u32_row_scalar(&mut sums_a, &out_mismatched, &in_mismatched);
        box_blur_slide_u32_row(&mut sums_b, &out_mismatched, &in_mismatched);
        assert_eq!(sums_b, sums_a, "mismatched slide parity mismatch");
        for i in 3..8 {
            let untouched = u32::from_ne_bytes(sums_a[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(untouched, u32::MAX - 5);
        }

        // 2. Underflow (`sum = 0, out = 200, in = 10` -> `u32::MAX - 189`) and
        //    overflow (`sum = u32::MAX - 5, out = 0, in = 20` -> `14`) across all `TEST_LENGTHS`.
        for &len in TEST_LENGTHS {
            let mut scalar_sums = vec![0u8; len * 4];
            let mut simd_sums = vec![0u8; len * 4];
            let mut out_row = vec![0u8; len];
            let mut in_row = vec![0u8; len];
            let mut expected = Vec::with_capacity(len);

            for i in 0..len {
                let (init, out_v, in_v, exp_v) = if i % 2 == 0 {
                    (0u32, 200u8, 10u8, u32::MAX - 189)
                } else {
                    (u32::MAX - 5, 0u8, 20u8, 14u32)
                };
                scalar_sums[i * 4..(i + 1) * 4].copy_from_slice(&init.to_ne_bytes());
                simd_sums[i * 4..(i + 1) * 4].copy_from_slice(&init.to_ne_bytes());
                out_row[i] = out_v;
                in_row[i] = in_v;
                expected.push(exp_v);
            }

            box_blur_slide_u32_row_scalar(&mut scalar_sums, &out_row, &in_row);
            box_blur_slide_u32_row(&mut simd_sums, &out_row, &in_row);
            assert_eq!(
                simd_sums, scalar_sums,
                "box_blur_slide_u32_row wrapping parity mismatch at len={len}"
            );
            for (i, &exp_v) in expected.iter().enumerate() {
                let got_v = u32::from_ne_bytes(simd_sums[i * 4..(i + 1) * 4].try_into().unwrap());
                assert_eq!(got_v, exp_v, "unexpected wrapped sum at len={len}, i={i}");
            }
        }
    }
}
