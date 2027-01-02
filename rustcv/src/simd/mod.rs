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

/// Fixed-point fractional shift (`Q17`) shared by [`HSV_SDIV_LUT`] and [`HSV_HDIV_LUT`].
pub(crate) const HSV_SHIFT: u32 = 17;
/// Unsigned half-LSB rounding bias (`2^16`) for [`HSV_SDIV_LUT`].
pub(crate) const HSV_HALF_U32: u32 = 1 << (HSV_SHIFT - 1);
/// Signed half-LSB rounding bias (`2^16`) for [`HSV_HDIV_LUT`].
pub(crate) const HSV_HALF_I32: i32 = 1 << (HSV_SHIFT - 1);

/// Compile-time `.rodata` Q17 reciprocal table for HSV saturation `S = round(255 * delta / max)`.
///
/// ## Exact 0-LSB Derivation & Non-Overflow Proof
///
/// - `HSV_SDIV_LUT[0] = 0` so pure black (`max == 0, delta == 0`) evaluates branchlessly to `0`.
/// - For `m ∈ 1..=255`, `HSV_SDIV_LUT[m] = ceil(255 * 2^17 / m) = (255 * 2^17 + r) / m` with
///   `0 <= r < m`.
/// - Evaluating `((delta * HSV_SDIV_LUT[m] + 2^16) >> 17)` introduces an upper rounding slack of
///   `delta * r / (m * 2^17) < m / 2^17 <= 255 / 131_072 ≈ 0.00195 < 1 / 255`, which is strictly
///   smaller than the minimum `1 / m` quantization step for all `0 <= delta <= m <= 255`.
/// - Peak intermediate `delta * LUT[m] + 2^16 <= 255 * 2^17 + 255 + 2^16 = 33_489_151 << i32::MAX`,
///   so signed/unsigned 32-bit multiply-add never overflows across scalar, NEON, AVX2, and WASM.
pub(crate) static HSV_SDIV_LUT: [u32; 256] = {
    let mut lut = [0u32; 256];
    let mut m = 1usize;
    while m < 256 {
        lut[m] = (255u32 << HSV_SHIFT).div_ceil(m as u32);
        m += 1;
    }
    lut
};

/// Compile-time `.rodata` Q17 reciprocal table for HSV hue `q = round_sym(30 * diff / delta)`.
///
/// ## Exact 0-LSB Derivation & Branchless Signed Rounding Identity
///
/// - `HSV_HDIV_LUT[0] = 0` so achromatic pixels (`delta == 0, diff == 0`, with `max == r` giving
///   `base = 0`) evaluate branchlessly to `H = 0`.
/// - For `d ∈ 1..=255`, `HSV_HDIV_LUT[d] = ceil(30 * 2^17 / d) as i32`.
/// - For any signed `diff ∈ [-d, +d]`:
///   `q = (diff * HSV_HDIV_LUT[d] + 2^16 + (diff >> 31)) >> 17`.
///   - When `diff >= 0`, `diff >> 31 == 0`, giving `floor((diff * L_d + 2^16) / 2^17)`.
///   - When `diff < 0`, `diff >> 31 == -1`; writing `X = (-diff) * L_d`, the exact integer
///     identity `floor((-X + 2^16 - 1) / 2^17) == -floor((X + 2^16) / 2^17)` guarantees symmetric
///     half-away-from-zero rounding identical to `(30 * diff ± delta/2) / delta` for all `65,280`
///     valid `(diff, delta)` pairs.
/// - Because `base ∈ {0, 60, 120}` and `q ∈ [-30, +30]`, `h_raw = base + q ∈ [-30, +150]` is
///   never `>= 180`, so branchless `h_raw + ((h_raw >> 31) & 180)` maps all outputs into `[0, 179]`.
/// - Peak magnitude `|diff * LUT[d]| + 2^16 <= 30 * 2^17 + 255 + 2^16 = 3_997_951 << i32::MAX`.
pub(crate) static HSV_HDIV_LUT: [i32; 256] = {
    let mut lut = [0i32; 256];
    let mut d = 1usize;
    while d < 256 {
        lut[d] = (30u32 << HSV_SHIFT).div_ceil(d as u32) as i32;
        d += 1;
    }
    lut
};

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

/// Scalar fallback: division-free 3-channel BGR -> 3-channel OpenCV 8-bit HSV using
/// [`HSV_SDIV_LUT`] and [`HSV_HDIV_LUT`] (`0 LSB` identical to exact integer division).
pub(crate) fn bgr_to_hsv_row_scalar(src_row: &[u8], dst_row: &mut [u8]) {
    let (src_px, _) = src_row.as_chunks::<3>();
    let (dst_px, _) = dst_row.as_chunks_mut::<3>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        let b = s[0];
        let g = s[1];
        let r = s[2];

        let max_val = r.max(g).max(b);
        let min_val = r.min(g).min(b);
        let delta = max_val - min_val;

        let s_out = ((u32::from(delta) * HSV_SDIV_LUT[usize::from(max_val)] + HSV_HALF_U32)
            >> HSV_SHIFT) as u8;

        let (base, diff) = if max_val == r {
            (0i32, i32::from(g) - i32::from(b))
        } else if max_val == g {
            (60i32, i32::from(b) - i32::from(r))
        } else {
            (120i32, i32::from(r) - i32::from(g))
        };

        let q =
            (diff * HSV_HDIV_LUT[usize::from(delta)] + HSV_HALF_I32 + (diff >> 31)) >> HSV_SHIFT;
        let h_raw = base + q;
        let h_out = (h_raw + ((h_raw >> 31) & 180)) as u8;

        d[0] = h_out;
        d[1] = s_out;
        d[2] = max_val;
    }
}

/// Exact Q15 rounding high-multiply `((a * b + 16_384) >> 15) as i16`.
///
/// Matches ARM64 NEON `vqrdmulhq_s16`, x86_64 AVX2 `_mm256_mulhrs_epi16`, and WASM SIMD128
/// `i16x8_q15mulr_sat` **bit-for-bit (`0 LSB`)** for all `a ∈ [-32_640, +32_640]` and
/// `b ∈ [0, 32_767]` (where `(-32_768, -32_768)` saturation never occurs).
#[inline]
pub(crate) const fn q15mulr(a: i16, b: i16) -> i16 {
    (((a as i32) * (b as i32) + 16_384) >> 15) as i16
}

/// Scalar fallback: 1:1 horizontal vertical-only bilinear blend `u8 × u8 -> u8` using Q15
/// fractional weight `wy_q15 ∈ [0, 32_767]`.
///
/// Evaluates `t = (top << 7)`, `b = (bot << 7)`, `v = t + q15mulr(b - t, wy_q15)`,
/// `((v + 64) >> 7) as u8`. Peak pre-rounding deviation vs `f64` is `< 0.011 LSB` with exact
/// constant-image preservation.
pub(crate) fn resize_bilinear_vert_u8_row_scalar(
    top: &[u8],
    bot: &[u8],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    for ((d, &t_u8), &b_u8) in dst[..n].iter_mut().zip(&top[..n]).zip(&bot[..n]) {
        let t = (i16::from(t_u8)) << 7;
        let b = (i16::from(b_u8)) << 7;
        let v = t + q15mulr(b - t, wy_q15);
        *d = ((v + 64) >> 7) as u8;
    }
}

/// Scalar fallback: 16-bit Q7 (`0..=32_640`) vertical bilinear blend `u16 × u16 -> u8` using
/// Q15 fractional weight `wy_q15 ∈ [0, 32_767]`.
///
/// Shared by both exact 2:1 horizontal decimation and general arbitrary-ratio bilinear resize,
/// matching NEON `vqrdmulhq_s16`, AVX2 `_mm256_mulhrs_epi16`, and WASM `i16x8_q15mulr_sat`
/// bit-for-bit (`0 LSB`, `< 0.011 LSB` vs `f64`, exact constant preservation).
pub(crate) fn resize_bilinear_vert_u16_row_scalar(
    top: &[u16],
    bot: &[u16],
    dst: &mut [u8],
    wy_q15: i16,
) {
    let n = dst.len().min(top.len()).min(bot.len());
    for ((d, &t_u16), &b_u16) in dst[..n].iter_mut().zip(&top[..n]).zip(&bot[..n]) {
        let t = t_u16 as i16;
        let b = b_u16 as i16;
        let v = t + q15mulr(b - t, wy_q15);
        *d = ((v + 64) >> 7) as u8;
    }
}

/// Scalar fallback: exact 2:1 horizontal bilinear decimation `u8 -> Q7 u16` (`(p0 + p1) << 6`).
///
/// Mathematically identical (`0` mismatches over all `65,536` `(p0, p1)` pairs) to general Q15
/// horizontal interpolation at `wx = 0.5` (`wx_q15 = 16_384`).
#[inline]
pub(crate) fn resize_bilinear_horiz_2x_scalar<const CH: usize>(src_row: &[u8], dst_q7: &mut [u16]) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let (dst_px, _) = dst_q7.as_chunks_mut::<CH>();
    let n_dst = dst_px.len().min(src_px.len() / 2);
    for (dc, out) in dst_px[..n_dst].iter_mut().enumerate() {
        let p0 = src_px[dc * 2];
        let p1 = src_px[dc * 2 + 1];
        for c in 0..CH {
            out[c] = (u16::from(p0[c]) + u16::from(p1[c])) << 6;
        }
    }
}

pub(crate) fn resize_bilinear_horiz_2x_ch1_scalar(src_row: &[u8], dst_q7: &mut [u16]) {
    resize_bilinear_horiz_2x_scalar::<1>(src_row, dst_q7);
}

pub(crate) fn resize_bilinear_horiz_2x_ch3_scalar(src_row: &[u8], dst_q7: &mut [u16]) {
    resize_bilinear_horiz_2x_scalar::<3>(src_row, dst_q7);
}

pub(crate) fn resize_bilinear_horiz_2x_ch4_scalar(src_row: &[u8], dst_q7: &mut [u16]) {
    resize_bilinear_horiz_2x_scalar::<4>(src_row, dst_q7);
}

/// Scalar fallback: general horizontal Q15 -> Q7 (`0..=32_640`) bilinear interpolation.
#[inline]
pub(crate) fn resize_bilinear_horiz_row_scalar<const CH: usize>(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let (dst_px, _) = dst_q7.as_chunks_mut::<CH>();
    let n = dst_px
        .len()
        .min(x0_lut.len())
        .min(x1_lut.len())
        .min(wx_q15.len());
    if src_px.is_empty() || n == 0 {
        return;
    }
    for (((out, &x0), &x1), &wx) in dst_px[..n]
        .iter_mut()
        .zip(&x0_lut[..n])
        .zip(&x1_lut[..n])
        .zip(&wx_q15[..n])
    {
        let p0 = src_px[x0 as usize];
        let p1 = src_px[x1 as usize];
        for c in 0..CH {
            let a = (i16::from(p0[c])) << 7;
            let b = (i16::from(p1[c])) << 7;
            out[c] = (a + q15mulr(b - a, wx)) as u16;
        }
    }
}

pub(crate) fn resize_bilinear_horiz_row_ch1_scalar(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    resize_bilinear_horiz_row_scalar::<1>(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
}

pub(crate) fn resize_bilinear_horiz_row_ch3_scalar(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    resize_bilinear_horiz_row_scalar::<3>(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
}

pub(crate) fn resize_bilinear_horiz_row_ch4_scalar(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    resize_bilinear_horiz_row_scalar::<4>(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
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

/// Scalar fallback: horizontal decimated 5-tap `[1, 4, 6, 4, 1]` sum (`u8 -> u16`, range `0..=4080`)
/// evaluated at even source columns `sc = 2 * dc` with edge-replicate clamping.
#[inline]
pub(crate) fn pyr_down_horiz_row_scalar<const CH: usize>(src_row: &[u8], dst_u16: &mut [u16]) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let (dst_px, _) = dst_u16.as_chunks_mut::<CH>();
    let src_cols = src_px.len();
    let dst_cols = dst_px.len().min(src_cols.div_ceil(2));
    if src_cols == 0 || dst_cols == 0 {
        return;
    }
    let last_c = src_cols - 1;
    if src_cols < 5 {
        for (dc, dst_p) in dst_px[..dst_cols].iter_mut().enumerate() {
            let sc = dc * 2;
            let p0 = src_px[sc.saturating_sub(2)];
            let p1 = src_px[sc.saturating_sub(1)];
            let p2 = src_px[sc];
            let p3 = src_px[(sc + 1).min(last_c)];
            let p4 = src_px[(sc + 2).min(last_c)];
            for k in 0..CH {
                dst_p[k] = u16::from(p0[k])
                    + 4 * u16::from(p1[k])
                    + 6 * u16::from(p2[k])
                    + 4 * u16::from(p3[k])
                    + u16::from(p4[k]);
            }
        }
        return;
    }

    // Left border (`dc = 0`, `sc = 0`): clamped taps `[0, 0, 0, 1, 2]`.
    {
        let p0 = src_px[0];
        let p3 = src_px[1];
        let p4 = src_px[2];
        for k in 0..CH {
            dst_px[0][k] = 11 * u16::from(p0[k]) + 4 * u16::from(p3[k]) + u16::from(p4[k]);
        }
    }

    let interior_end = ((src_cols - 1) / 2).min(dst_cols);
    for (idx, dst_p) in dst_px[1..interior_end].iter_mut().enumerate() {
        let sc = (idx + 1) * 2;
        let p0 = src_px[sc - 2];
        let p1 = src_px[sc - 1];
        let p2 = src_px[sc];
        let p3 = src_px[sc + 1];
        let p4 = src_px[sc + 2];
        for k in 0..CH {
            dst_p[k] = u16::from(p0[k])
                + 4 * u16::from(p1[k])
                + 6 * u16::from(p2[k])
                + 4 * u16::from(p3[k])
                + u16::from(p4[k]);
        }
    }

    for (offset, dst_p) in dst_px[interior_end..dst_cols].iter_mut().enumerate() {
        let sc = (interior_end + offset) * 2;
        let p0 = src_px[sc - 2];
        let p1 = src_px[sc - 1];
        let p2 = src_px[sc];
        let p3 = src_px[(sc + 1).min(last_c)];
        let p4 = src_px[(sc + 2).min(last_c)];
        for k in 0..CH {
            dst_p[k] = u16::from(p0[k])
                + 4 * u16::from(p1[k])
                + 6 * u16::from(p2[k])
                + 4 * u16::from(p3[k])
                + u16::from(p4[k]);
        }
    }
}

pub(crate) fn pyr_down_horiz_row_ch1_scalar(src_row: &[u8], dst_u16: &mut [u16]) {
    pyr_down_horiz_row_scalar::<1>(src_row, dst_u16);
}

pub(crate) fn pyr_down_horiz_row_ch3_scalar(src_row: &[u8], dst_u16: &mut [u16]) {
    pyr_down_horiz_row_scalar::<3>(src_row, dst_u16);
}

pub(crate) fn pyr_down_horiz_row_ch4_scalar(src_row: &[u8], dst_u16: &mut [u16]) {
    pyr_down_horiz_row_scalar::<4>(src_row, dst_u16);
}

/// Scalar fallback: vertical 5-tap `[1, 4, 6, 4, 1]` `u16 -> u8` pyramid reduction
/// `((s0 + 4*s1 + 6*s2 + 4*s3 + s4 + 128) >> 8) as u8`.
///
/// ## Exact 16-Bit Non-Overflow Proof
///
/// Each input element from [`pyr_down_horiz_row_scalar`] lies in `0..=4_080` (`16 * 255`).
/// The weighted vertical sum therefore peaks at `16 * 4_080 = 65_280`, and adding the half-LSB
/// rounding bias `+ 128` peaks at `65_408 <= u16::MAX (65_535)`, enabling exact 16-bit SIMD
/// evaluation without widening to `u32`.
pub(crate) fn pyr_down_vert_u16_row_scalar(
    s0: &[u16],
    s1: &[u16],
    s2: &[u16],
    s3: &[u16],
    s4: &[u16],
    dst: &mut [u8],
) {
    let n = dst
        .len()
        .min(s0.len())
        .min(s1.len())
        .min(s2.len())
        .min(s3.len())
        .min(s4.len());
    for (((((d, &a), &b), &c), &e), &f) in dst[..n]
        .iter_mut()
        .zip(&s0[..n])
        .zip(&s1[..n])
        .zip(&s2[..n])
        .zip(&s3[..n])
        .zip(&s4[..n])
    {
        let sum = a
            .wrapping_add(f)
            .wrapping_add((b.wrapping_add(e).wrapping_add(c)) << 2)
            .wrapping_add(c << 1);
        *d = (sum.wrapping_add(128) >> 8) as u8;
    }
}

/// Scalar fallback: horizontal polyphase `[1, 6, 1]` (even) / `[4, 4]` (odd) sum (`u8 -> u16`,
/// range `0..=2_040`) emitting `2 * src_cols` output pixels with edge-replicate clamping.
#[inline]
pub(crate) fn pyr_up_horiz_row_scalar<const CH: usize>(src_row: &[u8], dst_u16: &mut [u16]) {
    let (src_px, _) = src_row.as_chunks::<CH>();
    let (dst_px, _) = dst_u16.as_chunks_mut::<CH>();
    let src_cols = src_px.len().min(dst_px.len() / 2);
    if src_cols == 0 {
        return;
    }
    if src_cols == 1 {
        let p = src_px[0];
        for k in 0..CH {
            let v = 8 * u16::from(p[k]);
            dst_px[0][k] = v;
            dst_px[1][k] = v;
        }
        return;
    }

    let last_c = src_cols - 1;
    // Left border (`c = 0`): clamped left neighbor `src_px[0]`.
    {
        let cur = src_px[0];
        let next = src_px[1];
        for k in 0..CH {
            dst_px[0][k] = 7 * u16::from(cur[k]) + u16::from(next[k]);
            dst_px[1][k] = 4 * (u16::from(cur[k]) + u16::from(next[k]));
        }
    }

    // Interior (`c in 1..last_c`): branchless 3-pixel window emitting even & odd output pair.
    for (idx, win) in src_px[..src_cols].windows(3).enumerate() {
        let c = idx + 1;
        for k in 0..CH {
            dst_px[c * 2][k] =
                u16::from(win[0][k]) + 6 * u16::from(win[1][k]) + u16::from(win[2][k]);
            dst_px[c * 2 + 1][k] = 4 * (u16::from(win[1][k]) + u16::from(win[2][k]));
        }
    }

    // Right border (`c = last_c`): clamped right neighbor `src_px[last_c]`.
    {
        let prev = src_px[last_c - 1];
        let cur = src_px[last_c];
        for k in 0..CH {
            dst_px[last_c * 2][k] = u16::from(prev[k]) + 7 * u16::from(cur[k]);
            dst_px[last_c * 2 + 1][k] = 8 * u16::from(cur[k]);
        }
    }
}

pub(crate) fn pyr_up_horiz_row_ch1_scalar(src_row: &[u8], dst_u16: &mut [u16]) {
    pyr_up_horiz_row_scalar::<1>(src_row, dst_u16);
}

pub(crate) fn pyr_up_horiz_row_ch3_scalar(src_row: &[u8], dst_u16: &mut [u16]) {
    pyr_up_horiz_row_scalar::<3>(src_row, dst_u16);
}

pub(crate) fn pyr_up_horiz_row_ch4_scalar(src_row: &[u8], dst_u16: &mut [u16]) {
    pyr_up_horiz_row_scalar::<4>(src_row, dst_u16);
}

/// Scalar fallback: vertical even-row polyphase `[1, 6, 1]` `u16 -> u8` reduction
/// `((s_prev + 6*s_cur + s_next + 32) >> 6) as u8` (peak `16_352 << u16::MAX`).
pub(crate) fn pyr_up_vert_even_u16_row_scalar(
    s_prev: &[u16],
    s_cur: &[u16],
    s_next: &[u16],
    dst: &mut [u8],
) {
    let n = dst
        .len()
        .min(s_prev.len())
        .min(s_cur.len())
        .min(s_next.len());
    for (((d, &a), &b), &c) in dst[..n]
        .iter_mut()
        .zip(&s_prev[..n])
        .zip(&s_cur[..n])
        .zip(&s_next[..n])
    {
        let sum = a.wrapping_add(c).wrapping_add(b << 2).wrapping_add(b << 1);
        *d = (sum.wrapping_add(32) >> 6) as u8;
    }
}

/// Scalar fallback: vertical odd-row polyphase `[4, 4]` `u16 -> u8` reduction
/// `((s_cur + s_next + 8) >> 4) as u8` (equivalent to `(4*(s_cur + s_next) + 32) >> 6`;
/// peak `4_088 << u16::MAX`).
pub(crate) fn pyr_up_vert_odd_u16_row_scalar(s_cur: &[u16], s_next: &[u16], dst: &mut [u8]) {
    let n = dst.len().min(s_cur.len()).min(s_next.len());
    for ((d, &b), &c) in dst[..n].iter_mut().zip(&s_cur[..n]).zip(&s_next[..n]) {
        *d = (b.wrapping_add(c).wrapping_add(8) >> 4) as u8;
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
pub(crate) fn bgr_to_hsv_row(src_row: &[u8], dst_row: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::bgr_to_hsv_row_avx2(src_row, dst_row);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::bgr_to_hsv_row_neon(src_row, dst_row);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::bgr_to_hsv_row_wasm(src_row, dst_row);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        bgr_to_hsv_row_scalar(src_row, dst_row);
    }
}

#[inline]
pub(crate) fn resize_bilinear_vert_u8_row(top: &[u8], bot: &[u8], dst: &mut [u8], wy_q15: i16) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_vert_u8_row_avx2(top, bot, dst, wy_q15);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_vert_u8_row_neon(top, bot, dst, wy_q15);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_vert_u8_row_wasm(top, bot, dst, wy_q15);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_vert_u8_row_scalar(top, bot, dst, wy_q15);
    }
}

#[inline]
pub(crate) fn resize_bilinear_vert_u16_row(top: &[u16], bot: &[u16], dst: &mut [u8], wy_q15: i16) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_vert_u16_row_avx2(top, bot, dst, wy_q15);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_vert_u16_row_neon(top, bot, dst, wy_q15);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_vert_u16_row_wasm(top, bot, dst, wy_q15);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_vert_u16_row_scalar(top, bot, dst, wy_q15);
    }
}

#[inline]
pub(crate) fn resize_bilinear_horiz_2x_ch1(src_row: &[u8], dst_q7: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_horiz_2x_ch1_avx2(src_row, dst_q7);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_horiz_2x_ch1_neon(src_row, dst_q7);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_horiz_2x_ch1_wasm(src_row, dst_q7);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_horiz_2x_ch1_scalar(src_row, dst_q7);
    }
}

#[inline]
pub(crate) fn resize_bilinear_horiz_2x_ch3(src_row: &[u8], dst_q7: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_horiz_2x_ch3_avx2(src_row, dst_q7);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_horiz_2x_ch3_neon(src_row, dst_q7);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_horiz_2x_ch3_wasm(src_row, dst_q7);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_horiz_2x_ch3_scalar(src_row, dst_q7);
    }
}

#[inline]
pub(crate) fn resize_bilinear_horiz_2x_ch4(src_row: &[u8], dst_q7: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_horiz_2x_ch4_avx2(src_row, dst_q7);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_horiz_2x_ch4_neon(src_row, dst_q7);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_horiz_2x_ch4_wasm(src_row, dst_q7);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_horiz_2x_ch4_scalar(src_row, dst_q7);
    }
}

#[inline]
pub(crate) fn resize_bilinear_horiz_row_ch1(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_horiz_row_ch1_avx2(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_horiz_row_ch1_neon(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_horiz_row_ch1_wasm(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_horiz_row_ch1_scalar(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
}

#[inline]
pub(crate) fn resize_bilinear_horiz_row_ch3(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_horiz_row_ch3_avx2(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_horiz_row_ch3_neon(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_horiz_row_ch3_wasm(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_horiz_row_ch3_scalar(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
}

#[inline]
pub(crate) fn resize_bilinear_horiz_row_ch4(
    src_row: &[u8],
    x0_lut: &[u32],
    x1_lut: &[u32],
    wx_q15: &[i16],
    dst_q7: &mut [u16],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::resize_bilinear_horiz_row_ch4_avx2(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::resize_bilinear_horiz_row_ch4_neon(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::resize_bilinear_horiz_row_ch4_wasm(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        resize_bilinear_horiz_row_ch4_scalar(src_row, x0_lut, x1_lut, wx_q15, dst_q7);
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

/// Scalar fallback: 2-row fused vertical 5-tap binomial `[1, 4, 6, 4, 1] / 16` kernel.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gaussian_5tap_2rows_scalar(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    r4: &[u8],
    r5: &[u8],
    dst0: &mut [u8],
    dst1: &mut [u8],
) {
    gaussian_5tap_row_scalar(r0, r1, r2, r3, r4, dst0);
    gaussian_5tap_row_scalar(r1, r2, r3, r4, r5, dst1);
}

/// Dispatches 2-row fused vertical 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian convolution (`0 LSB`
/// exact), reusing `r1..r4` in NEON registers on `aarch64` to cut L1 loads by 40%.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gaussian_5tap_2rows(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    r4: &[u8],
    r5: &[u8],
    dst0: &mut [u8],
    dst1: &mut [u8],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::gaussian_5tap_2rows_neon(r0, r1, r2, r3, r4, r5, dst0, dst1);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        gaussian_5tap_row(r0, r1, r2, r3, r4, dst0);
        gaussian_5tap_row(r1, r2, r3, r4, r5, dst1);
    }
}

/// Dispatches horizontal interior 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian convolution across a
/// single source row (`dst_interior.len() == (cols - 4) * CH`).
///
/// Delegates to [`gaussian_5tap_row`] (`vmlal_u8` multiply-accumulate on NEON), which avoids the
/// serial `vextq_u8` dependency chain and measured faster on Apple Silicon (`312 µs` vs `328 µs`
/// on `720p` 1T) with zero duplicate unsafe kernels.
#[inline]
pub(crate) fn gaussian_horiz_5tap_interior_row<const CH: usize>(
    src_row: &[u8],
    dst_interior: &mut [u8],
) {
    let n = dst_interior.len().min(src_row.len().saturating_sub(4 * CH));
    if n == 0 {
        return;
    }
    gaussian_5tap_row(
        &src_row[..n],
        &src_row[CH..CH + n],
        &src_row[2 * CH..2 * CH + n],
        &src_row[3 * CH..3 * CH + n],
        &src_row[4 * CH..4 * CH + n],
        &mut dst_interior[..n],
    );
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

#[inline]
pub(crate) fn pyr_down_horiz_row_ch1(src_row: &[u8], dst_u16: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_down_horiz_row_ch1_avx2(src_row, dst_u16);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_down_horiz_row_ch1_neon(src_row, dst_u16);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_down_horiz_row_ch1_wasm(src_row, dst_u16);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_down_horiz_row_ch1_scalar(src_row, dst_u16);
    }
}

#[inline]
pub(crate) fn pyr_down_horiz_row_ch3(src_row: &[u8], dst_u16: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_down_horiz_row_ch3_avx2(src_row, dst_u16);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_down_horiz_row_ch3_neon(src_row, dst_u16);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_down_horiz_row_ch3_wasm(src_row, dst_u16);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_down_horiz_row_ch3_scalar(src_row, dst_u16);
    }
}

#[inline]
pub(crate) fn pyr_down_horiz_row_ch4(src_row: &[u8], dst_u16: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_down_horiz_row_ch4_avx2(src_row, dst_u16);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_down_horiz_row_ch4_neon(src_row, dst_u16);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_down_horiz_row_ch4_wasm(src_row, dst_u16);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_down_horiz_row_ch4_scalar(src_row, dst_u16);
    }
}

#[inline]
pub(crate) fn pyr_down_vert_u16_row(
    s0: &[u16],
    s1: &[u16],
    s2: &[u16],
    s3: &[u16],
    s4: &[u16],
    dst: &mut [u8],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_down_vert_u16_row_avx2(s0, s1, s2, s3, s4, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_down_vert_u16_row_neon(s0, s1, s2, s3, s4, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_down_vert_u16_row_wasm(s0, s1, s2, s3, s4, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_down_vert_u16_row_scalar(s0, s1, s2, s3, s4, dst);
    }
}

#[inline]
pub(crate) fn pyr_up_horiz_row_ch1(src_row: &[u8], dst_u16: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_up_horiz_row_ch1_avx2(src_row, dst_u16);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_up_horiz_row_ch1_neon(src_row, dst_u16);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_up_horiz_row_ch1_wasm(src_row, dst_u16);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_up_horiz_row_ch1_scalar(src_row, dst_u16);
    }
}

#[inline]
pub(crate) fn pyr_up_horiz_row_ch3(src_row: &[u8], dst_u16: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_up_horiz_row_ch3_avx2(src_row, dst_u16);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_up_horiz_row_ch3_neon(src_row, dst_u16);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_up_horiz_row_ch3_wasm(src_row, dst_u16);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_up_horiz_row_ch3_scalar(src_row, dst_u16);
    }
}

#[inline]
pub(crate) fn pyr_up_horiz_row_ch4(src_row: &[u8], dst_u16: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_up_horiz_row_ch4_avx2(src_row, dst_u16);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_up_horiz_row_ch4_neon(src_row, dst_u16);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_up_horiz_row_ch4_wasm(src_row, dst_u16);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_up_horiz_row_ch4_scalar(src_row, dst_u16);
    }
}

#[inline]
pub(crate) fn pyr_up_vert_even_u16_row(
    s_prev: &[u16],
    s_cur: &[u16],
    s_next: &[u16],
    dst: &mut [u8],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_up_vert_even_u16_row_avx2(s_prev, s_cur, s_next, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_up_vert_even_u16_row_neon(s_prev, s_cur, s_next, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_up_vert_even_u16_row_wasm(s_prev, s_cur, s_next, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_up_vert_even_u16_row_scalar(s_prev, s_cur, s_next, dst);
    }
}

#[inline]
pub(crate) fn pyr_up_vert_odd_u16_row(s_cur: &[u16], s_next: &[u16], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::pyr_up_vert_odd_u16_row_avx2(s_cur, s_next, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::pyr_up_vert_odd_u16_row_neon(s_cur, s_next, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::pyr_up_vert_odd_u16_row_wasm(s_cur, s_next, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        pyr_up_vert_odd_u16_row_scalar(s_cur, s_next, dst);
    }
}

/// Validates memory-safety and monotonicity preconditions for Q16 fixed-point affine interior
/// bilinear sampling across `count = dst_len / CH` output pixels.
///
/// ## Monotonicity & Strict Bounds Proof
///
/// Let `fx(k) = fx_start + k * step_x` and `fy(k) = fy_start + k * step_y` in `i64` for
/// `k ∈ 0..count`. Because `fx(k)` and `fy(k)` are linear (hence monotone) functions of `k`:
///
/// - Checking `0 <= fx(0) < (src_cols - 1) << 16` and `0 <= fx(count - 1) < (src_cols - 1) << 16`
///   is both **necessary and sufficient** for every `k ∈ 0..count` to satisfy
///   `0 <= (fx(k) >> 16) <= src_cols - 2`, so the 2-tap horizontal footprint `[x0, x0 + 1]`
///   lies strictly inside `0..src_cols`.
/// - Checking `0 <= fy(0) < (src_rows - 1) << 16` and `0 <= fy(count - 1) < (src_rows - 1) << 16`
///   guarantees every `k ∈ 0..count` satisfies `0 <= (fy(k) >> 16) <= src_rows - 2`, so the
///   2-tap vertical footprint `[y0, y0 + 1]` lies strictly inside `0..src_rows`.
/// - Restricting `src_cols <= 32_767` and `src_rows <= 32_767` guarantees
///   `max_fx, max_fy <= 32_766 << 16 = 2_147_352_576 < i32::MAX`, so all intermediate `fx(k)`
///   and `fy(k)` fit in signed `i32` without overflow (using `wrapping_add` after the final
///   pixel `k = count - 1` avoids spurious post-loop overflow).
/// - Checking `src_step >= src_cols * CH` and
///   `src_data.len() >= (src_rows - 1) * src_step + src_cols * CH` proves that for every
///   `k ∈ 0..count`, both `r0 = y0 * src_step + x0 * CH` and `r1 = r0 + src_step` have at
///   least `2 * CH` readable bytes strictly within `src_data`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_interior_bounds_valid<const CH: usize>(
    src_data: &[u8],
    src_rows: usize,
    src_cols: usize,
    src_step: usize,
    dst_len: usize,
    fx_start: i32,
    fy_start: i32,
    step_x: i32,
    step_y: i32,
) -> Option<usize> {
    let count = dst_len / CH;
    if count == 0 || src_rows < 2 || src_cols < 2 || src_rows > 32_767 || src_cols > 32_767 {
        return None;
    }
    let row_bytes = src_cols.checked_mul(CH)?;
    if src_step < row_bytes {
        return None;
    }
    let min_src_len = (src_rows - 1)
        .checked_mul(src_step)?
        .checked_add(row_bytes)?;
    if src_data.len() < min_src_len {
        return None;
    }

    let max_fx = ((src_cols - 1) as i64) << 16;
    let max_fy = ((src_rows - 1) as i64) << 16;
    let fx0 = i64::from(fx_start);
    let fy0 = i64::from(fy_start);
    let last_k = (count - 1) as i64;
    let fx_last = fx0.checked_add(last_k.checked_mul(i64::from(step_x))?)?;
    let fy_last = fy0.checked_add(last_k.checked_mul(i64::from(step_y))?)?;

    if fx0 < 0
        || fx0 >= max_fx
        || fx_last < 0
        || fx_last >= max_fx
        || fy0 < 0
        || fy0 >= max_fy
        || fy_last < 0
        || fy_last >= max_fy
    {
        return None;
    }
    Some(count)
}

/// Scalar fallback: Q16 fixed-point affine interior bilinear sampling using 16-bit Q15 -> Q7
/// [`q15mulr`] arithmetic (`0 LSB` bit-exact with NEON, AVX2, and WASM SIMD128 kernels).
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_scalar<const CH: usize>(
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
    let Some(count) = warp_affine_interior_bounds_valid::<CH>(
        src_data,
        src_rows,
        src_cols,
        src_step,
        dst.len(),
        fx_start,
        fy_start,
        step_x,
        step_y,
    ) else {
        return;
    };

    let (dst_px, _) = dst[..count * CH].as_chunks_mut::<CH>();
    let mut fx = fx_start;
    let mut fy = fy_start;

    for out in dst_px {
        let x0 = (fx >> 16) as usize;
        let y0 = (fy >> 16) as usize;
        let wx_q15 = ((fx & 0xFFFF) >> 1) as i16;
        let wy_q15 = ((fy & 0xFFFF) >> 1) as i16;

        let r0 = y0 * src_step + x0 * CH;
        let r1 = r0 + src_step;
        for (c, dst_c) in out.iter_mut().enumerate() {
            let p00 = i16::from(src_data[r0 + c]) << 7;
            let p01 = i16::from(src_data[r0 + CH + c]) << 7;
            let p10 = i16::from(src_data[r1 + c]) << 7;
            let p11 = i16::from(src_data[r1 + CH + c]) << 7;
            let top = p00 + q15mulr(p01 - p00, wx_q15);
            let bot = p10 + q15mulr(p11 - p10, wx_q15);
            let val = top + q15mulr(bot - top, wy_q15);
            *dst_c = ((val + 64) >> 7) as u8;
        }
        fx = fx.wrapping_add(step_x);
        fy = fy.wrapping_add(step_y);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch1_scalar(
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
    warp_affine_bilinear_interior_scalar::<1>(
        src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch3_scalar(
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
    warp_affine_bilinear_interior_scalar::<3>(
        src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch4_scalar(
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
    warp_affine_bilinear_interior_scalar::<4>(
        src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch1(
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::warp_affine_bilinear_interior_ch1_avx2(
                    src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
                );
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::warp_affine_bilinear_interior_ch1_neon(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::warp_affine_bilinear_interior_ch1_wasm(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        warp_affine_bilinear_interior_ch1_scalar(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch3(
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::warp_affine_bilinear_interior_ch3_avx2(
                    src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
                );
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::warp_affine_bilinear_interior_ch3_neon(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::warp_affine_bilinear_interior_ch3_wasm(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        warp_affine_bilinear_interior_ch3_scalar(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_bilinear_interior_ch4(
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::warp_affine_bilinear_interior_ch4_avx2(
                    src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
                );
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::warp_affine_bilinear_interior_ch4_neon(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::warp_affine_bilinear_interior_ch4_wasm(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        warp_affine_bilinear_interior_ch4_scalar(
            src_data, src_rows, src_cols, src_step, dst, fx_start, fy_start, step_x, step_y,
        );
    }
}

/// Scalar fallback (and x86_64/WASM L1-resident fast path): 8× unrolled 256-entry `u8` LUT
/// remap (`dst[i] = lut[src[i]]`), hiding L1 load latency across independent lookups.
pub(crate) fn lut_remap_u8_row_scalar(src: &[u8], dst: &mut [u8], lut: &[u8; 256]) {
    let n = src.len().min(dst.len());
    let (src_chunks, src_rem) = src[..n].as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst[..n].as_chunks_mut::<8>();
    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        d[0] = lut[usize::from(s[0])];
        d[1] = lut[usize::from(s[1])];
        d[2] = lut[usize::from(s[2])];
        d[3] = lut[usize::from(s[3])];
        d[4] = lut[usize::from(s[4])];
        d[5] = lut[usize::from(s[5])];
        d[6] = lut[usize::from(s[6])];
        d[7] = lut[usize::from(s[7])];
    }
    for (&s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        *d = lut[usize::from(s)];
    }
}

/// Dispatches 256-entry `u8` LUT remap (`dst[i] = lut[src[i]]`):
/// - ARM64 NEON: in-register `vqtbl4q_u8` across 4×64-byte table quarters (32 B / iter).
/// - x86_64 / WASM / other: 8× unrolled L1-resident scalar lookup (`0 LSB` bit-exact).
#[inline]
pub(crate) fn lut_remap_u8_row(src: &[u8], dst: &mut [u8], lut: &[u8; 256]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::lut_remap_u8_row_neon(src, dst, lut);
    }
    #[cfg(any(miri, not(all(target_arch = "aarch64", target_feature = "neon"))))]
    {
        lut_remap_u8_row_scalar(src, dst, lut);
    }
}

/// Scalar fallback: element-wise 3-way unsigned byte minimum `dst[i] = min(a[i], b[i], c[i])`.
pub(crate) fn morph_min3_u8_row_scalar(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    for (((d, &va), &vb), &vc) in dst[..n].iter_mut().zip(&a[..n]).zip(&b[..n]).zip(&c[..n]) {
        *d = va.min(vb).min(vc);
    }
}

/// Scalar fallback: element-wise 3-way unsigned byte maximum `dst[i] = max(a[i], b[i], c[i])`.
pub(crate) fn morph_max3_u8_row_scalar(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    for (((d, &va), &vb), &vc) in dst[..n].iter_mut().zip(&a[..n]).zip(&b[..n]).zip(&c[..n]) {
        *d = va.max(vb).max(vc);
    }
}

/// Scalar fallback: in-place unsigned byte minimum accumulate `dst[i] = dst[i].min(src[i])`.
pub(crate) fn morph_min_acc_u8_row_scalar(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d = (*d).min(s);
    }
}

/// Scalar fallback: in-place unsigned byte maximum accumulate `dst[i] = dst[i].max(src[i])`.
pub(crate) fn morph_max_acc_u8_row_scalar(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d = (*d).max(s);
    }
}

/// Dispatches 3-way unsigned byte minimum across AVX2, NEON, WASM SIMD128, or scalar (`0 LSB`).
#[inline]
pub(crate) fn morph_min3_u8_row(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::morph_min3_u8_row_avx2(a, b, c, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::morph_min3_u8_row_neon(a, b, c, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::morph_min3_u8_row_wasm(a, b, c, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        morph_min3_u8_row_scalar(a, b, c, dst);
    }
}

/// Dispatches 3-way unsigned byte maximum across AVX2, NEON, WASM SIMD128, or scalar (`0 LSB`).
#[inline]
pub(crate) fn morph_max3_u8_row(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::morph_max3_u8_row_avx2(a, b, c, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::morph_max3_u8_row_neon(a, b, c, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::morph_max3_u8_row_wasm(a, b, c, dst);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        morph_max3_u8_row_scalar(a, b, c, dst);
    }
}

/// Dispatches in-place unsigned byte minimum accumulate across AVX2, NEON, WASM SIMD128, or scalar.
#[inline]
pub(crate) fn morph_min_acc_u8_row(dst: &mut [u8], src: &[u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::morph_min_acc_u8_row_avx2(dst, src);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::morph_min_acc_u8_row_neon(dst, src);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::morph_min_acc_u8_row_wasm(dst, src);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        morph_min_acc_u8_row_scalar(dst, src);
    }
}

/// Dispatches in-place unsigned byte maximum accumulate across AVX2, NEON, WASM SIMD128, or scalar.
#[inline]
pub(crate) fn morph_max_acc_u8_row(dst: &mut [u8], src: &[u8]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support on this CPU.
            unsafe {
                avx2::morph_max_acc_u8_row_avx2(dst, src);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        neon::morph_max_acc_u8_row_neon(dst, src);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        wasm::morph_max_acc_u8_row_wasm(dst, src);
    }
    #[cfg(any(
        miri,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))
    ))]
    {
        morph_max_acc_u8_row_scalar(dst, src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_LENGTHS: &[usize] = &[
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 95, 96, 97, 129, 131,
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

            let mut exp_hsv = vec![0xAAu8; px * 3];
            let mut got_hsv = vec![0x55u8; px * 3];
            bgr_to_hsv_row_scalar(&src3, &mut exp_hsv);
            bgr_to_hsv_row(&src3, &mut got_hsv);
            assert_eq!(got_hsv, exp_hsv, "bgr_to_hsv mismatch at px={px}");
        }
    }

    /// Reference integer-division OpenCV 8-bit HSV conversion used to verify 0-LSB LUT & SIMD parity.
    fn bgr_to_hsv_ref_div(b: u8, g: u8, r: u8) -> [u8; 3] {
        let max_val = r.max(g).max(b);
        let min_val = r.min(g).min(b);
        let delta = max_val - min_val;

        let max_u32 = u32::from(max_val);
        let s_out = (u32::from(delta) * 255 + max_u32 / 2)
            .checked_div(max_u32)
            .unwrap_or(0) as u8;

        let delta_i32 = i32::from(delta);
        let half_delta = delta_i32 / 2;
        let (base, diff) = if max_val == r {
            (0i32, i32::from(g) - i32::from(b))
        } else if max_val == g {
            (60i32, i32::from(b) - i32::from(r))
        } else {
            (120i32, i32::from(r) - i32::from(g))
        };
        let num = 30 * diff;
        let rounded = if num >= 0 {
            num + half_delta
        } else {
            num - half_delta
        };
        let h_out = rounded
            .checked_div(delta_i32)
            .map_or(0, |q| (base + q).rem_euclid(180)) as u8;
        [h_out, s_out, max_val]
    }

    #[test]
    fn hsv_luts_match_exact_integer_division_exhaustively_and_simd_matches_reference() {
        // 1. Exhaustive verification over ALL 32,896 valid `(delta, max)` pairs (0 <= delta <= max <= 255).
        for max_val in 0u32..=255 {
            for delta in 0u32..=max_val {
                let exact_s = (delta * 255 + max_val / 2)
                    .checked_div(max_val)
                    .unwrap_or(0) as u8;
                let lut_s =
                    ((delta * HSV_SDIV_LUT[max_val as usize] + HSV_HALF_U32) >> HSV_SHIFT) as u8;
                assert_eq!(
                    lut_s, exact_s,
                    "SDIV_LUT mismatch at max={max_val}, delta={delta}"
                );
            }
        }

        // 2. Exhaustive verification over ALL 65,280 `(diff, delta)` pairs + `delta == 0` across all 3 sectors.
        for delta in 0i32..=255 {
            let half_delta = delta / 2;
            for diff in -delta..=delta {
                let num = 30 * diff;
                let rounded = if num >= 0 {
                    num + half_delta
                } else {
                    num - half_delta
                };
                let exact_q = rounded.checked_div(delta).unwrap_or(0);
                let lut_q = (diff * HSV_HDIV_LUT[delta as usize] + HSV_HALF_I32 + (diff >> 31))
                    >> HSV_SHIFT;
                assert_eq!(
                    lut_q, exact_q,
                    "HDIV_LUT mismatch at delta={delta}, diff={diff}"
                );
                for base in [0i32, 60, 120] {
                    if delta == 0 && base != 0 {
                        continue;
                    }
                    let exact_h = (base + exact_q).rem_euclid(180) as u8;
                    let h_raw = base + lut_q;
                    let lut_h = (h_raw + ((h_raw >> 31) & 180)) as u8;
                    assert_eq!(lut_h, exact_h);
                    assert!(lut_h < 180);
                }
            }
        }

        // 3. Targeted corner pixels + dense 32x32x32 RGB cube (32,768 triplets) through SIMD & scalar.
        let mut src = Vec::with_capacity((32 * 32 * 32 + 16) * 3);
        // Corner cases: black, white, grays, negative red-sector wrap (-1 -> 179), 180 -> 0, ties.
        for px in [
            [0u8, 0, 0],
            [255, 255, 255],
            [128, 128, 128],
            [1, 1, 1],
            [5, 0, 255],
            [1, 0, 255],
            [255, 0, 255],
            [0, 255, 255],
            [255, 255, 0],
            [0, 0, 255],
            [0, 255, 0],
            [255, 0, 0],
            [2, 1, 2],
            [1, 0, 2],
            [254, 255, 255],
            [255, 254, 255],
        ] {
            src.extend_from_slice(&px);
        }
        // 32x32x32 dense grid covering 0..=255 inclusively (step 8 + 255).
        let vals: [u8; 32] = core::array::from_fn(|i| if i == 31 { 255 } else { (i * 8) as u8 });
        for &r in &vals {
            for &g in &vals {
                for &b in &vals {
                    src.extend_from_slice(&[b, g, r]);
                }
            }
        }
        let n_px = src.len() / 3;
        let mut got_scalar = vec![0u8; src.len()];
        let mut got_simd = vec![0u8; src.len()];
        bgr_to_hsv_row_scalar(&src, &mut got_scalar);
        bgr_to_hsv_row(&src, &mut got_simd);
        assert_eq!(got_simd, got_scalar, "SIMD vs scalar bgr_to_hsv mismatch");

        for i in 0..n_px {
            let b = src[i * 3];
            let g = src[i * 3 + 1];
            let r = src[i * 3 + 2];
            let expected = bgr_to_hsv_ref_div(b, g, r);
            let actual = [got_simd[i * 3], got_simd[i * 3 + 1], got_simd[i * 3 + 2]];
            assert_eq!(
                actual, expected,
                "0-LSB HSV mismatch for BGR({b},{g},{r}): got={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn pyramid_simd_kernels_match_scalar_bit_exact() {
        for &src_cols in &[
            1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 21, 22, 23, 31, 32, 33, 64, 65, 131,
        ] {
            let dst_down_cols = src_cols.div_ceil(2);
            let dst_up_cols = src_cols * 2;

            for ch in [1usize, 3, 4] {
                let src = pattern_bytes(src_cols * ch, ch * 17 + src_cols);

                // pyr_down horizontal (u8 -> u16)
                let mut exp_down = vec![0xAA55u16; dst_down_cols * ch];
                let mut got_down = vec![0x55AAu16; dst_down_cols * ch];
                match ch {
                    1 => {
                        pyr_down_horiz_row_ch1_scalar(&src, &mut exp_down);
                        pyr_down_horiz_row_ch1(&src, &mut got_down);
                    }
                    3 => {
                        pyr_down_horiz_row_ch3_scalar(&src, &mut exp_down);
                        pyr_down_horiz_row_ch3(&src, &mut got_down);
                    }
                    4 => {
                        pyr_down_horiz_row_ch4_scalar(&src, &mut exp_down);
                        pyr_down_horiz_row_ch4(&src, &mut got_down);
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    got_down, exp_down,
                    "pyr_down_horiz ch={ch} mismatch at src_cols={src_cols}"
                );

                // pyr_up horizontal (u8 -> u16)
                let mut exp_up = vec![0xAA55u16; dst_up_cols * ch];
                let mut got_up = vec![0x55AAu16; dst_up_cols * ch];
                match ch {
                    1 => {
                        pyr_up_horiz_row_ch1_scalar(&src, &mut exp_up);
                        pyr_up_horiz_row_ch1(&src, &mut got_up);
                    }
                    3 => {
                        pyr_up_horiz_row_ch3_scalar(&src, &mut exp_up);
                        pyr_up_horiz_row_ch3(&src, &mut got_up);
                    }
                    4 => {
                        pyr_up_horiz_row_ch4_scalar(&src, &mut exp_up);
                        pyr_up_horiz_row_ch4(&src, &mut got_up);
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    got_up, exp_up,
                    "pyr_up_horiz ch={ch} mismatch at src_cols={src_cols}"
                );
            }
        }

        // Vertical u16 -> u8 kernels (pyr_down 5-tap & pyr_up even/odd polyphase)
        for &len in TEST_LENGTHS {
            let make_u16 = |max_val: u16, seed: usize| -> Vec<u16> {
                (0..len)
                    .map(|i| match i {
                        0 => 0,
                        1 => max_val,
                        _ => {
                            (((i * 197 + seed * 37) ^ (i * 13)) % (usize::from(max_val) + 1)) as u16
                        }
                    })
                    .collect()
            };
            // pyr_down vertical: inputs in 0..=4080 (16 * 255)
            let r0 = make_u16(4080, 1);
            let r1 = make_u16(4080, 2);
            let r2 = make_u16(4080, 3);
            let r3 = make_u16(4080, 4);
            let r4 = make_u16(4080, 5);
            let mut exp_vd = vec![0xAAu8; len];
            let mut got_vd = vec![0x55u8; len];
            pyr_down_vert_u16_row_scalar(&r0, &r1, &r2, &r3, &r4, &mut exp_vd);
            pyr_down_vert_u16_row(&r0, &r1, &r2, &r3, &r4, &mut got_vd);
            assert_eq!(got_vd, exp_vd, "pyr_down_vert mismatch at len={len}");

            // pyr_up vertical: inputs in 0..=2040 (8 * 255)
            let u0 = make_u16(2040, 10);
            let u1 = make_u16(2040, 20);
            let u2 = make_u16(2040, 30);
            let mut exp_ve = vec![0xAAu8; len];
            let mut got_ve = vec![0x55u8; len];
            pyr_up_vert_even_u16_row_scalar(&u0, &u1, &u2, &mut exp_ve);
            pyr_up_vert_even_u16_row(&u0, &u1, &u2, &mut got_ve);
            assert_eq!(got_ve, exp_ve, "pyr_up_vert_even mismatch at len={len}");

            let mut exp_vo = vec![0xAAu8; len];
            let mut got_vo = vec![0x55u8; len];
            pyr_up_vert_odd_u16_row_scalar(&u1, &u2, &mut exp_vo);
            pyr_up_vert_odd_u16_row(&u1, &u2, &mut got_vo);
            assert_eq!(got_vo, exp_vo, "pyr_up_vert_odd mismatch at len={len}");
        }
    }

    #[test]
    fn resize_16bit_fast_paths_and_general_simd_kernels_match_scalar_bit_exact() {
        for &len in TEST_LENGTHS {
            // 1. 1:1 vertical-only u8 x u8 -> u8 (Q15)
            let top_u8 = pattern_bytes(len, 11);
            let bot_u8 = pattern_bytes(len, 23);
            for wy_q15 in [0i16, 1, 8192, 16384, 24576, 32766, 32767] {
                let mut exp = vec![0xAAu8; len];
                let mut got = vec![0x55u8; len];
                resize_bilinear_vert_u8_row_scalar(&top_u8, &bot_u8, &mut exp, wy_q15);
                resize_bilinear_vert_u8_row(&top_u8, &bot_u8, &mut got, wy_q15);
                assert_eq!(
                    got, exp,
                    "resize_bilinear_vert_u8 mismatch at len={len}, wy_q15={wy_q15}"
                );
            }

            // 2. General / 2:1 vertical Q7 u16 -> u8 (Q15)
            let top_q7: Vec<u16> = (0..len)
                .map(|i| match i {
                    0 => 0,
                    1 => 255 * 128,
                    _ => (((i * 257 + 13) % 256) * 128) as u16,
                })
                .collect();
            let bot_q7: Vec<u16> = (0..len)
                .map(|i| match i {
                    0 => 255 * 128,
                    1 => 255 * 128,
                    _ => ((i * 193 + 71) % 32641) as u16,
                })
                .collect();
            for wy_q15 in [0i16, 1, 8192, 16384, 24576, 32766, 32767] {
                let mut exp = vec![0xAAu8; len];
                let mut got = vec![0x55u8; len];
                resize_bilinear_vert_u16_row_scalar(&top_q7, &bot_q7, &mut exp, wy_q15);
                resize_bilinear_vert_u16_row(&top_q7, &bot_q7, &mut got, wy_q15);
                assert_eq!(
                    got, exp,
                    "resize_bilinear_vert_u16 mismatch at len={len}, wy_q15={wy_q15}"
                );
            }

            // 3. Exact 2:1 horizontal decimation (u8 -> Q7 u16) across ch = 1, 3, 4
            for ch in [1usize, 3, 4] {
                let src_2x = pattern_bytes(len * 2 * ch, ch * 31 + len);
                let mut exp = vec![0xAA55u16; len * ch];
                let mut got = vec![0x55AAu16; len * ch];
                match ch {
                    1 => {
                        resize_bilinear_horiz_2x_ch1_scalar(&src_2x, &mut exp);
                        resize_bilinear_horiz_2x_ch1(&src_2x, &mut got);
                    }
                    3 => {
                        resize_bilinear_horiz_2x_ch3_scalar(&src_2x, &mut exp);
                        resize_bilinear_horiz_2x_ch3(&src_2x, &mut got);
                    }
                    4 => {
                        resize_bilinear_horiz_2x_ch4_scalar(&src_2x, &mut exp);
                        resize_bilinear_horiz_2x_ch4(&src_2x, &mut got);
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    got, exp,
                    "resize_bilinear_horiz_2x ch={ch} mismatch at len={len}"
                );
            }

            // 4. General horizontal Q15 -> Q7 interpolation across ch = 1, 3, 4
            let src_cols = 47usize;
            let x0_lut: Vec<u32> = (0..len).map(|i| ((i * 7) % src_cols) as u32).collect();
            let x1_lut: Vec<u32> = (0..len)
                .map(|i| (((i * 7) % src_cols) + 1).min(src_cols - 1) as u32)
                .collect();
            let wx_q15: Vec<i16> = (0..len)
                .map(|i| match i {
                    0 => 0,
                    1 => 16384,
                    2 => 32767,
                    _ => ((i * 2503) % 32768) as i16,
                })
                .collect();
            for ch in [1usize, 3, 4] {
                let src = pattern_bytes(src_cols * ch, ch * 43 + len);
                let mut exp = vec![0xAA55u16; len * ch];
                let mut got = vec![0x55AAu16; len * ch];
                match ch {
                    1 => {
                        resize_bilinear_horiz_row_ch1_scalar(
                            &src, &x0_lut, &x1_lut, &wx_q15, &mut exp,
                        );
                        resize_bilinear_horiz_row_ch1(&src, &x0_lut, &x1_lut, &wx_q15, &mut got);
                    }
                    3 => {
                        resize_bilinear_horiz_row_ch3_scalar(
                            &src, &x0_lut, &x1_lut, &wx_q15, &mut exp,
                        );
                        resize_bilinear_horiz_row_ch3(&src, &x0_lut, &x1_lut, &wx_q15, &mut got);
                    }
                    4 => {
                        resize_bilinear_horiz_row_ch4_scalar(
                            &src, &x0_lut, &x1_lut, &wx_q15, &mut exp,
                        );
                        resize_bilinear_horiz_row_ch4(&src, &x0_lut, &x1_lut, &wx_q15, &mut got);
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    got, exp,
                    "resize_bilinear_horiz_row ch={ch} mismatch at len={len}"
                );
            }
        }
    }

    #[test]
    fn resize_gaussian_box_and_sobel_simd_kernels_match_scalar_bit_exact() {
        for &len in TEST_LENGTHS {
            // 1. Gaussian 3-tap & 5-tap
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

            let s5 = pattern_bytes(len, 60);
            let mut exp_2r0 = vec![0xAAu8; len];
            let mut exp_2r1 = vec![0xAAu8; len];
            let mut got_2r0 = vec![0x55u8; len];
            let mut got_2r1 = vec![0x55u8; len];
            gaussian_5tap_2rows_scalar(&s0, &s1, &s2, &s3, &s4, &s5, &mut exp_2r0, &mut exp_2r1);
            gaussian_5tap_2rows(&s0, &s1, &s2, &s3, &s4, &s5, &mut got_2r0, &mut got_2r1);
            assert_eq!(
                got_2r0, exp_2r0,
                "gaussian_5tap_2rows dst0 mismatch at len={len}"
            );
            assert_eq!(
                got_2r1, exp_2r1,
                "gaussian_5tap_2rows dst1 mismatch at len={len}"
            );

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

    #[test]
    fn warp_affine_bilinear_interior_simd_matches_scalar_bit_exact() {
        let src_rows = 41usize;
        let src_cols = 53usize;
        let extra_pad = 13usize;

        for ch in [1usize, 3, 4] {
            let src_step = src_cols * ch + extra_pad;
            let mut src = vec![0xA5u8; src_rows * src_step];
            for r in 0..src_rows {
                for c in 0..src_cols {
                    for k in 0..ch {
                        src[r * src_step + c * ch + k] =
                            ((r * 29 + c * 17 + k * 61 + (r ^ c) * 7) & 0xFF) as u8;
                    }
                }
            }

            // Cover forward, backward, vertical-only, horizontal-only, and rotated steps across
            // every SIMD lane boundary (including 0, 1..4, 7..9, 15..17, 31..33, 63..65, 131).
            let configs: &[(i32, i32, i32, i32)] = &[
                // Forward diagonal rotation-like step
                ((2 << 16) + 12345, (3 << 16) + 54321, 18432, 11264),
                // Negative X and positive Y step
                ((50 << 16) + 60000, (1 << 16) + 100, -21504, 14336),
                // Pure vertical stepping (`step_x == 0`)
                ((19 << 16) + 32768, (38 << 16) + 65535, 0, -16384),
                // Pure horizontal stepping (`step_y == 0`) with exact integer coordinates
                (0, 0, 16384, 0),
                // Tiny subpixel step hitting fractional extremes (`0x0000`, `0x8000`, `0xFFFF`)
                ((10 << 16) + 65535, (20 << 16) + 32768, -257, 513),
            ];

            for &(fx_start, fy_start, step_x, step_y) in configs {
                for &len in TEST_LENGTHS {
                    let mut exp = vec![0xAAu8; len * ch];
                    let mut got = vec![0x55u8; len * ch];
                    match ch {
                        1 => {
                            warp_affine_bilinear_interior_ch1_scalar(
                                &src, src_rows, src_cols, src_step, &mut exp, fx_start, fy_start,
                                step_x, step_y,
                            );
                            warp_affine_bilinear_interior_ch1(
                                &src, src_rows, src_cols, src_step, &mut got, fx_start, fy_start,
                                step_x, step_y,
                            );
                        }
                        3 => {
                            warp_affine_bilinear_interior_ch3_scalar(
                                &src, src_rows, src_cols, src_step, &mut exp, fx_start, fy_start,
                                step_x, step_y,
                            );
                            warp_affine_bilinear_interior_ch3(
                                &src, src_rows, src_cols, src_step, &mut got, fx_start, fy_start,
                                step_x, step_y,
                            );
                        }
                        4 => {
                            warp_affine_bilinear_interior_ch4_scalar(
                                &src, src_rows, src_cols, src_step, &mut exp, fx_start, fy_start,
                                step_x, step_y,
                            );
                            warp_affine_bilinear_interior_ch4(
                                &src, src_rows, src_cols, src_step, &mut got, fx_start, fy_start,
                                step_x, step_y,
                            );
                        }
                        _ => unreachable!(),
                    }
                    assert_eq!(
                        got, exp,
                        "warp_affine_bilinear_interior ch={ch} mismatch at len={len}, cfg=({fx_start},{fy_start},{step_x},{step_y})"
                    );
                }
            }

            // Invalid / out-of-bounds preconditions must safely no-op without mutating `dst`.
            let mut sentinel = vec![0xA5u8; 8 * ch];
            let max_fx = ((src_cols - 1) as i32) << 16;
            for &(fx, fy, sx, sy) in &[
                (-1, 0, 0, 0),
                (0, -1, 0, 0),
                (max_fx, 0, 0, 0),
                (max_fx - 10, 0, 100, 0),
                (10, 0, -100, 0),
            ] {
                match ch {
                    1 => warp_affine_bilinear_interior_ch1(
                        &src,
                        src_rows,
                        src_cols,
                        src_step,
                        &mut sentinel,
                        fx,
                        fy,
                        sx,
                        sy,
                    ),
                    3 => warp_affine_bilinear_interior_ch3(
                        &src,
                        src_rows,
                        src_cols,
                        src_step,
                        &mut sentinel,
                        fx,
                        fy,
                        sx,
                        sy,
                    ),
                    4 => warp_affine_bilinear_interior_ch4(
                        &src,
                        src_rows,
                        src_cols,
                        src_step,
                        &mut sentinel,
                        fx,
                        fy,
                        sx,
                        sy,
                    ),
                    _ => unreachable!(),
                }
                assert!(
                    sentinel.iter().all(|&b| b == 0xA5),
                    "invalid Q16 bounds mutated dst for ch={ch} cfg=({fx},{fy},{sx},{sy})"
                );
            }
        }
    }

    #[test]
    fn lut_remap_u8_row_simd_matches_scalar_bit_exact() {
        // Non-monotonic bijective LUT hitting every value in 0..=255 and every 64-byte quarter.
        let mut perm_lut = [0u8; 256];
        for (i, slot) in perm_lut.iter_mut().enumerate() {
            *slot = ((i * 197 + 43) & 0xFF) as u8;
        }
        let mut inv_lut = [0u8; 256];
        for (i, slot) in inv_lut.iter_mut().enumerate() {
            *slot = 255 - (i as u8);
        }
        let const_lut = [0x7Bu8; 256];

        // 1. Exhaustive 256-byte ramp covering every quarter boundary (0, 63, 64, 127, 128, 191, 192, 255).
        let ramp: Vec<u8> = (0u8..=255).collect();
        for lut in [&perm_lut, &inv_lut, &const_lut] {
            let mut exp = vec![0xAAu8; 256];
            let mut got = vec![0x55u8; 256];
            lut_remap_u8_row_scalar(&ramp, &mut exp, lut);
            lut_remap_u8_row(&ramp, &mut got, lut);
            assert_eq!(got, exp, "lut_remap_u8_row 256-byte ramp mismatch");
            for i in 0..256 {
                assert_eq!(got[i], lut[i], "lut_remap_u8_row wrong value at idx={i}");
            }
        }

        // 2. All SIMD lane boundaries (`0..=131`), including 15/16/17, 31/32/33, 63/64/65, 131.
        for &len in TEST_LENGTHS {
            let src = pattern_bytes(len, 91);
            let mut exp = vec![0xAAu8; len];
            let mut got = vec![0x55u8; len];
            lut_remap_u8_row_scalar(&src, &mut exp, &perm_lut);
            lut_remap_u8_row(&src, &mut got, &perm_lut);
            assert_eq!(got, exp, "lut_remap_u8_row mismatch at len={len}");
        }
    }

    #[test]
    fn morph_min_max_simd_kernels_match_scalar_bit_exact() {
        for &len in TEST_LENGTHS {
            let a = pattern_bytes(len, 11);
            let b = pattern_bytes(len, 23);
            let c = pattern_bytes(len, 37);

            let mut exp_min3 = vec![0xAAu8; len];
            let mut got_min3 = vec![0x55u8; len];
            morph_min3_u8_row_scalar(&a, &b, &c, &mut exp_min3);
            morph_min3_u8_row(&a, &b, &c, &mut got_min3);
            assert_eq!(got_min3, exp_min3, "morph_min3 mismatch at len={len}");

            let mut exp_max3 = vec![0xAAu8; len];
            let mut got_max3 = vec![0x55u8; len];
            morph_max3_u8_row_scalar(&a, &b, &c, &mut exp_max3);
            morph_max3_u8_row(&a, &b, &c, &mut got_max3);
            assert_eq!(got_max3, exp_max3, "morph_max3 mismatch at len={len}");

            let mut exp_min_acc = a.clone();
            let mut got_min_acc = a.clone();
            morph_min_acc_u8_row_scalar(&mut exp_min_acc, &b);
            morph_min_acc_u8_row(&mut got_min_acc, &b);
            assert_eq!(
                got_min_acc, exp_min_acc,
                "morph_min_acc mismatch at len={len}"
            );

            let mut exp_max_acc = a.clone();
            let mut got_max_acc = a.clone();
            morph_max_acc_u8_row_scalar(&mut exp_max_acc, &b);
            morph_max_acc_u8_row(&mut got_max_acc, &b);
            assert_eq!(
                got_max_acc, exp_max_acc,
                "morph_max_acc mismatch at len={len}"
            );
        }
    }

    #[test]
    fn pyr_down_rolling_and_gaussian_horiz_5tap_match_scalar_bit_exact() {
        // Cover every rolling-loop, trailing single-step, and scalar-tail boundary width.
        let widths: Vec<usize> = (1..=49)
            .chain([63, 64, 65, 127, 128, 129, 320, 640, 1280])
            .collect();
        for &src_cols in &widths {
            let dst_cols = src_cols.div_ceil(2);
            for ch in [1usize, 3, 4] {
                let src = pattern_bytes(src_cols * ch, ch * 53 + src_cols);
                let mut exp = vec![0xAA55u16; dst_cols * ch];
                let mut got = vec![0x55AAu16; dst_cols * ch];
                match ch {
                    1 => {
                        pyr_down_horiz_row_ch1_scalar(&src, &mut exp);
                        pyr_down_horiz_row_ch1(&src, &mut got);
                    }
                    3 => {
                        pyr_down_horiz_row_ch3_scalar(&src, &mut exp);
                        pyr_down_horiz_row_ch3(&src, &mut got);
                    }
                    4 => {
                        pyr_down_horiz_row_ch4_scalar(&src, &mut exp);
                        pyr_down_horiz_row_ch4(&src, &mut got);
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    got, exp,
                    "pyr_down_horiz rolling mismatch ch={ch} src_cols={src_cols}"
                );
            }
        }

        let gauss_widths: Vec<usize> = (5..=140).chain([320, 640, 1280]).collect();
        for &cols in &gauss_widths {
            for ch in [1usize, 3, 4] {
                let src = pattern_bytes(cols * ch, ch * 71 + cols);
                let n = (cols - 4) * ch;
                let mut exp = vec![0xAAu8; n];
                let mut got = vec![0x55u8; n];
                gaussian_5tap_row_scalar(
                    &src[..n],
                    &src[ch..ch + n],
                    &src[2 * ch..2 * ch + n],
                    &src[3 * ch..3 * ch + n],
                    &src[4 * ch..4 * ch + n],
                    &mut exp,
                );
                match ch {
                    1 => gaussian_horiz_5tap_interior_row::<1>(&src, &mut got),
                    3 => gaussian_horiz_5tap_interior_row::<3>(&src, &mut got),
                    4 => gaussian_horiz_5tap_interior_row::<4>(&src, &mut got),
                    _ => unreachable!(),
                }
                assert_eq!(
                    got, exp,
                    "gaussian_horiz_5tap_interior_row mismatch ch={ch} cols={cols}"
                );
            }
        }
    }
}
