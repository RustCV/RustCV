//! x86_64 AVX2 fixed-point YUV→BGR24 decode kernels (`YUYV` and `NV12`).
//!
//! Dispatched at runtime via `std::arch::is_x86_feature_detected!("avx2")`. Computes 8 pixels
//! simultaneously in 256-bit `i32` lanes to preserve bit-exact (`0 LSB`) parity with the scalar
//! Q8 decoder across all 6 colorimetry matrices (`BT.601`/`BT.709`/`BT.2020` × `Limited`/`Full`).

use std::arch::x86_64::*;

use super::{nv12_row_to_bgr_scalar, yuyv_row_to_bgr_scalar, YuvCoeffs};

/// Pack 8 signed 32-bit lanes (`__m256i`) into 8 saturated `u8` values in lane order `0..8`.
///
/// SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_i32x8_to_u8x8(v: __m256i) -> [u8; 8] {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let v16 = _mm_packs_epi32(lo, hi);
    let v8 = _mm_packus_epi16(v16, v16);
    (_mm_cvtsi128_si64(v8) as u64).to_ne_bytes()
}

/// Compute 8 BGR24 pixels from 8 `(y, u_raw, v_raw)` values in `i32` lanes and store 24 bytes
/// into `dst` (`dst.len() >= 24`).
///
/// SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn yuv8_to_bgr24_store(
    y: __m256i,
    u_raw: __m256i,
    v_raw: __m256i,
    c: YuvCoeffs,
    dst: &mut [u8],
) {
    let v_y_offset = _mm256_set1_epi32(c.y_offset);
    let v_y_scale = _mm256_set1_epi32(c.y_scale);
    let v_u_to_b = _mm256_set1_epi32(c.u_to_b);
    let v_u_to_g = _mm256_set1_epi32(c.u_to_g);
    let v_v_to_g = _mm256_set1_epi32(c.v_to_g);
    let v_v_to_r = _mm256_set1_epi32(c.v_to_r);
    let v_128 = _mm256_set1_epi32(128);

    let y_scaled = _mm256_mullo_epi32(_mm256_sub_epi32(y, v_y_offset), v_y_scale);
    let u = _mm256_sub_epi32(u_raw, v_128);
    let v = _mm256_sub_epi32(v_raw, v_128);

    let b32 = _mm256_srai_epi32::<8>(_mm256_add_epi32(
        _mm256_add_epi32(y_scaled, _mm256_mullo_epi32(u, v_u_to_b)),
        v_128,
    ));
    let g32 = _mm256_srai_epi32::<8>(_mm256_add_epi32(
        _mm256_sub_epi32(
            _mm256_sub_epi32(y_scaled, _mm256_mullo_epi32(u, v_u_to_g)),
            _mm256_mullo_epi32(v, v_v_to_g),
        ),
        v_128,
    ));
    let r32 = _mm256_srai_epi32::<8>(_mm256_add_epi32(
        _mm256_add_epi32(y_scaled, _mm256_mullo_epi32(v, v_v_to_r)),
        v_128,
    ));

    // SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
    let bs = unsafe { pack_i32x8_to_u8x8(b32) };
    // SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
    let gs = unsafe { pack_i32x8_to_u8x8(g32) };
    // SAFETY: Caller guarantees AVX2 is enabled on the current CPU.
    let rs = unsafe { pack_i32x8_to_u8x8(r32) };

    let (px_out, _) = dst[..24].as_chunks_mut::<3>();
    for i in 0..8 {
        px_out[i] = [bs[i], gs[i], rs[i]];
    }
}

/// AVX2-accelerated YUYV scanline decoder processing 4 macropixels (8 pixels, 16 B -> 24 B)
/// per iteration, falling through to the scalar tail for `< 4` remaining pairs.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")` before invoking.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn yuyv_row_to_bgr_avx2(
    src_row: &[u8],
    dst_row: &mut [u8],
    pairs: usize,
    c: YuvCoeffs,
) {
    let safe_pairs = pairs.min(src_row.len() / 4).min(dst_row.len() / 6);
    let mut pair_idx = 0usize;

    if safe_pairs >= 4 {
        let y_mask = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
        let u_mask = _mm_setr_epi8(1, 1, 5, 5, 9, 9, 13, 13, -1, -1, -1, -1, -1, -1, -1, -1);
        let v_mask = _mm_setr_epi8(3, 3, 7, 7, 11, 11, 15, 15, -1, -1, -1, -1, -1, -1, -1, -1);
        let src_ptr = src_row.as_ptr();

        while pair_idx + 4 <= safe_pairs {
            // SAFETY: `pair_idx + 4 <= safe_pairs <= src_row.len() / 4` guarantees at least
            // 16 readable bytes at `src_ptr.add(pair_idx * 4)`.
            let raw = unsafe { _mm_loadu_si128(src_ptr.add(pair_idx * 4).cast::<__m128i>()) };
            let y = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(raw, y_mask));
            let u = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(raw, u_mask));
            let v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(raw, v_mask));

            let di = pair_idx * 6;
            // SAFETY: AVX2 is enabled by `#[target_feature(enable = "avx2")]`, and
            // `pair_idx + 4 <= safe_pairs <= dst_row.len() / 6` guarantees `di + 24 <= dst_row.len()`.
            unsafe {
                yuv8_to_bgr24_store(y, u, v, c, &mut dst_row[di..di + 24]);
            }
            pair_idx += 4;
        }
    }

    if pair_idx < safe_pairs {
        yuyv_row_to_bgr_scalar(
            &src_row[pair_idx * 4..],
            &mut dst_row[pair_idx * 6..],
            safe_pairs - pair_idx,
            c,
        );
    }
}

/// AVX2-accelerated NV12 scanline decoder processing 8 pixels (8 Y + 8 UV -> 24 BGR bytes)
/// per iteration, falling through to the scalar tail for `< 8` remaining pixels.
///
/// SAFETY: Caller must verify `std::arch::is_x86_feature_detected!("avx2")` before invoking.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn nv12_row_to_bgr_avx2(
    y_row: &[u8],
    uv_row: &[u8],
    dst_row: &mut [u8],
    width: usize,
    c: YuvCoeffs,
) {
    let safe_width = width.min(y_row.len()).min(dst_row.len() / 3);
    let simd_limit = safe_width.min(uv_row.len() & !1);
    let mut x = 0usize;

    if simd_limit >= 8 {
        let u_mask = _mm_setr_epi8(0, 0, 2, 2, 4, 4, 6, 6, -1, -1, -1, -1, -1, -1, -1, -1);
        let v_mask = _mm_setr_epi8(1, 1, 3, 3, 5, 5, 7, 7, -1, -1, -1, -1, -1, -1, -1, -1);
        let y_ptr = y_row.as_ptr();
        let uv_ptr = uv_row.as_ptr();

        while x + 8 <= simd_limit {
            // SAFETY: `x + 8 <= simd_limit` guarantees at least 8 readable bytes in both
            // `y_row` and `uv_row` (`x` is always a multiple of 8, matching UV pair offset).
            let y8 = unsafe { _mm_loadl_epi64(y_ptr.add(x).cast::<__m128i>()) };
            let uv8 = unsafe { _mm_loadl_epi64(uv_ptr.add(x).cast::<__m128i>()) };
            let y = _mm256_cvtepu8_epi32(y8);
            let u = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(uv8, u_mask));
            let v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(uv8, v_mask));

            let di = x * 3;
            // SAFETY: AVX2 is enabled by `#[target_feature(enable = "avx2")]`, and
            // `x + 8 <= simd_limit <= safe_width <= dst_row.len() / 3` guarantees `di + 24 <= dst_row.len()`.
            unsafe {
                yuv8_to_bgr24_store(y, u, v, c, &mut dst_row[di..di + 24]);
            }
            x += 8;
        }
    }

    if x < safe_width {
        nv12_row_to_bgr_scalar(
            &y_row[x..],
            &uv_row[x..],
            &mut dst_row[x * 3..],
            safe_width - x,
            c,
        );
    }
}
