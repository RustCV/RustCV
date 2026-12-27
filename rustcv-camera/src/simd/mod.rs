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

/// Returns the active SIMD backend identifier for the current CPU/target:
/// - `"avx2"` on `x86_64` when AVX2 is detected at runtime
/// - `"neon"` on `aarch64` when NEON is enabled (baseline on ARM64)
/// - `"wasm-simd128"` on `wasm32` built with `+simd128`
/// - `"scalar"` on all other targets (including `riscv64gc` and non-SIMD `wasm32`)
///
/// The identifier `"rvv"` is reserved for future stabilized RISC-V Vector 1.0 kernels.
#[inline]
pub fn simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        "scalar"
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        "neon"
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        "scalar"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_backend_reports_valid_identifier_for_current_arch() {
        let backend = simd_backend();
        assert!(
            matches!(backend, "avx2" | "neon" | "wasm-simd128" | "scalar" | "rvv"),
            "unexpected simd_backend identifier: {backend:?}"
        );

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        assert_eq!(backend, "neon");

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        assert_eq!(backend, "wasm-simd128");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(backend, "avx2");
            } else {
                assert_eq!(backend, "scalar");
            }
        }
    }
}
