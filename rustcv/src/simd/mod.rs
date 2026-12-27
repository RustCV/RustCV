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
