//! Zero-dependency IEEE-754 binary16 (`f16`) floating-point type.
//!
//! ## Bit Layout & Design Rationale
//!
//! Rust's primitive `f16` is still unstable on `MSRV 1.88`, and external crates add supply-chain
//! dependencies for a straightforward 16-bit storage format required by FP16 neural inference
//! (`blob_from_image_into`, CPU DLPack v1.0, `ndarray`). [`F16`] provides a pure-Rust,
//! zero-dependency `#[repr(transparent)]` wrapper over `u16` matching the exact IEEE-754-2008
//! binary16 layout:
//!
//! ```text
//! bit:    15 | 14 13 12 11 10 | 9 8 7 6 5 4 3 2 1 0
//! field:  S  |   exponent(5)  |     mantissa(10)
//! ```
//!
//! - **Exponent bias**: `15` (compared to `127` in `f32`, shift delta = `112`).
//! - **Finite normal range**: `±[2^-14 (6.1035e-5), 65504.0]`; values with `|x| >= 65520.0`
//!   round to `±Infinity` under IEEE-754 round-to-nearest-ties-to-even (RNTE).
//! - **Subnormal range**: `±[2^-24 (5.9605e-8), 2^-14 - 2^-24]`.
//! - **Determinism**: Uses pure integer bit manipulation (no target-specific FP16 instructions),
//!   guaranteeing bit-identical results across `x86_64`, `aarch64`, `riscv64`, and `wasm32`,
//!   verified exhaustively across all `65,536` bit patterns in unit tests.

use std::cmp::Ordering;
use std::fmt;

/// IEEE-754 binary16 half-precision floating-point scalar (`2` bytes).
#[repr(transparent)]
#[derive(Clone, Copy, Default)]
pub struct F16(u16);

impl F16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0x0000);
    /// Negative zero (`-0.0`).
    pub const NEG_ZERO: Self = Self(0x8000);
    /// Positive one (`1.0`).
    pub const ONE: Self = Self(0x3C00);
    /// Negative one (`-1.0`).
    pub const NEG_ONE: Self = Self(0xBC00);
    /// Positive infinity (`+inf`).
    pub const INFINITY: Self = Self(0x7C00);
    /// Negative infinity (`-inf`).
    pub const NEG_INFINITY: Self = Self(0xFC00);
    /// Canonical quiet NaN.
    pub const NAN: Self = Self(0x7E00);
    /// Largest finite value (`65504.0`).
    pub const MAX: Self = Self(0x7BFF);
    /// Smallest (most negative) finite value (`-65504.0`).
    pub const MIN: Self = Self(0xFBFF);
    /// Smallest positive normal value (`2^-14 ≈ 6.1035156e-5`).
    pub const MIN_POSITIVE: Self = Self(0x0400);
    /// Smallest positive subnormal value (`2^-24 ≈ 5.9604645e-8`).
    pub const MIN_POSITIVE_SUBNORMAL: Self = Self(0x0001);

    /// Construct an [`F16`] directly from its raw IEEE-754 bit pattern.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Return the underlying IEEE-754 binary16 bit pattern.
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Construct an [`F16`] from native-endian bytes.
    #[inline]
    pub const fn from_ne_bytes(bytes: [u8; 2]) -> Self {
        Self(u16::from_ne_bytes(bytes))
    }

    /// Convert this [`F16`] to native-endian bytes.
    #[inline]
    pub const fn to_ne_bytes(self) -> [u8; 2] {
        self.0.to_ne_bytes()
    }

    /// Construct an [`F16`] from little-endian bytes.
    #[inline]
    pub const fn from_le_bytes(bytes: [u8; 2]) -> Self {
        Self(u16::from_le_bytes(bytes))
    }

    /// Convert this [`F16`] to little-endian bytes.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }

    /// Returns `true` if this value is NaN.
    #[inline]
    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7FFF) > 0x7C00
    }

    /// Returns `true` if this value is positive or negative infinity.
    #[inline]
    pub const fn is_infinite(self) -> bool {
        (self.0 & 0x7FFF) == 0x7C00
    }

    /// Returns `true` if this value is neither infinite nor NaN.
    #[inline]
    pub const fn is_finite(self) -> bool {
        (self.0 & 0x7C00) != 0x7C00
    }

    /// Returns `true` if the sign bit is set (including `-0.0` and negative NaNs).
    #[inline]
    pub const fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }

    /// Convert a 32-bit float into [`F16`] using IEEE-754 round-to-nearest-ties-to-even.
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 0xFF {
            // Infinity or NaN.
            if mant == 0 {
                return Self(sign | 0x7C00);
            }
            // Preserve payload while ensuring the quiet-NaN bit (`0x0200`) is set so a
            // signaling NaN with zero upper payload never collapses into Infinity.
            return Self(sign | 0x7E00 | ((mant >> 13) as u16));
        }

        // Re-bias f32 exponent (bias 127) to binary16 exponent (bias 15).
        let half_exp = exp - 127 + 15;

        // Exponent >= 31 overflows binary16 finite range -> signed Infinity (`0x7C00`).
        if half_exp >= 31 {
            return Self(sign | 0x7C00);
        }

        if half_exp <= 0 {
            // Magnitude < 2^-25 is strictly below half of the smallest subnormal (2^-24 / 2),
            // so RNTE always underflows to signed zero (`±0.0`).
            if half_exp < -10 {
                return Self(sign);
            }
            // Subnormal / underflow-rounding range (`-10 <= half_exp <= 0`):
            // Restore the implicit leading `1` bit (`0x0080_0000`) and shift right by
            // `14 - half_exp` (`14..=24`), applying exact RNTE on the discarded `shift` bits.
            let sig = mant | 0x0080_0000;
            let shift = (14 - half_exp) as u32;
            let shifted = sig >> shift;
            let half_ulp = 1u32 << (shift - 1);
            let rem = sig & ((1u32 << shift) - 1);
            let round_up = rem > half_ulp || (rem == half_ulp && (shifted & 1) != 0);
            // Carry out of `0x03FF` naturally produces `0x0400` (smallest normal `2^-14`).
            let result = shifted + u32::from(round_up);
            return Self(sign | (result as u16));
        }

        // Normal binary16 range (`1 <= half_exp <= 30`):
        // Truncate f32's 23-bit mantissa to 10 bits (`>> 13`) and apply RNTE on the lower 13 bits
        // (`0x1000` is the exact midpoint `1 << 12`).
        let base = ((half_exp as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (base & 1) != 0);
        // Carry out of `0x7BFF` (`MAX = 65504.0`, triggered at `>= 65520.0`) naturally produces
        // `0x7C00` (`INFINITY`).
        let result = base + u32::from(round_up);
        Self(sign | (result as u16))
    }

    /// Convert this [`F16`] losslessly into a 32-bit `f32`.
    #[inline]
    pub fn to_f32(self) -> f32 {
        let sign = u32::from(self.0 & 0x8000) << 16;
        let exp = u32::from((self.0 >> 10) & 0x1F);
        let mant = u32::from(self.0 & 0x03FF);

        if exp == 0 {
            if mant == 0 {
                // Preserve signed zero (`+0.0` / `-0.0`).
                return f32::from_bits(sign);
            }
            // Binary16 subnormal (`mant * 2^-24`): every binary16 subnormal is an exact *normal*
            // `f32`. Shift the highest set bit into bit 10 (`leading_zeros() - 21` yields
            // `1..=10` for 10-bit `mant`), strip the implicit bit, and adjust the f32 exponent.
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let f32_exp = (127 - 14 - shift) << 23;
            return f32::from_bits(sign | f32_exp | (norm_mant << 13));
        }

        if exp == 0x1F {
            if mant == 0 {
                // Signed Infinity.
                return f32::from_bits(sign | 0x7F80_0000);
            }
            // Quiet NaN: force quiet bit (`0x0040_0000`) and shift 10-bit payload into top bits.
            return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
        }

        // Normal binary16: re-bias exponent (`+112`) and left-align 10-bit mantissa into 23 bits.
        let f32_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f32_exp | (mant << 13))
    }
}

impl From<F16> for f32 {
    #[inline]
    fn from(value: F16) -> Self {
        value.to_f32()
    }
}

impl From<f32> for F16 {
    #[inline]
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl PartialEq for F16 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_f32() == other.to_f32()
    }
}

impl PartialOrd for F16 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl fmt::Debug for F16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F16({:?})", self.to_f32())
    }
}

impl fmt::Display for F16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_all_65536_f16_bit_patterns_roundtrip_via_f32() {
        for bits in 0u16..=u16::MAX {
            let h = F16::from_bits(bits);
            let f = h.to_f32();
            let back = F16::from_f32(f);
            if h.is_nan() {
                assert!(f.is_nan(), "expected NaN for bits=0x{bits:04X}, got {f}");
                assert!(
                    back.is_nan(),
                    "expected roundtripped NaN for bits=0x{bits:04X}, got 0x{:04X}",
                    back.to_bits()
                );
            } else {
                assert_eq!(
                    back.to_bits(),
                    bits,
                    "roundtrip mismatch for bits=0x{bits:04X} (f32={f}, back=0x{:04X})",
                    back.to_bits()
                );
            }
        }
    }

    // Bit-exact IEEE-754 power-of-two helper avoids soft-float `powi` ULP drift under Miri.
    const fn pow2_f32(exp: i32) -> f32 {
        assert!(exp >= -126 && exp <= 127);
        f32::from_bits(((127 + exp) as u32) << 23)
    }

    #[test]
    fn special_values_and_exact_constants() {
        assert_eq!(F16::ZERO.to_f32().to_bits(), 0.0f32.to_bits());
        assert_eq!(F16::NEG_ZERO.to_f32().to_bits(), (-0.0f32).to_bits());
        assert_eq!(F16::ZERO, F16::NEG_ZERO);
        assert_eq!(F16::from_f32(-0.0).to_bits(), F16::NEG_ZERO.to_bits());
        assert_eq!(F16::ONE.to_f32(), 1.0);
        assert_eq!(F16::NEG_ONE.to_f32(), -1.0);
        assert_eq!(F16::MAX.to_f32(), 65504.0);
        assert_eq!(F16::MIN.to_f32(), -65504.0);
        assert_eq!(F16::MIN_POSITIVE.to_f32(), pow2_f32(-14));
        assert_eq!(F16::MIN_POSITIVE_SUBNORMAL.to_f32(), pow2_f32(-24));
        assert!(F16::INFINITY.to_f32().is_infinite());
        assert!(!F16::INFINITY.is_sign_negative());
        assert!(F16::NEG_INFINITY.to_f32().is_infinite());
        assert!(F16::NEG_INFINITY.is_sign_negative());
        assert!(F16::NAN.is_nan());
        assert_ne!(F16::NAN, F16::NAN);
    }

    #[test]
    fn round_to_nearest_ties_to_even_and_overflow_underflow() {
        // Exact tie between 1.0 (0x3C00, even) and 1.0 + 2^-10 (0x3C01, odd) -> rounds to even (0x3C00)
        assert_eq!(F16::from_f32(1.0 + pow2_f32(-11)).to_bits(), 0x3C00);
        // Slightly above tie -> rounds up to 0x3C01
        assert_eq!(
            F16::from_f32(1.0 + pow2_f32(-11) + pow2_f32(-23)).to_bits(),
            0x3C01
        );
        // Exact tie between 0x3C01 (odd) and 0x3C02 (even) -> rounds up to even (0x3C02)
        assert_eq!(
            F16::from_f32(1.0 + pow2_f32(-10) + pow2_f32(-11)).to_bits(),
            0x3C02
        );

        // Overflow boundary: max finite is 65504.0 (0x7BFF); 65519.0 rounds down to 65504.0,
        // while exact midpoint 65520.0 ties to even (0x7C00 = +inf).
        assert_eq!(F16::from_f32(65519.0).to_bits(), F16::MAX.to_bits());
        assert_eq!(F16::from_f32(65520.0).to_bits(), F16::INFINITY.to_bits());
        assert_eq!(
            F16::from_f32(-65520.0).to_bits(),
            F16::NEG_INFINITY.to_bits()
        );
        assert_eq!(F16::from_f32(1e20).to_bits(), F16::INFINITY.to_bits());

        // Subnormal underflow boundary: smallest subnormal is 2^-24.
        // Midpoint 2^-25 ties to even -> +0.0; slightly above 2^-25 rounds to 0x0001.
        assert_eq!(F16::from_f32(pow2_f32(-25)).to_bits(), 0x0000);
        assert_eq!(F16::from_f32(-pow2_f32(-25)).to_bits(), 0x8000);
        assert_eq!(
            F16::from_f32(pow2_f32(-25) * 1.001).to_bits(),
            F16::MIN_POSITIVE_SUBNORMAL.to_bits()
        );

        // Subnormal-to-normal carry boundary: largest subnormal is 0x03FF = (1023/1024)*2^-14.
        // Midpoint between 0x03FF (odd) and 0x0400 (even normal 2^-14) carries cleanly to 0x0400.
        let sub_normal_mid = (1023.5 / 1024.0) * pow2_f32(-14);
        assert_eq!(F16::from_f32(sub_normal_mid).to_bits(), 0x0400);

        // Signaling NaN in f32 becomes quiet NaN in F16 without turning into Infinity.
        let snan = f32::from_bits(0x7F80_0001);
        assert!(F16::from_f32(snan).is_nan());
    }
}
