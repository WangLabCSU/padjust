use core::cmp::Ordering;

/// Rounding / tie-breaking rule for exact `f64` rounding primitives.
#[expect(
    clippy::enum_variant_names,
    reason = "ToEven* and ToOdd* pair IEEE 754 rounding modes with perturbation directions"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(unreachable_pub)] // Required to be `pub` by `RoundTarget`; Rust 1.85–1.86 warns `unreachable_pub`.
pub enum TieBreak {
    /// Standard IEEE 754 round-to-nearest-even.
    ToEven,
    /// `ToEven(base + eps)`: round-to-nearest with exact midpoints broken upward.
    ToEvenUp,
    /// `ToEven(base - eps)`: round-to-nearest with exact midpoints broken downward.
    ToEvenDown,
    /// IEEE 754 round-to-odd: exact `f64` values stay unchanged; inexact values
    /// round to the adjacent odd `f64` (guarantees single rounding to `f32`).
    ToOdd,
    /// `ToOdd(base + eps)`: round-to-odd for a value strictly above `base`.
    ToOddUp,
    /// `ToOdd(base - eps)`: round-to-odd for a value strictly below `base`.
    ToOddDown,
}

impl TieBreak {
    /// Applies the rounding rule to the floor `f64` bit pattern (`raw_floor_bits`)
    /// given whether the exact remainder is nonzero (`rem_nonzero`) and how it
    /// compares against half an ULP (`cmp_half`).
    #[inline]
    pub(super) fn apply(self, raw_floor_bits: u64, rem_nonzero: bool, cmp_half: Ordering) -> u64 {
        let q_odd = (raw_floor_bits & 1) != 0;
        match self {
            Self::ToEven => {
                let up = cmp_half == Ordering::Greater || (cmp_half == Ordering::Equal && q_odd);
                raw_floor_bits + u64::from(up)
            }
            Self::ToEvenUp => raw_floor_bits + u64::from(cmp_half != Ordering::Less),
            Self::ToEvenDown => raw_floor_bits + u64::from(cmp_half == Ordering::Greater),
            Self::ToOdd => {
                if rem_nonzero {
                    raw_floor_bits | 1
                } else {
                    raw_floor_bits
                }
            }
            Self::ToOddUp => raw_floor_bits | 1,
            Self::ToOddDown => {
                if rem_nonzero {
                    raw_floor_bits | 1
                } else if q_odd || raw_floor_bits == 0 {
                    raw_floor_bits
                } else {
                    raw_floor_bits - 1
                }
            }
        }
    }

    /// Result for a strictly positive value below `2^-1075`.
    #[inline]
    pub(super) fn underflow_pos(self) -> f64 {
        match self {
            Self::ToOdd | Self::ToOddUp | Self::ToOddDown => f64::from_bits(1),
            Self::ToEven | Self::ToEvenUp | Self::ToEvenDown => 0.0,
        }
    }
}

/// Compile-time target precision policy (`RoundF64` or `RoundF32`), eliminating
/// runtime precision branches across all adjustment algorithms.
#[allow(unreachable_pub)] // Required to be `pub` by `Sealed::Round`; Rust 1.85–1.86 warns `unreachable_pub`.
pub trait RoundTarget: Copy {
    /// Number of significand bits in the final IEEE 754 output format (`53` for `f64`, `24` for `f32`).
    const TARGET_MANTISSA_BITS: u32;
    const TIE: TieBreak;
    const TIE_UP: TieBreak;
    const TIE_DOWN: TieBreak;

    /// Returns true when `p * count` can exceed 53 bits and requires exact rounding.
    fn is_large_mul_usize(n: usize) -> bool;

    /// Extra outward-rounding margin needed so `f64` round-to-nearest addition
    /// cannot silently collapse onto a target-float midpoint (`0.0` for `f64`,
    /// `2 * f64::EPSILON * |hi| + f64::MIN_POSITIVE` for `f32`).
    fn enclose_pad(hi: f64) -> f64;

    /// Accepts a rigorous Ziv enclosure `[lo, hi]` (`lo <= exact <= hi`) when
    /// both endpoints round to the exact same target float.
    fn ziv_accept(lo: f64, hi: f64) -> Option<f64>;

    /// Certifies a symmetric Ziv enclosure `[hi + (corr - margin), hi + (corr + margin)]`.
    #[inline]
    fn ziv_enclose(hi: f64, corr: f64, margin: f64) -> Option<f64> {
        Self::ziv_enclose_asymmetric(hi, corr, margin, margin)
    }

    /// Certifies an asymmetric Ziv enclosure `[hi + (corr - neg_margin), hi + (corr + pos_margin)]`.
    #[inline]
    fn ziv_enclose_asymmetric(hi: f64, corr: f64, neg_margin: f64, pos_margin: f64) -> Option<f64> {
        let pad = Self::enclose_pad(hi);
        Self::ziv_accept(
            hi + (corr - (neg_margin + pad)),
            hi + (corr + (pos_margin + pad)),
        )
    }
}

/// Target rounding policy for `f64` outputs (`RN_f64`).
#[derive(Debug, Clone, Copy)]
pub struct RoundF64;

impl RoundTarget for RoundF64 {
    const TARGET_MANTISSA_BITS: u32 = f64::MANTISSA_DIGITS;
    const TIE: TieBreak = TieBreak::ToEven;
    const TIE_UP: TieBreak = TieBreak::ToEvenUp;
    const TIE_DOWN: TieBreak = TieBreak::ToEvenDown;

    #[inline]
    fn is_large_mul_usize(n: usize) -> bool {
        (n as u128) > (1_u128 << f64::MANTISSA_DIGITS)
    }

    #[inline]
    fn enclose_pad(_hi: f64) -> f64 {
        0.0
    }

    #[inline]
    fn ziv_accept(lo: f64, hi: f64) -> Option<f64> {
        (lo.to_bits() == hi.to_bits()).then_some(lo)
    }
}

/// Target rounding policy for `f32` outputs (`RTO_f64`, preventing double rounding).
#[derive(Debug, Clone, Copy)]
pub struct RoundF32;

impl RoundTarget for RoundF32 {
    const TARGET_MANTISSA_BITS: u32 = f32::MANTISSA_DIGITS;
    const TIE: TieBreak = TieBreak::ToOdd;
    const TIE_UP: TieBreak = TieBreak::ToOddUp;
    const TIE_DOWN: TieBreak = TieBreak::ToOddDown;

    #[inline]
    fn is_large_mul_usize(n: usize) -> bool {
        n >= (1_usize << (f64::MANTISSA_DIGITS - f32::MANTISSA_DIGITS))
    }

    #[inline]
    fn enclose_pad(hi: f64) -> f64 {
        2.0 * f64::EPSILON * hi.abs() + f64::MIN_POSITIVE
    }

    #[inline]
    fn ziv_accept(lo: f64, hi: f64) -> Option<f64> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "check whether both enclosure endpoints round to the same f32"
        )]
        let lo32 = lo as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "check whether both enclosure endpoints round to the same f32"
        )]
        let hi32 = hi as f32;
        (lo32.to_bits() == hi32.to_bits()).then_some(lo)
    }
}

/// Decomposes a positive finite `f64` into `(m, e)` such that `x == m * 2^e` exactly.
#[inline]
pub(crate) fn decompose_pos(x: f64) -> (u64, i32) {
    debug_assert!(
        x > 0.0 && x.is_finite(),
        "expected positive finite f64, got {x}"
    );
    let bits = x.to_bits();
    let raw_exp = (bits >> 52) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    if raw_exp == 0 {
        (frac, -1074)
    } else {
        ((1_u64 << 52) | frac, raw_exp - 1075)
    }
}

/// Encodes an IEEE 754 floor bit pattern from binary exponent `bin_exp` and
/// 53-bit normal (or 52-bit subnormal) significand `quot`.
#[inline]
pub(super) fn encode_raw_floor(bin_exp: i64, quot: u64) -> u64 {
    if bin_exp >= -1022 {
        #[expect(clippy::cast_sign_loss, reason = "bin_exp is in -1022..=1023")]
        {
            (((bin_exp + 1022) as u64) << 52) + quot
        }
    } else {
        quot
    }
}

#[inline]
pub(super) fn bit_len_u128(v: u128) -> i32 {
    #[expect(
        clippy::cast_possible_wrap,
        reason = "bit length of u128 is in 0..=128"
    )]
    {
        (u128::BITS - v.leading_zeros()) as i32
    }
}

#[inline]
pub(super) fn bit_len_u64(v: u64) -> i32 {
    #[expect(clippy::cast_possible_wrap, reason = "bit length of u64 is in 0..=64")]
    {
        (u64::BITS - v.leading_zeros()) as i32
    }
}
