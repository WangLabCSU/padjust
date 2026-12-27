mod benjamini_hochberg;
mod benjamini_yekutieli;
mod bonferroni;
mod hochberg;
mod holm;
mod holm_sidak;
mod hommel;
mod none;
mod qvalue;
mod sidak;
mod two_stage;

pub(crate) use benjamini_hochberg::{benjamini_hochberg, benjamini_hochberg_slice};
pub(crate) use benjamini_yekutieli::{benjamini_yekutieli, benjamini_yekutieli_slice};
pub(crate) use bonferroni::{bonferroni, bonferroni_iter};
pub(crate) use hochberg::{hochberg, hochberg_slice};
pub(crate) use holm::{holm, holm_slice};
pub(crate) use holm_sidak::{holm_sidak, holm_sidak_slice};
pub(crate) use hommel::{hommel, hommel_slice};
pub(crate) use none::{none, none_iter};
pub use qvalue::Pi0;
pub(crate) use qvalue::{qvalue, qvalue_slice};
pub(crate) use sidak::{sidak, sidak_iter};
pub(crate) use two_stage::{two_stage_bh, two_stage_bh_slice, two_stage_bky, two_stage_bky_slice};

use crate::exact::{TieBreak, round_mul_div_u64, round_mul_usize};
use crate::fma::fma;
use crate::two_float::TwoFloat;

/// Lower threshold above which `TwoFloat` intermediates and `EPSILON^2` Ziv
/// margins stay strictly normal (`2^-900`, so `q * EPSILON^2 >= 2^-1004 >> MIN_POSITIVE`).
pub(super) const NORMAL_SAFE: f64 = f64::from_bits(((1023 - 900) as u64) << 52);

/// Exact power-of-two lift (`2^768`) that scales every positive `f64` down to
/// the smallest subnormal (`2^-1074`) into strictly normal space (`>= 2^-306`)
/// without rounding error.
pub(super) const TINY_LIFT: f64 = f64::from_bits(((1023 + 768) as u64) << 52);
const INV_TINY_LIFT: f64 = f64::from_bits(((1023 - 768) as u64) << 52);
/// `f64::MIN_POSITIVE * TINY_LIFT` (`2^-254`): boundary between normal and
/// subnormal unlifted outputs.
const MIN_NORMAL_LIFTED: f64 = f64::from_bits(((1023 - 254) as u64) << 52);

/// Exact power-of-two lift `x * 2^768` for non-negative subnormal `f64`
/// (`0.0 <= x < f64::MIN_POSITIVE`) using integer bit-OR + normal subtraction,
/// completely avoiding x86 subnormal FP microcode assists.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "two-instruction subnormal lift used inside hot subnormal loops"
)]
pub(super) fn lift_subnormal(x: f64) -> f64 {
    f64::from_bits(MIN_NORMAL_LIFTED.to_bits() | x.abs().to_bits()) - MIN_NORMAL_LIFTED
}

/// Exact inverse of [`lift_subnormal`] (`y * 2^-768` for `y = lift_subnormal(x)`),
/// recovering the original subnormal `f64` with zero subnormal FP instructions.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "two-instruction inverse of lift_subnormal"
)]
pub(super) fn unlift_subnormal(y: f64) -> f64 {
    f64::from_bits((MIN_NORMAL_LIFTED + y).to_bits() - MIN_NORMAL_LIFTED.to_bits())
}

/// Exact power-of-two lift `x * 2^768` for any non-negative `f64`, avoiding
/// x86 subnormal FP assists when `x < f64::MIN_POSITIVE`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "small helper shared by lifted Ziv paths"
)]
pub(super) fn lift_by_tiny(x: f64) -> f64 {
    let bits = x.abs().to_bits();
    if bits < f64::MIN_POSITIVE.to_bits() {
        f64::from_bits(MIN_NORMAL_LIFTED.to_bits() | bits) - MIN_NORMAL_LIFTED
    } else {
        x * TINY_LIFT
    }
}

/// Returns the upper bound of `running_min * 2^768` in strictly normal lifted
/// space (never triggering subnormal FP assists).
#[inline]
pub(super) fn lifted_upper_bound(running_min: f64) -> f64 {
    if running_min >= f64::from_bits(((1023 - 256) as u64) << 52) {
        f64::INFINITY
    } else {
        upper_bound(lift_by_tiny(running_min))
    }
}

/// Returns the count of leading subnormal entries (`< f64::MIN_POSITIVE`) in
/// an ascending-sorted slice of non-negative validated p-values.
#[inline]
pub(super) fn subnormal_prefix_len(sorted: &[f64]) -> usize {
    if sorted.is_empty() || sorted[0] >= f64::MIN_POSITIVE {
        return 0;
    }
    if sorted[sorted.len() - 1] < f64::MIN_POSITIVE {
        return sorted.len();
    }
    sorted.partition_point(|&v| v < f64::MIN_POSITIVE)
}

// Branchless min/max/clamp helpers for inputs already guaranteed non-`NaN`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
pub(super) fn clamp_one(x: f64) -> f64 {
    if x < 1.0 { x } else { 1.0 }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
pub(super) fn min_non_nan(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
pub(super) fn max_non_nan(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Returns a value strictly above `x` (`8 * EPSILON` relative, plus 2 subnormal
/// steps) so cheap `f64` product filters never falsely skip a value `<= x`.
#[inline]
pub(super) fn upper_bound(x: f64) -> f64 {
    x * (1.0 + 8.0 * f64::EPSILON) + f64::from_bits(2)
}

/// Above `2^53`, adjacent `usize` values can round to the same `f64`.
#[inline]
pub(super) fn is_large_usize(n: usize) -> bool {
    n as u128 > 1 << f64::MANTISSA_DIGITS
}

/// Converts a `usize` count into `f64`, using a signed `i64` cast when
/// `LARGE == false` (`count <= 2^53`) for single-instruction SSE2 conversion.
#[inline]
pub(super) fn usize_to_f64<const LARGE: bool>(count: usize) -> f64 {
    if LARGE {
        count as f64
    } else {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "callers pass counts at most 2^53, which fit non-negatively in i64"
        )]
        {
            count as i64 as f64
        }
    }
}

/// Exact IEEE 754 rounding of `x * count` for non-negative finite `x`.
#[inline]
pub(super) fn mul_usize_exact<const LARGE: bool>(x: f64, count: usize) -> f64 {
    if LARGE {
        round_mul_usize(x, count, TieBreak::ToEven)
    } else {
        x * usize_to_f64::<false>(count)
    }
}

/// Completes a Ziv enclosure in `TINY_LIFT`-scaled space (`y_lifted = y * 2^768`),
/// returning `Some(RN(y))` for both normal (`>= MIN_POSITIVE`) and subnormal
/// (`< MIN_POSITIVE`) results with zero double rounding.
#[inline]
fn finish_lifted_ziv(q: f64, corr: f64, margin: f64) -> Option<f64> {
    if q >= MIN_NORMAL_LIFTED {
        let lo = q + (corr - margin);
        let hi = q + (corr + margin);
        if lo.to_bits() == hi.to_bits() && lo >= MIN_NORMAL_LIFTED {
            return Some(lo * INV_TINY_LIFT);
        }
        return None;
    }

    // Subnormal output (`0 < q < MIN_NORMAL_LIFTED`): adding `C = 2^-254` aligns
    // IEEE 754 rounding on `[C, 2*C)` with the exact subnormal grid `k * 2^-1074`
    // (preserving LSB parity for ties-to-even). `FastTwoSum(C, q)` is exact.
    let t_hi = MIN_NORMAL_LIFTED + q;
    let t_lo = q - (t_hi - MIN_NORMAL_LIFTED);
    let delta = t_lo + corr;
    let sub_margin = margin + MIN_NORMAL_LIFTED * (64.0 * f64::EPSILON * f64::EPSILON);
    let r_lo = t_hi + (delta - sub_margin);
    let r_hi = t_hi + (delta + sub_margin);
    if r_lo.to_bits() == r_hi.to_bits()
        && (MIN_NORMAL_LIFTED..2.0 * MIN_NORMAL_LIFTED).contains(&r_lo)
    {
        return Some(f64::from_bits(r_lo.to_bits() - MIN_NORMAL_LIFTED.to_bits()));
    }
    None
}

/// Exact IEEE 754 rounding of `(x * num) / den` for non-negative finite `x`,
/// `num >= 1`, `den >= 1`.
///
/// Uses a fast `TwoFloat` Ziv enclosure in the normal range and falls back to
/// exact `u128` rational rounding on tiny values, midpoints, or large counts
/// (`> 2^53`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop scaling helper; inlining avoids register spills in BH/Hommel/TwoStage"
)]
pub(super) fn scale_ratio_u64<const LARGE: bool>(x: f64, num: usize, den: usize) -> f64 {
    if x == 0.0 || num == den {
        return x;
    }
    if !LARGE {
        let nf = usize_to_f64::<false>(num);
        let df = usize_to_f64::<false>(den);
        let prod_hi = x * nf;
        if prod_hi >= NORMAL_SAFE {
            let q = prod_hi / df;
            if q >= NORMAL_SAFE {
                let product = TwoFloat::new_mul_with_fma(x, nf);
                let rem = fma(-q, df, product.hi()).map_or_else(
                    || {
                        let back = TwoFloat::new_mul(q, df);
                        (product.hi() - back.hi()) - back.lo() + product.lo()
                    },
                    |high_rem| high_rem + product.lo(),
                );
                let corr = rem / df;
                let margin = q * (8.0 * f64::EPSILON * f64::EPSILON);
                let lo = q + (corr - margin);
                let hi = q + (corr + margin);
                if lo.to_bits() == hi.to_bits() {
                    return lo;
                }
            }
        }
    }
    scale_ratio_u64_slow(x, num, den)
}

#[cold]
fn scale_ratio_u64_slow(x: f64, num: usize, den: usize) -> f64 {
    round_mul_div_u64(x, num, den, TieBreak::ToEven)
}

/// Fast Ziv enclosure for `(x * numerator) / denominator` where `numerator` is
/// a positive `TwoFloat` and `denominator` is a positive `f64` (no `denom.lo` term).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop scaling helper for BY and QValue"
)]
pub(super) fn scale_two_float_by_f64_ziv(
    x: f64,
    numerator: TwoFloat,
    denominator: f64,
    margin_factor: f64,
) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    let prod_hi = x * numerator.hi();
    if prod_hi >= NORMAL_SAFE {
        let q = prod_hi / denominator;
        if (NORMAL_SAFE..1e200).contains(&q) && denominator < 1e200 {
            let product = TwoFloat::new_mul_with_fma(x, numerator.hi());
            let rem = fma(-q, denominator, product.hi())
                .and_then(|high_rem| {
                    let low = fma(x, numerator.lo(), product.lo())?;
                    Some(high_rem + low)
                })
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denominator);
                    let low = product.lo() + x * numerator.lo();
                    (product.hi() - back.hi()) - back.lo() + low
                });
            let corr = rem / denominator;
            let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
            let lo = q + (corr - margin);
            let hi = q + (corr + margin);
            if lo.to_bits() == hi.to_bits() {
                return Some(lo);
            }
            return None;
        }
    }
    scale_two_float_by_f64_ziv_tiny(x, numerator, denominator, margin_factor)
}

#[cold]
fn scale_two_float_by_f64_ziv_tiny(
    x: f64,
    numerator: TwoFloat,
    denominator: f64,
    margin_factor: f64,
) -> Option<f64> {
    scale_two_float_by_f64_ziv_lifted(lift_by_tiny(x), numerator, denominator, margin_factor)
}

/// Evaluates `RN((x_lifted * 2^-768 * numerator) / denominator)` in lifted
/// normal space (`x_lifted = x * 2^768`) without subnormal FP assists.
#[inline]
pub(super) fn scale_two_float_by_f64_ziv_lifted(
    x_lifted: f64,
    numerator: TwoFloat,
    denominator: f64,
    margin_factor: f64,
) -> Option<f64> {
    if x_lifted == 0.0 {
        return Some(0.0);
    }
    let prod_hi = x_lifted * numerator.hi();
    if prod_hi >= NORMAL_SAFE && denominator < 1e200 {
        let q = prod_hi / denominator;
        if (NORMAL_SAFE..1e200).contains(&q) {
            let product = TwoFloat::new_mul_with_fma(x_lifted, numerator.hi());
            let rem = fma(-q, denominator, product.hi())
                .and_then(|high_rem| {
                    let low = fma(x_lifted, numerator.lo(), product.lo())?;
                    Some(high_rem + low)
                })
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denominator);
                    let low = product.lo() + x_lifted * numerator.lo();
                    (product.hi() - back.hi()) - back.lo() + low
                });
            let corr = rem / denominator;
            let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
            return finish_lifted_ziv(q, corr, margin);
        }
    }
    None
}

/// Fast Ziv enclosure for `(x * numerator) / denominator` where `numerator` is
/// an exact positive `f64` and `denominator` is a positive `TwoFloat`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop scaling helper for QValue(Lambda)"
)]
pub(super) fn scale_f64_by_two_float_ziv(
    x: f64,
    numerator: f64,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    let prod_hi = x * numerator;
    if prod_hi >= NORMAL_SAFE {
        let q = prod_hi / denominator.hi();
        if (NORMAL_SAFE..1e200).contains(&q) && denominator.hi() < 1e200 {
            let product = TwoFloat::new_mul_with_fma(x, numerator);
            let rem = fma(-q, denominator.hi(), product.hi())
                .and_then(|high_rem| {
                    let low = fma(-q, denominator.lo(), product.lo())?;
                    Some(high_rem + low)
                })
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denominator.hi());
                    let low = product.lo() - q * denominator.lo();
                    (product.hi() - back.hi()) - back.lo() + low
                });
            let corr = rem / denominator.hi();
            let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
            let lo = q + (corr - margin);
            let hi = q + (corr + margin);
            if lo.to_bits() == hi.to_bits() {
                return Some(lo);
            }
            return None;
        }
    }
    scale_f64_by_two_float_ziv_tiny(x, numerator, denominator, margin_factor)
}

#[cold]
fn scale_f64_by_two_float_ziv_tiny(
    x: f64,
    numerator: f64,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    let x_lifted = lift_by_tiny(x);
    let prod_hi = x_lifted * numerator;
    if prod_hi >= NORMAL_SAFE && denominator.hi() < 1e200 {
        let q = prod_hi / denominator.hi();
        if (NORMAL_SAFE..1e200).contains(&q) {
            let product = TwoFloat::new_mul_with_fma(x_lifted, numerator);
            let rem = fma(-q, denominator.hi(), product.hi())
                .and_then(|high_rem| {
                    let low = fma(-q, denominator.lo(), product.lo())?;
                    Some(high_rem + low)
                })
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denominator.hi());
                    let low = product.lo() - q * denominator.lo();
                    (product.hi() - back.hi()) - back.lo() + low
                });
            let corr = rem / denominator.hi();
            let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
            return finish_lifted_ziv(q, corr, margin);
        }
    }
    None
}

/// Fast Ziv enclosure for `(x * numerator) / denominator` where `numerator` and
/// `denominator` are positive `TwoFloat` values.
///
/// Returns `Some(rounded)` only when every intermediate stays strictly normal
/// and both ends of the interval `± margin_factor * EPSILON^2 * q` round to the
/// exact same `f64`. Callers must handle `None` with an exact cold path.
#[inline]
pub(super) fn scale_two_float_ziv(
    x: f64,
    numerator: TwoFloat,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    let prod_hi = x * numerator.hi();
    if prod_hi >= NORMAL_SAFE {
        let q = prod_hi / denominator.hi();
        if (NORMAL_SAFE..1e200).contains(&q) && denominator.hi() < 1e200 {
            let product = TwoFloat::new_mul_with_fma(x, numerator.hi());
            let rem = fma(-q, denominator.hi(), product.hi())
                .and_then(|high_rem| {
                    let mid = fma(x, numerator.lo(), product.lo())?;
                    let low = fma(-q, denominator.lo(), mid)?;
                    Some(high_rem + low)
                })
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denominator.hi());
                    let low = product.lo() + x * numerator.lo() - q * denominator.lo();
                    (product.hi() - back.hi()) - back.lo() + low
                });
            let corr = rem / denominator.hi();
            let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
            let lo = q + (corr - margin);
            let hi = q + (corr + margin);
            if lo.to_bits() == hi.to_bits() {
                return Some(lo);
            }
            return None;
        }
    }
    scale_two_float_ziv_tiny(x, numerator, denominator, margin_factor)
}

#[cold]
fn scale_two_float_ziv_tiny(
    x: f64,
    numerator: TwoFloat,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    let x_lifted = lift_by_tiny(x);
    let prod_hi = x_lifted * numerator.hi();
    if prod_hi >= NORMAL_SAFE && denominator.hi() < 1e200 {
        let q = prod_hi / denominator.hi();
        if (NORMAL_SAFE..1e200).contains(&q) {
            let product = TwoFloat::new_mul_with_fma(x_lifted, numerator.hi());
            let rem = fma(-q, denominator.hi(), product.hi())
                .and_then(|high_rem| {
                    let mid = fma(x_lifted, numerator.lo(), product.lo())?;
                    let low = fma(-q, denominator.lo(), mid)?;
                    Some(high_rem + low)
                })
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denominator.hi());
                    let low = product.lo() + x_lifted * numerator.lo() - q * denominator.lo();
                    (product.hi() - back.hi()) - back.lo() + low
                });
            let corr = rem / denominator.hi();
            let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
            return finish_lifted_ziv(q, corr, margin);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifted_ziv_matches_exact_across_subnormal_and_min_positive_boundaries() {
        let cases: &[(u64, usize, usize)] = &[
            // Smallest subnormal midpoints: 2.5 -> 2 (even), 3.5 -> 4 (even)
            (1, 5, 2),
            (1, 7, 2),
            (1, 3, 2),
            (1, 100_000, 99_999),
            (3885, 66, 2),
            // Right below, at, and above `f64::MIN_POSITIVE`
            (f64::MIN_POSITIVE.to_bits() - 1, 3, 2),
            (f64::MIN_POSITIVE.to_bits() - 1, 2, 3),
            (f64::MIN_POSITIVE.to_bits() - 1, 100_001, 100_000),
            (f64::MIN_POSITIVE.to_bits(), 5, 3),
            (f64::MIN_POSITIVE.to_bits() + 1, 100_000, 100_001),
            (f64::MIN_POSITIVE.to_bits() + 2, 5, 3),
            // Tiny normal (`< 2^-900`, like GWAS p-values)
            (4.720_014e-308_f64.to_bits(), 85_927, 1),
            (1e-299_f64.to_bits(), 100_000, 7),
            (1e-305_f64.to_bits(), 100_000, 99_999),
        ];

        for &(bits, num, den) in cases {
            let x = f64::from_bits(bits);
            let exact = round_mul_div_u64(x, num, den, TieBreak::ToEven);
            assert_eq!(
                scale_ratio_u64::<false>(x, num, den).to_bits(),
                exact.to_bits(),
                "scale_ratio_u64 bits={bits:#x} num={num} den={den}"
            );
            if let Some(got) =
                scale_two_float_by_f64_ziv(x, TwoFloat::from(num as f64), den as f64, 64.0)
            {
                assert_eq!(
                    got.to_bits(),
                    exact.to_bits(),
                    "scale_two_float_by_f64_ziv bits={bits:#x} num={num} den={den}"
                );
            }
            if let Some(got) =
                scale_f64_by_two_float_ziv(x, num as f64, TwoFloat::from(den as f64), 64.0)
            {
                assert_eq!(
                    got.to_bits(),
                    exact.to_bits(),
                    "scale_f64_by_two_float_ziv bits={bits:#x} num={num} den={den}"
                );
            }
            if let Some(got) = scale_two_float_ziv(
                x,
                TwoFloat::from(num as f64),
                TwoFloat::from(den as f64),
                64.0,
            ) {
                assert_eq!(
                    got.to_bits(),
                    exact.to_bits(),
                    "scale_two_float_ziv bits={bits:#x} num={num} den={den}"
                );
            }
        }
    }

    #[test]
    fn lifted_ziv_rejects_boundary_above_min_positive_with_subnormal_q() {
        // Construct `y_exact = MIN_POSITIVE + 0.75 * 2^-1074` (`RN = MIN_POSITIVE + 1 ULP`)
        // with `q = MIN_NORMAL_LIFTED - 2^-307` and `corr = +1.25 * 2^-306`.
        let q = f64::from_bits(MIN_NORMAL_LIFTED.to_bits() - 1);
        let ulp_sub = f64::from_bits(1) * TINY_LIFT;
        let corr = 1.25 * ulp_sub;
        let margin = q * (64.0 * f64::EPSILON * f64::EPSILON);
        assert_eq!(finish_lifted_ziv(q, corr, margin), None);
    }

    #[test]
    fn lift_and_unlift_subnormal_roundtrip_exactly() {
        for bits in [
            0_u64,
            1,
            2,
            3885,
            1_u64 << 25,
            f64::MIN_POSITIVE.to_bits() - 2,
            f64::MIN_POSITIVE.to_bits() - 1,
        ] {
            let x = f64::from_bits(bits);
            let lifted = lift_subnormal(x);
            assert_eq!(lifted.to_bits(), (x * TINY_LIFT).to_bits(), "bits={bits}");
            assert_eq!(unlift_subnormal(lifted).to_bits(), bits, "bits={bits}");
        }
        assert_eq!(lift_subnormal(-0.0).to_bits(), 0);
    }
}
