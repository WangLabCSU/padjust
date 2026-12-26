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

pub(crate) use benjamini_hochberg::benjamini_hochberg;
pub(crate) use benjamini_yekutieli::benjamini_yekutieli;
pub(crate) use bonferroni::{bonferroni, bonferroni_iter};
pub(crate) use hochberg::hochberg;
pub(crate) use holm::holm;
pub(crate) use holm_sidak::holm_sidak;
pub(crate) use hommel::hommel;
pub(crate) use none::{none, none_iter};
pub use qvalue::Pi0;
pub(crate) use qvalue::qvalue;
pub(crate) use sidak::{sidak, sidak_iter};
pub(crate) use two_stage::{two_stage_bh, two_stage_bky};

use crate::exact::{TieBreak, round_mul_div_u64, round_mul_usize};
use crate::fma::fma;
use crate::two_float::TwoFloat;

/// Lower threshold above which `TwoFloat` intermediates and `EPSILON^2` Ziv
/// margins stay strictly normal (`2^-900`, so `q * EPSILON^2 >= 2^-1004 >> MIN_POSITIVE`).
pub(super) const NORMAL_SAFE: f64 = f64::from_bits(((1023 - 900) as u64) << 52);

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

/// Exact IEEE 754 rounding of `(x * num) / den` for non-negative finite `x`,
/// `num >= 1`, `den >= 1`.
///
/// Uses a fast `TwoFloat` Ziv enclosure in the normal range and falls back to
/// exact `u128` rational rounding on midpoints, large counts (`> 2^53`), or
/// tiny values.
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
        let q = prod_hi / df;
        if prod_hi >= NORMAL_SAFE && q >= NORMAL_SAFE {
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
    scale_ratio_u64_exact(x, num, den)
}

#[cold]
fn scale_ratio_u64_exact(x: f64, num: usize, den: usize) -> f64 {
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
    let q = prod_hi / denominator;
    if prod_hi >= NORMAL_SAFE && (NORMAL_SAFE..1e200).contains(&q) && denominator < 1e200 {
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
    let q = prod_hi / denominator.hi();
    if prod_hi >= NORMAL_SAFE && (NORMAL_SAFE..1e200).contains(&q) && denominator.hi() < 1e200 {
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
    let q = prod_hi / denominator.hi();
    if prod_hi >= NORMAL_SAFE && (NORMAL_SAFE..1e200).contains(&q) && denominator.hi() < 1e200 {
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
    }
    None
}
