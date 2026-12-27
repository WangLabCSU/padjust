use super::exact::{round_mul_div_u64, round_mul_usize};
use super::fma::fma;
use super::rounding::RoundTarget;
use super::subnormal::{INV_TINY_LIFT, MIN_NORMAL_LIFTED, NORMAL_SAFE, lift_by_tiny};
use super::two_float::TwoFloat;

/// Above `2^53`, adjacent `usize` values can round to the same `f64`.
#[inline]
pub(crate) fn is_large_usize(n: usize) -> bool {
    n as u128 > 1 << f64::MANTISSA_DIGITS
}

/// Converts a `usize` count into `f64`, using a signed `i64` cast when
/// `LARGE == false` (`count <= 2^53`) for single-instruction SSE2 conversion.
#[inline]
pub(crate) fn usize_to_f64<const LARGE: bool>(count: usize) -> f64 {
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

/// Exact IEEE 754 rounding of `x * count` for non-negative finite `x` under `R`.
#[inline]
pub(crate) fn mul_usize_exact<const LARGE: bool, R: RoundTarget>(x: f64, count: usize) -> f64 {
    if LARGE {
        round_mul_usize(x, count, R::TIE)
    } else {
        x * usize_to_f64::<false>(count)
    }
}

/// Shared Ziv `(q, corr)` residual computation for `(x * (num_hi + num_lo)) / (den_hi + den_lo)`.
/// Compile-time `HAS_NUM_LO` and `HAS_DEN_LO` eliminate unused low-order terms.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-core residual builder specialized per caller at compile time"
)]
fn ratio_ziv_terms<const HAS_NUM_LO: bool, const HAS_DEN_LO: bool>(
    x: f64,
    num_hi: f64,
    num_lo: f64,
    den_hi: f64,
    den_lo: f64,
) -> Option<(f64, f64)> {
    let prod_hi = x * num_hi;
    if prod_hi < NORMAL_SAFE || den_hi >= 1e200 {
        return None;
    }
    let q = prod_hi / den_hi;
    if !(NORMAL_SAFE..1e200).contains(&q) {
        return None;
    }
    let product = TwoFloat::new_mul_with_fma(x, num_hi);
    let rem = fma(-q, den_hi, product.hi())
        .and_then(|high_rem| {
            let mut low = product.lo();
            if HAS_NUM_LO {
                low = fma(x, num_lo, low)?;
            }
            if HAS_DEN_LO {
                low = fma(-q, den_lo, low)?;
            }
            Some(high_rem + low)
        })
        .unwrap_or_else(|| {
            let back = TwoFloat::new_mul(q, den_hi);
            let mut low = product.lo();
            if HAS_NUM_LO {
                low += x * num_lo;
            }
            if HAS_DEN_LO {
                low -= q * den_lo;
            }
            (product.hi() - back.hi()) - back.lo() + low
        });
    Some((q, rem / den_hi))
}

/// Completes a Ziv enclosure in `TINY_LIFT`-scaled space (`y_lifted = y * 2^768`),
/// returning `Some(rounded)` for both normal and subnormal outputs.
#[inline]
fn finish_lifted_ziv<R: RoundTarget>(q: f64, corr: f64, margin: f64) -> Option<f64> {
    if q >= MIN_NORMAL_LIFTED {
        let safe_margin = margin + R::enclose_pad(q);
        let lo = q + (corr - safe_margin);
        let hi = q + (corr + safe_margin);
        if lo >= MIN_NORMAL_LIFTED {
            return R::ziv_accept(lo * INV_TINY_LIFT, hi * INV_TINY_LIFT);
        }
        return None;
    }

    let t_hi = MIN_NORMAL_LIFTED + q;
    let t_lo = q - (t_hi - MIN_NORMAL_LIFTED);
    let delta = t_lo + corr;
    let sub_margin = margin + MIN_NORMAL_LIFTED * (64.0 * f64::EPSILON * f64::EPSILON);
    let r_lo = t_hi + (delta - sub_margin);
    let r_hi = t_hi + (delta + sub_margin);
    if (MIN_NORMAL_LIFTED..2.0 * MIN_NORMAL_LIFTED).contains(&r_lo)
        && (MIN_NORMAL_LIFTED..2.0 * MIN_NORMAL_LIFTED).contains(&r_hi)
    {
        let lo = f64::from_bits(r_lo.to_bits() - MIN_NORMAL_LIFTED.to_bits());
        let hi = f64::from_bits(r_hi.to_bits() - MIN_NORMAL_LIFTED.to_bits());
        return R::ziv_accept(lo, hi);
    }
    None
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop Ziv enclosure wrapper specialized on HAS_NUM_LO/HAS_DEN_LO"
)]
fn scale_ziv_core<const HAS_NUM_LO: bool, const HAS_DEN_LO: bool, R: RoundTarget>(
    x: f64,
    num_hi: f64,
    num_lo: f64,
    den_hi: f64,
    den_lo: f64,
    margin_factor: f64,
) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    if let Some((q, corr)) =
        ratio_ziv_terms::<HAS_NUM_LO, HAS_DEN_LO>(x, num_hi, num_lo, den_hi, den_lo)
    {
        let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
        return R::ziv_enclose(q, corr, margin);
    }
    scale_ziv_tiny::<HAS_NUM_LO, HAS_DEN_LO, R>(x, num_hi, num_lo, den_hi, den_lo, margin_factor)
}

#[cold]
#[inline(never)]
fn scale_ziv_tiny<const HAS_NUM_LO: bool, const HAS_DEN_LO: bool, R: RoundTarget>(
    x: f64,
    num_hi: f64,
    num_lo: f64,
    den_hi: f64,
    den_lo: f64,
    margin_factor: f64,
) -> Option<f64> {
    scale_ziv_lifted_core::<HAS_NUM_LO, HAS_DEN_LO, R>(
        lift_by_tiny(x),
        num_hi,
        num_lo,
        den_hi,
        den_lo,
        margin_factor,
    )
}

#[inline]
fn scale_ziv_lifted_core<const HAS_NUM_LO: bool, const HAS_DEN_LO: bool, R: RoundTarget>(
    x_lifted: f64,
    num_hi: f64,
    num_lo: f64,
    den_hi: f64,
    den_lo: f64,
    margin_factor: f64,
) -> Option<f64> {
    if x_lifted == 0.0 {
        return Some(0.0);
    }
    let (q, corr) =
        ratio_ziv_terms::<HAS_NUM_LO, HAS_DEN_LO>(x_lifted, num_hi, num_lo, den_hi, den_lo)?;
    let margin = q * (margin_factor * f64::EPSILON * f64::EPSILON);
    finish_lifted_ziv::<R>(q, corr, margin)
}

/// Exact IEEE 754 rounding of `(x * num) / den` for non-negative finite `x`,
/// `num >= 1`, `den >= 1` under target precision `R`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop scaling helper; inlining avoids register spills in BH/Hommel/TwoStage"
)]
pub(crate) fn scale_ratio_u64<const LARGE: bool, R: RoundTarget>(
    x: f64,
    num: usize,
    den: usize,
) -> f64 {
    if x == 0.0 || num == den {
        return x;
    }
    if !LARGE {
        if let Some(val) = ratio_ziv_terms::<false, false>(
            x,
            usize_to_f64::<false>(num),
            0.0,
            usize_to_f64::<false>(den),
            0.0,
        )
        .and_then(|(q, corr)| R::ziv_enclose(q, corr, q * (8.0 * f64::EPSILON * f64::EPSILON)))
        {
            return val;
        }
    }
    scale_ratio_u64_slow::<R>(x, num, den)
}

#[cold]
#[inline(never)]
fn scale_ratio_u64_slow<R: RoundTarget>(x: f64, num: usize, den: usize) -> f64 {
    round_mul_div_u64(x, num, den, R::TIE)
}

/// Fast Ziv enclosure for `(x * numerator) / denominator` (`TwoFloat / f64`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "thin wrapper forwarding to specialized Ziv core"
)]
pub(crate) fn scale_two_float_by_f64_ziv<R: RoundTarget>(
    x: f64,
    numerator: TwoFloat,
    denominator: f64,
    margin_factor: f64,
) -> Option<f64> {
    scale_ziv_core::<true, false, R>(
        x,
        numerator.hi(),
        numerator.lo(),
        denominator,
        0.0,
        margin_factor,
    )
}

/// Lifted Ziv enclosure for `(x_lifted * 2^-768 * numerator) / denominator` (`TwoFloat / f64`).
#[inline]
pub(crate) fn scale_two_float_by_f64_ziv_lifted<R: RoundTarget>(
    x_lifted: f64,
    numerator: TwoFloat,
    denominator: f64,
    margin_factor: f64,
) -> Option<f64> {
    scale_ziv_lifted_core::<true, false, R>(
        x_lifted,
        numerator.hi(),
        numerator.lo(),
        denominator,
        0.0,
        margin_factor,
    )
}

/// Fast Ziv enclosure for `(x * numerator) / denominator` (`f64 / TwoFloat`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "thin wrapper forwarding to specialized Ziv core"
)]
pub(crate) fn scale_f64_by_two_float_ziv<R: RoundTarget>(
    x: f64,
    numerator: f64,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    scale_ziv_core::<false, true, R>(
        x,
        numerator,
        0.0,
        denominator.hi(),
        denominator.lo(),
        margin_factor,
    )
}

/// Lifted Ziv enclosure for `(x_lifted * 2^-768 * numerator) / denominator` (`f64 / TwoFloat`).
#[inline]
pub(crate) fn scale_f64_by_two_float_ziv_lifted<R: RoundTarget>(
    x_lifted: f64,
    numerator: f64,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    scale_ziv_lifted_core::<false, true, R>(
        x_lifted,
        numerator,
        0.0,
        denominator.hi(),
        denominator.lo(),
        margin_factor,
    )
}

/// Fast Ziv enclosure for `(x * numerator) / denominator` (`TwoFloat / TwoFloat`).
#[inline]
pub(crate) fn scale_two_float_ziv<R: RoundTarget>(
    x: f64,
    numerator: TwoFloat,
    denominator: TwoFloat,
    margin_factor: f64,
) -> Option<f64> {
    scale_ziv_core::<true, true, R>(
        x,
        numerator.hi(),
        numerator.lo(),
        denominator.hi(),
        denominator.lo(),
        margin_factor,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;
    use crate::numeric::rounding::TieBreak;
    use crate::numeric::subnormal::TINY_LIFT;

    #[test]
    fn lifted_ziv_matches_exact_across_subnormal_and_min_positive_boundaries() {
        let cases: &[(u64, usize, usize)] = &[
            (1, 5, 2),
            (1, 7, 2),
            (1, 3, 2),
            (1, 100_000, 99_999),
            (3885, 66, 2),
            (f64::MIN_POSITIVE.to_bits() - 1, 3, 2),
            (f64::MIN_POSITIVE.to_bits() - 1, 2, 3),
            (f64::MIN_POSITIVE.to_bits() - 1, 100_001, 100_000),
            (f64::MIN_POSITIVE.to_bits(), 5, 3),
            (f64::MIN_POSITIVE.to_bits() + 1, 100_000, 100_001),
            (f64::MIN_POSITIVE.to_bits() + 2, 5, 3),
            (4.720_014e-308_f64.to_bits(), 85_927, 1),
            (1e-299_f64.to_bits(), 100_000, 7),
            (1e-305_f64.to_bits(), 100_000, 99_999),
        ];

        for &(bits, num, den) in cases {
            let x = f64::from_bits(bits);
            let exact = round_mul_div_u64(x, num, den, TieBreak::ToEven);
            assert_eq!(
                scale_ratio_u64::<false, RoundF64>(x, num, den).to_bits(),
                exact.to_bits()
            );
            if let Some(got) = scale_two_float_by_f64_ziv::<RoundF64>(
                x,
                TwoFloat::from(num as f64),
                den as f64,
                64.0,
            ) {
                assert_eq!(got.to_bits(), exact.to_bits());
            }
            if let Some(got) = scale_f64_by_two_float_ziv::<RoundF64>(
                x,
                num as f64,
                TwoFloat::from(den as f64),
                64.0,
            ) {
                assert_eq!(got.to_bits(), exact.to_bits());
            }
            if let Some(got) = scale_two_float_ziv::<RoundF64>(
                x,
                TwoFloat::from(num as f64),
                TwoFloat::from(den as f64),
                64.0,
            ) {
                assert_eq!(got.to_bits(), exact.to_bits());
            }
        }
    }

    #[test]
    fn lifted_ziv_rejects_boundary_above_min_positive_with_subnormal_q() {
        let q = f64::from_bits(MIN_NORMAL_LIFTED.to_bits() - 1);
        let ulp_sub = f64::from_bits(1) * TINY_LIFT;
        let corr = 1.25 * ulp_sub;
        let margin = q * (64.0 * f64::EPSILON * f64::EPSILON);
        assert_eq!(finish_lifted_ziv::<RoundF64>(q, corr, margin), None);
    }
}
