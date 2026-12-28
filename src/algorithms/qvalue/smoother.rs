use crate::algorithms::benjamini_hochberg::benjamini_hochberg_sorted;
use crate::algorithms::scan::{clamp_one, cummin_two_float_ratio, min_non_nan};
use crate::numeric::exact::round_big_ratio;
use crate::numeric::rounding::decompose_pos;
use crate::numeric::scale::scale_two_float_ziv;
use crate::numeric::{BigUint, RoundTarget, TwoFloat};

use super::grid::{GRID_LEN, GRID_ONE_MINUS_SCALED, GRID_SHIFT, INV_ONE_MINUS_LAMBDA, grid_counts};

/// Linear smoother weights evaluating R's
/// `predict(smooth.spline(seq(0.05, 0.95, 0.05), pi0, df = 3), x = 0.95)$y`.
/// Treated as exact `f64` input constants for subsequent arithmetic.
const SMOOTHER_WEIGHTS: [f64; GRID_LEN] = [
    -2.482_571_588_885_845_3e-3,
    -6.518_909_506_574_094e-3,
    -1.052_686_823_094_284_5e-2,
    -1.442_952_517_081_677e-2,
    -1.806_634_217_961_626_5e-2,
    -2.116_232_731_291_522_3e-2,
    -2.329_946_314_850_242e-2,
    -2.389_262_740_788_105e-2,
    -2.217_336_361_473_099e-2,
    -1.718_617_867_653_9e-2,
    -7.803_486_357_818_212e-3,
    7.233_220_941_485_174e-3,
    2.923_705_518_125_923_5e-2,
    5.945_435_836_702_709_5e-2,
    9.888_798_411_117_194e-2,
    1.480_555_524_115_715_3e-1,
    2.066_750_195_280_718_5e-1,
    2.732_738_571_700_622_5e-1,
    3.447_246_154_841_129e-1,
];

pub(super) fn qvalue_smoother<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    let counts = grid_counts(sorted, n);
    if counts[GRID_LEN - 1] == 0 {
        return benjamini_hochberg_sorted::<R>(sorted, n);
    }

    let mut pos_sum = TwoFloat::ZERO;
    let mut neg_sum = TwoFloat::ZERO;
    for j in 0..GRID_LEN {
        let term = SMOOTHER_WEIGHTS[j] * (TwoFloat::from(counts[j]) * INV_ONE_MINUS_LAMBDA[j]);
        if SMOOTHER_WEIGHTS[j].is_sign_negative() {
            neg_sum -= term;
        } else {
            pos_sum += term;
        }
    }
    let raw_scale = pos_sum - neg_sum;
    let sum_abs = pos_sum.hi() + neg_sum.hi();
    let abs_err = 128.0 * f64::EPSILON * f64::EPSILON * sum_abs;
    let n_tf = TwoFloat::from(n);

    if raw_scale.hi() + abs_err <= 0.0 || (raw_scale - n_tf).hi() - abs_err >= 0.0 {
        return benjamini_hochberg_sorted::<R>(sorted, n);
    }

    if raw_scale.hi() - abs_err <= 0.0
        || (raw_scale - n_tf).hi() + abs_err >= 0.0
        || abs_err > raw_scale.hi() * 1e-25_f64
    {
        qvalue_smoother_exact_loop::<R>(sorted, &counts, n);
        return;
    }

    let mut exact_cache: Option<Option<(BigUint, BigUint, i32)>> = None;
    let margin_factor = 128.0 * (sum_abs / raw_scale.hi()).max(1.0) + 64.0;
    let cap = scale_two_float_ziv::<R>(1.0, raw_scale, n_tf, margin_factor).unwrap_or_else(|| {
        let Some((num, den, exp)) = exact_cache
            .get_or_insert_with(|| smoother_exact_rational(&counts, n))
            .as_ref()
        else {
            return 1.0;
        };
        clamp_one(round_big_ratio(num, &den.mul_u64(n as u64), *exp, R::TIE))
    });

    cummin_two_float_ratio::<R, _>(
        sorted,
        clamp_one(cap),
        raw_scale,
        margin_factor,
        |p, rank| {
            let Some((num, den, exp)) = exact_cache
                .get_or_insert_with(|| smoother_exact_rational(&counts, n))
                .as_ref()
            else {
                return 1.0;
            };
            let (mp, ep) = decompose_pos(p);
            round_big_ratio(
                &num.mul_u64(mp),
                &den.mul_u64(rank as u64),
                *exp + ep,
                R::TIE,
            )
        },
    );
}

#[cold]
#[inline(never)]
fn qvalue_smoother_exact_loop<R: RoundTarget>(
    sorted: &mut [f64],
    counts: &[usize; GRID_LEN],
    n: usize,
) {
    let Some((num, den, exp)) = smoother_exact_rational(counts, n) else {
        return benjamini_hochberg_sorted::<R>(sorted, n);
    };
    let mut running_min = clamp_one(round_big_ratio(&num, &den.mul_u64(n as u64), exp, R::TIE));
    let lp = sorted.len();
    for (step, slot) in sorted.iter_mut().rev().enumerate() {
        let p = *slot;
        if p == 0.0 {
            // `sorted` is ascending, so all remaining entries are already `±0.0`;
            // stopping here preserves each zero's original sign bit.
            break;
        }
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let (mp, ep) = decompose_pos(p);
            let candidate = round_big_ratio(
                &num.mul_u64(mp),
                &den.mul_u64(rank as u64),
                exp + ep,
                R::TIE,
            );
            running_min = min_non_nan(running_min, clamp_one(candidate));
        }
        *slot = running_min;
    }
}

/// Computes the exact rational `(num, den, exp)` for `pi0_smoother * n = (num / den) * 2^exp`.
/// Returns `None` if the exact value is `<= 0` or `>= n` (both trigger BH fallback).
#[cold]
#[inline(never)]
fn smoother_exact_rational(
    counts: &[usize; GRID_LEN],
    n: usize,
) -> Option<(BigUint, BigUint, i32)> {
    let mut common_den = BigUint::from_u64(1);
    for &d in &GRID_ONE_MINUS_SCALED {
        common_den = common_den.mul_u64(d);
    }

    let mut min_exp = i32::MAX;
    let mut decomp = [(0_u64, 0_i32, false); GRID_LEN];
    for j in 0..GRID_LEN {
        let w = SMOOTHER_WEIGHTS[j];
        let (mw, ew) = decompose_pos(w.abs());
        let term_exp = ew + GRID_SHIFT;
        if term_exp < min_exp {
            min_exp = term_exp;
        }
        decomp[j] = (mw, term_exp, w.is_sign_negative());
    }

    let mut pos_num = BigUint::zero();
    let mut neg_num = BigUint::zero();
    for j in 0..GRID_LEN {
        let count = counts[j];
        if count == 0 {
            continue;
        }
        let (mw, term_exp, is_neg) = decomp[j];
        let (factor, rem) = common_den.div_rem_u64(GRID_ONE_MINUS_SCALED[j]);
        debug_assert_eq!(rem, 0, "D_j divides common_den");
        let term = factor
            .mul(&BigUint::from_u128(u128::from(mw) * (count as u128)))
            .shl_bits((term_exp - min_exp).unsigned_abs() as usize);
        if is_neg {
            neg_num = neg_num.add(&term);
        } else {
            pos_num = pos_num.add(&term);
        }
    }

    if pos_num <= neg_num {
        return None;
    }
    let total_num = pos_num.sub(&neg_num);
    let n_den = common_den.mul_u64(n as u64);

    let ge_n = if min_exp >= 0 {
        total_num.shl_bits(min_exp.unsigned_abs() as usize) >= n_den
    } else {
        total_num >= n_den.shl_bits(min_exp.unsigned_abs() as usize)
    };
    if ge_n {
        return None;
    }
    Some((total_num, common_den, min_exp))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;
    use crate::numeric::rounding::TieBreak;

    #[test]
    fn qvalue_smoother_matches_exact_rational_evaluation() {
        let mut sorted = [0.0_f64; 100];
        for (i, slot) in sorted[..40].iter_mut().enumerate() {
            *slot = 1e-4 * ((i + 1) as f64);
        }
        for (i, slot) in sorted[40..].iter_mut().enumerate() {
            *slot = ((i as f64) + 0.5) / 60.0;
        }
        sorted.sort_unstable_by_key(|s| s.abs().to_bits());

        let counts = grid_counts(&sorted, 100);
        let (num, den, exp) = smoother_exact_rational(&counts, 100).expect("valid smoother pi0");

        let mut expected = [0.0_f64; 100];
        let mut running_min = clamp_one(round_big_ratio(
            &num,
            &den.mul_u64(100),
            exp,
            TieBreak::ToEven,
        ));
        for i in (0..100).rev() {
            let (mp, ep) = decompose_pos(sorted[i]);
            let cand = round_big_ratio(
                &num.mul_u64(mp),
                &den.mul_u64((i + 1) as u64),
                exp + ep,
                TieBreak::ToEven,
            );
            running_min = running_min.min(cand);
            expected[i] = running_min;
        }

        let mut got = sorted;
        qvalue_smoother::<RoundF64>(&mut got, 100);
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "mismatch at rank {}", i + 1);
        }
    }

    #[test]
    fn qvalue_smoother_exact_loop_preserves_mixed_signed_zero_bits() {
        // `counts[k - 1] = 20 - k` with `n = 40` yields `pi0_smoother ≈ 0.5`,
        // so ranks 3–4 cap at `pi0_smoother` while leading `0.0` and `-0.0` keep their sign bits.
        let counts: [usize; super::super::grid::GRID_LEN] = core::array::from_fn(|j| 19 - j);
        let mut sorted = [0.0_f64, -0.0, 0.5, 0.9];
        qvalue_smoother_exact_loop::<RoundF64>(&mut sorted, &counts, 40);
        assert_eq!(sorted[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(sorted[1].to_bits(), (-0.0_f64).to_bits());
        assert!((sorted[2] - 0.5).abs() < 1e-12);
        assert_eq!(sorted[2].to_bits(), sorted[3].to_bits());
    }
}
