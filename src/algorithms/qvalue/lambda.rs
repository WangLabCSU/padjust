use core::cmp::Ordering;

use crate::algorithms::benjamini_hochberg::benjamini_hochberg_sorted;
use crate::algorithms::scan::min_non_nan;
use crate::numeric::compare::cmp_prod_usize;
use crate::numeric::exact::{round_big_ratio, round_ratio_u128};
use crate::numeric::rounding::decompose_pos;
use crate::numeric::scale::{
    is_large_usize, scale_f64_by_two_float_ziv, scale_f64_by_two_float_ziv_lifted, scale_ratio_u64,
    scale_two_float_ziv, usize_to_f64,
};
use crate::numeric::subnormal::{
    lift_subnormal, lifted_upper_bound_scaled, prefix_len as subnormal_prefix_len, upper_bound,
};
use crate::numeric::{BigUint, RoundTarget, TwoFloat};

/// Threshold `2^-185` below which `1 / (1 - lambda)` shifts any `(p * w) / rank`
/// by less than the minimum possible nonzero distance from an `f64` midpoint.
const TINY_LAMBDA_THRESHOLD: f64 = f64::from_bits(((1023 - 185) as u64) << 52);

pub(super) fn qvalue_at_lambda<R: RoundTarget>(
    sorted: &mut [f64],
    n: usize,
    w: usize,
    lambda: f64,
) {
    // Fallback to BH when w == 0 or exact `w / (n * (1 - lambda)) >= 1` (`lambda * n >= n - w`).
    if w == 0 || cmp_prod_usize(lambda, n, 1.0, n - w) != Ordering::Less {
        return benjamini_hochberg_sorted::<R>(sorted, n);
    }

    let one_minus_l = TwoFloat::new_sub(1.0, lambda);
    let cap = qvalue_lambda_scale::<R>(1.0, w, n, lambda, one_minus_l);

    if lambda >= f64::EPSILON / 4.0 && !is_large_usize(w.max(sorted.len())) {
        qvalue_at_lambda_fast::<R>(sorted, w, lambda, one_minus_l, cap);
    } else {
        qvalue_at_lambda_slow::<R>(sorted, w, lambda, one_minus_l, cap);
    }
}

#[inline(never)]
fn qvalue_at_lambda_fast<R: RoundTarget>(
    sorted: &mut [f64],
    w: usize,
    lambda: f64,
    one_minus_l: TwoFloat,
    cap: f64,
) {
    let w_f64 = usize_to_f64::<false>(w);
    let oml_hi = one_minus_l.hi();
    let lp = sorted.len();
    let sub_end = subnormal_prefix_len(sorted);
    let mut running_min = cap;
    let mut bound = upper_bound(running_min * oml_hi);

    for (step, slot) in sorted[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p = *slot;
            let rank_f = usize_to_f64::<false>(rank);
            if p * w_f64 <= bound * rank_f {
                let candidate =
                    scale_f64_by_two_float_ziv::<R>(p, w_f64, one_minus_l * rank_f, 64.0)
                        .unwrap_or_else(|| qvalue_lambda_exact::<R>(p, w, rank, lambda));
                running_min = min_non_nan(running_min, candidate);
                bound = upper_bound(running_min * oml_hi);
            }
        }
        *slot = running_min;
    }

    if sub_end > 0 {
        qvalue_at_lambda_subnormal::<R>(
            &mut sorted[..sub_end],
            w,
            w_f64,
            lambda,
            one_minus_l,
            running_min,
        );
    }
}

#[cold]
#[inline(never)]
fn qvalue_at_lambda_subnormal<R: RoundTarget>(
    sorted: &mut [f64],
    w: usize,
    w_f64: f64,
    lambda: f64,
    one_minus_l: TwoFloat,
    mut running_min: f64,
) {
    let oml_hi = one_minus_l.hi();
    let mut bound_lifted = lifted_upper_bound_scaled(running_min, oml_hi);
    let len = sorted.len();

    for (step, slot) in sorted.iter_mut().rev().enumerate() {
        let p = *slot;
        if p == 0.0 {
            // `sorted` is ascending, so all remaining entries are already `±0.0`;
            // stopping here preserves each zero's original sign bit.
            break;
        }
        if running_min > 0.0_f64 {
            let rank = len - step;
            let p_lifted = lift_subnormal(p);
            let rank_f = usize_to_f64::<false>(rank);
            if p_lifted * w_f64 <= bound_lifted * rank_f {
                let candidate = scale_f64_by_two_float_ziv_lifted::<R>(
                    p_lifted,
                    w_f64,
                    one_minus_l * rank_f,
                    64.0,
                )
                .unwrap_or_else(|| qvalue_lambda_exact::<R>(p, w, rank, lambda));
                running_min = min_non_nan(running_min, candidate);
                bound_lifted = lifted_upper_bound_scaled(running_min, oml_hi);
            }
        }
        *slot = running_min;
    }
}

#[cold]
#[inline(never)]
fn qvalue_at_lambda_slow<R: RoundTarget>(
    sorted: &mut [f64],
    w: usize,
    lambda: f64,
    one_minus_l: TwoFloat,
    cap: f64,
) {
    let wf = w as f64;
    let oml_hi = one_minus_l.hi();
    let lp = sorted.len();
    let mut running_min = cap;
    let mut bound = upper_bound(running_min * oml_hi);

    for (step, slot) in sorted.iter_mut().rev().enumerate() {
        let p = *slot;
        if p == 0.0 {
            // `sorted` is ascending, so all remaining entries are already `±0.0`;
            // stopping here preserves each zero's original sign bit.
            break;
        }
        if running_min > 0.0_f64 {
            let rank = lp - step;
            if p * wf <= bound * (rank as f64) {
                let candidate = qvalue_lambda_scale::<R>(p, w, rank, lambda, one_minus_l);
                running_min = min_non_nan(running_min, candidate);
                bound = upper_bound(running_min * oml_hi);
            }
        }
        *slot = running_min;
    }
}

/// Exact IEEE 754 rounding of `(p * w) / (den_rank * (1 - lambda))` for `0 <= lambda < 1`.
#[inline]
fn qvalue_lambda_scale<R: RoundTarget>(
    p: f64,
    w: usize,
    den_rank: usize,
    lambda: f64,
    one_minus_l: TwoFloat,
) -> f64 {
    if p == 0.0 {
        return p;
    }
    if lambda == 0.0 {
        return if is_large_usize(w.max(den_rank)) {
            scale_ratio_u64::<true, R>(p, w, den_rank)
        } else {
            scale_ratio_u64::<false, R>(p, w, den_rank)
        };
    }
    if lambda >= f64::EPSILON / 4.0 && !is_large_usize(w.max(den_rank)) {
        let w_tf = TwoFloat::from(usize_to_f64::<false>(w));
        let denom = one_minus_l * usize_to_f64::<false>(den_rank);
        if let Some(val) = scale_two_float_ziv::<R>(p, w_tf, denom, 64.0) {
            return val;
        }
    }
    qvalue_lambda_exact::<R>(p, w, den_rank, lambda)
}

#[cold]
#[inline(never)]
fn qvalue_lambda_exact<R: RoundTarget>(p: f64, w: usize, den_rank: usize, lambda: f64) -> f64 {
    let (mp, ep) = decompose_pos(p);
    let pw = u128::from(mp) * (w as u128);
    if lambda < TINY_LAMBDA_THRESHOLD {
        return round_ratio_u128(pw, den_rank as u64, ep, R::TIE_UP);
    }
    let (ml, el) = decompose_pos(lambda);
    let one_minus_l_num = BigUint::from_u64(1)
        .shl_bits(el.unsigned_abs() as usize)
        .sub(&BigUint::from_u64(ml));
    let num = BigUint::from_u128(pw);
    let den = one_minus_l_num.mul_u64(den_rank as u64);
    round_big_ratio(&num, &den, ep - el, R::TIE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;

    #[test]
    fn qvalue_at_lambda_estimates_pi0_from_tail_fraction() {
        let mut sorted = [0.01_f64, 0.02, 0.06, 0.8];
        qvalue_at_lambda::<RoundF64>(&mut sorted, 4, 1, 0.5);
        for (g, w) in sorted.iter().zip([0.02, 0.02, 0.04, 0.4]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_at_lambda_zero_preserves_exact_bh_values() {
        let mut sorted = [0.001_f64, 0.01, 0.04, 0.05, 0.2];
        qvalue_at_lambda::<RoundF64>(&mut sorted, 5, 5, 0.0);
        for (g, w) in sorted.iter().zip([0.005, 0.025, 0.0625, 0.0625, 0.2]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_at_lambda_falls_back_to_bh_when_tail_count_is_zero() {
        let mut sorted = [0.05_f64; 3];
        qvalue_at_lambda::<RoundF64>(&mut sorted, 3, 0, 0.5);
        assert_eq!(sorted.map(f64::to_bits), [0.05_f64.to_bits(); 3]);
    }

    #[test]
    fn qvalue_at_lambda_breaks_tiny_lambda_midpoint_upward() {
        // `3 * p_mid / 2` lands at an exact midpoint with even lower neighbor,
        // while `1 / (1 - 1e-300) > 1` pushes the exact value strictly above it.
        let p_mid = f64::from_bits(0x3f80_0000_0000_0003);
        let mut sorted = [0.0, p_mid, 0.5, 0.5];
        qvalue_at_lambda::<RoundF64>(&mut sorted, 4, 3, 1e-300);
        let base_mid = (3.0 * p_mid) / 2.0;
        assert_eq!(sorted[1].to_bits(), base_mid.to_bits() + 1);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn qvalue_at_lambda_keeps_low_bits_for_large_tail_count() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 1;
        let p = 0.05_f64 * f64::EPSILON / 2.0;
        let mut sorted = [p];
        qvalue_at_lambda::<RoundF64>(&mut sorted, n + 1, n, f64::EPSILON / 8.0);
        assert_eq!(sorted[0].to_bits(), 0.05_f64.to_bits() + 1);
    }

    #[test]
    fn qvalue_at_lambda_fast_preserves_mixed_signed_zero_bits() {
        // `w = 1, n = 4, lambda = 0.5` => `pi0 = 0.5`; rank 4: `0.75 * 2 / 4 = 0.375`, rank 3: `0.375 * 2 / 3 = 0.25`.
        let mut sorted = [0.0_f64, -0.0, 0.375, 0.75];
        qvalue_at_lambda::<RoundF64>(&mut sorted, 4, 1, 0.5);
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.0_f64, -0.0, 0.25, 0.375].map(f64::to_bits)
        );
    }

    #[test]
    fn qvalue_at_lambda_slow_preserves_mixed_signed_zero_bits() {
        // `lambda = 0.0` takes `qvalue_at_lambda_slow`; `w = 2, n = 4` => `pi0 = 0.5`.
        let mut sorted = [0.0_f64, -0.0, 0.375, 0.75];
        qvalue_at_lambda::<RoundF64>(&mut sorted, 4, 2, 0.0);
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.0_f64, -0.0, 0.25, 0.375].map(f64::to_bits)
        );
    }
}
