use crate::numeric::exact::round_mul_div_u64;
use crate::numeric::scale::{
    is_large_usize, scale_ratio_u64, scale_two_float_by_f64_ziv, scale_two_float_by_f64_ziv_lifted,
    scale_two_float_ziv, usize_to_f64,
};
use crate::numeric::subnormal::{lift_subnormal, lifted_upper_bound, prefix_len, upper_bound};
use crate::numeric::{RoundTarget, TwoFloat};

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

/// Reverse cumulative-minimum scan for `min(1.0, p * n / rank)` on ascending
/// sorted p-values (Benjamini–Hochberg and q-value unit-`pi0` fallback).
pub(super) fn cummin_ratio<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if is_large_usize(n) {
        crate::cold_path();
        cummin_ratio_impl::<true, R>(sorted, n);
    } else {
        cummin_ratio_impl::<false, R>(sorted, n);
    }
}

#[inline(never)]
fn cummin_ratio_impl<const LARGE: bool, R: RoundTarget>(sorted: &mut [f64], n: usize) {
    let nf = usize_to_f64::<LARGE>(n);
    let lp = sorted.len();
    let sub_end = prefix_len(sorted);
    let mut running_min = 1.0_f64;
    let mut bound = upper_bound(running_min);

    for (step, slot) in sorted[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p = *slot;
            if p * nf <= bound * usize_to_f64::<LARGE>(rank) {
                running_min = min_non_nan(running_min, scale_ratio_u64::<LARGE, R>(p, n, rank));
                bound = upper_bound(running_min);
            }
        }
        *slot = running_min;
    }
    if sub_end > 0 {
        cummin_ratio_subnormal::<LARGE, R>(&mut sorted[..sub_end], n, nf, running_min);
    }
}

#[cold]
#[inline(never)]
fn cummin_ratio_subnormal<const LARGE: bool, R: RoundTarget>(
    sorted: &mut [f64],
    n: usize,
    nf: f64,
    mut running_min: f64,
) {
    let mut bound_lifted = lifted_upper_bound(running_min);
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
            if p_lifted * nf <= bound_lifted * usize_to_f64::<LARGE>(rank) {
                running_min = min_non_nan(running_min, round_mul_div_u64(p, n, rank, R::TIE));
                bound_lifted = lifted_upper_bound(running_min);
            }
        }
        *slot = running_min;
    }
}

#[cold]
#[inline(never)]
fn call_exact_rank<F: FnMut(f64, usize) -> f64>(exact: &mut F, p: f64, rank: usize) -> f64 {
    exact(p, rank)
}

/// Shared reverse cumulative-minimum scan for `min(cap, p * scale / rank)`
/// where `scale` is a positive `TwoFloat` and `exact(p, rank)` is the cold
/// exact fallback used only when Ziv does not accept.
pub(super) fn cummin_two_float_ratio<R: RoundTarget, F: FnMut(f64, usize) -> f64>(
    sorted: &mut [f64],
    cap: f64,
    scale: TwoFloat,
    margin_factor: f64,
    mut exact: F,
) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if is_large_usize(sorted.len()) {
        crate::cold_path();
        cummin_two_float_impl::<true, R, F>(sorted, cap, scale, margin_factor, &mut exact);
    } else {
        cummin_two_float_impl::<false, R, F>(sorted, cap, scale, margin_factor, &mut exact);
    }
}

#[inline(never)]
fn cummin_two_float_impl<const LARGE: bool, R: RoundTarget, F: FnMut(f64, usize) -> f64>(
    sorted: &mut [f64],
    cap: f64,
    scale: TwoFloat,
    margin_factor: f64,
    exact: &mut F,
) {
    let scale_hi = scale.hi();
    let lp = sorted.len();
    let sub_end = prefix_len(sorted);
    let mut running_min = cap;
    let mut bound = upper_bound(running_min);

    for (step, slot) in sorted[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p = *slot;
            let rank_f = usize_to_f64::<LARGE>(rank);
            if p * scale_hi <= bound * rank_f {
                let approx = if LARGE {
                    scale_two_float_ziv::<R>(p, scale, TwoFloat::from(rank), margin_factor)
                } else {
                    scale_two_float_by_f64_ziv::<R>(p, scale, rank_f, margin_factor)
                };
                let candidate = approx.unwrap_or_else(|| call_exact_rank(exact, p, rank));
                running_min = min_non_nan(running_min, candidate);
                bound = upper_bound(running_min);
            }
        }
        *slot = running_min;
    }

    if sub_end > 0 {
        cummin_two_float_subnormal::<LARGE, R, F>(
            &mut sorted[..sub_end],
            running_min,
            scale,
            margin_factor,
            exact,
        );
    }
}

#[cold]
#[inline(never)]
fn cummin_two_float_subnormal<const LARGE: bool, R: RoundTarget, F: FnMut(f64, usize) -> f64>(
    sorted: &mut [f64],
    mut running_min: f64,
    scale: TwoFloat,
    margin_factor: f64,
    exact: &mut F,
) {
    let scale_hi = scale.hi();
    let mut bound_lifted = lifted_upper_bound(running_min);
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
            let rank_f = usize_to_f64::<LARGE>(rank);
            if p_lifted * scale_hi <= bound_lifted * rank_f {
                let approx = if LARGE {
                    scale_two_float_ziv::<R>(p, scale, TwoFloat::from(rank), margin_factor)
                } else {
                    scale_two_float_by_f64_ziv_lifted::<R>(p_lifted, scale, rank_f, margin_factor)
                };
                let candidate = approx.unwrap_or_else(|| call_exact_rank(exact, p, rank));
                running_min = min_non_nan(running_min, candidate);
                bound_lifted = lifted_upper_bound(running_min);
            }
        }
        *slot = running_min;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;

    #[test]
    fn cummin_ratio_applies_reverse_cumulative_minimum() {
        let mut sorted = [0.01_f64, 0.04, 0.05, 0.2];
        cummin_ratio::<RoundF64>(&mut sorted, 4);
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.04_f64, 2.0 / 30.0, 2.0 / 30.0, 0.2].map(f64::to_bits)
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn cummin_ratio_preserves_low_bits_for_large_n() {
        // `n = 2^53 + 3` rounds up to `2^53 + 4` in `f64`. With `p = 3 * 2^-55`,
        // exact `p * n = 0.75 + 9 * 2^-55` rounds to `0.75 + 2 ULP`, whereas
        // rounding `n` to `f64` first would give `0.75 + 3 ULP`.
        let n = (1_usize << f64::MANTISSA_DIGITS) + 3;
        let mut sorted = [0.75 * (f64::EPSILON / 2.0)];
        cummin_ratio::<RoundF64>(&mut sorted, n);
        assert_eq!(sorted[0].to_bits(), 0.75_f64.to_bits() + 2);
    }

    #[test]
    fn cummin_two_float_ratio_caps_and_applies_reverse_cumulative_minimum() {
        let mut sorted = [0.01_f64, 0.04, 0.5];
        cummin_two_float_ratio::<RoundF64, _>(
            &mut sorted,
            0.5,
            TwoFloat::from(2.0),
            64.0,
            |p, _| p,
        );
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.02_f64, 0.04, 1.0 / 3.0].map(f64::to_bits)
        );
    }

    #[test]
    fn cummin_ratio_preserves_mixed_signed_zero_bits() {
        let mut sorted = [0.0_f64, -0.0, 0.25];
        cummin_ratio::<RoundF64>(&mut sorted, 3);
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.0_f64, -0.0, 0.25].map(f64::to_bits)
        );
    }

    #[test]
    fn cummin_two_float_ratio_preserves_mixed_signed_zero_bits() {
        let mut sorted = [0.0_f64, -0.0, 0.25];
        cummin_two_float_ratio::<RoundF64, _>(
            &mut sorted,
            1.0,
            TwoFloat::from(3.0),
            64.0,
            |p, _| p,
        );
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.0_f64, -0.0, 0.25].map(f64::to_bits)
        );
    }
}
