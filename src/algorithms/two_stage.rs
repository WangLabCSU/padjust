use core::cmp::Ordering;

use crate::Float;
use crate::numeric::compare::cmp_prod_usize;
use crate::numeric::exact::{round_big_ratio, round_mul_div_u64, round_ratio_u128};
use crate::numeric::fma::fma;
use crate::numeric::rounding::decompose_pos;
use crate::numeric::scale::{is_large_usize, scale_ratio_u64, usize_to_f64};
use crate::numeric::subnormal::{
    LIFT_BOUND_MAX, NORMAL_SAFE, lift_by_tiny, lift_subnormal, lifted_upper_bound, upper_bound,
};
use crate::numeric::{BigUint, RoundTarget, TwoFloat};
use crate::pvalues::Sortable;

use super::scan::{clamp_one, max_non_nan, min_non_nan};

pub(crate) fn two_stage_bh<T: Float>(input: Sortable<'_, T>) {
    let n = input.n();
    input.with_sorted(|sorted| two_stage_impl::<false, T::Round>(sorted, n));
}

pub(crate) fn two_stage_bky<T: Float>(input: Sortable<'_, T>) {
    let n = input.n();
    input.with_sorted(|sorted| two_stage_impl::<true, T::Round>(sorted, n));
}

fn two_stage_impl<const BKY: bool, R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if is_large_usize(n) {
        crate::cold_path();
        two_stage_scale::<BKY, true, false, R>(sorted, n);
    } else if n == sorted.len() && sorted[sorted.len() - 1] < f64::MIN_POSITIVE {
        crate::cold_path();
        two_stage_scale::<BKY, false, true, R>(sorted, n);
    } else {
        two_stage_scale::<BKY, false, false, R>(sorted, n);
    }
}

struct TwoStageState {
    first_rank: usize,
    min_level: f64,
    lo_bound: f64,
    hi_bound: f64,
}

impl TwoStageState {
    #[inline]
    fn new<const BKY: bool, const SUBNORMAL: bool>(len: usize) -> Self {
        let min_level = 1.0_f64;
        let (lo_bound, hi_bound) = ratio_bounds::<BKY, SUBNORMAL>(min_level);
        Self {
            first_rank: len,
            min_level,
            lo_bound,
            hi_bound,
        }
    }

    #[inline]
    fn update_min<const BKY: bool, const SUBNORMAL: bool>(&mut self, candidate: f64) {
        self.min_level = min_non_nan(self.min_level, candidate);
        (self.lo_bound, self.hi_bound) = ratio_bounds::<BKY, SUBNORMAL>(self.min_level);
    }
}

/// Find the smallest significance level that rejects each hypothesis in
/// ascending `sorted`, capped at 1. `n` is the total number of tests.
///
/// The two-pointer loop only moves `first_rank` toward zero (`O(n)` after sort).
/// When `SUBNORMAL = true`, values are lifted by `2^768` to stay free of x86
/// subnormal FP assists.
#[inline(never)]
fn two_stage_scale<const BKY: bool, const LARGE: bool, const SUBNORMAL: bool, R: RoundTarget>(
    sorted: &mut [f64],
    n: usize,
) {
    let total_f = usize_to_f64::<LARGE>(n);
    let mut state = TwoStageState::new::<BKY, SUBNORMAL>(sorted.len());

    if !SUBNORMAL && n > sorted.len() {
        advance_two_stage::<BKY, LARGE, SUBNORMAL, R>(sorted, n, total_f, 1.0, n, &mut state);
    }

    for i in (0..sorted.len()).rev() {
        let p = sorted[i];
        if p == 0.0 {
            // `sorted` is ascending, so all remaining entries are already `±0.0`;
            // stopping here preserves each zero's original sign bit.
            break;
        }
        state.first_rank = state.first_rank.min(i);
        advance_two_stage::<BKY, LARGE, SUBNORMAL, R>(sorted, n, total_f, p, i + 1, &mut state);
        sorted[i] = state.min_level;
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inner step shared by padding and main loop; specialized on LARGE and SUBNORMAL"
)]
fn advance_two_stage<const BKY: bool, const LARGE: bool, const SUBNORMAL: bool, R: RoundTarget>(
    sorted: &[f64],
    n: usize,
    total_f: f64,
    p: f64,
    rank: usize,
    state: &mut TwoStageState,
) {
    let p_work = if SUBNORMAL { lift_subnormal(p) } else { p };
    let rank_f = usize_to_f64::<LARGE>(rank);
    let mut count = n - state.first_rank;
    let mut s_num = p_work * usize_to_f64::<LARGE>(count);
    while s_num <= state.hi_bound * rank_f {
        while state.first_rank > 0 && s_num < state.lo_bound * rank_f {
            let first_p = sorted[state.first_rank - 1];
            let f_work = if SUBNORMAL {
                lift_subnormal(first_p)
            } else {
                first_p
            };
            if f_work * total_f <= state.hi_bound * usize_to_f64::<LARGE>(state.first_rank) {
                break;
            }
            state.first_rank -= 1;
            count = n - state.first_rank;
            s_num = p_work * usize_to_f64::<LARGE>(count);
        }
        if s_num > state.hi_bound * rank_f {
            break;
        }
        if state.first_rank == 0 {
            let second = eval_stage::<BKY, LARGE, SUBNORMAL, R>(p, count, rank);
            state.update_min::<BKY, SUBNORMAL>(second);
            break;
        }

        let first_p = sorted[state.first_rank - 1];
        let fr_f = usize_to_f64::<LARGE>(state.first_rank);
        let f_work = if SUBNORMAL {
            lift_subnormal(first_p)
        } else {
            first_p
        };
        let f_num = f_work * total_f;
        if first_p == 0.0 {
            let second = eval_stage::<BKY, LARGE, SUBNORMAL, R>(p, count, rank);
            state.update_min::<BKY, SUBNORMAL>(second);
            break;
        }
        if !LARGE && (SUBNORMAL || (s_num >= NORMAL_SAFE && f_num >= NORMAL_SAFE)) {
            let lhs = f_num * rank_f;
            let rhs = s_num * fr_f;
            if lhs < rhs * (1.0 - 8.0 * f64::EPSILON) && (SUBNORMAL || rhs < 1e300) {
                let second = eval_stage::<BKY, LARGE, SUBNORMAL, R>(p, count, rank);
                state.update_min::<BKY, SUBNORMAL>(second);
                break;
            }
            if lhs > rhs * (1.0 + 8.0 * f64::EPSILON)
                && (SUBNORMAL || lhs < 1e300)
                && s_num < state.lo_bound * rank_f
            {
                if f_num <= state.hi_bound * fr_f {
                    let first =
                        eval_stage::<BKY, LARGE, SUBNORMAL, R>(first_p, n, state.first_rank);
                    state.update_min::<BKY, SUBNORMAL>(first);
                }
                state.first_rank -= 1;
                count = n - state.first_rank;
                s_num = p_work * usize_to_f64::<LARGE>(count);
                continue;
            }
        }

        let second = eval_stage::<BKY, LARGE, SUBNORMAL, R>(p, count, rank);
        if second >= state.min_level {
            break;
        }
        if f_num <= state.hi_bound * fr_f {
            let first = eval_stage::<BKY, LARGE, SUBNORMAL, R>(first_p, n, state.first_rank);
            if first <= second {
                state.update_min::<BKY, SUBNORMAL>(second);
                break;
            }
            state.update_min::<BKY, SUBNORMAL>(first);
        }
        state.first_rank -= 1;
        count = n - state.first_rank;
        s_num = p_work * usize_to_f64::<LARGE>(count);
    }
}

/// Returns `(lo_bound, hi_bound)` bracketing the `p * count / rank` threshold
/// corresponding to `level` so cheap `f64` product checks never skip an exact hit.
#[inline]
fn ratio_bounds<const BKY: bool, const SUBNORMAL: bool>(level: f64) -> (f64, f64) {
    if SUBNORMAL {
        if level >= LIFT_BOUND_MAX {
            (f64::INFINITY, f64::INFINITY)
        } else {
            let lifted = lift_by_tiny(level);
            let lo = max_non_nan(lifted * (1.0 - 8.0 * f64::EPSILON), 0.0);
            (lo, lifted_upper_bound(level))
        }
    } else {
        let ratio = if BKY { level / (1.0 + level) } else { level };
        let lo = max_non_nan(ratio * (1.0 - 8.0 * f64::EPSILON) - f64::from_bits(2), 0.0);
        (lo, upper_bound(ratio))
    }
}

#[inline]
fn eval_stage<const BKY: bool, const LARGE: bool, const SUBNORMAL: bool, R: RoundTarget>(
    p: f64,
    count: usize,
    rank: usize,
) -> f64 {
    if p == 0.0 {
        return p;
    }
    if SUBNORMAL {
        // For subnormal `p < 2^-1022` and `count <= 2^53`, `p * count / rank < 2^-969 << 2^-185`,
        // so BKY's `w / (rank - w)` rounds identically to `w / rank` with ties broken upward.
        let tie = if BKY { R::TIE_UP } else { R::TIE };
        return clamp_one(round_mul_div_u64(p, count, rank, tie));
    }
    if !BKY {
        return clamp_one(scale_ratio_u64::<LARGE, R>(p, count, rank));
    }
    if !LARGE {
        if let Some(val) = bky_stage_fast::<R>(p, count, rank) {
            return val;
        }
    }
    stage_alpha_bky_exact::<R>(p, count, rank)
}

#[inline]
fn bky_stage_fast<R: RoundTarget>(p: f64, count: usize, rank: usize) -> Option<f64> {
    let count_f = usize_to_f64::<false>(count);
    let rank_f = usize_to_f64::<false>(rank);
    let prod_hi = p * count_f;
    let half_rank = 0.5 * rank_f;
    if prod_hi > half_rank * (1.0 + 4.0 * f64::EPSILON) {
        return Some(1.0);
    }
    if prod_hi >= half_rank * (1.0 - 4.0 * f64::EPSILON) || prod_hi < NORMAL_SAFE {
        return None;
    }
    let w = TwoFloat::new_mul_with_fma(p, count_f);
    if w.hi() >= rank_f * (f64::EPSILON / 4.0) {
        let denom = TwoFloat::new_sub(rank_f, w.hi()) - w.lo();
        let q = w.hi() / denom.hi();
        if q >= NORMAL_SAFE {
            let rem = fma(-q, denom.hi(), w.hi())
                .and_then(|high_rem| fma(-q, denom.lo(), w.lo()).map(|low| high_rem + low))
                .unwrap_or_else(|| {
                    let back = TwoFloat::new_mul(q, denom.hi());
                    (w.hi() - back.hi()) - back.lo() + (w.lo() - q * denom.lo())
                });
            let corr = rem / denom.hi();
            let margin = q * (64.0 * f64::EPSILON * f64::EPSILON);
            return R::ziv_enclose(q, corr, margin).map(clamp_one);
        }
    } else {
        let q = w.hi() / rank_f;
        if q >= NORMAL_SAFE {
            let rem = fma(-q, rank_f, w.hi()).map_or_else(
                || {
                    let back = TwoFloat::new_mul(q, rank_f);
                    (w.hi() - back.hi()) - back.lo() + w.lo()
                },
                |high_rem| high_rem + w.lo(),
            );
            let corr = rem / rank_f;
            let base_margin = 8.0 * f64::EPSILON * f64::EPSILON * q;
            return R::ziv_enclose_asymmetric(q, corr, base_margin, base_margin + 2.0 * q * q)
                .map(clamp_one);
        }
    }
    None
}

/// Exact IEEE 754 rounding of `min(1, (p * count) / (rank - p * count))`.
#[cold]
#[inline(never)]
fn stage_alpha_bky_exact<R: RoundTarget>(p: f64, count: usize, rank: usize) -> f64 {
    if cmp_prod_usize(p, count, 0.5, rank) != Ordering::Less {
        return 1.0;
    }
    let (m, e) = decompose_pos(p);
    let w = u128::from(m) * (count as u128);
    let w_bits = i32::try_from(u128::BITS - w.leading_zeros()).unwrap_or(128);
    let r_bits = i32::try_from(u64::BITS - (rank as u64).leading_zeros()).unwrap_or(64);

    if e + w_bits - r_bits < -185 {
        return clamp_one(round_ratio_u128(w, rank as u64, e, R::TIE_UP));
    }

    let (num, den) = if e <= 0 {
        let num = BigUint::from_u128(w);
        let den = BigUint::from_u64(rank as u64)
            .shl_bits(e.unsigned_abs() as usize)
            .sub(&num);
        (num, den)
    } else {
        let num = BigUint::from_u128(w).shl_bits(e.unsigned_abs() as usize);
        let den = BigUint::from_u64(rank as u64).sub(&num);
        (num, den)
    };
    clamp_one(round_big_ratio(&num, &den, 0, R::TIE))
}

#[cfg(test)]
mod tests {
    use super::{Sortable, two_stage_bh, two_stage_bky};

    #[test]
    fn two_stage_bh_returns_smallest_rejecting_alpha() {
        let mut bh = [0.01_f64, 0.4];
        two_stage_bh(Sortable::try_from_slice(&mut bh, None).expect("valid"));
        for (got, want) in bh.into_iter().zip([0.02, 0.2]) {
            assert!((got - want).abs() <= 1e-15, "BH got {got}, want {want}");
        }
    }

    #[test]
    fn two_stage_bky_returns_smallest_rejecting_alpha() {
        let mut bky = [0.01_f64, 0.4];
        two_stage_bky(Sortable::try_from_slice(&mut bky, None).expect("valid"));
        for (got, want) in bky.into_iter().zip([1.0 / 49.0, 0.25]) {
            assert!((got - want).abs() <= 1e-15, "BKY got {got}, want {want}");
        }
    }

    #[test]
    fn two_stage_bh_handles_tied_bh_values_and_first_stage_jumps() {
        let mut p = [0.031_25_f64, 0.093_75, 0.140_625, 0.625];
        two_stage_bh(Sortable::try_from_slice(&mut p, None).expect("valid"));
        let expected = [0.125, 0.140_625, 0.140_625, 0.187_5];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_bky_rejects_all_four_at_exactly_one_half() {
        let mut p = [0.25_f64, 0.25, 0.25, 1.0];
        two_stage_bky(Sortable::try_from_slice(&mut p, None).expect("valid"));
        assert_eq!(p.map(f64::to_bits), [0.5_f64.to_bits(); 4]);
    }

    #[test]
    fn two_stage_bh_treats_missing_comparisons_as_ones() {
        // With `n = 4`, the missing 4th p-value is `1.0`; at `alpha = 0.5`,
        // stage 1 rejects 2 values (`m0 = 2`), so rank 4 rejects (`1.0 * 2 / 4 = 0.5`)
        // and pulls rank 3 down to `0.5`.
        let mut bh = [0.015_625_f64, 0.062_5, 1.0];
        two_stage_bh(Sortable::try_from_slice(&mut bh, Some(4)).expect("valid"));
        assert_eq!(
            bh.map(f64::to_bits),
            [0.062_5_f64, 0.093_75, 0.5].map(f64::to_bits)
        );
    }

    #[test]
    fn two_stage_bky_treats_missing_comparisons_as_ones() {
        let mut bky = [0.015_625_f64, 0.062_5, 1.0];
        two_stage_bky(Sortable::try_from_slice(&mut bky, Some(4)).expect("valid"));
        assert_eq!(
            bky.map(f64::to_bits),
            [1.0_f64 / 15.0, 3.0 / 29.0, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn two_stage_bky_caps_values_at_one() {
        let mut p = [0.0_f64, 0.125, 1.0, 1.0, 1.0];
        two_stage_bky(Sortable::try_from_slice(&mut p, None).expect("valid"));
        let expected = [0.0, 1.0 / 3.0, 1.0, 1.0, 1.0];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_bh_preserves_f64_precision_for_tied_values() {
        let mut bh = [0.003_f64; 3];
        two_stage_bh(Sortable::try_from_slice(&mut bh, Some(6)).expect("valid"));
        assert_eq!(bh.map(f64::to_bits), [0.006_f64.to_bits(); 3]);
    }

    #[test]
    fn two_stage_bky_preserves_f64_precision_for_tied_values() {
        let mut bky = [0.04_f64; 3];
        two_stage_bky(Sortable::try_from_slice(&mut bky, Some(7)).expect("valid"));
        assert_eq!(
            bky.map(f64::to_bits),
            [0.102_941_176_470_588_24_f64.to_bits(); 3]
        );
    }

    #[test]
    fn two_stage_bh_f32_rounds_only_after_final_scaling() {
        let mut bh = [0.001_f32, 0.012];
        two_stage_bh(Sortable::try_from_slice(&mut bh, Some(6)).expect("valid"));
        assert_eq!(bh[1].to_bits(), 0.030_000_001_f32.to_bits());
    }

    #[test]
    fn two_stage_bky_f32_rounds_only_after_final_scaling() {
        let mut bky = [0.001_f32, 0.012];
        two_stage_bky(Sortable::try_from_slice(&mut bky, Some(6)).expect("valid"));
        assert_eq!(bky[1].to_bits(), 0.030_927_835_f32.to_bits());
    }

    #[test]
    fn two_stage_bh_handles_subnormal_only_input() {
        let mut p = [f64::from_bits(1), f64::from_bits(2)];
        two_stage_bh(Sortable::try_from_slice(&mut p, None).expect("valid"));
        assert_eq!(
            p.map(f64::to_bits),
            [f64::from_bits(2), f64::from_bits(2)].map(f64::to_bits)
        );
    }

    #[test]
    fn two_stage_padded_check_distinguishes_product_just_below_rank() {
        let mut p = [0.001_f64, 0.2, 0.3];
        two_stage_bh(Sortable::try_from_slice(&mut p, Some(10)).expect("valid"));
        assert_eq!(p[2].to_bits(), 0.899_999_999_999_999_9_f64.to_bits());
    }

    #[test]
    fn two_stage_bky_breaks_tiny_midpoint_ties_upward() {
        // For tiny normal `p_tiny = (2^52 + 3) * 2^-900`, `3 * p_tiny / 2` lands
        // at an exact midpoint whose lower neighbor is even (so `(3 * p_tiny) / 2`
        // rounds down), while `3 * p_tiny / (2 - 3 * p_tiny)` lies strictly above
        // the midpoint and must round up.
        let p_tiny = f64::from_bits(((1023 - 900 + 52) << 52) | 3);
        let mut p2 = [p_tiny, p_tiny, 1.0];
        two_stage_bky(Sortable::try_from_slice(&mut p2, None).expect("valid"));
        let base_mid = (3.0 * p_tiny) / 2.0;
        assert_eq!(p2[1].to_bits(), base_mid.to_bits() + 1);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn two_stage_bh_keeps_low_bits_for_large_n() {
        let n = (1_usize << (f64::MANTISSA_DIGITS + 2)) + 8;
        let third = 1.0_f64 / 3.0;
        let p = third * f64::EPSILON;
        let mut bh = [0.0, 0.0, 0.0, 0.0, 0.0, p, p, p];
        two_stage_bh(Sortable::try_from_slice(&mut bh, Some(n)).expect("valid"));
        assert_eq!(bh[7].to_bits(), third.to_bits());
    }

    #[test]
    fn two_stage_bh_preserves_mixed_signed_zero_bits() {
        // Stage 1 rejects both zeros (`r1 = 2`, `m0 = 1`), so rank 3 scales to `0.75 * 1 / 3 = 0.25`.
        let mut p = [0.0_f64, -0.0, 0.75];
        two_stage_bh(Sortable::try_from_slice(&mut p, None).expect("valid"));
        assert_eq!(p.map(f64::to_bits), [0.0_f64, -0.0, 0.25].map(f64::to_bits));
    }
}
