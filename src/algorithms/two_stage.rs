use core::cmp::Ordering;

use crate::big_uint::BigUint;
use crate::exact::{
    TieBreak, cmp_prod_usize, decompose_pos, round_big_ratio, round_mul_div_u64, round_ratio_u128,
};
use crate::fma::fma;
use crate::two_float::TwoFloat;
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use super::{
    NORMAL_SAFE, clamp_one, is_large_usize, lift_by_tiny, lift_subnormal, lifted_upper_bound,
    max_non_nan, min_non_nan, scale_ratio_u64, upper_bound, usize_to_f64,
};

pub(crate) fn two_stage_bh_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, two_stage_impl::<false>)
}

pub(crate) fn two_stage_bh<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, two_stage_impl::<false>)
}

pub(crate) fn two_stage_bky_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, two_stage_impl::<true>)
}

pub(crate) fn two_stage_bky<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, two_stage_impl::<true>)
}

fn two_stage_impl<const BKY: bool>(sorted: &mut [f64], n: usize) {
    #[cold]
    fn two_stage_scale_large<const BKY: bool>(sorted: &mut [f64], n: usize) {
        two_stage_scale::<BKY, true>(sorted, n);
    }

    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if is_large_usize(n) {
        two_stage_scale_large::<BKY>(sorted, n);
    } else {
        two_stage_scale::<BKY, false>(sorted, n);
    }
}

/// Find the smallest significance level that rejects each hypothesis in
/// the sorted `sorted`, capped at 1. `n` is the total number of tests.
///
/// The optimized two-pointer loop only moves `first_rank` toward zero, reducing
/// the scan from `O(n²)` to `O(n)`.
#[inline(never)]
fn two_stage_scale<const BKY: bool, const LARGE: bool>(sorted: &mut [f64], n: usize) {
    if n == sorted.len() && !LARGE && sorted[sorted.len() - 1] < f64::MIN_POSITIVE {
        two_stage_scale_subnormal::<BKY>(sorted, n);
        return;
    }

    let total_f = usize_to_f64::<LARGE>(n);
    let mut min_level = 1.0_f64;
    let (mut lo_bound, mut hi_bound) = ratio_bounds::<BKY>(min_level);
    let mut first_rank = sorted.len();

    // Only the last missing p = 1 (at rank n) can lower the running minimum;
    // handle it once up front so the main loop needs no `Chain` or bounds checks.
    if n > sorted.len() {
        advance_two_stage::<BKY, LARGE>(
            sorted,
            n,
            total_f,
            1.0,
            n,
            &mut first_rank,
            &mut min_level,
            &mut lo_bound,
            &mut hi_bound,
        );
    }

    for i in (0..sorted.len()).rev() {
        let p = sorted[i];
        first_rank = first_rank.min(i);
        advance_two_stage::<BKY, LARGE>(
            sorted,
            n,
            total_f,
            p,
            i + 1,
            &mut first_rank,
            &mut min_level,
            &mut lo_bound,
            &mut hi_bound,
        );
        sorted[i] = min_level;
    }
}

#[cold]
fn two_stage_scale_subnormal<const BKY: bool>(sorted: &mut [f64], n: usize) {
    let total_f = usize_to_f64::<false>(n);
    let mut min_level = 1.0_f64;
    let mut lo_lifted = f64::INFINITY;
    let mut hi_lifted = f64::INFINITY;
    let mut first_rank = sorted.len();

    let update_lifted_bounds = |level: f64| -> (f64, f64) {
        if level >= f64::from_bits(((1023 - 256) as u64) << 52) {
            (f64::INFINITY, f64::INFINITY)
        } else {
            let lifted = lift_by_tiny(level);
            let lo = max_non_nan(lifted * (1.0 - 8.0 * f64::EPSILON), 0.0);
            let hi = lifted_upper_bound(level);
            (lo, hi)
        }
    };

    let eval_sub = |p: f64, count: usize, rank: usize| -> f64 {
        if p == 0.0 {
            return p;
        }
        // For subnormal `p < 2^-1022` and `count <= 2^53`, `p * count / rank < 2^-969 << 2^-185`,
        // so BKY's `w / (rank - w)` rounds identically to `w / rank` with ties broken upward.
        let tie = if BKY { TieBreak::Up } else { TieBreak::ToEven };
        clamp_one(round_mul_div_u64(p, count, rank, tie))
    };

    for i in (0..sorted.len()).rev() {
        let p = sorted[i];
        let p_lifted = lift_subnormal(p);
        let rank = i + 1;
        let rank_f = usize_to_f64::<false>(rank);
        first_rank = first_rank.min(i);
        let mut count = n - first_rank;
        let mut count_f = usize_to_f64::<false>(count);
        let mut s_num = p_lifted * count_f;

        while s_num <= hi_lifted * rank_f {
            while first_rank > 0 && s_num < lo_lifted * rank_f {
                let first_p = sorted[first_rank - 1];
                let f_lifted = lift_subnormal(first_p);
                if f_lifted * total_f <= hi_lifted * usize_to_f64::<false>(first_rank) {
                    break;
                }
                first_rank -= 1;
                count = n - first_rank;
                count_f = usize_to_f64::<false>(count);
                s_num = p_lifted * count_f;
            }
            if s_num > hi_lifted * rank_f {
                break;
            }
            if first_rank == 0 {
                let second = eval_sub(p, count, rank);
                min_level = min_non_nan(min_level, second);
                (lo_lifted, hi_lifted) = update_lifted_bounds(min_level);
                break;
            }
            let first_p = sorted[first_rank - 1];
            let f_num = lift_subnormal(first_p) * total_f;
            let fr_f = usize_to_f64::<false>(first_rank);
            let lhs = f_num * rank_f;
            let rhs = s_num * fr_f;
            if first_p == 0.0 || lhs < rhs * (1.0 - 8.0 * f64::EPSILON) {
                let second = eval_sub(p, count, rank);
                min_level = min_non_nan(min_level, second);
                (lo_lifted, hi_lifted) = update_lifted_bounds(min_level);
                break;
            }
            if lhs > rhs * (1.0 + 8.0 * f64::EPSILON) && s_num < lo_lifted * rank_f {
                if f_num <= hi_lifted * fr_f {
                    let first = eval_sub(first_p, n, first_rank);
                    min_level = min_non_nan(min_level, first);
                    (lo_lifted, hi_lifted) = update_lifted_bounds(min_level);
                }
                first_rank -= 1;
                count = n - first_rank;
                count_f = usize_to_f64::<false>(count);
                s_num = p_lifted * count_f;
                continue;
            }
            let second = eval_sub(p, count, rank);
            if second >= min_level {
                break;
            }
            if f_num <= hi_lifted * fr_f {
                let first = eval_sub(first_p, n, first_rank);
                if first <= second {
                    min_level = min_non_nan(min_level, second);
                    (lo_lifted, hi_lifted) = update_lifted_bounds(min_level);
                    break;
                }
                min_level = min_non_nan(min_level, first);
                (lo_lifted, hi_lifted) = update_lifted_bounds(min_level);
            }
            first_rank -= 1;
            count = n - first_rank;
            count_f = usize_to_f64::<false>(count);
            s_num = p_lifted * count_f;
        }
        sorted[i] = min_level;
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "inner step shared by padding and main loop; inlining avoids pointer indirection"
)]
fn advance_two_stage<const BKY: bool, const LARGE: bool>(
    sorted: &[f64],
    n: usize,
    total_f: f64,
    p: f64,
    rank: usize,
    first_rank: &mut usize,
    min_level: &mut f64,
    lo_bound: &mut f64,
    hi_bound: &mut f64,
) {
    let rank_f = usize_to_f64::<LARGE>(rank);
    let mut count = n - *first_rank;
    let mut count_f = usize_to_f64::<LARGE>(count);
    let mut s_num = p * count_f;
    while s_num <= *hi_bound * rank_f {
        // Fast-skip steps guaranteed to have `second < min_level <= first`.
        while *first_rank > 0 && s_num < *lo_bound * rank_f {
            let first_p = sorted[*first_rank - 1];
            if first_p * total_f <= *hi_bound * usize_to_f64::<LARGE>(*first_rank) {
                break;
            }
            *first_rank -= 1;
            count = n - *first_rank;
            count_f = usize_to_f64::<LARGE>(count);
            s_num = p * count_f;
        }
        if s_num > *hi_bound * rank_f {
            break;
        }
        if *first_rank == 0 {
            let second = stage_alpha::<BKY, LARGE>(p, count, rank);
            *min_level = min_non_nan(*min_level, second);
            (*lo_bound, *hi_bound) = ratio_bounds::<BKY>(*min_level);
            break;
        }

        // Compare `first_ratio = first_p * n / first_rank` against
        // `second_ratio = p * count / rank` cheaply to avoid evaluating both
        // `stage_alpha` calls when only one determines the next `min_level`.
        let first_p = sorted[*first_rank - 1];
        let fr_f = usize_to_f64::<LARGE>(*first_rank);
        let f_num = first_p * total_f;
        if first_p == 0.0 {
            let second = stage_alpha::<BKY, LARGE>(p, count, rank);
            *min_level = min_non_nan(*min_level, second);
            (*lo_bound, *hi_bound) = ratio_bounds::<BKY>(*min_level);
            break;
        }
        if !LARGE && s_num >= NORMAL_SAFE && f_num >= NORMAL_SAFE {
            let lhs = f_num * rank_f;
            let rhs = s_num * fr_f;
            if lhs < rhs * (1.0 - 8.0 * f64::EPSILON) && rhs < 1e300 {
                let second = stage_alpha::<BKY, LARGE>(p, count, rank);
                *min_level = min_non_nan(*min_level, second);
                (*lo_bound, *hi_bound) = ratio_bounds::<BKY>(*min_level);
                break;
            }
            if lhs > rhs * (1.0 + 8.0 * f64::EPSILON) && lhs < 1e300 && s_num < *lo_bound * rank_f {
                if f_num <= *hi_bound * fr_f {
                    let first = stage_alpha::<BKY, LARGE>(first_p, n, *first_rank);
                    *min_level = min_non_nan(*min_level, first);
                    (*lo_bound, *hi_bound) = ratio_bounds::<BKY>(*min_level);
                }
                *first_rank -= 1;
                count = n - *first_rank;
                count_f = usize_to_f64::<LARGE>(count);
                s_num = p * count_f;
                continue;
            }
        }

        let second = stage_alpha::<BKY, LARGE>(p, count, rank);
        if second >= *min_level {
            break;
        }
        if f_num <= *hi_bound * fr_f {
            let first = stage_alpha::<BKY, LARGE>(first_p, n, *first_rank);
            if first <= second {
                *min_level = min_non_nan(*min_level, second);
                (*lo_bound, *hi_bound) = ratio_bounds::<BKY>(*min_level);
                break;
            }
            *min_level = min_non_nan(*min_level, first);
            (*lo_bound, *hi_bound) = ratio_bounds::<BKY>(*min_level);
        }
        *first_rank -= 1;
        count = n - *first_rank;
        count_f = usize_to_f64::<LARGE>(count);
        s_num = p * count_f;
    }
}

/// Returns `(lo_bound, hi_bound)` bracketing the `p * count / rank` threshold
/// corresponding to `level` so cheap `f64` product checks never skip an exact hit.
#[inline]
fn ratio_bounds<const BKY: bool>(level: f64) -> (f64, f64) {
    let ratio = if BKY { level / (1.0 + level) } else { level };
    let lo = max_non_nan(ratio * (1.0 - 8.0 * f64::EPSILON) - f64::from_bits(2), 0.0);
    (lo, upper_bound(ratio))
}

#[inline]
fn stage_alpha<const BKY: bool, const LARGE: bool>(p: f64, count: usize, rank: usize) -> f64 {
    if p == 0.0 {
        return p;
    }
    if !BKY {
        return clamp_one(scale_ratio_u64::<LARGE>(p, count, rank));
    }

    if !LARGE {
        let count_f = usize_to_f64::<false>(count);
        let rank_f = usize_to_f64::<false>(rank);
        let prod_hi = p * count_f;
        let half_rank = 0.5 * rank_f;
        if prod_hi < half_rank * (1.0 - 4.0 * f64::EPSILON) {
            if prod_hi >= NORMAL_SAFE {
                let w = TwoFloat::new_mul_with_fma(p, count_f);
                if w.hi() >= rank_f * (f64::EPSILON / 4.0) {
                    let denom = TwoFloat::new_sub(rank_f, w.hi()) - w.lo();
                    let q = w.hi() / denom.hi();
                    if q >= NORMAL_SAFE {
                        let rem = fma(-q, denom.hi(), w.hi())
                            .and_then(|high_rem| {
                                let low = fma(-q, denom.lo(), w.lo())?;
                                Some(high_rem + low)
                            })
                            .unwrap_or_else(|| {
                                let back = TwoFloat::new_mul(q, denom.hi());
                                (w.hi() - back.hi()) - back.lo() + (w.lo() - q * denom.lo())
                            });
                        let corr = rem / denom.hi();
                        let margin = q * (64.0 * f64::EPSILON * f64::EPSILON);
                        let lo = q + (corr - margin);
                        let hi = q + (corr + margin);
                        if lo.to_bits() == hi.to_bits() {
                            return clamp_one(lo);
                        }
                    }
                } else {
                    // `w / (rank - w)` lies in `(w / rank, (w / rank) * (1 + 2 * w / rank))`.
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
                        let upper_extra = 2.0 * q * q;
                        let lo = q + (corr - base_margin);
                        let hi = q + (corr + base_margin + upper_extra);
                        if lo.to_bits() == hi.to_bits() {
                            return clamp_one(lo);
                        }
                    }
                }
            }
        } else if prod_hi > half_rank * (1.0 + 4.0 * f64::EPSILON) {
            return 1.0;
        }
    }

    stage_alpha_bky_exact(p, count, rank)
}

/// Exact IEEE 754 rounding of `min(1, (p * count) / (rank - p * count))`.
#[cold]
fn stage_alpha_bky_exact(p: f64, count: usize, rank: usize) -> f64 {
    if cmp_prod_usize(p, count, 0.5, rank) != Ordering::Less {
        return 1.0;
    }
    let (m, e) = decompose_pos(p);
    let w = u128::from(m) * (count as u128);
    let w_bits = i32::try_from(u128::BITS - w.leading_zeros()).unwrap_or(128);
    let r_bits = i32::try_from(u64::BITS - (rank as u64).leading_zeros()).unwrap_or(64);

    // Any nonzero distance of `w * 2^e / rank` from an `f64` midpoint is at
    // least `2^-181 * 2^E`, while the positive shift `w / (rank - w) - w / rank`
    // is `< 2^-184 * 2^E` whenever `w * 2^e / rank < 2^-185`.
    if e + w_bits - r_bits < -185 {
        return clamp_one(round_ratio_u128(w, rank as u64, e, TieBreak::Up));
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
    clamp_one(round_big_ratio(&num, &den, 0, TieBreak::ToEven))
}

#[cfg(test)]
mod tests {
    use super::{two_stage_bh, two_stage_bky};

    #[test]
    fn two_stage_returns_the_smallest_alpha_that_rejects_each_hypothesis() {
        let mut bh = [0.01_f64, 0.4];
        let mut bky = bh;
        two_stage_bh(bh.iter_mut(), None).expect("valid");
        two_stage_bky(bky.iter_mut(), None).expect("valid");

        for (got, want) in bh.into_iter().zip([0.02, 0.2]) {
            assert!((got - want).abs() <= 1e-15, "BH got {got}, want {want}");
        }
        for (got, want) in bky.into_iter().zip([1.0 / 49.0, 0.25]) {
            assert!((got - want).abs() <= 1e-15, "BKY got {got}, want {want}");
        }
    }

    #[test]
    fn two_stage_bh_handles_tied_bh_values_and_first_stage_jumps() {
        let mut p = [0.031_25_f64, 0.093_75, 0.140_625, 0.625];
        two_stage_bh(p.iter_mut(), None).expect("valid");
        let expected = [0.125, 0.140_625, 0.140_625, 0.187_5];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_bky_rejects_all_four_at_exactly_one_half() {
        let mut p = [0.25_f64, 0.25, 0.25, 1.0];
        two_stage_bky(p.iter_mut(), None).expect("valid");
        assert_eq!(p.map(f64::to_bits), [0.5_f64.to_bits(); 4]);
    }

    #[test]
    fn two_stage_treats_missing_comparisons_as_ones() {
        let mut bh = [0.015_625_f64, 0.062_5, 1.0];
        let mut bh_padded = [0.015_625_f64, 0.062_5, 1.0, 1.0];
        let mut bky = bh;
        let mut bky_padded = bh_padded;

        two_stage_bh(bh.iter_mut(), Some(4)).expect("valid");
        two_stage_bh(bh_padded.iter_mut(), None).expect("valid");
        assert_eq!(bh.map(f64::to_bits), bh_padded.map(f64::to_bits)[..3]);

        two_stage_bky(bky.iter_mut(), Some(4)).expect("valid");
        two_stage_bky(bky_padded.iter_mut(), None).expect("valid");
        assert_eq!(bky.map(f64::to_bits), bky_padded.map(f64::to_bits)[..3]);
    }

    #[test]
    fn two_stage_bky_caps_values_at_one() {
        let mut p = [0.0_f64, 0.125, 1.0, 1.0, 1.0];
        two_stage_bky(p.iter_mut(), None).expect("valid");
        let expected = [0.0, 1.0 / 3.0, 1.0, 1.0, 1.0];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_preserves_f64_precision_for_tied_values() {
        let mut bh = [0.003_f64; 3];
        let mut bky = [0.04_f64; 3];
        two_stage_bh(bh.iter_mut(), Some(6)).expect("valid");
        two_stage_bky(bky.iter_mut(), Some(7)).expect("valid");

        assert_eq!(bh.map(f64::to_bits), [0.006_f64.to_bits(); 3]);
        assert_eq!(
            bky.map(f64::to_bits),
            [0.102_941_176_470_588_24_f64.to_bits(); 3]
        );
    }

    #[test]
    fn two_stage_f32_rounds_only_after_final_scaling() {
        let mut bh = [0.001_f32, 0.012];
        let mut bky = bh;
        two_stage_bh(bh.iter_mut(), Some(6)).expect("valid");
        two_stage_bky(bky.iter_mut(), Some(6)).expect("valid");

        assert_eq!(bh[1].to_bits(), 0.030_000_001_f32.to_bits());
        assert_eq!(bky[1].to_bits(), 0.030_927_835_f32.to_bits());
    }

    #[test]
    fn two_stage_padded_check_distinguishes_product_just_below_rank() {
        let mut p = [0.001_f64, 0.2, 0.3];
        two_stage_bh(p.iter_mut(), Some(10)).expect("valid");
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
        two_stage_bky(p2.iter_mut(), None).expect("valid");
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
        two_stage_bh(bh.iter_mut(), Some(n)).unwrap();
        assert_eq!(bh[7].to_bits(), third.to_bits());
    }
}
