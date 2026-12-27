use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::exact::{
    TieBreak, cmp_prod_usize, hommel_convex_ge, round_mul_div_u64, round_mul_usize,
};
use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::hochberg::hochberg_impl;
use super::{
    clamp_one, is_large_usize, lift_subnormal, max_non_nan, min_non_nan, mul_usize_exact,
    scale_ratio_u64, unlift_subnormal, usize_to_f64,
};

pub(crate) fn hommel<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hommel_impl)
}

/// Exact Hommel lower-convex-hull predicate: `(y_a - y_new) * dx_b >= (y_b - y_a) * dx_a`.
/// Uses a fast `f64` filter and falls back to exact 256-bit arithmetic near collinearity.
#[inline]
fn convex_ge(y_new: f64, y_a: f64, y_b: f64, dx_a: usize, dx_b: usize) -> bool {
    if y_new.to_bits() == y_a.to_bits() {
        return y_b.to_bits() == y_a.to_bits();
    }
    let lhs = (y_a - y_new) * (dx_b as f64);
    let rhs = (y_b - y_a) * (dx_a as f64);
    let tol = 8.0 * f64::EPSILON;
    if lhs > rhs * (1.0 + tol) {
        return true;
    }
    if rhs > lhs * (1.0 + tol) {
        return false;
    }
    convex_ge_exact(y_new, y_a, y_b, dx_a, dx_b)
}

#[cold]
fn convex_ge_exact(y_new: f64, y_a: f64, y_b: f64, dx_a: usize, dx_b: usize) -> bool {
    hommel_convex_ge(y_new, y_a, y_b, dx_a, dx_b)
}

/// Exact tangent predicate: `y_back * dx_prev >= y_prev * dx_back`.
#[inline]
fn tangent_ge(y_back: f64, dx_prev: usize, y_prev: f64, dx_back: usize) -> bool {
    if y_back.to_bits() == y_prev.to_bits() {
        return y_back == 0.0 || dx_prev >= dx_back;
    }
    let lhs = y_back * (dx_prev as f64);
    let rhs = y_prev * (dx_back as f64);
    let tol = 4.0 * f64::EPSILON;
    if lhs > rhs * (1.0 + tol) {
        return true;
    }
    if rhs > lhs * (1.0 + tol) {
        return false;
    }
    tangent_ge_exact(y_back, dx_prev, y_prev, dx_back)
}

#[cold]
fn tangent_ge_exact(y_back: f64, dx_prev: usize, y_prev: f64, dx_back: usize) -> bool {
    cmp_prod_usize(y_back, dx_prev, y_prev, dx_back) != Ordering::Less
}

/// Hommel adjustment on ascending-sorted `slots` in `[0.0, 1.0]` for `n`
/// total comparisons (treating `n - slots.len()` missing values as `1.0`).
///
/// Uses an exact lower convex hull (Meijer, Krebs, & Goeman, 2019) so every
/// tangent vertex is mathematically optimal in `O(slots.len())` time after
/// sorting, without heuristic search windows or `O(n^2)` fallback.
fn hommel_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    if n <= 1 || slots.last().is_none_or(|s| **s == T::ZERO) {
        return;
    }
    if n == 2 {
        hochberg_impl::<T, false>(slots, n);
        return;
    }
    if is_large_usize(n) {
        hommel_exact_hull::<T, true>(slots, n);
    } else {
        hommel_exact_hull::<T, false>(slots, n);
    }
}

/// Phase 1: builds the exact lower convex hull of `(x, y)` and records the
/// optimal `(denom, y_opt)` per window (`denom == 0` encodes `x_opt == n`).
fn hommel_hull_caps<T: Float>(slots: &[&mut T], n: usize) -> Vec<(usize, f64)> {
    let lp = slots.len();
    let mut hull: Vec<(usize, f64)> = Vec::with_capacity(lp.min(256));
    let mut head = 0_usize;
    let mut opt_caps: Vec<(usize, f64)> = Vec::with_capacity(lp);

    for m in (0..lp).rev() {
        let x_new = m + 1;
        let y_new: f64 = (*slots[m]).into();

        // Compact dead prefix once only one point remains.
        if head >= 64 && hull.len() - head == 1 {
            hull[0] = hull[head];
            hull.truncate(1);
            head = 0;
        }

        while hull.len() - head >= 2 {
            let len = hull.len();
            let (x_a, y_a) = hull[len - 1];
            let (x_b, y_b) = hull[len - 2];
            if convex_ge(y_new, y_a, y_b, x_a - x_new, x_b - x_a) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push((x_new, y_new));

        // Optimal tangent from `(m, 0)` moves monotonically toward smaller `x`.
        while hull.len() - head >= 2 {
            let (x_back, y_back) = hull[head];
            let (x_prev, y_prev) = hull[head + 1];
            if tangent_ge(y_back, x_prev - m, y_prev, x_back - m) {
                head += 1;
            } else {
                break;
            }
        }

        let (x_opt, y_opt) = hull[head];
        let denom = if x_opt == n { 0 } else { x_opt - m };
        opt_caps.push((denom, y_opt));
    }
    opt_caps
}

fn hommel_exact_hull<T: Float, const LARGE: bool>(slots: &mut [&mut T], n: usize) {
    let lp = slots.len();
    let pad = n - lp;

    // The final candidate at rank `n` always simplifies to `p_max`
    // (`slots[lp - 1]` when `pad == 0`, or an implicit `1.0` when `pad > 0`).
    let p_max = if pad == 0 {
        (*slots[lp - 1]).into()
    } else {
        1.0
    };

    if p_max < f64::MIN_POSITIVE {
        hommel_exact_hull_subnormal::<T, LARGE>(slots, n, p_max);
        return;
    }

    let opt_caps = hommel_hull_caps(slots, n);

    // Phase 2: `c_j` is monotonically non-increasing in `j`, so `suffix_max` is
    // always the cap at `pad + suffix_start + 1`, evaluated lazily only when a
    // cap actually becomes active. Moreover, `j * val <= j * y_opt / denom`
    // simplifies to `val * denom <= y_opt`, eliminating divisions in the scan.
    let cap_at = |idx: usize| -> f64 {
        let (denom, y_opt) = opt_caps[idx];
        if denom == 0 {
            p_max
        } else {
            min_non_nan(p_max, scale_ratio_u64::<LARGE>(y_opt, pad + idx + 1, denom))
        }
    };

    let mut suffix_start = lp;
    let mut suffix_max = 0.0_f64;
    let mut suffix_dirty = false;
    for slot in slots.iter_mut() {
        let val: f64 = (**slot).into();
        while suffix_start > 0 {
            let idx = suffix_start - 1;
            let j = pad + suffix_start;
            let (denom, y_opt) = opt_caps[idx];
            if denom == 0 {
                if mul_usize_exact::<LARGE>(val, j) <= p_max {
                    break;
                }
                suffix_max = p_max;
                suffix_dirty = false;
                suffix_start -= 1;
                continue;
            }
            if !LARGE {
                let scaled = val * usize_to_f64::<false>(j);
                if scaled > p_max {
                    suffix_start -= 1;
                    suffix_dirty = true;
                    continue;
                }
                let lhs = val * usize_to_f64::<false>(denom);
                if lhs > y_opt * (1.0 + 4.0 * f64::EPSILON) {
                    suffix_start -= 1;
                    suffix_dirty = true;
                    continue;
                }
                if scaled < p_max && lhs < y_opt * (1.0 - 4.0 * f64::EPSILON) {
                    break;
                }
            }
            let cap = min_non_nan(p_max, scale_ratio_u64::<LARGE>(y_opt, j, denom));
            if mul_usize_exact::<LARGE>(val, j) <= cap {
                break;
            }
            suffix_max = cap;
            suffix_dirty = false;
            suffix_start -= 1;
        }
        if suffix_dirty {
            suffix_max = cap_at(suffix_start);
            suffix_dirty = false;
        }
        let j_final = pad + suffix_start;
        let scaled = mul_usize_exact::<LARGE>(val, j_final);
        let adjusted = max_non_nan(scaled, suffix_max);
        **slot = T::from_f64(clamp_one(adjusted));
    }
}

/// Phase 1 (subnormal): builds the exact lower convex hull on `2^768`-lifted
/// values so every homogeneous predicate runs in normal `f64` without assists.
#[cold]
fn hommel_hull_caps_subnormal<T: Float>(slots: &[&mut T], n: usize) -> Vec<(usize, f64)> {
    let lp = slots.len();
    let mut hull: Vec<(usize, f64)> = Vec::with_capacity(lp.min(256));
    let mut head = 0_usize;
    let mut opt_caps: Vec<(usize, f64)> = Vec::with_capacity(lp);

    for m in (0..lp).rev() {
        let x_new = m + 1;
        let y_new = lift_subnormal((*slots[m]).into());

        if head >= 64 && hull.len() - head == 1 {
            hull[0] = hull[head];
            hull.truncate(1);
            head = 0;
        }

        while hull.len() - head >= 2 {
            let len = hull.len();
            let (x_a, y_a) = hull[len - 1];
            let (x_b, y_b) = hull[len - 2];
            if convex_ge(y_new, y_a, y_b, x_a - x_new, x_b - x_a) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push((x_new, y_new));

        while hull.len() - head >= 2 {
            let (x_back, y_back) = hull[head];
            let (x_prev, y_prev) = hull[head + 1];
            if tangent_ge(y_back, x_prev - m, y_prev, x_back - m) {
                head += 1;
            } else {
                break;
            }
        }

        let (x_opt, y_opt) = hull[head];
        let denom = if x_opt == n { 0 } else { x_opt - m };
        opt_caps.push((denom, y_opt));
    }
    opt_caps
}

/// Subnormal-free Hommel exact hull for arrays whose maximum element is
/// `< f64::MIN_POSITIVE` (`pad == 0`). Lifting every `y` by `2^768` preserves
/// all homogeneous hull and tangent comparisons exactly while avoiding x86
/// subnormal FP microcode assists.
#[cold]
fn hommel_exact_hull_subnormal<T: Float, const LARGE: bool>(
    slots: &mut [&mut T],
    n: usize,
    p_max: f64,
) {
    let lp = slots.len();
    let p_max_lifted = lift_subnormal(p_max);
    let opt_caps = hommel_hull_caps_subnormal(slots, n);

    let cap_at = |idx: usize| -> f64 {
        let (denom, y_opt_lifted) = opt_caps[idx];
        if denom == 0 {
            p_max
        } else {
            let y_opt = unlift_subnormal(y_opt_lifted);
            min_non_nan(
                p_max,
                round_mul_div_u64(y_opt, idx + 1, denom, TieBreak::ToEven),
            )
        }
    };

    let mut suffix_start = lp;
    let mut suffix_max = 0.0_f64;
    let mut suffix_dirty = false;
    for slot in slots.iter_mut() {
        let val: f64 = (**slot).into();
        let val_lifted = lift_subnormal(val);
        while suffix_start > 0 {
            let idx = suffix_start - 1;
            let j = suffix_start;
            let (denom, y_opt_lifted) = opt_caps[idx];
            if denom == 0 {
                if !LARGE {
                    let scaled_lifted = val_lifted * usize_to_f64::<false>(j);
                    if scaled_lifted < p_max_lifted * (1.0 - 4.0 * f64::EPSILON) {
                        break;
                    }
                    if scaled_lifted > p_max_lifted * (1.0 + 4.0 * f64::EPSILON) {
                        suffix_max = p_max;
                        suffix_dirty = false;
                        suffix_start -= 1;
                        continue;
                    }
                }
                if round_mul_usize(val, j, TieBreak::ToEven) <= p_max {
                    break;
                }
                suffix_max = p_max;
                suffix_dirty = false;
                suffix_start -= 1;
                continue;
            }
            if !LARGE {
                let scaled_lifted = val_lifted * usize_to_f64::<false>(j);
                if scaled_lifted > p_max_lifted * (1.0 + 4.0 * f64::EPSILON) {
                    suffix_start -= 1;
                    suffix_dirty = true;
                    continue;
                }
                let lhs = val_lifted * usize_to_f64::<false>(denom);
                if lhs > y_opt_lifted * (1.0 + 4.0 * f64::EPSILON) {
                    suffix_start -= 1;
                    suffix_dirty = true;
                    continue;
                }
                if scaled_lifted < p_max_lifted * (1.0 - 4.0 * f64::EPSILON)
                    && lhs < y_opt_lifted * (1.0 - 4.0 * f64::EPSILON)
                {
                    break;
                }
            }
            let cap = cap_at(idx);
            if round_mul_usize(val, j, TieBreak::ToEven) <= cap {
                break;
            }
            suffix_max = cap;
            suffix_dirty = false;
            suffix_start -= 1;
        }
        if suffix_dirty {
            suffix_max = cap_at(suffix_start);
            suffix_dirty = false;
        }
        let scaled = round_mul_usize(val, suffix_start, TieBreak::ToEven);
        let adjusted = max_non_nan(scaled, suffix_max);
        **slot = T::from_f64(clamp_one(adjusted));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use proptest::prelude::*;

    use super::*;
    use crate::exact::{TieBreak, round_mul_div_u64, round_mul_usize};

    /// Direct O(n^2) exact evaluation of Hommel's (1988) closed-testing definition.
    fn hommel_definition(p: &[f64], n: usize) -> Vec<f64> {
        let lp = p.len();
        let mut sorted: Vec<(Option<usize>, f64)> = p
            .iter()
            .enumerate()
            .map(|(i, &val)| (Some(i), val))
            .collect();
        sorted.resize(n, (None, 1.0));
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut jc = vec![0.0_f64; n + 1];
        for (j, slot) in jc.iter_mut().enumerate().skip(1) {
            let start = n - j;
            let mut best = sorted[n - 1].1;
            for r in 1..j {
                let candidate = round_mul_div_u64(sorted[start + r - 1].1, j, r, TieBreak::ToEven);
                best = best.min(candidate);
            }
            *slot = best;
        }

        let mut out = vec![0.0_f64; lp];
        for &(orig_opt, pi) in &sorted {
            if let Some(orig) = orig_opt {
                let mut adj = 0.0_f64;
                for (j, &jc_j) in jc.iter().enumerate().skip(1) {
                    let scaled = round_mul_usize(pi, j, TieBreak::ToEven);
                    adj = adj.max(scaled.min(jc_j));
                }
                out[orig] = adj.min(1.0);
            }
        }
        out
    }

    fn run_hommel(input: &[f64], n: usize) -> Vec<f64> {
        let mut out = input.to_vec();
        hommel(out.iter_mut(), Some(n)).expect("valid p-values");
        out
    }

    fn assert_fast_matches_definition(input: &[f64], n: usize) {
        let fast = run_hommel(input, n);
        let expected = hommel_definition(input, n);

        for (i, (&f, &e)) in fast.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                f.to_bits(),
                e.to_bits(),
                "mismatch at index {i} for input={input:?}, n={n}: fast={f:?}, def={e:?}"
            );
        }
    }

    #[test]
    fn equal_p_values_stay_at_the_threshold() {
        let p = [0.05; 3];
        assert_eq!(run_hommel(&p, p.len()), p);
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn maximum_cap_does_not_round_down() {
        let p = [0.059, 0.177, 0.177];
        assert_eq!(run_hommel(&p, p.len()), [0.177; 3]);
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn tied_cross_products_match_definition_at_threshold() {
        let p = [0.015, 0.03, 0.05 * 0.75, 0.05];
        let adjusted = run_hommel(&p, p.len());
        assert_eq!(adjusted[0].to_bits(), 0.05_f64.to_bits());
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn distinct_cross_products_match_definition_at_threshold() {
        let mut p = [1.0; 50];
        p[0] = 0.00101;
        p[1..21].fill(0.021);
        p[21..41].fill(0.041);
        let adjusted = run_hommel(&p, p.len());
        assert_eq!(adjusted[0].to_bits(), 0.05_f64.to_bits());
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn rounded_scores_match_definition_on_collinear_points() {
        let step = 0.011 / 5.0;
        let p = [0.0025, 2.0 * step, 3.0 * step, 4.0 * step, 5.0 * step];
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn hommel_exact_hull_handles_extreme_exponent_span() {
        let p = [1e-300_f64, 0.5, 1.0];
        assert_fast_matches_definition(&p, p.len());
        let p2 = [1e-300_f64, 1e-200, 0.5, 0.5 + 1e-16, 1.0];
        assert_fast_matches_definition(&p2, p2.len());
    }

    #[test]
    fn hommel_matches_expected_values_on_unsorted_and_padded_inputs() {
        let mut unsorted = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        hommel(unsorted.iter_mut(), None).expect("valid p-values");
        for (g, w) in unsorted.iter().zip([0.08, 0.005, 0.2, 0.04, 0.1]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut padded = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        hommel(padded.iter_mut(), Some(8)).expect("valid p-values");
        for (g, w) in padded.iter().zip([0.2, 0.008, 0.8, 0.07, 0.25]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut ties = [0.03_f64; 4];
        hommel(ties.iter_mut(), Some(6)).expect("valid p-values");
        assert_eq!(ties.map(f64::to_bits), [0.09_f64.to_bits(); 4]);
    }

    #[test]
    fn hommel_matches_definition_on_subnormal_inputs() {
        assert_fast_matches_definition(
            &[
                f64::from_bits(1),
                f64::from_bits(1),
                f64::from_bits(2),
                f64::from_bits(3),
            ],
            4,
        );
        assert_fast_matches_definition(
            &[
                f64::from_bits(1),
                f64::from_bits(2),
                f64::from_bits(3),
                f64::from_bits(4),
                f64::from_bits(6),
            ],
            8,
        );
    }

    #[test]
    fn hommel_n_equals_two_delegates_to_hochberg() {
        let mut pair = [0.02_f64, 0.04];
        hommel(pair.iter_mut(), None).expect("valid p-values");
        assert!((pair[0] - 0.04).abs() <= 1e-15);
        assert!((pair[1] - 0.04).abs() <= 1e-15);

        let mut single_padded = [0.02_f64];
        hommel(single_padded.iter_mut(), Some(2)).expect("valid p-values");
        assert!((single_padded[0] - 0.04).abs() <= 1e-15);
    }

    #[test]
    fn hommel_handles_padded_inputs_past_hull() {
        let mut saturated = [0.6_f64, 0.9];
        hommel(saturated.iter_mut(), Some(5)).expect("valid p-values");
        assert_eq!(saturated.map(f64::to_bits), [1.0_f64.to_bits(); 2]);

        let mut mixed = [0.2_f64, 0.8];
        hommel(mixed.iter_mut(), Some(4)).expect("valid p-values");
        assert!((mixed[0] - 0.8).abs() <= 1e-15);
        assert_eq!(mixed[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn hommel_handles_huge_n_in_linear_space() {
        let mut p = [1e-12_f64, 1e-10];
        hommel(p.iter_mut(), Some(1_000_000_000)).expect("valid p-values");
        assert!((p[0] - 1e-3).abs() <= 1e-12);
        assert!((p[1] - 0.099_999_999_9).abs() <= 1e-12);
    }

    #[test]
    fn hommel_clamps_only_the_value_above_one_with_padding() {
        let below_one = 1.0 - f64::EPSILON / 2.0;
        let above_one = 1.0 + f64::EPSILON;
        let mut p = [below_one / 4.0, above_one / 2.0];
        hommel(p.iter_mut(), Some(4)).expect("valid p-values");
        assert_eq!(p.map(f64::to_bits), [below_one, 1.0].map(f64::to_bits));
    }

    #[test]
    fn hommel_compacts_hull_without_losing_exactness() {
        let input: Vec<f64> = (1..=160_usize)
            .map(|k| {
                let u = (k as f64) / 160.0;
                u * u * u
            })
            .collect();
        assert_fast_matches_definition(&input, input.len());
    }

    fn unit_and_subnormals(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
        let elem = prop_oneof![
            8 => 0.0_f64..=1.0_f64,
            1 => (1_u64..=16_u64).prop_map(f64::from_bits),
            1 => Just(0.0_f64),
            1 => Just(1.0_f64),
        ];
        prop::collection::vec(elem, 1..=max_len)
    }

    proptest! {
        #[test]
        fn fast_matches_definition_prop(
            p in unit_and_subnormals(60),
            extra_n in 0_usize..=25,
        ) {
            let n = (p.len() + extra_n).max(2);
            let got = run_hommel(&p, n);
            let expected = hommel_definition(&p, n);
            prop_assert_eq!(got, expected);
        }
    }
}
