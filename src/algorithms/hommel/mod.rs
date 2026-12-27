mod hull;

use crate::numeric::RoundTarget;
use crate::numeric::exact::{round_mul_div_u64, round_mul_usize};
use crate::numeric::scale::{mul_usize_exact, scale_ratio_u64, usize_to_f64};
use crate::numeric::subnormal::{lift_subnormal, unlift_subnormal};
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use self::hull::hommel_hull_caps;
use super::hochberg::hochberg_sorted;
use super::scan::{clamp_one, max_non_nan, min_non_nan};

pub(crate) fn hommel_slice<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, hommel_impl::<T::Round>)
}

pub(crate) fn hommel<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hommel_impl::<T::Round>)
}

/// Hommel adjustment on ascending-sorted `sorted` in `[0.0, 1.0]` for `n`
/// total comparisons (treating `n - sorted.len()` missing values as `1.0`).
///
/// Uses an exact lower convex hull (Meijer, Krebs, & Goeman, 2019) in `O(sorted.len())`
/// time after sorting. When `p_max < f64::MIN_POSITIVE`, `SUBNORMAL = true`
/// lifts values by `2^768` so homogeneous hull predicates stay free of x86
/// subnormal FP assists.
fn hommel_impl<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    #[cold]
    #[inline(never)]
    fn dispatch_subnormal<const LARGE: bool, R: RoundTarget>(
        sorted: &mut [f64],
        n: usize,
        p_max: f64,
    ) {
        hommel_exact_hull::<LARGE, true, R>(sorted, n, p_max);
    }

    if n <= 1 || sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if n == 2 {
        hochberg_sorted::<R>(sorted, n);
        return;
    }
    let p_max = if n == sorted.len() {
        sorted[sorted.len() - 1]
    } else {
        1.0
    };
    let subnormal = p_max < f64::MIN_POSITIVE;
    match (R::is_large_mul_usize(n), subnormal) {
        (false, false) => hommel_exact_hull::<false, false, R>(sorted, n, p_max),
        (true, false) => hommel_exact_hull::<true, false, R>(sorted, n, p_max),
        (false, true) => dispatch_subnormal::<false, R>(sorted, n, p_max),
        (true, true) => dispatch_subnormal::<true, R>(sorted, n, p_max),
    }
}

#[inline]
fn hommel_mul_j<const LARGE: bool, const SUBNORMAL: bool, R: RoundTarget>(
    val: f64,
    j: usize,
) -> f64 {
    if SUBNORMAL {
        round_mul_usize(val, j, R::TIE)
    } else {
        mul_usize_exact::<LARGE, R>(val, j)
    }
}

#[inline]
fn hommel_cap_at<const LARGE: bool, const SUBNORMAL: bool, R: RoundTarget>(
    opt_caps: &[(usize, f64)],
    idx: usize,
    pad: usize,
    p_max: f64,
) -> f64 {
    let (denom, y_opt_work) = opt_caps[idx];
    if denom == 0 {
        p_max
    } else if SUBNORMAL {
        min_non_nan(
            p_max,
            round_mul_div_u64(unlift_subnormal(y_opt_work), pad + idx + 1, denom, R::TIE),
        )
    } else {
        min_non_nan(
            p_max,
            scale_ratio_u64::<LARGE, R>(y_opt_work, pad + idx + 1, denom),
        )
    }
}

enum CapFilter {
    Break,
    Skip,
    Check,
}

#[inline]
fn hommel_filter_cap<const SUBNORMAL: bool>(
    val_work: f64,
    j: usize,
    denom: usize,
    y_opt_work: f64,
    p_max_work: f64,
) -> CapFilter {
    let scaled_work = val_work * usize_to_f64::<false>(j);
    let p_max_hi = if SUBNORMAL {
        p_max_work * (1.0 + 4.0 * f64::EPSILON)
    } else {
        p_max_work
    };
    if scaled_work > p_max_hi {
        return CapFilter::Skip;
    }
    let lhs = val_work * usize_to_f64::<false>(denom);
    if lhs > y_opt_work * (1.0 + 4.0 * f64::EPSILON) {
        return CapFilter::Skip;
    }
    let p_max_lo = if SUBNORMAL {
        p_max_work * (1.0 - 4.0 * f64::EPSILON)
    } else {
        p_max_work
    };
    if scaled_work < p_max_lo && lhs < y_opt_work * (1.0 - 4.0 * f64::EPSILON) {
        return CapFilter::Break;
    }
    CapFilter::Check
}

fn hommel_exact_hull<const LARGE: bool, const SUBNORMAL: bool, R: RoundTarget>(
    sorted: &mut [f64],
    n: usize,
    p_max: f64,
) {
    let lp = sorted.len();
    let pad = n - lp;
    let p_max_work = if SUBNORMAL {
        lift_subnormal(p_max)
    } else {
        p_max
    };
    let opt_caps = hommel_hull_caps::<SUBNORMAL>(sorted, n);

    let mut suffix_start = lp;
    let mut suffix_max = 0.0_f64;
    let mut suffix_dirty = false;
    for slot in sorted.iter_mut() {
        let val = *slot;
        let val_work = if SUBNORMAL { lift_subnormal(val) } else { val };
        while suffix_start > 0 {
            let idx = suffix_start - 1;
            let j = pad + suffix_start;
            let (denom, y_opt_work) = opt_caps[idx];
            if denom == 0 {
                if SUBNORMAL && !LARGE {
                    let scaled_work = val_work * usize_to_f64::<false>(j);
                    if scaled_work < p_max_work * (1.0 - 4.0 * f64::EPSILON) {
                        break;
                    }
                    if scaled_work > p_max_work * (1.0 + 4.0 * f64::EPSILON) {
                        suffix_max = p_max;
                        suffix_dirty = false;
                        suffix_start -= 1;
                        continue;
                    }
                }
                if hommel_mul_j::<LARGE, SUBNORMAL, R>(val, j) <= p_max {
                    break;
                }
                suffix_max = p_max;
                suffix_dirty = false;
                suffix_start -= 1;
                continue;
            }
            if !LARGE {
                match hommel_filter_cap::<SUBNORMAL>(val_work, j, denom, y_opt_work, p_max_work) {
                    CapFilter::Break => break,
                    CapFilter::Skip => {
                        suffix_start -= 1;
                        suffix_dirty = true;
                        continue;
                    }
                    CapFilter::Check => {}
                }
            }
            let cap = hommel_cap_at::<LARGE, SUBNORMAL, R>(&opt_caps, idx, pad, p_max);
            if hommel_mul_j::<LARGE, SUBNORMAL, R>(val, j) <= cap {
                break;
            }
            suffix_max = cap;
            suffix_dirty = false;
            suffix_start -= 1;
        }
        if suffix_dirty {
            suffix_max = hommel_cap_at::<LARGE, SUBNORMAL, R>(&opt_caps, suffix_start, pad, p_max);
            suffix_dirty = false;
        }
        let adjusted = max_non_nan(
            hommel_mul_j::<LARGE, SUBNORMAL, R>(val, pad + suffix_start),
            suffix_max,
        );
        *slot = clamp_one(adjusted);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use proptest::prelude::*;

    use super::*;
    use crate::numeric::exact::{round_mul_div_u64, round_mul_usize};
    use crate::numeric::rounding::TieBreak;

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
    fn hommel_matches_expected_values_on_unsorted_input() {
        let mut unsorted = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        hommel(unsorted.iter_mut(), None).expect("valid p-values");
        for (g, w) in unsorted.iter().zip([0.08, 0.005, 0.2, 0.04, 0.1]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn hommel_matches_expected_values_on_padded_input() {
        let mut padded = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        hommel(padded.iter_mut(), Some(8)).expect("valid p-values");
        for (g, w) in padded.iter().zip([0.2, 0.008, 0.8, 0.07, 0.25]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn hommel_preserves_ties_with_padding() {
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
