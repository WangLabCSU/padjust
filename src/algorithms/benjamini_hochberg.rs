use crate::exact::{TieBreak, round_mul_div_u64};
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use super::{
    is_large_usize, lift_subnormal, lifted_upper_bound, min_non_nan, scale_ratio_u64,
    subnormal_prefix_len, upper_bound, usize_to_f64,
};

pub(crate) fn benjamini_hochberg_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, benjamini_hochberg_sorted)
}

pub(crate) fn benjamini_hochberg<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, benjamini_hochberg_sorted)
}

pub(super) fn benjamini_hochberg_sorted(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if is_large_usize(n) {
        benjamini_hochberg_impl::<true>(sorted, n);
    } else {
        benjamini_hochberg_impl::<false>(sorted, n);
    }
}

#[inline(never)]
fn benjamini_hochberg_impl<const LARGE: bool>(sorted: &mut [f64], n: usize) {
    let nf = usize_to_f64::<LARGE>(n);
    let lp = sorted.len();
    let sub_end = subnormal_prefix_len(sorted);
    let mut running_min = 1.0_f64;
    let mut bound = upper_bound(running_min);
    for (step, slot) in sorted[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p = *slot;
            if p * nf <= bound * usize_to_f64::<LARGE>(rank) {
                running_min = min_non_nan(running_min, scale_ratio_u64::<LARGE>(p, n, rank));
                bound = upper_bound(running_min);
            }
        }
        *slot = running_min;
    }
    if sub_end > 0 {
        bh_subnormal_prefix::<LARGE>(&mut sorted[..sub_end], n, nf, running_min);
    }
}

#[cold]
fn bh_subnormal_prefix<const LARGE: bool>(
    sorted: &mut [f64],
    n: usize,
    nf: f64,
    mut running_min: f64,
) {
    let mut bound_lifted = lifted_upper_bound(running_min);
    let len = sorted.len();
    for (step, slot) in sorted.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = len - step;
            let p = *slot;
            if p == 0.0 {
                running_min = p;
                bound_lifted = 0.0;
            } else {
                let p_lifted = lift_subnormal(p);
                if p_lifted * nf <= bound_lifted * usize_to_f64::<LARGE>(rank) {
                    let cand = round_mul_div_u64(p, n, rank, TieBreak::ToEven);
                    running_min = min_non_nan(running_min, cand);
                    bound_lifted = lifted_upper_bound(running_min);
                }
            }
        }
        *slot = running_min;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bh_applies_reverse_cummin_rank_scaling() {
        // Reverse: 4/4*0.04=0.04, 4/3*0.035=0.0466->0.04, 4/2*0.03=0.06->0.04, 4/1*0.005=0.02
        let mut got = [0.005_f64, 0.03, 0.035, 0.04];
        benjamini_hochberg(got.iter_mut(), None).expect("valid p-values");
        let want = [0.02, 0.04, 0.04, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn bh_assigns_identical_bits_to_ties() {
        let mut ties = [0.02_f64, 0.02, 0.02];
        benjamini_hochberg(ties.iter_mut(), None).expect("valid p-values");
        assert!((ties[0] - 0.02).abs() <= 1e-15);
        assert_eq!(ties[0].to_bits(), ties[1].to_bits());
        assert_eq!(ties[1].to_bits(), ties[2].to_bits());
    }

    #[test]
    fn bh_supports_n_greater_than_len() {
        // 6/2 * 0.1 = 0.3, 6/1 * 0.04 = 0.24
        let mut padded = [0.04_f64, 0.1];
        benjamini_hochberg(padded.iter_mut(), Some(6)).expect("valid p-values");
        assert!((padded[0] - 0.24).abs() <= 1e-15);
        assert!((padded[1] - 0.3).abs() <= 1e-15);
    }

    #[test]
    fn bh_f32_rounds_to_significance_threshold_once() {
        let mut p = [0.001_f32, 0.01, 0.0375, 0.2];
        benjamini_hochberg(p.iter_mut(), None).expect("valid f32");
        assert_eq!(p[2].to_bits(), 0.05_f32.to_bits());
    }

    #[test]
    fn bh_rounds_single_quotient_exactly_at_midpoint() {
        // Exact `(0.9771689497716894_f64 * 219) / 214 == 1 - 2^-54` (rounds to even 1.0).
        let mut p = [0.0_f64; 214];
        p[213] = 0.977_168_949_771_689_4;
        benjamini_hochberg(p.iter_mut(), Some(219)).expect("valid p-values");
        assert_eq!(p[213].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn bh_avoids_double_rounding_on_non_binary_rank() {
        // Exact `7 * p / 3` rounds differently from `(7.0 / 3.0) * p`.
        let p_val = 0.094_732_603_048_299_67_f64;
        let mut p = [0.001_f64, 0.01, p_val];
        benjamini_hochberg(p.iter_mut(), Some(7)).expect("valid p-values");
        let exact = crate::exact::round_mul_div_u64(p_val, 7, 3, crate::exact::TieBreak::ToEven);
        assert_eq!(p[2].to_bits(), exact.to_bits());
    }
}
