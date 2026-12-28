use crate::Float;
use crate::numeric::RoundTarget;
use crate::numeric::exact::round_mul_usize;
use crate::numeric::scale::mul_usize_exact;
use crate::numeric::subnormal::prefix_len as subnormal_prefix_len;
use crate::pvalues::Sortable;

use super::scan::min_non_nan;

pub(crate) fn hochberg<T: Float>(input: Sortable<'_, T>) {
    let n = input.n();
    if let Some(mut sorted) = input.sort() {
        hochberg_sorted::<T::Round>(sorted.as_mut_slice(), n);
    }
}

pub(super) fn hochberg_sorted<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if R::is_large_mul_usize(n) {
        hochberg_impl::<true, R>(sorted, n);
    } else {
        hochberg_impl::<false, R>(sorted, n);
    }
}

fn hochberg_impl<const LARGE: bool, R: RoundTarget>(sorted: &mut [f64], n: usize) {
    let lp = sorted.len();
    let base = n - lp + 1;
    let sub_end = subnormal_prefix_len(sorted);
    let mut running_min = 1.0_f64;
    // Hochberg (1988): step-up reverse cumulative min of `factor * p` (capped at `1.0`),
    // where `factor = (n - lp + 1) + step` grows toward `n` as rank decreases.
    for (step, slot) in sorted[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            running_min = min_non_nan(running_min, mul_usize_exact::<LARGE, R>(*slot, base + step));
        }
        *slot = running_min;
    }
    if sub_end > 0 {
        hochberg_subnormal_prefix::<R>(&mut sorted[..sub_end], n - sub_end + 1, running_min);
    }
}

#[cold]
#[inline(never)]
fn hochberg_subnormal_prefix<R: RoundTarget>(
    sorted: &mut [f64],
    base: usize,
    mut running_min: f64,
) {
    for (step, slot) in sorted.iter_mut().rev().enumerate() {
        let p = *slot;
        if p == 0.0 {
            // `sorted` is ascending, so all remaining entries are already `±0.0`;
            // stopping here preserves each zero's original sign bit.
            break;
        }
        if running_min > 0.0_f64 {
            let scaled = round_mul_usize(p, base + step, R::TIE);
            running_min = min_non_nan(running_min, scaled);
        }
        *slot = running_min;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hochberg_enforces_step_up_cummin() {
        // Reverse pass: 1 * 0.05 = 0.05; 2 * 0.04 = 0.08 -> pulled to 0.05; 3 * 0.01 = 0.03
        let mut got = [0.01_f64, 0.04, 0.05];
        hochberg(Sortable::try_from_slice(&mut got, None).expect("valid"));
        let want = [0.03, 0.05, 0.05];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn hochberg_supports_n_greater_than_len() {
        // Multipliers are 4 for largest, 5 for smallest.
        let mut padded = [0.05_f64, 0.3];
        hochberg(Sortable::try_from_slice(&mut padded, Some(5)).expect("valid"));
        assert!((padded[0] - 0.25).abs() <= 1e-15);
        assert_eq!(padded[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn hochberg_preserves_mixed_signed_zero_bits() {
        let mut sorted = [0.0_f64, -0.0, 0.25];
        hochberg_sorted::<crate::numeric::RoundF64>(&mut sorted, 3);
        assert_eq!(
            sorted.map(f64::to_bits),
            [0.0_f64, -0.0, 0.25].map(f64::to_bits)
        );
    }
}
