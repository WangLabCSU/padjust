use crate::Float;
use crate::numeric::RoundTarget;
use crate::numeric::exact::round_mul_usize;
use crate::numeric::scale::mul_usize_exact;
use crate::numeric::subnormal::prefix_len as subnormal_prefix_len;
use crate::pvalues::Sortable;

use super::scan::{clamp_one, max_non_nan};

pub(crate) fn holm<T: Float>(mut input: Sortable<'_, T>) {
    let n = input.n();
    if n >= 2 {
        // If at most `n / 2` finite p-values lie at or below `threshold > 2 / n`,
        // the first excluded rank `k + 1` has multiplier `n - k >= n / 2`, so
        // `(n - k) * p_(k+1) > 1` and every excluded value adjusts to `1.0`.
        let threshold = (2.0 / (n as f64)) * (1.0 + 4.0 * f64::EPSILON);
        input.prefill_above(threshold, n / 2, T::ONE);
    }
    input.with_sorted(|sorted| holm_sorted::<T::Round>(sorted, n));
}

fn holm_sorted<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if R::is_large_mul_usize(n) {
        holm_impl::<true, R>(sorted, n);
    } else {
        holm_impl::<false, R>(sorted, n);
    }
}

fn holm_impl<const LARGE: bool, R: RoundTarget>(sorted: &mut [f64], n: usize) {
    // Holm (1979): step-down cumulative max of `factor * p` (`factor = n - step`), capped at `1.0`.
    let sub_end = subnormal_prefix_len(sorted);
    let mut running_max = if sub_end > 0 {
        holm_subnormal_prefix::<R>(&mut sorted[..sub_end], n)
    } else {
        0.0_f64
    };
    for (step, slot) in sorted[sub_end..].iter_mut().enumerate() {
        if running_max < 1.0 {
            let scaled = mul_usize_exact::<LARGE, R>(*slot, n - (sub_end + step));
            running_max = max_non_nan(running_max, clamp_one(scaled));
        }
        *slot = running_max;
    }
}

#[cold]
#[inline(never)]
fn holm_subnormal_prefix<R: RoundTarget>(sorted: &mut [f64], n: usize) -> f64 {
    let mut running_max = 0.0_f64;
    for (step, slot) in sorted.iter_mut().enumerate() {
        if running_max < 1.0 {
            let scaled = round_mul_usize(*slot, n - step, R::TIE);
            running_max = max_non_nan(running_max, clamp_one(scaled));
        }
        *slot = running_max;
    }
    running_max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holm_enforces_step_down_cummax() {
        // 3 * 0.01 = 0.03; 2 * 0.012 = 0.024 -> held at 0.03; 1 * 0.04 = 0.04
        let mut got = [0.01_f64, 0.012, 0.04];
        holm(Sortable::try_from_slice(&mut got, None).expect("valid"));
        let want = [0.03, 0.03, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn holm_supports_n_greater_than_len() {
        // 5 * 0.1 = 0.5, 4 * 0.3 = 1.2 -> 1.0
        let mut padded = [0.1_f64, 0.3];
        holm(Sortable::try_from_slice(&mut padded, Some(5)).expect("valid"));
        assert!((padded[0] - 0.5).abs() <= 1e-15);
        assert_eq!(padded[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn holm_pruned_f64_matches_full_sort_around_threshold() {
        let mut values: alloc::vec::Vec<f64> = (0..800_usize)
            .map(|i| match i {
                10 => 0.000_5,
                20 => 2.0 / 800.0,
                30 => f64::from_bits((2.0 / 800.0_f64).to_bits() + 1),
                40 => f64::NAN,
                i if i % 2 == 0 => 0.5 + (i as f64) * 1e-4,
                _ => 0.2 + (i as f64) * 1e-4,
            })
            .collect();
        let mut reference = values.clone();
        holm(Sortable::try_from_slice(&mut values, None).expect("valid pruned holm"));
        let input = Sortable::try_from_slice(&mut reference, None).expect("valid full holm");
        let n = input.n();
        input.with_sorted(|sorted| holm_sorted::<crate::numeric::RoundF64>(sorted, n));
        assert_eq!(
            values
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>(),
            reference
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>()
        );
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "construct matching f32 test slice from f64 inputs"
    )]
    fn holm_pruned_f32_matches_full_sort_around_threshold() {
        let mut values: alloc::vec::Vec<f32> = (0..800_usize)
            .map(|i| match i {
                10 => 0.000_5_f64 as f32,
                20 => (2.0 / 800.0_f64) as f32,
                30 => f64::from_bits((2.0 / 800.0_f64).to_bits() + 1) as f32,
                40 => f32::NAN,
                i if i % 2 == 0 => (0.5 + (i as f64) * 1e-4) as f32,
                _ => (0.2 + (i as f64) * 1e-4) as f32,
            })
            .collect();
        let mut reference = values.clone();
        holm(Sortable::try_from_slice(&mut values, None).expect("valid pruned f32 holm"));
        let input = Sortable::try_from_slice(&mut reference, None).expect("valid full f32 holm");
        let n = input.n();
        input.with_sorted(|sorted| holm_sorted::<crate::numeric::RoundF32>(sorted, n));
        assert_eq!(
            values
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>(),
            reference
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>()
        );
    }
}
