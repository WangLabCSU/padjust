use crate::Float;
use crate::numeric::RoundTarget;
use crate::pvalues::Sortable;

use super::scan::max_non_nan;
use super::sidak::{sidak_saturate, sidak_scale};

pub(crate) fn holm_sidak<T: Float>(mut input: Sortable<'_, T>) {
    let n = input.n();
    if n >= 2 {
        // If at most `n / 2` finite p-values lie at or below `threshold > 2 * S / n`,
        // the first excluded rank `k + 1` has exponent `n - k >= n / 2`, so
        // `(n - k) * p_(k+1) > S` and `1 - (1 - p)^exp` saturates to `1.0`.
        let threshold =
            (2.0 * sidak_saturate::<T::Round>() / (n as f64)) * (1.0 + 4.0 * f64::EPSILON);
        input.prefill_above(threshold, n / 2, T::ONE);
    }
    input.with_sorted(|sorted| holm_sidak_impl::<T::Round>(sorted, n));
}

fn holm_sidak_impl<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if n <= 1 || sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    // Holm–Šidák: step-down cumulative max of `1 - (1 - p)^exp` (`exp = n - step`).
    let mut running_max = 0.0_f64;
    for (step, slot) in sorted.iter_mut().enumerate() {
        if running_max < 1.0 {
            let p = *slot;
            let exp = n - step;
            running_max = max_non_nan(running_max, sidak_scale::<R>(p, exp));
        }
        *slot = running_max;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holm_sidak_enforces_step_down_cummax() {
        // 1 - 0.9^3 = 0.271; 1 - 0.9^2 = 0.19 -> held at 0.271; 1 - 0.5^1 = 0.5.
        let mut p = [0.1_f64, 0.1, 0.5];
        holm_sidak(Sortable::try_from_slice(&mut p, None).expect("valid"));
        let want = [0.271, 0.271, 0.5];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn holm_sidak_supports_n_greater_than_len() {
        // Exponents are 3 and 2: 1 - 0.8^3 = 0.488, 1 - 0.5^2 = 0.75.
        let mut p = [0.2_f64, 0.5];
        holm_sidak(Sortable::try_from_slice(&mut p, Some(3)).expect("valid"));
        assert!((p[0] - 0.488).abs() <= 1e-15);
        assert!((p[1] - 0.75).abs() <= 1e-15);
    }

    #[test]
    fn holm_sidak_assigns_identical_bits_to_ties() {
        let mut p = [0.1_f64, 0.1, 0.1];
        holm_sidak(Sortable::try_from_slice(&mut p, None).expect("valid"));
        assert!((p[0] - 0.271).abs() <= 1e-15);
        assert_eq!(p[0].to_bits(), p[1].to_bits());
        assert_eq!(p[1].to_bits(), p[2].to_bits());
    }

    #[test]
    fn holm_sidak_preserves_input_at_unit_exponent() {
        // Last rank has exponent 1, so 0.25 must not drift via expm1(ln1p(-0.25)).
        let mut p = [0.001_f64, 0.25];
        holm_sidak(Sortable::try_from_slice(&mut p, None).expect("valid"));
        assert_eq!(p[1].to_bits(), 0.25_f64.to_bits());
    }

    #[test]
    fn holm_sidak_keeps_running_max_at_unit_exponent() {
        // 1 - 0.8^2 = 0.36 > 0.25, so the running max carries into the unit-exponent rank.
        let mut p = [0.2_f64, 0.25];
        holm_sidak(Sortable::try_from_slice(&mut p, None).expect("valid"));
        assert!((p[0] - 0.36).abs() <= 1e-15);
        assert_eq!(p[1].to_bits(), p[0].to_bits());
    }

    #[test]
    fn holm_sidak_pruned_f64_matches_full_sort_around_threshold() {
        let mut values: alloc::vec::Vec<f64> = (0..800_usize)
            .map(|i| match i {
                10 => 0.001,
                20 => 75.0 / 800.0,
                30 => f64::from_bits((75.0 / 800.0_f64).to_bits() + 1),
                40 => f64::NAN,
                i if i % 2 == 0 => 0.6 + (i as f64) * 1e-4,
                _ => 0.3 + (i as f64) * 1e-4,
            })
            .collect();
        let mut reference = values.clone();
        holm_sidak(Sortable::try_from_slice(&mut values, None).expect("valid pruned"));
        let input = Sortable::try_from_slice(&mut reference, None).expect("valid full");
        let n = input.n();
        input.with_sorted(|sorted| holm_sidak_impl::<crate::numeric::RoundF64>(sorted, n));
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
    fn holm_sidak_pruned_f32_matches_full_sort_around_threshold() {
        let mut values: alloc::vec::Vec<f32> = (0..800_usize)
            .map(|i| match i {
                10 => 0.001_f64 as f32,
                20 => (75.0 / 800.0_f64) as f32,
                30 => f64::from_bits((75.0 / 800.0_f64).to_bits() + 1) as f32,
                40 => f32::NAN,
                i if i % 2 == 0 => (0.6 + (i as f64) * 1e-4) as f32,
                _ => (0.3 + (i as f64) * 1e-4) as f32,
            })
            .collect();
        let mut reference = values.clone();
        holm_sidak(Sortable::try_from_slice(&mut values, None).expect("valid pruned f32"));
        let input = Sortable::try_from_slice(&mut reference, None).expect("valid full f32");
        let n = input.n();
        input.with_sorted(|sorted| holm_sidak_impl::<crate::numeric::RoundF32>(sorted, n));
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
