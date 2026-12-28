mod harmonic;

use crate::Float;
use crate::numeric::RoundTarget;
use crate::pvalues::Sortable;

use self::harmonic::Harmonic;
use super::prune::prune_above;
use super::scan::cummin_two_float_ratio;

pub(crate) fn benjamini_yekutieli<T: Float>(mut input: Sortable<'_, T>) {
    let m = input.len();
    let n = input.n();
    if n > 1 {
        // Every finite p-value has rank `j <= m`, so any `p > m / (n * H_n)`
        // satisfies `(n * H_n / j) * p > 1` unconditionally and cannot pull the
        // reverse cumulative minimum below `1.0`.
        let scale_hi = Harmonic::new(n).scale().hi();
        let threshold = ((m as f64) / scale_hi) * (1.0 + 8.0 * f64::EPSILON);
        let Some(remaining) = prune_above(input, threshold, m, T::ONE) else {
            return;
        };
        input = remaining;
    }
    if let Some(mut sorted) = input.sort() {
        benjamini_yekutieli_impl::<T::Round>(sorted.as_mut_slice(), n);
    }
}

fn benjamini_yekutieli_impl<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    let harmonic = Harmonic::new(n);
    cummin_two_float_ratio::<R, _>(
        sorted,
        1.0,
        harmonic.scale(),
        harmonic.margin_factor(),
        |p, rank| harmonic.exact::<R>(p, rank),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn by_applies_harmonic_scaled_reverse_cummin() {
        let mut p = [0.015_f64, 0.09, 0.09, 0.6];
        benjamini_yekutieli(Sortable::try_from_slice(&mut p, None).expect("valid"));
        let want = [0.125, 0.25, 0.25, 1.0];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn by_matches_expected_values_at_n_1000() {
        let mut large = [1e-5_f64, 1e-4, 1e-3];
        benjamini_yekutieli(Sortable::try_from_slice(&mut large, Some(1000)).expect("valid"));
        let want_large: [f64; 3] = [0.074_854_708_605_503_46, 0.374_273_543_027_517_25, 1.0];
        for (g, w) in large.iter().zip(want_large) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn by_scales_subnormal_values() {
        let mut p = [f64::from_bits(3885); 2];
        benjamini_yekutieli(Sortable::try_from_slice(&mut p, Some(66)).expect("valid"));
        assert_eq!(p.map(f64::to_bits), [612_105; 2]);
    }

    #[test]
    fn by_preserves_f32_precision_for_large_n() {
        let mut p = [2.7e-11_f32];
        benjamini_yekutieli(
            Sortable::try_from_slice(&mut p, Some(100_000_000)).expect("valid f32"),
        );
        assert_eq!(p[0].to_bits(), 0.051_294_32_f32.to_bits());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn by_keeps_the_full_count_in_the_harmonic_number_and_scale() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 89;
        let mut p = [1.487_675_593_060_804_9e-19_f64];
        benjamini_yekutieli(Sortable::try_from_slice(&mut p, Some(n)).expect("valid"));
        assert_eq!(p[0].to_bits(), 0.05_f64.to_bits() + 1);

        let exact_limit = 1_usize << f64::MANTISSA_DIGITS;
        let mut boundary = [1.812_570_777_704_738e-19_f64];
        benjamini_yekutieli(
            Sortable::try_from_slice(&mut boundary, Some(exact_limit)).expect("valid"),
        );
        assert_eq!(
            boundary[0].to_bits(),
            0.060_919_557_535_237_305_f64.to_bits()
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn by_rounds_adjusted_values_at_usize_max() {
        let inv_n = 1.0 / (usize::MAX as f64);
        let mut extreme = [0.01 * inv_n, inv_n];
        benjamini_yekutieli(
            Sortable::try_from_slice(&mut extreme, Some(usize::MAX)).expect("valid"),
        );
        let expected = [0.449_386_352_207_380_3_f64, 1.0];
        assert_eq!(extreme.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "construct matching f32 test slice from f64 inputs"
    )]
    fn by_pruned_path_matches_full_sort_around_threshold() {
        let base: alloc::vec::Vec<f64> = (0..800_usize)
            .map(|i| match i {
                10 => 0.001,
                20 => 0.135,
                30 => 0.145,
                40 => f64::NAN,
                i if i % 2 == 0 => 0.6 + (i as f64) * 1e-4,
                _ => 0.3 + (i as f64) * 1e-4,
            })
            .collect();
        let mut values = base.clone();
        let mut reference = base.clone();
        benjamini_yekutieli(
            Sortable::try_from_slice(&mut values, Some(1000)).expect("valid pruned by"),
        );
        let input = Sortable::try_from_slice(&mut reference, Some(1000)).expect("valid full by");
        let n = input.n();
        if let Some(mut sorted) = input.sort() {
            benjamini_yekutieli_impl::<crate::numeric::RoundF64>(sorted.as_mut_slice(), n);
        }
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

        let mut values32: alloc::vec::Vec<f32> = base.iter().map(|&v| v as f32).collect();
        let mut reference32 = values32.clone();
        benjamini_yekutieli(
            Sortable::try_from_slice(&mut values32, Some(1000)).expect("valid pruned f32 by"),
        );
        let input =
            Sortable::try_from_slice(&mut reference32, Some(1000)).expect("valid full f32 by");
        let n = input.n();
        if let Some(mut sorted) = input.sort() {
            benjamini_yekutieli_impl::<crate::numeric::RoundF32>(sorted.as_mut_slice(), n);
        }
        assert_eq!(
            values32
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>(),
            reference32
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>()
        );
    }

    #[test]
    fn by_preserves_mixed_signed_zero_bits_across_pruned_and_full_paths() {
        let mut base = alloc::vec![0.9_f32; 800];
        base[0] = 0.0;
        base[1] = -0.0;
        base[2] = 0.5;
        base[3] = -0.0;
        base[4] = 0.0;

        let mut pruned = base.clone();
        let mut full = base;
        benjamini_yekutieli(Sortable::try_from_slice(&mut pruned, None).expect("valid pruned by"));
        let input = Sortable::try_from_slice(&mut full, None).expect("valid full by");
        let n = input.n();
        if let Some(mut sorted) = input.sort() {
            benjamini_yekutieli_impl::<crate::numeric::RoundF32>(sorted.as_mut_slice(), n);
        }

        assert_eq!(pruned[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(pruned[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(pruned[3].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(pruned[4].to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            pruned
                .iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>(),
            full.iter()
                .map(|v| v.to_bits())
                .collect::<alloc::vec::Vec<_>>()
        );
    }
}
