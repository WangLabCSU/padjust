mod harmonic;

use crate::numeric::RoundTarget;
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use self::harmonic::Harmonic;
use super::scan::cummin_two_float_ratio;

pub(crate) fn benjamini_yekutieli_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, benjamini_yekutieli_impl::<T::Round>)
}

pub(crate) fn benjamini_yekutieli<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, benjamini_yekutieli_impl::<T::Round>)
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
        benjamini_yekutieli(p.iter_mut(), None).expect("valid p-values");
        let want = [0.125, 0.25, 0.25, 1.0];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn by_matches_expected_values_at_n_1000() {
        let mut large = [1e-5_f64, 1e-4, 1e-3];
        benjamini_yekutieli(large.iter_mut(), Some(1000)).expect("valid p-values");
        let want_large: [f64; 3] = [0.074_854_708_605_503_46, 0.374_273_543_027_517_25, 1.0];
        for (g, w) in large.iter().zip(want_large) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn by_preserves_negative_zero() {
        let mut values = [-0.0_f64];
        benjamini_yekutieli(values.iter_mut(), Some(65)).expect("valid p-value");
        assert!(values[0].is_sign_negative());
    }

    #[test]
    fn by_scales_subnormal_values() {
        let mut p = [f64::from_bits(3885); 2];
        benjamini_yekutieli(p.iter_mut(), Some(66)).expect("valid p-values");
        assert_eq!(p.map(f64::to_bits), [612_105; 2]);
    }

    #[test]
    fn by_preserves_f32_precision_for_large_n() {
        let mut p = [2.7e-11_f32];
        benjamini_yekutieli(p.iter_mut(), Some(100_000_000)).expect("valid f32");
        assert_eq!(p[0].to_bits(), 0.051_294_32_f32.to_bits());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn by_keeps_the_full_count_in_the_harmonic_number_and_scale() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 89;
        let mut p = [1.487_675_593_060_804_9e-19_f64];
        benjamini_yekutieli(p.iter_mut(), Some(n)).expect("valid p-value");
        assert_eq!(p[0].to_bits(), 0.05_f64.to_bits() + 1);

        let exact_limit = 1_usize << f64::MANTISSA_DIGITS;
        let mut boundary = [1.812_570_777_704_738e-19_f64];
        benjamini_yekutieli(boundary.iter_mut(), Some(exact_limit)).expect("valid p-value");
        assert_eq!(
            boundary[0].to_bits(),
            0.060_919_557_535_237_305_f64.to_bits()
        );
    }

    #[test]
    fn by_handles_usize_max_in_constant_time() {
        let inv_n = 1.0 / (usize::MAX as f64);
        let mut extreme = [0.01 * inv_n, inv_n];
        benjamini_yekutieli(extreme.iter_mut(), Some(usize::MAX)).expect("valid p-values");
        assert!(0.0 < extreme[0] && extreme[0] < 1.0);
        assert_eq!(extreme[1].to_bits(), 1.0_f64.to_bits());
    }
}
