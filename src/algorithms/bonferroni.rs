use crate::Float;
use crate::numeric::RoundTarget;
use crate::numeric::scale::{mul_usize_exact, usize_to_f64};
use crate::pvalues::PValues;

use super::scan::clamp_one;

pub(crate) fn bonferroni<T: Float>(input: PValues<'_, T>) {
    #[cold]
    #[inline(never)]
    fn bonferroni_large<T: Float>(input: PValues<'_, T>, n: usize) {
        input.with_unsorted(
            |x| *x = T::from_f64(clamp_one(mul_usize_exact::<true, T::Round>((*x).into(), n))),
            |x| {
                if !x.is_nan() {
                    *x = T::from_f64(clamp_one(mul_usize_exact::<true, T::Round>((*x).into(), n)));
                }
            },
        );
    }

    if input.is_empty() {
        return;
    }
    let n = input.n();
    if T::Round::is_large_mul_usize(n) {
        bonferroni_large(input, n);
        return;
    }
    let count = usize_to_f64::<false>(n);
    input.with_unsorted(
        |x| *x = T::from_f64(clamp_one((*x).into() * count)),
        |x| {
            // Compute and blend branchlessly instead of `if !x.is_nan()` so the
            // loop stays SIMD-vectorized without branch mispredictions on random
            // `NaN`s, while preserving original `NaN` payloads (`clamp_one(NaN)`
            // would otherwise produce `1.0`).
            let raw = *x;
            let adj = T::from_f64(clamp_one(raw.into() * count));
            *x = if raw.is_nan() { raw } else { adj };
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonferroni_scales_by_n_and_clamps_to_one() {
        let mut values = [0.0_f64, 0.0625, 0.25, 0.5, 1.0];
        bonferroni(PValues::try_from_slice(&mut values, None).expect("valid p-values"));
        assert_eq!(
            values.map(f64::to_bits),
            [0.0_f64, 0.3125, 1.0, 1.0, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn bonferroni_supports_n_greater_than_len() {
        let mut values = [0.0625_f64, 0.15];
        bonferroni(PValues::try_from_slice(&mut values, Some(10)).expect("valid p-values"));
        assert_eq!(values.map(f64::to_bits), [0.625_f64, 1.0].map(f64::to_bits));
    }

    #[test]
    fn bonferroni_sparse_slice_preserves_nan_payloads() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = [0.0625_f64, nan, 0.3];
        bonferroni(PValues::try_from_slice(&mut values, Some(4)).expect("valid p-values"));
        assert_eq!(
            values.map(f64::to_bits),
            [0.25_f64, nan, 1.0].map(f64::to_bits)
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn bonferroni_preserves_exact_low_bits_for_large_n() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 1;
        let p = 0.05_f64 * (f64::EPSILON / 2.0);
        let mut buf = [p];
        bonferroni(PValues::try_from_slice(&mut buf, Some(n)).expect("valid"));
        assert_eq!(buf[0].to_bits(), 0.05_f64.to_bits() + 1);
    }
}
