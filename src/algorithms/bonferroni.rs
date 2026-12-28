use crate::Float;
use crate::numeric::RoundTarget;
use crate::numeric::scale::{mul_usize_exact, usize_to_f64};
use crate::pvalues::{PValues, Storage};

use super::scan::clamp_one;

pub(crate) fn bonferroni<T: Float>(input: PValues<'_, T>) {
    #[cold]
    #[inline(never)]
    fn bonferroni_large<T: Float>(storage: Storage<'_, T>, n: usize) {
        match storage {
            Storage::DenseSlice(p) => {
                for x in p {
                    *x = T::from_f64(clamp_one(mul_usize_exact::<true, T::Round>((*x).into(), n)));
                }
            }
            Storage::SparseSlice(p) => {
                for x in p {
                    if !x.is_nan() {
                        *x = T::from_f64(clamp_one(mul_usize_exact::<true, T::Round>(
                            (*x).into(),
                            n,
                        )));
                    }
                }
            }
            Storage::Slots(slots) => {
                for slot in slots {
                    *slot = T::from_f64(clamp_one(mul_usize_exact::<true, T::Round>(
                        (*slot).into(),
                        n,
                    )));
                }
            }
        }
    }

    if input.is_empty() {
        return;
    }
    let n = input.n();
    if T::Round::is_large_mul_usize(n) {
        bonferroni_large(input.into_storage(), n);
        return;
    }
    let count = usize_to_f64::<false>(n);
    match input.into_storage() {
        Storage::DenseSlice(p) => {
            for x in p {
                *x = T::from_f64(clamp_one((*x).into() * count));
            }
        }
        Storage::SparseSlice(p) => {
            // Compute and blend branchlessly instead of `if !x.is_nan()` so the
            // loop stays SIMD-vectorized without branch mispredictions on random
            // `NaN`s, while preserving original `NaN` payloads (`clamp_one(NaN)`
            // would otherwise produce `1.0`).
            for x in p {
                let raw = *x;
                let adj = T::from_f64(clamp_one(raw.into() * count));
                *x = if raw.is_nan() { raw } else { adj };
            }
        }
        Storage::Slots(slots) => {
            for slot in slots {
                *slot = T::from_f64(clamp_one((*slot).into() * count));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonferroni_scales_by_n_and_clamps_to_one() {
        let input = [0.0_f64, 0.01, 0.25, 0.5, 1.0];
        let want = [0.0, 0.05, 1.0, 1.0, 1.0];

        let mut via_iter = input;
        bonferroni(PValues::try_from_iter(via_iter.iter_mut(), None).expect("valid p-values"));
        for (g, w) in via_iter.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut via_slice = input;
        bonferroni(PValues::try_from_slice(&mut via_slice, None).expect("valid p-values"));
        for (g, w) in via_slice.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn bonferroni_supports_n_greater_than_len() {
        let mut via_iter = [0.02_f64, 0.15];
        bonferroni(PValues::try_from_iter(via_iter.iter_mut(), Some(10)).expect("valid p-values"));
        assert!((via_iter[0] - 0.2).abs() <= 1e-15);
        assert_eq!(via_iter[1].to_bits(), 1.0_f64.to_bits());

        let mut via_slice = [0.02_f64, 0.15];
        bonferroni(PValues::try_from_slice(&mut via_slice, Some(10)).expect("valid p-values"));
        assert!((via_slice[0] - 0.2).abs() <= 1e-15);
        assert_eq!(via_slice[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn bonferroni_slice_preserves_nans() {
        let mut with_nan = [0.01_f64, f64::from_bits(0x7ff8_0000_0000_0042), 0.3];
        bonferroni(PValues::try_from_slice(&mut with_nan, Some(4)).expect("valid p-values"));
        assert!((with_nan[0] - 0.04).abs() <= 1e-15);
        assert_eq!(with_nan[1].to_bits(), 0x7ff8_0000_0000_0042);
        assert_eq!(with_nan[2].to_bits(), 1.0_f64.to_bits());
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
