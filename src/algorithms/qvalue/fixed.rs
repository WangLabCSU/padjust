use crate::algorithms::benjamini_hochberg::benjamini_hochberg_sorted;
use crate::algorithms::scan::cummin_two_float_ratio;
use crate::numeric::exact::round_big_ratio;
use crate::numeric::rounding::decompose_pos;
use crate::numeric::scale::{is_large_usize, usize_to_f64};
use crate::numeric::{BigUint, RoundTarget, TwoFloat};

pub(super) fn qvalue_fixed<R: RoundTarget>(sorted: &mut [f64], n: usize, pi0: f64) {
    if pi0.to_bits() == 1.0_f64.to_bits() {
        return benjamini_hochberg_sorted::<R>(sorted, n);
    }
    let scale = if is_large_usize(n) {
        TwoFloat::from(pi0) * TwoFloat::from(n)
    } else {
        TwoFloat::new_mul_with_fma(pi0, usize_to_f64::<false>(n))
    };
    cummin_two_float_ratio::<R, _>(sorted, pi0, scale, 64.0, |p, rank| {
        qvalue_fixed_exact::<R>(p, pi0, n, rank)
    });
}

#[cold]
#[inline(never)]
fn qvalue_fixed_exact<R: RoundTarget>(p: f64, pi0: f64, n: usize, rank: usize) -> f64 {
    if p == 0.0 {
        return p;
    }
    let (mp, ep) = decompose_pos(p);
    let (mpi, epi) = decompose_pos(pi0);
    let num = BigUint::from_u128(u128::from(mp) * (n as u128)).mul_u64(mpi);
    let den = BigUint::from_u64(rank as u64);
    round_big_ratio(&num, &den, ep + epi, R::TIE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;

    #[test]
    fn qvalue_fixed_scales_bh_values() {
        let mut sorted = [0.005_f64, 0.03, 0.035, 0.04];
        qvalue_fixed::<RoundF64>(&mut sorted, 4, 0.5);
        for (g, w) in sorted.iter().zip([0.01, 0.02, 0.02, 0.02]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_fixed_caps_padded_values_at_pi0() {
        let mut sorted = [0.04_f64, 0.5];
        qvalue_fixed::<RoundF64>(&mut sorted, 6, 0.5);
        assert!((sorted[0] - 0.12).abs() <= 1e-15);
        assert_eq!(sorted[1].to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn qvalue_fixed_scales_single_element() {
        let mut sorted = [0.2_f64];
        qvalue_fixed::<RoundF64>(&mut sorted, 1, 0.5);
        assert!((sorted[0] - 0.1).abs() <= 1e-15);
    }

    #[test]
    fn qvalue_fixed_matches_bioconductor_at_threshold() {
        let mut sorted = [0.0625_f64; 3];
        qvalue_fixed::<RoundF64>(&mut sorted, 3, 0.8);
        assert_eq!(sorted.map(f64::to_bits), [0.05_f64.to_bits(); 3]);
    }

    #[test]
    fn qvalue_fixed_unit_pi0_preserves_exact_threshold() {
        let mut sorted = [0.05_f64; 3];
        qvalue_fixed::<RoundF64>(&mut sorted, 3, 1.0);
        assert_eq!(sorted.map(f64::to_bits), [0.05_f64.to_bits(); 3]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn qvalue_fixed_keeps_low_bits_for_large_n() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 1;
        let p = 0.05_f64 * f64::EPSILON;
        let mut sorted = [p];
        qvalue_fixed::<RoundF64>(&mut sorted, n, 0.5);
        assert_eq!(sorted[0].to_bits(), 0.05_f64.to_bits() + 1);

        let mut shrunk = [1.110_223_024_625_156_6e-17_f64];
        qvalue_fixed::<RoundF64>(&mut shrunk, (1_usize << 56) + 5, 0.0625);
        assert_eq!(shrunk[0].to_bits(), 0.050_000_000_000_000_01_f64.to_bits());
    }
}
