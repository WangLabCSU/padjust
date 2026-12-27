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
