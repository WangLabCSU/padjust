use crate::numeric::exact::{round_fixed_point, round_mul_usize};
use crate::numeric::rounding::decompose_pos;
use crate::numeric::{BigUint, RoundTarget};

#[cold]
#[inline(never)]
pub(super) fn sidak_tiny<R: RoundTarget>(p: f64, exp: usize) -> f64 {
    round_mul_usize(p, exp, R::TIE_DOWN)
}

/// Adaptive-precision Ziv fixed-point evaluation of `1 - (1 - p)^exp`.
#[cold]
#[inline(never)]
pub(super) fn sidak_exact_ziv<R: RoundTarget>(p: f64, exp: usize) -> f64 {
    let (m, e) = decompose_pos(p);
    // `e <= 0` because `0 < p < 1`. Ensure `w_bits > -e` so `p` is exact.
    let min_bits = e.unsigned_abs() as usize + 64;
    let mut words = (min_bits.div_ceil(64)).max(6);

    loop {
        let w_bits = words * 64;
        let shift = w_bits - (e.unsigned_abs() as usize);
        let one = BigUint::from_u64(1).shl_bits(w_bits);
        let p_big = BigUint::from_u64(m).shl_bits(shift);

        let base = one.sub(&p_big);
        let mut power = base.clone();
        let mut err = 0_u128;
        for bit in (0..exp.ilog2()).rev() {
            let (sq, trunc) = power.mul_fixed_trunc(&power, words);
            power = sq;
            err = 2 * err + u128::from(trunc);
            if exp & (1 << bit) != 0 {
                let (next, trunc) = power.mul_fixed_trunc(&base, words);
                power = next;
                err += u128::from(trunc);
            }
        }

        let power_hi = power.add(&BigUint::from_u128(err));
        let hi_val = one.sub(&power);
        let lo_val = if power_hi >= one {
            BigUint::zero()
        } else {
            one.sub(&power_hi)
        };

        let lo_f64 = round_fixed_point(&lo_val, w_bits, R::TIE).min(1.0);
        let hi_f64 = round_fixed_point(&hi_val, w_bits, R::TIE).min(1.0);
        if let Some(val) = R::ziv_accept(lo_f64, hi_f64) {
            return val;
        }
        words *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;

    #[test]
    fn sidak_exact_ziv_matches_exact_integer_powers() {
        for exp in 2..=31 {
            let denominator = 16_u128.pow(exp);
            for numerator in 1..16_u128 {
                let p = numerator as f64 / 16.0;
                let adjusted = denominator - (16 - numerator).pow(exp);
                let expected = adjusted as f64 / denominator as f64;
                let got = sidak_exact_ziv::<RoundF64>(p, exp as usize);
                assert_eq!(got.to_bits(), expected.to_bits(), "p = {p}, exp = {exp}");
            }
        }
    }
}
