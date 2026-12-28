use crate::numeric::fma::fma;
use crate::numeric::{RoundTarget, TwoFloat};

use super::exact::sidak_exact_ziv;

/// Veltkamp splitting constant `2^27 + 1` for non-FMA Dekker squaring/multiplication.
const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;

/// Fast alternating binomial-series Ziv evaluation of `1 - (1 - p)^exp` for
/// `NORMAL_SAFE <= p * exp < 0.01` and `9 <= exp <= 2^53`.
#[inline]
pub(super) fn sidak_taylor_small<R: RoundTarget>(p: f64, exp_f: f64, product: f64) -> Option<f64> {
    if R::MANTISSA_BITS <= f32::MANTISSA_DIGITS {
        #[cold]
        #[inline(never)]
        fn fallback<R: RoundTarget>(p: f64, exp_f: f64, product: f64) -> Option<f64> {
            sidak_taylor_small_two_float::<R>(p, exp_f, product)
        }

        if let Some(val) = sidak_taylor_small_fast::<R>(p, exp_f, product) {
            return Some(val);
        }
        return fallback::<R>(p, exp_f, product);
    }
    sidak_taylor_small_two_float::<R>(p, exp_f, product)
}

/// Pure `f64` alternating binomial-series Ziv fast path for `f32` targets.
#[inline]
fn sidak_taylor_small_fast<R: RoundTarget>(p: f64, exp_f: f64, product: f64) -> Option<f64> {
    let t1 = product;
    let t2 = 0.5 * ((exp_f - 1.0) * p) * t1;
    let t3 = ((exp_f - 2.0) * p) * (1.0 / 3.0) * t2;
    if product < 1e-4 {
        // Strictly alternating series: `0 < t4 < 0.25 * product * t3`.
        let corr = -t2 + t3;
        let margin = 16.0 * f64::EPSILON * t1 + 0.25 * product * t3;
        return R::ziv_enclose(t1, corr, margin);
    }
    let t4 = ((exp_f - 3.0) * p) * 0.25 * t3;
    let t5 = ((exp_f - 4.0) * p) * 0.2 * t4;
    let t6 = ((exp_f - 5.0) * p) * (1.0 / 6.0) * t5;
    let corr = (-t2 + (t3 - t4)) + (t5 - t6);
    let margin = 16.0 * f64::EPSILON * t1 + 0.25 * product * t6;
    R::ziv_enclose(t1, corr, margin)
}

#[inline]
fn sidak_taylor_small_two_float<R: RoundTarget>(p: f64, exp_f: f64, product: f64) -> Option<f64> {
    let t1 = TwoFloat::new_mul_with_fma(p, exp_f);
    if product < 1e-6 {
        let t2 = 0.5 * ((exp_f - 1.0) * p) * product;
        let t3 = ((exp_f - 2.0) * p) * (1.0 / 3.0) * t2;
        let t4 = ((exp_f - 3.0) * p) * 0.25 * t3;
        let corr = t1.lo() + (-t2 + (t3 - t4));
        let margin = 16.0 * f64::EPSILON * t2
            + 0.5 * product * t4
            + 16.0 * f64::EPSILON * f64::EPSILON * t1.hi();
        return R::ziv_enclose(t1.hi(), corr, margin);
    }

    let p_nm1 = TwoFloat::new_mul_with_fma(p, exp_f - 1.0);
    let t2 = (0.5 * t1) * p_nm1;
    let s = t1 - t2;
    let t3 = ((exp_f - 2.0) * p) * (1.0 / 3.0) * t2.hi();
    let t4 = ((exp_f - 3.0) * p) * 0.25 * t3;
    let t5 = ((exp_f - 4.0) * p) * 0.2 * t4;
    let t6 = ((exp_f - 5.0) * p) * (1.0 / 6.0) * t5;
    let t7 = ((exp_f - 6.0) * p) * (1.0 / 7.0) * t6;
    let t8 = ((exp_f - 7.0) * p) * 0.125 * t7;
    let corr = s.lo() + (((t3 - t4) + (t5 - t6)) + (t7 - t8));
    let margin = 32.0 * f64::EPSILON * t3
        + 0.25 * product * t8
        + 64.0 * f64::EPSILON * f64::EPSILON * s.hi();
    R::ziv_enclose(s.hi(), corr, margin)
}

/// Fast `TwoFloat` evaluation of `1 - (1 - p)^exp` via `q = (1 - p)^exp`.
#[inline]
pub(super) fn sidak_pow_complement<R: RoundTarget>(p: f64, exp: usize, exp_f: f64) -> f64 {
    let base = TwoFloat::new_sub(1.0, p);
    let base_hi = base.hi();
    let base_lo = base.lo();
    // Pre-split `base_hi` once outside the bit loop for the non-FMA Dekker path.
    let cb = SPLIT * base_hi;
    let b_hi = cb - (cb - base_hi);
    let b_lo = base_hi - b_hi;

    let mut q = base;
    for bit in (0..exp.ilog2()).rev() {
        // Fast squaring: only one Veltkamp split and FastTwoSum.
        let qh_val = q.hi();
        let sq = qh_val * qh_val;
        let sq_err = fma(qh_val, qh_val, -sq).unwrap_or_else(|| {
            let cq = SPLIT * qh_val;
            let q_hi = cq - (cq - qh_val);
            let q_lo = qh_val - q_hi;
            ((q_hi * q_hi - sq) + 2.0 * q_hi * q_lo) + q_lo * q_lo
        });
        let sq_low = fma(2.0 * qh_val, q.lo(), sq_err).unwrap_or(sq_err + 2.0 * qh_val * q.lo());
        q = TwoFloat::fast_add(sq, sq_low);

        if exp & (1 << bit) != 0 {
            let qh_val = q.hi();
            let prod = qh_val * base_hi;
            let prod_err = fma(qh_val, base_hi, -prod).unwrap_or_else(|| {
                let cq = SPLIT * qh_val;
                let q_hi = cq - (cq - qh_val);
                let q_lo = qh_val - q_hi;
                ((q_hi * b_hi - prod) + q_lo * b_hi + q_hi * b_lo) + q_lo * b_lo
            });
            let prod_low = fma(qh_val, base_lo, prod_err)
                .and_then(|acc| fma(q.lo(), base_hi, acc))
                .unwrap_or(prod_err + qh_val * base_lo + q.lo() * base_hi);
            q = TwoFloat::fast_add(prod, prod_low);
        }

        // `(1 - p)^exp <= (1 - p)^e < 1e-18 << 2^-54` guarantees rounding to 1.0.
        if q.hi() < 1e-18 {
            return 1.0;
        }
    }

    let adjusted = TwoFloat::ONE - q;
    let margin = q.hi() * (16.0 * exp_f * f64::EPSILON * f64::EPSILON)
        + adjusted.hi() * (8.0 * f64::EPSILON * f64::EPSILON);
    R::ziv_enclose(adjusted.hi(), adjusted.lo(), margin)
        .unwrap_or_else(|| sidak_exact_ziv::<R>(p, exp))
}

/// Cancellation-free `TwoFloat` loop updating `adjusted = 1 - (1 - p)^e` directly
/// for small `p * exp < 0.01` or large `exp > 2^24`.
#[inline]
pub(super) fn sidak_direct_loop<R: RoundTarget>(p: f64, exp: usize) -> f64 {
    let mut adjusted = TwoFloat::from(p);
    for bit in (0..exp.ilog2()).rev() {
        let ah = adjusted.hi();
        let twice = 2.0 * ah;
        let sq = ah * ah;
        let sq_err = fma(ah, ah, -sq).unwrap_or_else(|| {
            let ca = SPLIT * ah;
            let a_hi = ca - (ca - ah);
            let a_lo = ah - a_hi;
            ((a_hi * a_hi - sq) + 2.0 * a_hi * a_lo) + a_lo * a_lo
        });
        let difference = twice - sq;
        let residual = ((twice - difference) - sq) - sq_err;
        let low = fma(2.0 - twice, adjusted.lo(), residual)
            .unwrap_or(residual + (2.0 - twice) * adjusted.lo());
        adjusted = TwoFloat::fast_add(difference, low);

        if exp & (1 << bit) != 0 {
            adjusted += p * (1.0 - adjusted);
        }
    }

    let margin = adjusted.hi() * (64.0 * f64::from(usize::BITS) * f64::EPSILON * f64::EPSILON);
    R::ziv_enclose(adjusted.hi(), adjusted.lo(), margin)
        .unwrap_or_else(|| sidak_exact_ziv::<R>(p, exp))
}

#[cfg(test)]
mod tests {
    use super::{sidak_taylor_small, sidak_taylor_small_fast};
    use crate::algorithms::sidak::exact::sidak_exact_ziv;
    use crate::numeric::RoundF32;

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round certified f64 intermediates to final f32 outputs for comparison"
    )]
    fn taylor_fast_path_matches_exact_for_f32() {
        let cases: &[(f32, usize)] = &[
            (1e-10, 100_000), // product ≈ 1e-5 (< 1e-4 branch)
            (5e-10, 100_000), // product ≈ 5e-5 (< 1e-4 branch)
            (1e-9, 100_000),  // product ≈ 1e-4 (near branch boundary)
            (5e-8, 100_000),  // product ≈ 0.005 ([1e-4, 0.01) branch)
            (9e-8, 100_000),  // product ≈ 0.009 (near upper boundary)
        ];

        for &(p32, exp) in cases {
            let p = f64::from(p32);
            let exp_f = exp as f64;
            let product = p * exp_f;
            let want = sidak_exact_ziv::<RoundF32>(p, exp) as f32;
            let got = sidak_taylor_small::<RoundF32>(p, exp_f, product)
                .expect("taylor path certifies concrete f32 input") as f32;
            assert_eq!(got.to_bits(), want.to_bits(), "p={p32:e}, exp={exp}");

            let fast = sidak_taylor_small_fast::<RoundF32>(p, exp_f, product)
                .expect("f32 taylor fast path certifies concrete non-midpoint input")
                as f32;
            assert_eq!(
                fast.to_bits(),
                want.to_bits(),
                "f32 taylor fast path p={p32:e}, exp={exp}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round certified f64 intermediates to final f32 outputs for comparison"
    )]
    fn taylor_small_falls_back_to_two_float_near_f32_midpoint() {
        let p = f64::from(f32::from_bits(0x3174_cc09));
        let exp = 65_536_usize;
        let exp_f = exp as f64;
        let product = p * exp_f;
        assert_eq!(sidak_taylor_small_fast::<RoundF32>(p, exp_f, product), None);

        let want = sidak_exact_ziv::<RoundF32>(p, exp) as f32;
        let got = sidak_taylor_small::<RoundF32>(p, exp_f, product)
            .expect("TwoFloat fallback certifies near-midpoint f32 input") as f32;
        assert_eq!(got.to_bits(), want.to_bits());
    }
}
