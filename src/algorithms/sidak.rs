use alloc::vec;
use alloc::vec::Vec;

use crate::exact::{BigUint, TieBreak, decompose_pos, round_fixed_point, round_mul_usize};
use crate::fma::fma;
use crate::two_float::TwoFloat;
use crate::utils::{apply_unsorted_iter, apply_unsorted_slice};
use crate::{Error, Float};

// Since `(1 - p)^exp <= e^(-p * exp)` and `e^(-37.5) < 2^-54 = 0.5 * ulp(1.0-)`,
// any input with `p * exp > 37.5` rounds to `1.0` in `f64`.
const SATURATE: f64 = 37.5;

pub(crate) fn sidak<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_unsorted_slice(p, explicit_n, |p, n, _| {
        let saturate_p = saturate_threshold(n);
        for x in p.iter_mut() {
            sidak_scale_element(x, n, saturate_p);
        }
    })
}

pub(crate) fn sidak_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        let saturate_p = saturate_threshold(n);
        for slot in slots {
            sidak_scale_element(*slot, n, saturate_p);
        }
    })
}

#[inline]
fn saturate_threshold(n: usize) -> f64 {
    (SATURATE / (n as f64)) * (1.0 + 4.0 * f64::EPSILON)
}

#[inline]
fn sidak_scale_element<T: Float>(p: &mut T, n: usize, saturate_p: f64) {
    let value: f64 = (*p).into();
    if value > saturate_p {
        *p = T::ONE;
    } else if value > 0.0 {
        *p = T::from_f64(sidak_scale(value, n));
    }
}

/// Exact IEEE 754 rounding of `1 - (1 - p)^exp` for `p` in `[0.0, 1.0]` and
/// integer `exp >= 1`.
///
/// Uses a fast `(1 - p)^exp` double-double path when `p * exp >= 0.01` and
/// `exp <= 2^24` (pre-splitting `1 - p` once and using `FastTwoSum`), a
/// cancellation-free `1 - (1 - p)^e` loop for smaller `p` or larger `exp`, a
/// tiny-product shortcut, and an unbounded adaptive-precision Ziv fallback.
pub(super) fn sidak_scale(p: f64, exp: usize) -> f64 {
    if p == 0.0 || exp <= 1 {
        return p;
    }
    let exp_f = exp as f64;
    let product = p * exp_f;
    if p >= 1.0 || product > SATURATE {
        return 1.0;
    }

    // Fast path for moderate-to-large `p * exp` (`>= 0.01`) and `exp <= 2^24`:
    // computing `q = (1 - p)^exp` directly requires only one Veltkamp split
    // per step and `FastTwoSum`, while losing at most ~31 bits out of 106.
    if product >= 0.01 && exp <= (1 << 24) {
        return sidak_pow_complement(p, exp, exp_f);
    }

    // When `p * exp^2 < 2^-55`, `0 < exp * p - (1 - (1 - p)^exp) < (exp * p)^2 / 2`
    // is strictly smaller than the minimum nonzero distance of `exp * p` to any
    // `f64` midpoint, so rounding `exp * p` with ties broken downward is exact.
    if product * exp_f < f64::EPSILON / 8.0 {
        return sidak_tiny(p, exp);
    }

    sidak_direct_loop(p, exp)
}

/// Fast `TwoFloat` evaluation of `1 - (1 - p)^exp` via `q = (1 - p)^exp`.
#[inline]
fn sidak_pow_complement(p: f64, exp: usize, exp_f: f64) -> f64 {
    const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;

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
    let lower = adjusted.hi() + (adjusted.lo() - margin);
    let upper = adjusted.hi() + (adjusted.lo() + margin);
    if lower.to_bits() == upper.to_bits() {
        lower
    } else {
        sidak_exact_ziv(p, exp)
    }
}

/// Cancellation-free `TwoFloat` loop updating `adjusted = 1 - (1 - p)^e` directly
/// for small `p * exp < 0.01` or large `exp > 2^24`.
#[inline]
fn sidak_direct_loop(p: f64, exp: usize) -> f64 {
    const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;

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
    let lower = adjusted.hi() + (adjusted.lo() - margin);
    let upper = adjusted.hi() + (adjusted.lo() + margin);
    if lower.to_bits() == upper.to_bits() {
        lower
    } else {
        sidak_exact_ziv(p, exp)
    }
}

#[cold]
fn sidak_tiny(p: f64, exp: usize) -> f64 {
    round_mul_usize(p, exp, TieBreak::Down)
}

/// Adaptive-precision Ziv fixed-point evaluation of `1 - (1 - p)^exp`.
///
/// Tracks an exact upper bound `err` (in units of `2^(-64*words)`) on the
/// downward truncation of `(1 - p)^exp` so `[hi_val - err, hi_val]` rigorously
/// encloses the exact result. Doubles precision until both endpoints round to
/// the same `f64` (terminates immediately whenever `err == 0`, which includes
/// every possible exact `f64` midpoint).
#[cold]
fn sidak_exact_ziv(p: f64, exp: usize) -> f64 {
    /// Multiplies two `words`-limb fractions in `[0, 1)` (units of `2^(-64*words)`),
    /// returning the truncated top `words` limbs and whether any discarded bit was nonzero.
    fn mul_fixed_trunc(left: &[u64], right: &[u64], words: usize) -> (Vec<u64>, bool) {
        let mut prod = vec![0_u64; 2 * words];
        for (i, &a) in left.iter().enumerate() {
            let mut carry = 0_u128;
            let a128 = u128::from(a);
            for (j, &b) in right.iter().enumerate() {
                let sum = a128 * u128::from(b) + u128::from(prod[i + j]) + carry;
                #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
                {
                    prod[i + j] = sum as u64;
                }
                carry = sum >> 64;
            }
            #[expect(clippy::cast_possible_truncation, reason = "carry fits in u64")]
            {
                prod[i + words] = carry as u64;
            }
        }
        let truncated = prod[..words].iter().any(|&w| w != 0);
        (prod[words..].to_vec(), truncated)
    }

    /// Computes `2^(64*words) - value` for a nonzero `words`-limb fraction `value < 2^(64*words)`.
    fn one_minus_fixed(value: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(value.len());
        let mut carry = true;
        for &w in value {
            let (res, next_carry) = (!w).overflowing_add(u64::from(carry));
            out.push(res);
            carry = next_carry;
        }
        out
    }

    let (m, e) = decompose_pos(p);
    // `e <= 0` because `0 < p < 1`. Ensure `w_bits > -e` so `p` is exact.
    let min_bits = e.unsigned_abs() as usize + 64;
    let mut words = (min_bits.div_ceil(64)).max(6);

    loop {
        let w_bits = words * 64;
        let shift = w_bits - (e.unsigned_abs() as usize);
        let p_big = BigUint::from_u64(m).shl_bits(shift);
        let mut p_limbs = p_big.limbs().to_vec();
        p_limbs.resize(words, 0);

        let base = one_minus_fixed(&p_limbs);
        let mut power = base.clone();
        let mut err = 0_u128;
        for bit in (0..exp.ilog2()).rev() {
            let (sq, trunc) = mul_fixed_trunc(&power, &power, words);
            power = sq;
            err = 2 * err + u128::from(trunc);
            if exp & (1 << bit) != 0 {
                let (next, trunc) = mul_fixed_trunc(&power, &base, words);
                power = next;
                err += u128::from(trunc);
            }
        }

        let one = BigUint::from_u64(1).shl_bits(w_bits);
        let power_lo = BigUint::from_limbs(power);
        let err_big = BigUint::from_u128(err);
        let power_hi = power_lo.add(&err_big);

        let hi_val = one.sub(&power_lo);
        let lo_val = if power_hi >= one {
            BigUint::zero()
        } else {
            one.sub(&power_hi)
        };

        let lo_f64 = round_fixed_point(&lo_val, w_bits, TieBreak::ToEven).min(1.0);
        let hi_f64 = round_fixed_point(&hi_val, w_bits, TieBreak::ToEven).min(1.0);
        if lo_f64.to_bits() == hi_f64.to_bits() {
            return lo_f64;
        }
        words *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidak_distinguishes_near_and_exact_midpoints() {
        let below_half = f64::from_bits(0.5_f64.to_bits() - 1);
        assert_eq!(sidak_scale(below_half, 2).to_bits(), 0.75_f64.to_bits() - 1);

        let above_quarter = f64::from_bits(0.25_f64.to_bits() + 1);
        assert_eq!(
            sidak_scale(above_quarter, 2).to_bits(),
            0.4375_f64.to_bits() + 1
        );

        let tie = 1.0 - 1.0 / f64::from(1_u32 << 27);
        assert_eq!(sidak_scale(tie, 2).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn sidak_exact_ziv_matches_exact_integer_powers() {
        for exp in 2..=31 {
            let denominator = 16_u128.pow(exp);
            for numerator in 1..16_u128 {
                let p = numerator as f64 / 16.0;
                let adjusted = denominator - (16 - numerator).pow(exp);
                let expected = adjusted as f64 / denominator as f64;
                let got = sidak_exact_ziv(p, exp as usize);
                assert_eq!(got.to_bits(), expected.to_bits(), "p = {p}, exp = {exp}");
            }
        }
    }

    #[test]
    fn sidak_retains_small_corrections_across_power_steps() {
        for (p, exp, expected) in [
            (3.0 / 16.0, 27, 0.996_325_223_075_634_4_f64),
            (5.0 / 32.0, 13, 0.890_155_272_474_487_4),
            (8.881_784_197_001_256e-16, 5, 4.440_892_098_500_621e-15),
            (8.881_784_197_001_268e-16, 14, 1.243_449_787_580_170_4e-14),
        ] {
            assert_eq!(sidak_scale(p, exp).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn sidak_breaks_product_ties_toward_the_smaller_value() {
        for p in [
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
            f64::from_bits(0x3b80_0000_0000_0001),
        ] {
            assert_eq!(sidak_scale(p, 3).to_bits(), (3.0 * p).to_bits() - 1);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sidak_keeps_low_bits_of_large_exponents() {
        let count = 1_usize << f64::MANTISSA_DIGITS;
        let p = f64::from_bits(0x394f_ffff_ffff_ffff);
        assert_eq!(sidak_scale(p, count + 1).to_bits(), 0x3c9f_ffff_ffff_ffff);
        assert_eq!(
            sidak_scale(f64::from_bits(1), count + 3).to_bits(),
            0x0020_0000_0000_0001
        );
    }

    #[test]
    fn sidak_large_count_scales_small_p() {
        let n = usize::MAX;
        let got = sidak_scale(1.0 / n as f64, n);
        let want = -((-1.0 / n as f64).ln_1p() * n as f64).exp_m1();
        assert!((got - want).abs() < 1e-12);
    }

    #[test]
    fn sidak_slice_matches_iter_across_chunk_boundaries() {
        let mut slice = [0.9_f64; 130];
        slice[64] = f64::from_bits(0x7ff8_0000_0000_0042);
        slice[128] = f64::from_bits(0x394f_ffff_ffff_ffff);
        slice[129] = -0.0;
        let mut iter = slice;

        sidak(&mut slice, None).unwrap();
        sidak_iter(iter.iter_mut(), None).unwrap();
        assert_eq!(slice.map(f64::to_bits), iter.map(f64::to_bits));
        assert_eq!(slice[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(slice[64].to_bits(), 0x7ff8_0000_0000_0042);
        assert_eq!(slice[129].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn sidak_matches_closed_form() {
        let input = [0.0_f64, 0.2, 0.5, 1.0];
        let want = [0.0, 0.5904, 0.9375, 1.0];

        let mut via_iter = input;
        sidak_iter(via_iter.iter_mut(), None).expect("valid p-values");
        for (g, w) in via_iter.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut via_slice = input;
        sidak(&mut via_slice, None).expect("valid p-values");
        for (g, w) in via_slice.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn sidak_slice_preserves_nans() {
        let mut p = [0.5_f64, f64::NAN, 0.2];
        sidak(&mut p, None).expect("valid p-values");
        assert!((p[0] - 0.75).abs() <= 1e-15);
        assert!(p[1].is_nan());
        assert!((p[2] - 0.36).abs() <= 1e-15);
    }

    #[test]
    fn sidak_avoids_small_p_cancellation_f64() {
        let mut p = [1e-12_f64];
        sidak(&mut p, Some(10)).expect("valid p-values");
        let want = 9.999_999_999_955e-12_f64;
        assert!(
            (p[0] - want).abs() <= 1e-26,
            "got {:.17e}, want {:.17e}",
            p[0],
            want
        );
    }

    #[test]
    fn sidak_avoids_small_p_underflow_f32() {
        let mut p = [1e-9_f32];
        sidak(&mut p, Some(10)).expect("valid f32");
        assert!((p[0] - 1e-8_f32).abs() <= 1e-14_f32, "got {:.8e}", p[0]);
    }
}
