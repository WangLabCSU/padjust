mod exact;
mod exp_table;
mod pow;

use crate::numeric::RoundTarget;
use crate::numeric::subnormal::NORMAL_SAFE;
use crate::utils::{apply_unsorted_iter, apply_unsorted_slice};
use crate::{Error, Float};

use self::exact::sidak_tiny;
use self::exp_table::sidak_exp_table;
use self::pow::{sidak_direct_loop, sidak_pow_complement, sidak_taylor_small};

pub(crate) fn sidak<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_unsorted_slice(p, explicit_n, |p, n, n_non_nan| {
        let saturate_p = saturate_threshold::<T::Round>(n);
        if n_non_nan == p.len() {
            for x in p.iter_mut() {
                sidak_scale_non_nan(x, n, saturate_p);
            }
        } else {
            for x in p.iter_mut() {
                sidak_scale_maybe_nan(x, n, saturate_p);
            }
        }
    })
}

pub(crate) fn sidak_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        let saturate_p = saturate_threshold::<T::Round>(n);
        for slot in slots {
            sidak_scale_non_nan(*slot, n, saturate_p);
        }
    })
}

/// Saturation bound `S` where `e^(-S) < 2^-(TARGET_MANTISSA_BITS + 1)`
/// (`37.5` for `f64`, `17.5` for `f32`), guaranteeing `1 - (1 - p)^n` rounds to `1.0`.
#[inline]
fn sidak_saturate<R: RoundTarget>() -> f64 {
    if R::TARGET_MANTISSA_BITS <= 24 {
        17.5
    } else {
        37.5
    }
}

#[inline]
fn saturate_threshold<R: RoundTarget>(n: usize) -> f64 {
    (sidak_saturate::<R>() / (n as f64)) * (1.0 + 4.0 * f64::EPSILON)
}

#[inline]
fn sidak_scale_non_nan<T: Float>(p: &mut T, n: usize, saturate_p: f64) {
    let value: f64 = (*p).into();
    if value > saturate_p {
        *p = T::ONE;
    } else if value > 0.0 {
        *p = T::from_f64(sidak_scale::<T::Round>(value, n));
    }
}

#[inline]
fn sidak_scale_maybe_nan<T: Float>(p: &mut T, n: usize, saturate_p: f64) {
    let raw = *p;
    let value: f64 = raw.into();
    // Both saturated values (`value > saturate_p`, where `1 - (1 - p)^n` rounds
    // to `1.0`) and `NaN`s fail `value <= saturate_p` and share the branchless
    // `else` path, eliminating branch mispredictions between saturated values
    // and `NaN`s while preserving `-0.0` and original `NaN` payloads.
    if value <= saturate_p {
        if value > 0.0 {
            *p = T::from_f64(sidak_scale::<T::Round>(value, n));
        }
    } else {
        *p = if raw.is_nan() { raw } else { T::ONE };
    }
}

/// Exact IEEE 754 rounding of `1 - (1 - p)^exp` for `p` in `[0.0, 1.0]` and
/// integer `exp >= 1` under target precision `R`.
pub(super) fn sidak_scale<R: RoundTarget>(p: f64, exp: usize) -> f64 {
    if p == 0.0 || exp <= 1 {
        return p;
    }
    // Bypass subnormal FP multiplication completely: for subnormal `p < 2^-1022`
    // and `exp <= 2^53`, `p * exp^2 < 2^-916 << 2^-55`, so `sidak_tiny` is exact.
    if p < f64::MIN_POSITIVE && (exp as u128) <= (1_u128 << f64::MANTISSA_DIGITS) {
        return sidak_tiny::<R>(p, exp);
    }
    let exp_f = exp as f64;
    let product = p * exp_f;
    if p >= 1.0 || product > sidak_saturate::<R>() {
        return 1.0;
    }

    // Fast path for moderate-to-large `p * exp` (`>= 0.01`):
    // - For `p <= 2^-7` and `exp <= 2^53`, evaluate `1 - exp(exp * ln(1 - p))`
    //   via a 64-entry `2^(j/64)` table (~15 ns vs ~120 ns binary exponentiation).
    // - Otherwise, fall back to `sidak_pow_complement` (`exp <= 2^24`).
    if product >= 0.01 {
        if p <= 0.007_812_5 && (exp as u128) <= (1_u128 << f64::MANTISSA_DIGITS) {
            if let Some(val) = sidak_exp_table::<R>(p, exp_f) {
                return val;
            }
        }
        if exp <= (1 << 24) {
            return sidak_pow_complement::<R>(p, exp, exp_f);
        }
    }

    // When `p * exp^2 < 2^-55`, `0 < exp * p - (1 - (1 - p)^exp) < (exp * p)^2 / 2 < 2^-56 * p`,
    // which is strictly smaller than the minimum nonzero distance (`>= 2^-54 * p`) of
    // `exp * p` from any `f64` or `f32` midpoint, so rounding `exp * p` to nearest with
    // exact midpoints broken downward (`R::TIE_DOWN`) is exact.
    if product * exp_f < f64::EPSILON / 8.0 {
        return sidak_tiny::<R>(p, exp);
    }

    // Fast alternating binomial series for `product < 0.01` (`exp >= 9`, `exp <= 2^53`).
    if (NORMAL_SAFE..0.01).contains(&product)
        && exp >= 9
        && (exp as u128) <= (1_u128 << f64::MANTISSA_DIGITS)
    {
        if let Some(val) = sidak_taylor_small::<R>(p, exp_f, product) {
            return val;
        }
    }

    sidak_direct_loop::<R>(p, exp)
}

#[cfg(test)]
mod tests {
    use super::exact::sidak_exact_ziv;
    use super::*;
    use crate::numeric::RoundF64;

    #[test]
    fn sidak_distinguishes_near_and_exact_midpoints() {
        let below_half = f64::from_bits(0.5_f64.to_bits() - 1);
        assert_eq!(
            sidak_scale::<RoundF64>(below_half, 2).to_bits(),
            0.75_f64.to_bits() - 1
        );

        let above_quarter = f64::from_bits(0.25_f64.to_bits() + 1);
        assert_eq!(
            sidak_scale::<RoundF64>(above_quarter, 2).to_bits(),
            0.4375_f64.to_bits() + 1
        );

        let tie = 1.0 - 1.0 / f64::from(1_u32 << 27);
        assert_eq!(sidak_scale::<RoundF64>(tie, 2).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn sidak_retains_small_corrections_across_power_steps() {
        for (p, exp, expected) in [
            (3.0 / 16.0, 27, 0.996_325_223_075_634_4_f64),
            (5.0 / 32.0, 13, 0.890_155_272_474_487_4),
            (8.881_784_197_001_256e-16, 5, 4.440_892_098_500_621e-15),
            (8.881_784_197_001_268e-16, 14, 1.243_449_787_580_170_4e-14),
        ] {
            assert_eq!(
                sidak_scale::<RoundF64>(p, exp).to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn sidak_breaks_product_ties_toward_the_smaller_value() {
        for p in [
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
            f64::from_bits(0x3b80_0000_0000_0001),
        ] {
            assert_eq!(
                sidak_scale::<RoundF64>(p, 3).to_bits(),
                (3.0 * p).to_bits() - 1
            );
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sidak_keeps_low_bits_of_large_exponents() {
        let count = 1_usize << f64::MANTISSA_DIGITS;
        let p = f64::from_bits(0x394f_ffff_ffff_ffff);
        assert_eq!(
            sidak_scale::<RoundF64>(p, count + 1).to_bits(),
            0x3c9f_ffff_ffff_ffff
        );
        assert_eq!(
            sidak_scale::<RoundF64>(f64::from_bits(1), count + 3).to_bits(),
            0x0020_0000_0000_0001
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sidak_large_count_scales_small_p() {
        let n = usize::MAX;
        let got = sidak_scale::<RoundF64>(1.0 / n as f64, n);
        assert_eq!(got.to_bits(), 0.632_120_558_828_557_7_f64.to_bits());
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
    fn sidak_adjusts_four_values_in_place() {
        let mut values = [0.0_f64, 0.2, 0.5, 1.0];
        sidak(&mut values, None).expect("valid p-values");
        assert_eq!(
            values.map(f64::to_bits),
            [0.0_f64, 0.5904, 0.9375, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn sidak_iter_uses_only_the_yielded_values_as_the_comparison_count() {
        let mut values = [0.0_f64, 0.2, 0.5, 1.0];
        sidak_iter(values.iter_mut().step_by(2), None).expect("valid p-values");
        assert_eq!(
            values.map(f64::to_bits),
            [0.0_f64, 0.2, 0.75, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn sidak_table_and_taylor_fast_paths_match_exact_ziv() {
        let cases: &[(f64, usize)] = &[
            // `sidak_taylor_small` (< 1e-6)
            (1e-12, 85_927),
            (1e-14, 100_000),
            (3.7e-11, 10_000),
            // `sidak_taylor_small` ([1e-6, 0.01))
            (1e-9, 85_927),
            (1e-8, 85_927),
            (1e-7, 85_927),
            // `sidak_exp_table` ([0.01, 37.5], p <= 2^-7)
            (1.2e-7, 85_927),
            (1e-6, 85_927),
            (1e-5, 85_927),
            (1e-4, 85_927),
            (4.3e-4, 85_927),
            (0.005, 100),
            (0.007_812_5, 1_000),
        ];
        for &(p, exp) in cases {
            let got = sidak_scale::<RoundF64>(p, exp);
            let want = sidak_exact_ziv::<RoundF64>(p, exp);
            assert_eq!(got.to_bits(), want.to_bits(), "p={p:e}, exp={exp}");
        }
    }
}
