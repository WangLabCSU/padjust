use super::TwoFloat;

impl TwoFloat {
    /// Returns `ln(self)` to double-double precision (~104+ bits) for
    /// `self > 0`, following IEEE 754 special values for non-positive and
    /// non-finite inputs.
    pub(crate) const fn ln(self) -> Self {
        const LN2: TwoFloat = TwoFloat::new(core::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);
        const FRACTION_BITS: u32 = f64::MANTISSA_DIGITS - 1;
        // Shifting by FRACTION_BITS normalizes the smallest subnormal.
        // Keep two spare bits and subtract the same shift from the exponent below.
        const SUBNORMAL_SHIFT: u32 = FRACTION_BITS + 2;
        const SUBNORMAL_LIFT: f64 = 2_u64.pow(SUBNORMAL_SHIFT) as f64;

        const fn pow2(e: i32) -> f64 {
            f64::from_bits(((1023 + e).unsigned_abs() as u64) << FRACTION_BITS)
        }

        if self.hi.is_nan() || self.hi < 0.0 {
            return Self::new(f64::NAN, 0.0);
        }
        if self.hi == 0.0 {
            return Self::new(f64::NEG_INFINITY, 0.0);
        }
        if !self.hi.is_finite() {
            return Self::new(f64::INFINITY, 0.0);
        }

        let (normal_hi, normal_lo, exp_offset) = if self.hi < f64::MIN_POSITIVE {
            (
                self.hi * SUBNORMAL_LIFT,
                self.lo * SUBNORMAL_LIFT,
                SUBNORMAL_SHIFT,
            )
        } else {
            (self.hi, self.lo, 0)
        };
        let bits = normal_hi.to_bits();
        let mut shift = ((bits >> FRACTION_BITS) as i32) - 1023;
        let mut m_hi =
            f64::from_bits((bits & ((1_u64 << FRACTION_BITS) - 1)) | (1023_u64 << FRACTION_BITS));
        if m_hi >= core::f64::consts::SQRT_2 {
            m_hi *= 0.5;
            shift += 1;
        }
        // Split `2^-shift` into two normal powers of two so scaling `normal_lo`
        // never overflows or underflows for any `-1022 <= shift <= 1024`.
        let half = shift / 2;
        let m_lo = (normal_lo * pow2(-half)) * pow2(-(shift - half));
        let m = Self::new(m_hi, m_lo);
        let exp = shift as f64 - exp_offset as f64;

        // ln(self) = exp * ln(2) + ln(m). Carry the low parts of ln(2) and
        // ln(m) separately from the rounding errors in the main product and sum.
        let ln_m = Self::ln_mantissa(m);
        let main_product = Self::new_mul(exp, LN2.hi);
        let low_product = Self::new_mul(exp, LN2.lo);
        let sum = Self::new_add(main_product.hi, ln_m.hi);

        let rounding = Self::new_add(main_product.lo, sum.lo);
        let low_parts = Self::new_add(low_product.hi, ln_m.lo);
        let correction = Self::new_add(rounding.hi, low_parts.hi);
        let rest = correction.lo + (rounding.lo + low_parts.lo + low_product.lo);
        let result = Self::new_add(sum.hi, correction.hi);
        Self::new_add(result.hi, result.lo + rest)
    }

    /// Choose `center` as the nearest multiple of 1/32 to `m.hi`, then use
    /// `ln(m) = ln(center) + ln(m / center)`.
    const fn ln_mantissa(m: Self) -> Self {
        const DENOMINATOR: f64 = 32.0;

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rounding 32 * value on [1/sqrt(2), sqrt(2)] gives 23 through 45"
        )]
        const fn numerator(value: f64) -> usize {
            (value * DENOMINATOR + 0.5) as usize
        }

        const FIRST: usize = numerator(core::f64::consts::FRAC_1_SQRT_2);
        const COUNT: usize = numerator(core::f64::consts::SQRT_2) - FIRST + 1;
        // Build the table at compile time. For these centers, |t| < 0.169,
        // so 20 terms leave a relative truncation error below 2^-107.
        static LN_CENTERS: [TwoFloat; COUNT] = {
            let mut logs = [TwoFloat::ZERO; COUNT];
            let mut i = 0;
            while i < COUNT {
                let center = TwoFloat::new((FIRST + i) as f64 / DENOMINATOR, 0.0);
                logs[i] = center.ln_ratio(TwoFloat::ONE, 20);
                i += 1;
            }
            logs
        };

        // At runtime, |m.hi - center| <= 1/64 gives |t| < 1/91. Eight terms
        // now leave a relative truncation error below 2^-108.
        let nearest = numerator(m.hi);
        let center = Self::new(nearest as f64 / DENOMINATOR, 0.0);
        LN_CENTERS[nearest - FIRST].add(m.ln_ratio(center, 8))
    }

    /// With `t = (self - center) / (self + center)`, expand
    /// `ln(self / center) = 2 * (t + t^3/3 + t^5/5 + ...)`.
    const fn ln_ratio(self, center: Self, terms: usize) -> Self {
        // Form 2*t directly so halving the smallest offset from 1 cannot erase it.
        let diff = self.sub(center);
        let twice_t = Self::new(2.0 * diff.hi, 2.0 * diff.lo).div(self.add(center));
        let t = Self::new(0.5 * twice_t.hi, 0.5 * twice_t.lo);
        let t2 = t.mul(t);

        // Work backwards. For both ranges the higher half contributes less
        // than 2^-55 relative to 2*t, so that half can use plain f64.
        let mut denom = 2 * terms - 1;
        let mut tail = 1.0 / denom as f64;
        denom -= 2;
        while denom > terms {
            tail = 1.0 / denom as f64 + t2.hi() * tail;
            denom -= 2;
        }
        let mut poly = Self::new(tail, 0.0);
        while denom >= 3 {
            poly = Self::new_div(1.0, denom as f64).add(t2.mul(poly));
            denom -= 2;
        }
        twice_t.add(twice_t.mul(t2).mul(poly))
    }
}

#[cfg(test)]
mod tests {
    use super::TwoFloat;

    #[test]
    fn ln_matches_reference_values_and_special_cases() {
        const LN_TEN: TwoFloat = TwoFloat::new(10.0, 0.0).ln();

        assert_eq!(TwoFloat::from(1.0).ln().hi().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            TwoFloat::from(2.0).ln().hi().to_bits(),
            core::f64::consts::LN_2.to_bits()
        );
        assert_eq!(LN_TEN.hi().to_bits(), core::f64::consts::LN_10.to_bits());
        assert_eq!(LN_TEN, TwoFloat::from(core::hint::black_box(10.0)).ln());
        // Verify full double-double (~104+ bit) precision near the worst-case
        // `m ≈ sqrt(2)` and `m ≈ sqrt(2)/2` reduction boundaries.
        for (x, want_hi, want_lo) in [
            (
                1.4_f64,
                0.336_472_236_621_212_9,
                -2.749_511_929_341_821_2e-17,
            ),
            (0.71, -0.342_490_308_946_776, 1.525_540_794_718_348_7e-17),
            (10.0, core::f64::consts::LN_10, -2.170_756_223_382_249_4e-16),
        ] {
            let got = TwoFloat::from(x).ln();
            let want = TwoFloat::new(want_hi, want_lo);
            let rel_err = (got - want).hi().abs() / want_hi.abs();
            assert!(rel_err < 1e-30, "x={x}: rel_err={rel_err:.3e}");
        }

        // Verify `self.lo` is preserved even right next to `1.0` and on
        // double-double fractions like `1/3`.
        let near_one = TwoFloat::new_add(1.0, 1e-20);
        assert!((near_one.ln().hi() - 1e-20).abs() <= 1e-35);
        let ln_third_plus_three = TwoFloat::new_div(1.0, 3.0).ln() + TwoFloat::from(3.0).ln();
        assert!(ln_third_plus_three.hi().abs() < 1e-30);

        // `ln(2^-1074) = -1074 * ln(2)`.
        let subnormal_ln = TwoFloat::from(f64::from_bits(1)).ln();
        let expected_sub = -1074.0 * TwoFloat::from(2.0).ln();
        assert_eq!(subnormal_ln.hi().to_bits(), expected_sub.hi().to_bits());

        assert_eq!(
            TwoFloat::from(0.0).ln().hi().to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(-0.0).ln().hi().to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(f64::INFINITY).ln().hi().to_bits(),
            f64::INFINITY.to_bits()
        );
        assert!(TwoFloat::from(-1.0).ln().hi().is_nan());
        assert!(TwoFloat::from(f64::NAN).ln().hi().is_nan());
    }

    #[test]
    fn ln_preserves_the_smallest_offsets_from_one() {
        let smallest = f64::from_bits(1);
        for offset in [smallest, -smallest] {
            let x = TwoFloat::new_add(1.0, offset);
            assert_eq!(x.ln(), TwoFloat::from(offset));
        }
    }

    #[test]
    fn ln_is_accurate_across_a_change_of_center() {
        // 47/64 is halfway between 23/32 and 24/32. The references are
        // 256-bit MPFR logarithms split into the nearest f64 and its residual.
        let midpoint = 47.0_f64 / 64.0;
        for (x, hi, lo) in [
            (
                f64::from_bits(midpoint.to_bits() - 1),
                -0.308_735_481_649_613_4,
                -2.395_781_693_320_863_5e-17,
            ),
            (
                midpoint,
                -0.308_735_481_649_613_3,
                1.619_918_608_514_810_2e-17,
            ),
            (
                f64::from_bits(midpoint.to_bits() + 1),
                -0.308_735_481_649_613_1,
                8.450_378_722_469_903e-19,
            ),
        ] {
            let got = TwoFloat::from(x).ln();
            let error = (got - TwoFloat::new(hi, lo)).hi().abs();
            assert!(error < hi.abs() * 5e-32, "x={x}, error={error:e}");
        }
    }

    #[test]
    fn ln_keeps_the_correction_when_adding_the_exponent() {
        // At 2932, rounding 12 * ln(2) before adding ln(2932 / 4096)
        // loses part of the correction. Reference computed with 256-bit MPFR.
        let expected = TwoFloat::new(7.983_440_063_006_542, 3.546_267_626_854_826e-17);
        let got = TwoFloat::from(2932.0).ln();
        let error = (got - expected).hi().abs();
        assert!(error < expected.hi() * 1e-32, "error={error:e}");
    }
}
