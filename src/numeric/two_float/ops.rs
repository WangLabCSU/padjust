use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::TwoFloat;
use crate::numeric::fma::fma;

impl From<f64> for TwoFloat {
    #[inline]
    fn from(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }
}

impl From<usize> for TwoFloat {
    #[inline]
    fn from(value: usize) -> Self {
        // Both halves are exact in f64. Keep the bits lost when their sum rounds,
        // even when usize::MAX rounds up to 2^64.
        #[cold]
        #[inline(never)]
        fn split(value: usize) -> TwoFloat {
            const LOW_MASK: usize = usize::MAX >> (usize::BITS / 2);
            TwoFloat::new_add((value & !LOW_MASK) as f64, (value & LOW_MASK) as f64)
        }

        if value as u128 <= 1 << f64::MANTISSA_DIGITS {
            Self::from(value as f64)
        } else {
            split(value)
        }
    }
}

impl PartialOrd for TwoFloat {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.hi.partial_cmp(&other.hi) {
            Some(Ordering::Equal) => self.lo.partial_cmp(&other.lo),
            ord => ord,
        }
    }

    #[inline]
    fn lt(&self, other: &Self) -> bool {
        self.hi < other.hi || (self.hi <= other.hi && self.lo < other.lo)
    }

    #[inline]
    fn le(&self, other: &Self) -> bool {
        self.hi < other.hi || (self.hi <= other.hi && self.lo <= other.lo)
    }

    #[inline]
    fn gt(&self, other: &Self) -> bool {
        self.hi > other.hi || (self.hi >= other.hi && self.lo > other.lo)
    }

    #[inline]
    fn ge(&self, other: &Self) -> bool {
        self.hi > other.hi || (self.hi >= other.hi && self.lo >= other.lo)
    }
}

impl Neg for TwoFloat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::neg(self)
    }
}

impl Add for TwoFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl Add<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: f64) -> Self {
        // `DWPlusFP` (Joldes, Muller & Popescu 2017, Algorithm 4,
        // https://doi.org/10.1145/3121432): with unit roundoff `u = 2^-53`,
        // relative error is at most `~2u^2` (~105 bits). Under cancellation
        // (`rhs ≈ -self.hi`), `self.hi + rhs` is exact by Sterbenz's lemma so
        // `sum.lo == 0.0` and `sum.lo + self.lo` loses no precision.
        let sum = Self::new_add(self.hi, rhs);
        Self::new_add(sum.hi, sum.lo + self.lo)
    }
}

impl Add<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn add(self, rhs: TwoFloat) -> TwoFloat {
        rhs + self
    }
}

impl Sub for TwoFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl Sub<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: f64) -> Self {
        self + -rhs
    }
}

impl Sub<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn sub(self, rhs: TwoFloat) -> TwoFloat {
        -rhs + self
    }
}

impl Mul for TwoFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let product = Self::new_mul_with_fma(self.hi, rhs.hi);
        let low = fma(self.hi, rhs.lo, product.lo)
            .and_then(|acc| fma(self.lo, rhs.hi, acc))
            .unwrap_or(product.lo + self.hi * rhs.lo + self.lo * rhs.hi);
        Self::new_add(product.hi, low)
    }
}

impl Mul<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        let product = Self::new_mul_with_fma(self.hi, rhs);
        let low = fma(self.lo, rhs, product.lo).unwrap_or(product.lo + self.lo * rhs);
        Self::new_add(product.hi, low)
    }
}

impl Mul<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn mul(self, rhs: TwoFloat) -> TwoFloat {
        rhs * self
    }
}

impl Div for TwoFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self::new(q, 0.0);
        }
        let remainder = fma(-q, rhs.hi, self.hi)
            .and_then(|high_rem| fma(-q, rhs.lo, high_rem + self.lo))
            .unwrap_or_else(|| {
                let product = Self::new_mul(q, rhs.hi);
                (self.hi - product.hi) - product.lo + self.lo - q * rhs.lo
            });
        Self::new_add(q, remainder / rhs.hi)
    }
}

impl Div<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        let q = self.hi / rhs;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self::from(q);
        }
        let high_rem = fma(-q, rhs, self.hi).unwrap_or_else(|| {
            let product = Self::new_mul(q, rhs);
            (self.hi - product.hi) - product.lo
        });
        Self::new_add(q, (high_rem + self.lo) / rhs)
    }
}

impl Div<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn div(self, rhs: TwoFloat) -> TwoFloat {
        TwoFloat::from(self) / rhs
    }
}

macro_rules! impl_assign {
    ($rhs:ty) => {
        impl AddAssign<$rhs> for TwoFloat {
            #[inline]
            fn add_assign(&mut self, rhs: $rhs) {
                *self = *self + rhs;
            }
        }

        impl SubAssign<$rhs> for TwoFloat {
            #[inline]
            fn sub_assign(&mut self, rhs: $rhs) {
                *self = *self - rhs;
            }
        }

        impl MulAssign<$rhs> for TwoFloat {
            #[inline]
            fn mul_assign(&mut self, rhs: $rhs) {
                *self = *self * rhs;
            }
        }

        impl DivAssign<$rhs> for TwoFloat {
            #[inline]
            fn div_assign(&mut self, rhs: $rhs) {
                *self = *self / rhs;
            }
        }
    };
}

impl_assign!(TwoFloat);
impl_assign!(f64);

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use super::TwoFloat;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn usize_conversion_keeps_both_signs_of_the_rounding_error() {
        let limit = 1_usize << f64::MANTISSA_DIGITS;
        assert_eq!(
            TwoFloat::from(limit + 1) - TwoFloat::from(limit),
            TwoFloat::ONE
        );
        assert_eq!(
            TwoFloat::from(limit + 3) - TwoFloat::from(limit + 4),
            TwoFloat::from(-1.0)
        );
        let max = TwoFloat::from(usize::MAX);
        assert_eq!(max.hi().to_bits(), 2.0_f64.powi(64).to_bits());
        assert_eq!(max.lo().to_bits(), (-1.0_f64).to_bits());
    }

    #[test]
    fn arithmetic_preserves_rounding_residuals() {
        assert_eq!(TwoFloat::default(), TwoFloat::ZERO);

        let sum = TwoFloat::new_add(1.0, 1e-20);
        assert_eq!(sum.hi().to_bits(), 1.0_f64.to_bits());
        assert_eq!(sum.lo().to_bits(), 1e-20_f64.to_bits());
        assert_eq!((sum - 1.0).hi().to_bits(), 1e-20_f64.to_bits());
        assert_eq!(1.0 - sum, TwoFloat::from(-1e-20));
        assert_eq!(2.0 * sum, TwoFloat::new(2.0, 2e-20));
        assert_eq!(sum / 2.0, TwoFloat::new(0.5, 5e-21));
        assert_eq!(1.0 / sum, TwoFloat::new(1.0, -1e-20));

        let prod = TwoFloat::new_mul_with_fma(0.3, 10.0);
        assert_eq!(prod, TwoFloat::new_mul(0.3, 10.0));
        assert!(prod < TwoFloat::from(3.0));

        // Truncating bit-mask splits leave 27-bit low halves whose product needs
        // 54 bits and rounds; Veltkamp's split keeps `|lo| <= 2^26` so `lo * lo` is exact.
        let low_heavy = f64::from_bits(1.0_f64.to_bits() | ((1_u64 << 27) - 1));
        let sq = TwoFloat::new_mul(low_heavy, low_heavy);
        assert_eq!(sq, TwoFloat::new_mul_with_fma(low_heavy, low_heavy));
        // `(1 + (2^27 - 1) * 2^-52)^2 = 1 + (2^28 - 2) * 2^-52 + (2^27 - 1)^2 * 2^-104`.
        // The high f64 holds `1 + (2^28 - 2) * 2^-52 + 2^2 * 2^-52`; exact `lo` ends in `+1 * 2^-104`.
        assert_eq!(
            sq.lo().to_bits(),
            (-2.0_f64.powi(-76) + 2.0_f64.powi(-104)).to_bits()
        );

        let third = TwoFloat::new_div(1.0, 3.0);
        assert_eq!((third * 3.0).hi().to_bits(), 1.0_f64.to_bits());

        let neg_third = TwoFloat::new_div(-1.0, 3.0);
        assert_eq!((neg_third * 3.0).hi().to_bits(), (-1.0_f64).to_bits());

        let mut acc = TwoFloat::default();
        acc += 1.0;
        acc += TwoFloat::from(1e-20);
        acc -= 1.0;
        assert_eq!(acc.hi().to_bits(), 1e-20_f64.to_bits());
        acc *= 3.0;
        acc /= TwoFloat::from(3.0);
        acc -= TwoFloat::from(1e-20);
        assert_eq!(acc.hi().to_bits(), 0.0_f64.to_bits());
        let mut scaled = TwoFloat::from(1.0);
        scaled /= 3.0;
        scaled *= TwoFloat::from(3.0);
        assert_eq!(scaled.hi().to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn ordering_matches_partial_cmp_for_residuals_and_nans() {
        fn assert_order_consistent(lhs: TwoFloat, rhs: TwoFloat, expected: Option<Ordering>) {
            assert_eq!(lhs.partial_cmp(&rhs), expected);
            assert_eq!(lhs.lt(&rhs), expected == Some(Ordering::Less));
            assert_eq!(
                lhs.le(&rhs),
                matches!(expected, Some(Ordering::Less | Ordering::Equal))
            );
            assert_eq!(lhs.gt(&rhs), expected == Some(Ordering::Greater));
            assert_eq!(
                lhs.ge(&rhs),
                matches!(expected, Some(Ordering::Greater | Ordering::Equal))
            );
        }

        let below = TwoFloat::new(1.0, -1e-20);
        let exact = TwoFloat::from(1.0);
        let above = TwoFloat::new(1.0, 1e-20);
        let nan = TwoFloat::from(f64::NAN);

        assert_order_consistent(below, exact, Some(Ordering::Less));
        assert_order_consistent(above, exact, Some(Ordering::Greater));
        assert_order_consistent(exact, exact, Some(Ordering::Equal));
        assert_order_consistent(TwoFloat::from(-0.0), TwoFloat::ZERO, Some(Ordering::Equal));
        assert_order_consistent(nan, exact, None);
        assert_order_consistent(exact, nan, None);
        assert_order_consistent(nan, nan, None);
    }
}
