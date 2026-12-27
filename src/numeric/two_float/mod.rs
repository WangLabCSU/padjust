mod ln;
mod ops;

use super::fma::fma;

/// Double-double floating-point number represented as `hi + lo`, where `lo`
/// carries a correction to `hi` for subsequent arithmetic.
///
/// Compile-time (`const fn`) operations on this type use Veltkamp/Dekker
/// splitting without hardware FMA, while the runtime arithmetic operators in
/// `ops` (`*`, `/`) and [`Self::new_mul_with_fma`] use compile-time hardware
/// FMA when enabled by the target.
///
/// See [Muller & Rideau (2022), Definition 2.1](https://doi.org/10.1145/3484514).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct TwoFloat {
    hi: f64,
    lo: f64,
}

impl TwoFloat {
    pub(crate) const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    pub(crate) const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    /// Creates a `TwoFloat` from normalized components where `hi` is the
    /// rounded `f64` value of `hi + lo`.
    #[inline]
    pub(crate) const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// Returns the high component without applying the correction in `lo`.
    #[inline]
    pub(crate) const fn hi(&self) -> f64 {
        self.hi
    }

    #[inline]
    pub(crate) const fn lo(&self) -> f64 {
        self.lo
    }

    /// Dekker's `FastTwoSum`: exact `x + y` as `hi + lo` when `|x| >= |y|`.
    #[inline]
    pub(crate) const fn fast_add(x: f64, y: f64) -> Self {
        let sum = x + y;
        Self {
            hi: sum,
            lo: y - (sum - x),
        }
    }

    /// Knuth's `TwoSum` returns the rounded sum `x + y` and the part lost to
    /// rounding.
    ///
    /// See [Ogita, Rump & Oishi (2005), Algorithm 3.1](https://doi.org/10.1137/030601818).
    #[inline]
    pub(crate) const fn new_add(x: f64, y: f64) -> Self {
        let sum = x + y;
        let y_virtual = sum - x;
        let error = (x - (sum - y_virtual)) + (y - y_virtual);
        Self { hi: sum, lo: error }
    }

    #[inline]
    pub(crate) const fn new_sub(x: f64, y: f64) -> Self {
        Self::new_add(x, -y)
    }

    /// Exact product `x * y` as `hi + lo` via Veltkamp splitting and Dekker's
    /// multiplication (`TwoProduct`), usable in `const` contexts without
    /// hardware FMA.
    ///
    /// Exact for finite inputs where `|x|`, `|y| <= f64::MAX / (2^27 + 1)` and
    /// `|x * y|` does not underflow.
    ///
    /// See [Ogita, Rump & Oishi (2005), Algorithms 3.2 and 3.3](https://doi.org/10.1137/030601818).
    #[inline]
    pub(crate) const fn new_mul(x: f64, y: f64) -> Self {
        const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;
        let cx = SPLIT * x;
        let x_hi = cx - (cx - x);
        let x_lo = x - x_hi;
        let cy = SPLIT * y;
        let y_hi = cy - (cy - y);
        let y_lo = y - y_hi;
        let product = x * y;
        let error = ((x_hi * y_hi - product) + x_lo * y_hi + x_hi * y_lo) + x_lo * y_lo;
        Self {
            hi: product,
            lo: error,
        }
    }

    /// Returns the exact product `x * y` as `hi + lo`, using compile-time
    /// hardware FMA when enabled by the target and falling back to
    /// [`Self::new_mul`] (Veltkamp/Dekker) otherwise.
    #[inline]
    pub(crate) fn new_mul_with_fma(x: f64, y: f64) -> Self {
        let product = x * y;
        if let Some(error) = fma(x, y, -product) {
            Self {
                hi: product,
                lo: error,
            }
        } else {
            Self::new_mul(x, y)
        }
    }

    /// Compile-time quotient `x / y` as `hi + lo` without hardware FMA.
    #[inline]
    pub(crate) const fn new_div(x: f64, y: f64) -> Self {
        let q = x / y;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self { hi: q, lo: 0.0 };
        }
        let product = Self::new_mul(q, y);
        let remainder = (x - product.hi) - product.lo;
        Self::new_add(q, remainder / y)
    }

    #[inline]
    pub(crate) const fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// Adds two `TwoFloat` values (`SloppyDWPlusDW`).
    ///
    /// With unit roundoff `u = 2^-53`, the relative error is at most `~3u^2`
    /// (~104 bits) when `self` and `rhs` have the same sign. Under severe
    /// opposite-sign cancellation (`self.hi + rhs.hi` near zero),
    /// `sum.lo + self.lo + rhs.lo` rounds in plain `f64`, so the `O(u^2)`
    /// relative error bound no longer holds and precision can drop toward
    /// plain `f64` (53 bits).
    ///
    /// See [Joldes, Muller & Popescu (2017), Algorithm 5](https://doi.org/10.1145/3121432).
    #[inline]
    pub(crate) const fn add(self, rhs: Self) -> Self {
        let sum = Self::new_add(self.hi, rhs.hi);
        Self::new_add(sum.hi, sum.lo + self.lo + rhs.lo)
    }

    #[inline]
    pub(crate) const fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    /// Compile-time double-double product without hardware FMA.
    /// Runtime code should prefer the `*` operator (which uses FMA when available).
    #[inline]
    pub(crate) const fn mul(self, rhs: Self) -> Self {
        let product = Self::new_mul(self.hi, rhs.hi);
        Self::new_add(product.hi, product.lo + self.hi * rhs.lo + self.lo * rhs.hi)
    }

    /// Compile-time double-double quotient without hardware FMA.
    /// Runtime code should prefer the `/` operator (which uses FMA when available).
    #[inline]
    pub(crate) const fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self::new(q, 0.0);
        }
        let product = Self::new_mul(q, rhs.hi);
        let remainder = (self.hi - product.hi) - product.lo + self.lo - q * rhs.lo;
        Self::new_add(q, remainder / rhs.hi)
    }
}
