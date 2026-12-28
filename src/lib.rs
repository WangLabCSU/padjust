//! Multiple-testing p-value adjustment in Rust with correctly rounded IEEE 754 precision.
//!
//! Use [`Method::adjust`] for slices or [`Method::adjust_iter`] for iterators
//! of mutable references. Both adjust p-values in place and leave `NaN` values
//! untouched. By default, `n` is the number of non-`NaN` p-values.
//!
//! # Precision
//!
//! Every method computes the **correctly rounded IEEE 754 result**
//! (round-to-nearest-even, ≤ 0.5 ULP) for both `f64` and `f32` across all
//! finite inputs in `[0.0, 1.0]` (both normal and subnormal). Fast paths use
//! error-bounded enclosures and fall back to exact rational (`u128` / `BigUint`)
//! or unbounded adaptive-precision Ziv refinement whenever a result is near a
//! midpoint. `f32` inputs use round-to-odd `f64` intermediates so the final
//! conversion to `f32` incurs no double rounding. For [`Method::QValue`], the
//! Bioconductor `lambda` grid and cubic smoothing spline weights are treated as
//! exact `f64` constants with exact arithmetic thereafter.
//!
//! # `no_std`
//!
//! `padjust` supports `#![no_std]` (requiring `alloc`) when default features
//! are disabled (`default-features = false`). The default `std` feature
//! enables runtime CPU feature detection for hardware FMA instructions
//! (`x86`/`x86_64` FMA and `AArch64` NEON); without `std`, hardware FMA is
//! used only when enabled at compile time via target features.
//!
//! # Methods
//!
//! The family-wise error rate (FWER) is the probability of at least one
//! false rejection. The false discovery rate (FDR) is the expected fraction
//! of false rejections among all rejections, counting that fraction as zero
//! when there are no rejections.
//!
//! Methods shared with R's `stats::p.adjust` agree up to floating-point rounding.
//!
//! - [`Method::Bonferroni`] — Bonferroni FWER correction (Dunn, 1961)
//! - [`Method::Sidak`] — Šidák FWER correction (Šidák, 1967)
//! - [`Method::Holm`] — Holm–Bonferroni step-down FWER correction (Holm, 1979)
//! - [`Method::HolmSidak`] — Holm–Šidák step-down FWER correction (Holm, 1979;
//!   Šidák, 1967)
//! - [`Method::Hochberg`] — Hochberg step-up FWER correction (Hochberg, 1988)
//! - [`Method::Hommel`] — Hommel closed-testing FWER correction (Hommel, 1988;
//!   Meijer, Krebs, & Goeman, 2019)
//! - [`Method::BenjaminiHochberg`] ([`Method::BH`] / [`Method::FDR`]) —
//!   Benjamini–Hochberg FDR correction (Benjamini & Hochberg, 1995)
//! - [`Method::BenjaminiYekutieli`] ([`Method::BY`]) — Benjamini–Yekutieli FDR
//!   correction under arbitrary dependence (Benjamini & Yekutieli, 2001)
//! - [`Method::QValue`] — Storey's q-value adaptive FDR correction with
//!   configurable [`Pi0`] estimation (Storey, 2002; Storey & Tibshirani, 2003;
//!   Storey, Taylor, & Siegmund, 2004)
//! - [`Method::TwoStageBH`] / [`Method::TwoStageBKY`] — two-stage adaptive FDR
//!   procedures (Benjamini, Krieger, & Yekutieli, 2006)
//! - [`Method::None`] — pass-through (no adjustment)
//!
//! # Examples
//!
//! ## Adjust p-values and identify rejections
//!
//! [`Method::adjust`] updates the values in place and keeps the input order.
//! Compare each adjusted value with your threshold.
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let mut adjusted = [0.2_f64, 0.001, 0.045, 0.01];
//! Method::BH.adjust(&mut adjusted)?;
//! assert_eq!(adjusted, [0.2, 0.004, 0.06, 0.02]);
//!
//! let rejected = adjusted.map(|value| value <= 0.05);
//! assert_eq!(rejected, [false, true, false, true]);
//! # Ok(())
//! # }
//! ```
//!
//! ## Store adjusted p-values in a new `Vec`
//!
//! Use `to_vec()` to copy a borrowed slice, then adjust the copy.
//! The original p-values remain available for reporting.
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let raw: &[f64] = &[0.01, 0.04, 0.2];
//! let mut adjusted = raw.to_vec();
//! Method::BH.adjust(&mut adjusted)?;
//!
//! assert_eq!(adjusted, [0.03, 0.06, 0.2]);
//! assert_eq!(raw, &[0.01, 0.04, 0.2]);
//! # Ok(())
//! # }
//! ```
//!
//! ## Parse a method name and adjust `f32` values
//!
//! Method names are case-insensitive. Both `"BY"` and the statsmodels
//! name `"fdr_by"` select [`Method::BenjaminiYekutieli`].
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let method: Method = "fdr_by".parse()?;
//! assert_eq!(method, Method::BY);
//!
//! let mut values = [0.01_f32, 0.04];
//! method.adjust(&mut values)?;
//! assert_eq!(values, [0.03, 0.06]);
//! # Ok(())
//! # }
//! ```
//!
//! ## Specify the total number of tests
//!
//! By default, only the two observed values count toward `n`. If they
//! belong to a family of ten tests, pass `10` to [`Method::adjust_with_n`].
//! The missing value stays in place.
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let mut subset = [0.01_f64, f64::NAN, 0.05];
//! Method::Bonferroni.adjust_with_n(&mut subset, 10)?;
//! assert_eq!(subset[0], 0.1);
//! assert!(subset[1].is_nan());
//! assert_eq!(subset[2], 0.5);
//! # Ok(())
//! # }
//! ```
//!
//! ## Adjust one column in place
//!
//! Pass mutable references to the p-values to [`Method::adjust_iter`].
//! Each row keeps its label.
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let mut rows = [("A", 0.02_f64), ("B", 0.001), ("C", 0.4)];
//! Method::Holm.adjust_iter(rows.iter_mut().map(|(_, value)| value))?;
//! assert_eq!(rows, [("A", 0.04), ("B", 0.003), ("C", 0.4)]);
//! # Ok(())
//! # }
//! ```
//!
//! ## Estimate Storey's q-values
//!
//! [`Pi0::lambda`] estimates the proportion of true null hypotheses from
//! the fraction of p-values at or above a threshold. Here one of four
//! values reaches `0.5`, so the estimate is `0.25 / (1 - 0.5) = 0.5`.
//! Use [`Pi0::fixed`] to supply that proportion directly.
//! To estimate it across multiple thresholds, use [`Pi0::bootstrap`] or
//! [`Pi0::smoother`].
//!
//! ```
//! use padjust::{Method, Pi0};
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let raw = [0.001_f64, 0.01, 0.03, 0.8];
//! let mut estimated = raw;
//! Method::QValue(Pi0::lambda(0.5)?).adjust(&mut estimated)?;
//! assert_eq!(estimated, [0.002, 0.01, 0.02, 0.4]);
//!
//! let mut fixed = raw;
//! Method::QValue(Pi0::fixed(0.5)?).adjust(&mut fixed)?;
//! assert_eq!(fixed, estimated);
//! # Ok(())
//! # }
//! ```
//!
//! ## Compare two-stage decisions
//!
//! [`Method::TwoStageBH`] and [`Method::TwoStageBKY`] return adjusted
//! p-values. At a threshold of `0.05`, the methods differ on the second
//! hypothesis in this pair.
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let raw = [0.01_f64, 0.098];
//! let mut two_stage_bh = raw;
//! let mut two_stage_bky = raw;
//! Method::TwoStageBH.adjust(&mut two_stage_bh)?;
//! Method::TwoStageBKY.adjust(&mut two_stage_bky)?;
//!
//! let alpha = 0.05;
//! assert_eq!(two_stage_bh.map(|value| value <= alpha), [true, true]);
//! assert_eq!(two_stage_bky.map(|value| value <= alpha), [true, false]);
//! # Ok(())
//! # }
//! ```
//!
//! ## Apply Šidák correction to very small p-values
//!
//! For both inputs, `1.0 - p` rounds to `1.0` in `f64`. [`Method::Sidak`]
//! preserves the small positive results, including the subnormal value.
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let mut values = [f64::from_bits(1), 1e-20];
//! Method::Sidak.adjust(&mut values)?;
//! assert_eq!(values, [f64::from_bits(2), 2e-20]);
//! # Ok(())
//! # }
//! ```
//!
//! ## Locate an invalid p-value
//!
//! [`Error::InvalidPValue`] reports the zero-based index of the first
//! invalid entry. The entire input stays unchanged on error.
//!
//! ```
//! use padjust::{Error, Method};
//!
//! let mut values = [0.01_f64, 1.2, 0.04];
//! let error = Method::Holm.adjust(&mut values).unwrap_err();
//! assert_eq!(error, Error::InvalidPValue { index: 1, value: 1.2 });
//! assert_eq!(values, [0.01, 1.2, 0.04]);
//! ```
//!
//! # References
//!
//! - **[`Method::Bonferroni`]**: Dunn, O. J. (1961). Multiple comparisons
//!   among means. *Journal of the American Statistical Association*, 56(293),
//!   52–64. <https://doi.org/10.1080/01621459.1961.10482090>
//! - **[`Method::Sidak`]**: Šidák, Z. (1967). Rectangular confidence regions
//!   for the means of multivariate normal distributions. *Journal of the
//!   American Statistical Association*, 62(318), 626–633.
//!   <https://doi.org/10.1080/01621459.1967.10482935>
//! - **[`Method::Holm`] / [`Method::HolmSidak`]**: Holm, S. (1979). A simple
//!   sequentially rejective multiple test procedure. *Scandinavian Journal of
//!   Statistics*, 6(2), 65–70. <https://www.jstor.org/stable/4615733>
//! - **[`Method::Hochberg`]**: Hochberg, Y. (1988). A sharper Bonferroni
//!   procedure for multiple tests of significance. *Biometrika*, 75(4),
//!   800–802. <https://doi.org/10.1093/biomet/75.4.800>
//! - **[`Method::Hommel`]**:
//!   - Hommel, G. (1988). A stagewise rejective multiple test procedure based
//!     on a modified Bonferroni test. *Biometrika*, 75(2), 383–386.
//!     <https://doi.org/10.1093/biomet/75.2.383>
//!   - Meijer, R. J., Krebs, T. J. P., & Goeman, J. J. (2019). Hommel's
//!     procedure in linear time. *Biometrical Journal*, 61(1), 73–82.
//!     <https://doi.org/10.1002/bimj.201700316>
//! - **[`Method::BenjaminiHochberg`] (`BH` / `FDR`)**: Benjamini, Y., &
//!   Hochberg, Y. (1995). Controlling the false discovery rate: a practical
//!   and powerful approach to multiple testing. *Journal of the Royal
//!   Statistical Society: Series B (Methodological)*, 57(1), 289–300.
//!   <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>
//! - **[`Method::BenjaminiYekutieli`] (`BY`)**: Benjamini, Y., & Yekutieli, D.
//!   (2001). The control of the false discovery rate in multiple testing under
//!   dependency. *The Annals of Statistics*, 29(4), 1165–1188.
//!   <https://doi.org/10.1214/aos/1013699998>
//! - **[`Method::QValue`]**:
//!   - Storey, J. D. (2002). A direct approach to false discovery rates.
//!     *Journal of the Royal Statistical Society: Series B (Statistical
//!     Methodology)*, 64(3), 479–498.
//!     <https://doi.org/10.1111/1467-9868.00346> ([`Pi0::lambda`])
//!   - Storey, J. D., & Tibshirani, R. (2003). Statistical significance for
//!     genomewide studies. *Proceedings of the National Academy of Sciences*,
//!     100(16), 9440–9445. <https://doi.org/10.1073/pnas.1530509100>
//!     ([`Pi0::smoother`])
//!   - Storey, J. D., Taylor, J. E., & Siegmund, D. (2004). Strong control,
//!     conservative point estimation and simultaneous conservative consistency
//!     of false discovery rates: a unified approach. *Journal of the Royal
//!     Statistical Society: Series B (Statistical Methodology)*, 66(1),
//!     187–205. <https://doi.org/10.1111/j.1467-9868.2004.00439.x>
//!     ([`Pi0::bootstrap`])
//! - **[`Method::TwoStageBH`] / [`Method::TwoStageBKY`]**: Benjamini, Y.,
//!   Krieger, A. M., & Yekutieli, D. (2006). Adaptive linear step-up
//!   procedures that control the false discovery rate. *Biometrika*, 93(3),
//!   491–507. <https://doi.org/10.1093/biomet/93.3.491>

#![no_std]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

use alloc::borrow::ToOwned;
use core::fmt;
use core::str::FromStr;

mod algorithms;
mod error;
mod numeric;
mod pvalues;

pub use crate::algorithms::Pi0;
pub use crate::error::Error;
pub use crate::pvalues::Float;
use crate::pvalues::{PValues, Sortable};

/// Multiple-testing p-value adjustment method.
///
/// Associated constants [`Method::BH`], [`Method::BY`], and [`Method::FDR`]
/// are provided as convenient aliases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Method {
    /// Holm–Bonferroni step-down method ([Holm, 1979](https://www.jstor.org/stable/4615733))
    /// controlling the FWER under arbitrary dependence.
    Holm,
    /// Hochberg step-up method ([Hochberg, 1988](https://doi.org/10.1093/biomet/75.4.800))
    /// controlling the FWER under independence or non-negative dependence.
    Hochberg,
    /// Hommel closed-testing method ([Hommel, 1988](https://doi.org/10.1093/biomet/75.2.383);
    /// linear-time hull algorithm by [Meijer, Krebs, & Goeman, 2019](https://doi.org/10.1002/bimj.201700316))
    /// controlling the FWER under independence or non-negative dependence.
    Hommel,
    /// Bonferroni correction ([Dunn, 1961](https://doi.org/10.1080/01621459.1961.10482090))
    /// multiplying each p-value by `n`, controlling the FWER under arbitrary dependence.
    Bonferroni,
    /// Benjamini–Hochberg step-up procedure ([Benjamini & Hochberg, 1995](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x))
    /// controlling the FDR under independence or positive regression dependence
    /// on the subset of true null hypotheses (PRDS; see
    /// [Benjamini & Yekutieli, 2001, Theorem 1.2](https://doi.org/10.1214/aos/1013699998)).
    /// Also aliased as [`Method::BH`] and [`Method::FDR`].
    BenjaminiHochberg,
    /// Benjamini–Yekutieli step-up procedure ([Benjamini & Yekutieli, 2001](https://doi.org/10.1214/aos/1013699998))
    /// controlling the FDR under arbitrary dependence. Also aliased as [`Method::BY`].
    BenjaminiYekutieli,
    /// Storey's q-value adaptive FDR procedure
    /// ([Storey, 2002](https://doi.org/10.1111/1467-9868.00346);
    /// [Storey & Tibshirani, 2003](https://doi.org/10.1073/pnas.1530509100);
    /// [Storey, Taylor, & Siegmund, 2004](https://doi.org/10.1111/j.1467-9868.2004.00439.x))
    /// using the given [`Pi0`] estimator.
    QValue(Pi0),
    /// Two-stage adaptive Benjamini–Hochberg FDR procedure
    /// ([Benjamini, Krieger, & Yekutieli, 2006](https://doi.org/10.1093/biomet/93.3.491)).
    ///
    /// If BH rejects some but not all of the `n` hypotheses at level `alpha`,
    /// it runs again at `alpha * n / (n - rejected)`, where `rejected` is the
    /// first pass's rejection count. Each adjusted p-value is the smallest
    /// `alpha` at which the procedure rejects that hypothesis.
    TwoStageBH,
    /// Two-stage sharpened FDR procedure
    /// ([Benjamini, Krieger, & Yekutieli, 2006, Definition 6](https://doi.org/10.1093/biomet/93.3.491)).
    ///
    /// Runs [`Method::TwoStageBH`] at `alpha / (1 + alpha)` and returns the
    /// smallest rejecting `alpha` for each hypothesis, capped at 1. A value
    /// of 1 can mean rejection at `alpha = 1` or no rejection at any level.
    TwoStageBKY,
    /// Šidák correction (`1 - (1 - p)^n`, [Šidák, 1967](https://doi.org/10.1080/01621459.1967.10482935))
    /// controlling the FWER under independence or non-negative dependence.
    Sidak,
    /// Holm–Šidák step-down method ([Holm, 1979](https://www.jstor.org/stable/4615733);
    /// [Šidák, 1967](https://doi.org/10.1080/01621459.1967.10482935))
    /// controlling the FWER under independence or non-negative dependence.
    HolmSidak,
    /// Pass-through; leaves the input p-values unchanged.
    None,
}

impl Method {
    /// Alias for [`Method::BenjaminiHochberg`].
    pub const BH: Self = Self::BenjaminiHochberg;

    /// Alias for [`Method::BenjaminiYekutieli`].
    pub const BY: Self = Self::BenjaminiYekutieli;

    /// Alias for [`Method::BenjaminiHochberg`] (matches R's `"fdr"`).
    pub const FDR: Self = Self::BenjaminiHochberg;

    /// All supported adjustment methods, with the default [`Pi0`] for [`Method::QValue`].
    pub const ALL: &[Self] = &[
        Self::Holm,
        Self::Hochberg,
        Self::Hommel,
        Self::Bonferroni,
        Self::BenjaminiHochberg,
        Self::BenjaminiYekutieli,
        Self::Sidak,
        Self::HolmSidak,
        Self::QValue(Pi0::bootstrap()),
        Self::TwoStageBH,
        Self::TwoStageBKY,
        Self::None,
    ];

    /// Returns the canonical name for this method.
    ///
    /// The name of [`Method::QValue`] omits its [`Pi0`] parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// assert_eq!(Method::BenjaminiHochberg.as_str(), "BH");
    /// assert_eq!(Method::FDR.as_str(), "BH");
    /// assert_eq!(Method::Holm.as_str(), "holm");
    /// ```
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BenjaminiHochberg => "BH",
            Self::Bonferroni => "bonferroni",
            Self::Holm => "holm",
            Self::QValue(_) => "qvalue",
            Self::BenjaminiYekutieli => "BY",
            Self::Sidak => "sidak",
            Self::HolmSidak => "holm-sidak",
            Self::Hochberg => "hochberg",
            Self::Hommel => "hommel",
            Self::TwoStageBKY => "tsbky",
            Self::TwoStageBH => "tsbh",
            Self::None => "none",
        }
    }

    /// Adjusts p-values in place with `n` defaulting to the non-`NaN` count.
    ///
    /// Accepts any contiguous slice of `f32` or `f64` (`&mut [T]`,
    /// `&mut Vec<T>`, `&mut [T; N]`). `NaN` entries are left untouched. For
    /// arbitrary iterators yielding `&mut T`, see [`Method::adjust_iter`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`). On error, no elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01, f64::NAN, 0.04];
    /// Method::Bonferroni.adjust(&mut p)?;
    /// assert!((p[0] - 0.02).abs() < 1e-12);
    /// assert!(p[1].is_nan());
    /// assert!((p[2] - 0.08).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust<T: Float>(self, p: &mut [T]) -> Result<(), Error> {
        self.dispatch_slice(p, None)
    }

    /// Adjusts p-values in place with an explicit comparison count `n`.
    ///
    /// `n` may exceed the number of non-`NaN` values in `p`. `NaN` entries are
    /// left untouched. For arbitrary iterators yielding `&mut T`, see
    /// [`Method::adjust_iter_with_n`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`), or [`Error::InvalidCount`] if `n` is
    /// smaller than the number of non-`NaN` values in `p`. On error, no
    /// elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01_f64, 0.04];
    /// Method::Holm.adjust_with_n(&mut p, 5)?;
    /// assert!((p[0] - 0.05).abs() < 1e-12);
    /// assert!((p[1] - 0.16).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_with_n<T: Float>(self, p: &mut [T], n: usize) -> Result<(), Error> {
        self.dispatch_slice(p, Some(n))
    }

    #[inline]
    fn dispatch_slice<T: Float>(self, p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
        match self {
            Self::None => {
                PValues::check_slice(p, explicit_n)?;
                Ok(())
            }
            Self::Bonferroni => {
                algorithms::bonferroni(PValues::try_from_slice(p, explicit_n)?);
                Ok(())
            }
            Self::Sidak => {
                algorithms::sidak(PValues::try_from_slice(p, explicit_n)?);
                Ok(())
            }
            _ => {
                self.dispatch_sortable(Sortable::try_from_slice(p, explicit_n)?);
                Ok(())
            }
        }
    }

    /// Adjusts p-values yielded by an iterator in place with `n` defaulting to
    /// the non-`NaN` count.
    ///
    /// When your input is already a contiguous slice, prefer [`Method::adjust`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`). On error, no elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01_f64, 0.99, 0.04];
    /// Method::Bonferroni.adjust_iter(p.iter_mut().step_by(2))?;
    /// assert!((p[0] - 0.02).abs() < 1e-12);
    /// assert_eq!(p[1], 0.99);
    /// assert!((p[2] - 0.08).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_iter<'a, T, I>(self, p: I) -> Result<(), Error>
    where
        T: Float + 'a,
        I: IntoIterator<Item = &'a mut T>,
    {
        self.dispatch_iter(p.into_iter(), None)
    }

    /// Adjusts p-values yielded by an iterator in place with an explicit
    /// comparison count `n`.
    ///
    /// When your input is already a contiguous slice, prefer
    /// [`Method::adjust_with_n`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`), or [`Error::InvalidCount`] if `n` is
    /// smaller than the number of non-`NaN` values yielded by `p`. On error, no
    /// elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01_f64, 0.99, 0.04];
    /// Method::Holm.adjust_iter_with_n(p.iter_mut().step_by(2), 5)?;
    /// assert!((p[0] - 0.05).abs() < 1e-12);
    /// assert_eq!(p[1], 0.99);
    /// assert!((p[2] - 0.16).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_iter_with_n<'a, T, I>(self, p: I, n: usize) -> Result<(), Error>
    where
        T: Float + 'a,
        I: IntoIterator<Item = &'a mut T>,
    {
        self.dispatch_iter(p.into_iter(), Some(n))
    }

    #[inline]
    fn dispatch_iter<'a, T, I>(self, iter: I, explicit_n: Option<usize>) -> Result<(), Error>
    where
        T: Float + 'a,
        I: Iterator<Item = &'a mut T>,
    {
        match self {
            Self::None => {
                PValues::check_iter(iter, explicit_n)?;
                Ok(())
            }
            Self::Bonferroni => {
                algorithms::bonferroni(PValues::try_from_iter(iter, explicit_n)?);
                Ok(())
            }
            Self::Sidak => {
                algorithms::sidak(PValues::try_from_iter(iter, explicit_n)?);
                Ok(())
            }
            _ => {
                self.dispatch_sortable(Sortable::try_from_iter(iter, explicit_n)?);
                Ok(())
            }
        }
    }

    #[inline]
    fn dispatch_sortable<T: Float>(self, sortable: Sortable<'_, T>) {
        match self {
            Self::BenjaminiHochberg => algorithms::benjamini_hochberg(sortable),
            Self::Holm => algorithms::holm(sortable),
            Self::QValue(pi0) => algorithms::qvalue(sortable, pi0),
            Self::BenjaminiYekutieli => algorithms::benjamini_yekutieli(sortable),
            Self::HolmSidak => algorithms::holm_sidak(sortable),
            Self::Hochberg => algorithms::hochberg(sortable),
            Self::Hommel => algorithms::hommel(sortable),
            Self::TwoStageBH => algorithms::two_stage_bh(sortable),
            Self::TwoStageBKY => algorithms::two_stage_bky(sortable),
            Self::None | Self::Bonferroni | Self::Sidak => {
                unreachable!("non-ranking methods are handled before ordering")
            }
        }
    }
}

impl fmt::Display for Method {
    /// Formats the canonical method name returned by [`Method::as_str`].
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Method {
    type Err = Error;

    /// Parses a method name case-insensitively.
    ///
    /// Accepts canonical names (`"holm"`, `"hochberg"`, `"hommel"`,
    /// `"bonferroni"`, `"BH"`, `"BY"`, `"fdr"`, `"qvalue"`, `"tsbh"`,
    /// `"tsbky"`, `"sidak"`, `"holm-sidak"`, `"none"`) as well as R /
    /// `statsmodels` aliases (`"simes-hochberg"`, `"fdr_bh"`, `"fdr_by"`,
    /// `"fdr_tsbh"`, `"fdr_tsbky"`, `"fdr_twostage"`, `"benjamini-hochberg"`,
    /// `"benjamini-yekutieli"`, `"storey"`, `"q-value"`, `"holm_sidak"`).
    ///
    /// Parsing [`Method::QValue`] uses [`Pi0::default`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ParseMethod`] if `s` does not match any supported name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("bh")
            || s.eq_ignore_ascii_case("fdr")
            || s.eq_ignore_ascii_case("fdr_bh")
            || s.eq_ignore_ascii_case("fdr-bh")
            || s.eq_ignore_ascii_case("benjamini-hochberg")
            || s.eq_ignore_ascii_case("benjamini_hochberg")
        {
            return Ok(Self::BenjaminiHochberg);
        } else if s.eq_ignore_ascii_case("bonferroni") {
            return Ok(Self::Bonferroni);
        } else if s.eq_ignore_ascii_case("holm") {
            return Ok(Self::Holm);
        } else if s.eq_ignore_ascii_case("qvalue")
            || s.eq_ignore_ascii_case("q-value")
            || s.eq_ignore_ascii_case("q_value")
            || s.eq_ignore_ascii_case("storey")
        {
            return Ok(Self::QValue(Pi0::default()));
        } else if s.eq_ignore_ascii_case("by")
            || s.eq_ignore_ascii_case("fdr_by")
            || s.eq_ignore_ascii_case("fdr-by")
            || s.eq_ignore_ascii_case("benjamini-yekutieli")
            || s.eq_ignore_ascii_case("benjamini_yekutieli")
        {
            return Ok(Self::BenjaminiYekutieli);
        }

        if s.eq_ignore_ascii_case("sidak") {
            return Ok(Self::Sidak);
        } else if s.eq_ignore_ascii_case("holm-sidak") || s.eq_ignore_ascii_case("holm_sidak") {
            return Ok(Self::HolmSidak);
        }

        if s.eq_ignore_ascii_case("hochberg")
            || s.eq_ignore_ascii_case("simes-hochberg")
            || s.eq_ignore_ascii_case("simes_hochberg")
        {
            Ok(Self::Hochberg)
        } else if s.eq_ignore_ascii_case("hommel") {
            Ok(Self::Hommel)
        } else if s.eq_ignore_ascii_case("tsbky")
            || s.eq_ignore_ascii_case("fdr_tsbky")
            || s.eq_ignore_ascii_case("fdr-tsbky")
            || s.eq_ignore_ascii_case("fdr_twostage")
            || s.eq_ignore_ascii_case("two-stage-bky")
            || s.eq_ignore_ascii_case("two_stage_bky")
        {
            Ok(Self::TwoStageBKY)
        } else if s.eq_ignore_ascii_case("tsbh")
            || s.eq_ignore_ascii_case("fdr_tsbh")
            || s.eq_ignore_ascii_case("fdr-tsbh")
            || s.eq_ignore_ascii_case("two-stage-bh")
            || s.eq_ignore_ascii_case("two_stage_bh")
        {
            Ok(Self::TwoStageBH)
        } else if s.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else {
            Err(Error::ParseMethod {
                input: s.to_owned(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::string::ToString;
    use alloc::vec;
    use alloc::vec::Vec;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn public_types_are_send_sync_static() {
        const fn assert_send_sync_static<T: Send + Sync + 'static>() {}

        assert_send_sync_static::<Method>();
        assert_send_sync_static::<Pi0>();
        assert_send_sync_static::<Error>();
    }

    fn adjusted(p: &[f64], method: Method) -> Result<Vec<f64>, Error> {
        let mut out = p.to_vec();
        method.adjust(&mut out)?;
        Ok(out)
    }

    fn adjusted_with_n(p: &[f64], method: Method, n: usize) -> Result<Vec<f64>, Error> {
        let mut out = p.to_vec();
        method.adjust_with_n(&mut out, n)?;
        Ok(out)
    }

    fn assert_approx_eq(got: &[f64], want: &[f64], tol: f64, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{ctx}[{idx}]: expected NaN, got {g}");
            } else {
                assert!(
                    (g - w).abs() <= tol,
                    "{ctx}[{idx}]: got {g:?}, want {w:?} (diff {})",
                    (g - w).abs()
                );
            }
        }
    }

    #[test]
    fn method_aliases_resolve_to_the_named_procedures() {
        assert_eq!(Method::BH, Method::BenjaminiHochberg);
        assert_eq!(Method::FDR, Method::BenjaminiHochberg);
        assert_eq!(Method::BY, Method::BenjaminiYekutieli);
    }

    #[test]
    fn canonical_method_names_roundtrip_through_display_and_parse() {
        assert_eq!(Method::ALL.len(), 12);
        for &method in Method::ALL {
            let s = method.to_string();
            assert_eq!(s, method.as_str());
            assert_eq!(s.parse::<Method>(), Ok(method));
        }
    }

    #[test]
    fn method_from_str_accepts_case_insensitive_aliases() {
        let parse_cases: &[(&str, Method)] = &[
            ("holm", Method::Holm),
            ("HOLM", Method::Holm),
            ("hochberg", Method::Hochberg),
            ("Hochberg", Method::Hochberg),
            ("simes-hochberg", Method::Hochberg),
            ("hommel", Method::Hommel),
            ("bonferroni", Method::Bonferroni),
            ("BH", Method::BenjaminiHochberg),
            ("bh", Method::BenjaminiHochberg),
            ("fdr", Method::BenjaminiHochberg),
            ("FDR", Method::BenjaminiHochberg),
            ("fdr_bh", Method::BenjaminiHochberg),
            ("benjamini-hochberg", Method::BenjaminiHochberg),
            ("Benjamini_Hochberg", Method::BenjaminiHochberg),
            ("BY", Method::BenjaminiYekutieli),
            ("by", Method::BenjaminiYekutieli),
            ("fdr_by", Method::BenjaminiYekutieli),
            ("benjamini-yekutieli", Method::BenjaminiYekutieli),
            ("Benjamini_Yekutieli", Method::BenjaminiYekutieli),
            ("qvalue", Method::QValue(Pi0::default())),
            ("Q-VALUE", Method::QValue(Pi0::default())),
            ("q_value", Method::QValue(Pi0::default())),
            ("storey", Method::QValue(Pi0::default())),
            ("tsbh", Method::TwoStageBH),
            ("fdr_tsbh", Method::TwoStageBH),
            ("two-stage-bh", Method::TwoStageBH),
            ("tsbky", Method::TwoStageBKY),
            ("fdr_tsbky", Method::TwoStageBKY),
            ("fdr_twostage", Method::TwoStageBKY),
            ("two-stage-bky", Method::TwoStageBKY),
            ("sidak", Method::Sidak),
            ("SIDAK", Method::Sidak),
            ("holm-sidak", Method::HolmSidak),
            ("Holm_Sidak", Method::HolmSidak),
            ("none", Method::None),
            ("NONE", Method::None),
        ];

        for &(input, expected) in parse_cases {
            assert_eq!(input.parse::<Method>(), Ok(expected), "input {input:?}");
        }
    }

    #[test]
    fn method_from_str_rejects_unknown_names() {
        for bad in ["", " ", " BH ", "unknown"] {
            assert_eq!(
                bad.parse::<Method>(),
                Err(Error::ParseMethod {
                    input: bad.to_owned(),
                })
            );
        }
    }

    const UNSORTED: [f64; 5] = [0.04, 0.001, 0.2, 0.01, 0.05];
    const R_ADJUSTED: &[(Method, [f64; 5])] = &[
        (Method::Bonferroni, [0.2, 0.005, 1.0, 0.05, 0.25]),
        (Method::Holm, [0.12, 0.005, 0.2, 0.04, 0.12]),
        (Method::Hochberg, [0.1, 0.005, 0.2, 0.04, 0.1]),
        (Method::Hommel, [0.08, 0.005, 0.2, 0.04, 0.1]),
        (Method::BH, [0.0625, 0.005, 0.2, 0.025, 0.0625]),
        (Method::FDR, [0.0625, 0.005, 0.2, 0.025, 0.0625]),
        (
            Method::BY,
            [
                0.142_708_333_333_333_33,
                0.011_416_666_666_666_667,
                0.456_666_666_666_666_67,
                0.057_083_333_333_333_33,
                0.142_708_333_333_333_33,
            ],
        ),
        (Method::None, UNSORTED),
    ];

    #[test]
    fn adjust_matches_r_in_original_slice_order() {
        for &(method, expected) in R_ADJUSTED {
            let mut buf = UNSORTED;
            method.adjust(&mut buf).expect("valid p-values");
            assert_approx_eq(&buf, &expected, 1e-15, method.as_str());
        }
    }

    #[test]
    fn adjust_iter_matches_r_in_original_iteration_order() {
        for &(method, expected) in R_ADJUSTED {
            let mut via_iter = UNSORTED;
            method.adjust_iter(&mut via_iter).expect("valid p-values");
            assert_approx_eq(&via_iter, &expected, 1e-15, method.as_str());
        }
    }

    #[test]
    fn adjust_with_n_accepts_non_nan_count_smaller_than_slice_len() {
        let mut p = [0.04, f64::NAN, 0.001, 0.2, f64::NAN, 0.01];
        Method::BH.adjust_with_n(&mut p, 4).expect("n == 4 non-NaN");
        assert_approx_eq(
            &p,
            &[
                0.053_333_333_333_333_33,
                f64::NAN,
                0.004,
                0.2,
                f64::NAN,
                0.02,
            ],
            1e-15,
            "explicit n == n_non_nan",
        );
    }

    #[test]
    fn adjust_accepts_empty_slices() {
        for &method in Method::ALL {
            let mut empty: [f64; 0] = [];
            method.adjust(&mut empty).expect("empty");
            method.adjust_with_n(&mut empty, 0).expect("empty n=0");
            method.adjust_with_n(&mut empty, 5).expect("empty n=5");
        }
    }

    #[test]
    fn adjust_leaves_all_nan_slices_unchanged() {
        for &method in Method::ALL {
            let mut all_nan = [f64::NAN, f64::NAN];
            method.adjust(&mut all_nan).expect("all nan");
            assert!(all_nan.iter().all(|x| x.is_nan()));
            method.adjust_with_n(&mut all_nan, 5).expect("all nan n=5");
            assert!(all_nan.iter().all(|x| x.is_nan()));
        }
    }

    #[test]
    fn adjust_handles_single_non_nan_element() {
        for &method in Method::ALL {
            let mut single = [0.05_f64];
            method.adjust(&mut single).expect("single");

            let mut surrounded_by_nan = [f64::NAN, 0.25, f64::NAN];
            method
                .adjust(&mut surrounded_by_nan)
                .expect("single valid with NaNs");
            assert!(surrounded_by_nan[0].is_nan());
            assert!(surrounded_by_nan[2].is_nan());

            if matches!(method, Method::TwoStageBKY) {
                assert!((single[0] - 1.0 / 19.0).abs() <= 1e-15, "{method}");
                assert!(
                    (surrounded_by_nan[1] - 1.0 / 3.0).abs() <= 1e-15,
                    "{method}"
                );
            } else {
                assert_eq!(single[0].to_bits(), 0.05_f64.to_bits(), "{method}");
                assert_eq!(
                    surrounded_by_nan[1].to_bits(),
                    0.25_f64.to_bits(),
                    "{method}"
                );
            }
        }
    }

    #[test]
    fn adjust_preserves_endpoint_scalars() {
        for &method in Method::ALL {
            let mut zero = [0.0_f64];
            method.adjust(&mut zero).expect("zero");
            assert_eq!(zero[0].to_bits(), 0.0_f64.to_bits(), "{method}");

            let mut neg_zero = [-0.0_f64];
            method.adjust(&mut neg_zero).expect("neg zero");
            assert_eq!(neg_zero[0].to_bits(), (-0.0_f64).to_bits(), "{method}");

            let mut one = [1.0_f64];
            method.adjust(&mut one).expect("one");
            assert_eq!(one[0].to_bits(), 1.0_f64.to_bits(), "{method}");
        }
    }

    #[test]
    fn adjust_preserves_mixed_signed_zero_bits_across_all_methods() {
        let extra_methods = [
            Method::QValue(Pi0::fixed(0.5).expect("valid fixed pi0")),
            Method::QValue(Pi0::lambda(0.5).expect("valid lambda pi0")),
            Method::QValue(Pi0::lambda(1e-20).expect("valid tiny lambda pi0")),
            Method::QValue(Pi0::bootstrap()),
            Method::QValue(Pi0::smoother()),
        ];
        let base64 = [0.0_f64, -0.0, 0.25, -0.0, 0.0, 0.75, 0.9, 0.95];
        let base32 = [0.0_f32, -0.0, 0.25, -0.0, 0.0, 0.75, 0.9, 0.95];

        for method in Method::ALL.iter().copied().chain(extra_methods) {
            let mut got64 = base64;
            method.adjust(&mut got64).expect("valid f64");
            for idx in [0, 1, 3, 4] {
                assert_eq!(
                    got64[idx].to_bits(),
                    base64[idx].to_bits(),
                    "f64 {method} idx={idx}"
                );
            }

            let mut got32 = base32;
            method.adjust(&mut got32).expect("valid f32");
            for idx in [0, 1, 3, 4] {
                assert_eq!(
                    got32[idx].to_bits(),
                    base32[idx].to_bits(),
                    "f32 {method} idx={idx}"
                );
            }
        }
    }

    #[test]
    fn boundary_floats_stay_within_unit_interval() {
        let boundary = [
            f64::NAN,
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0 - f64::EPSILON,
            1.0,
            f64::NAN,
        ];

        for &method in Method::ALL {
            let mut got = boundary;
            method.adjust(&mut got).expect("all boundary values valid");
            assert!(got[0].is_nan());
            assert!(got[7].is_nan());
            for (idx, (&raw, &adj)) in boundary[1..7].iter().zip(&got[1..7]).enumerate() {
                assert!(
                    (0.0..=1.0).contains(&adj),
                    "method={method} idx={idx} raw={raw:?} adj={adj:?}"
                );
                if !matches!(
                    method,
                    Method::QValue(_) | Method::TwoStageBH | Method::TwoStageBKY
                ) {
                    assert!(
                        adj >= raw,
                        "method={method} idx={idx}: adj {adj:?} < raw {raw:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn adjust_rejects_invalid_p_values_atomically() {
        let invalid_values = [
            -1e-16,
            -0.5,
            1.0 + f64::EPSILON,
            1.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];

        for &bad in &invalid_values {
            for &method in Method::ALL {
                let mut buf = [0.01, f64::NAN, bad, 0.2];
                assert_eq!(
                    method.adjust(&mut buf),
                    Err(Error::InvalidPValue {
                        index: 2,
                        value: bad,
                    })
                );
                assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
                assert!(buf[1].is_nan());
                assert_eq!(buf[2].to_bits(), bad.to_bits());
                assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());
            }
        }
    }

    #[test]
    fn adjust_leaves_f32_slice_unchanged_when_the_last_value_is_invalid() {
        let mut values = [0.01_f32; 500];
        values[1] = f32::NAN;
        values[499] = 1.0 + f32::EPSILON;
        let original = values.map(f32::to_bits);
        for &method in Method::ALL {
            assert_eq!(
                method.adjust(&mut values),
                Err(Error::InvalidPValue {
                    index: 499,
                    value: 1.0 + f64::from(f32::EPSILON),
                }),
                "{method}"
            );
            assert_eq!(values.map(f32::to_bits), original, "{method}");
        }
    }

    #[test]
    fn adjust_rejects_invalid_count_atomically() {
        let mut buf = [0.01, f64::NAN, 0.04, 0.2];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut buf, 2),
                Err(Error::InvalidCount { n: 2, min_n: 3 })
            );
            assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
            assert!(buf[1].is_nan());
            assert_eq!(buf[2].to_bits(), 0.04_f64.to_bits());
            assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());

            let mut single = [0.5_f64];
            assert_eq!(
                method.adjust_with_n(&mut single, 0),
                Err(Error::InvalidCount { n: 0, min_n: 1 })
            );
            assert_eq!(single[0].to_bits(), 0.5_f64.to_bits());
        }
    }

    #[test]
    fn adjust_prioritizes_invalid_p_value_over_invalid_count() {
        let mut both_bad = [0.1, 0.2, 1.5, 0.4];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut both_bad, 1),
                Err(Error::InvalidPValue {
                    index: 2,
                    value: 1.5,
                })
            );
            assert_eq!(
                both_bad.map(f64::to_bits),
                [0.1_f64, 0.2, 1.5, 0.4].map(f64::to_bits)
            );
        }
    }

    #[test]
    fn adjust_iter_updates_struct_fields_via_map() {
        struct PValue {
            p: f64,
        }

        let mut values = [
            PValue { p: 0.04 },
            PValue { p: f64::NAN },
            PValue { p: 0.001 },
            PValue { p: 0.2 },
            PValue { p: 0.01 },
        ];
        Method::BH
            .adjust_iter(values.iter_mut().map(|v| &mut v.p))
            .expect("valid");
        let got: Vec<f64> = values.iter().map(|v| v.p).collect();
        assert_approx_eq(
            &got,
            &[0.053_333_333_333_333_33, f64::NAN, 0.004, 0.2, 0.02],
            1e-15,
            "struct field iterator",
        );
    }

    #[test]
    fn adjust_iter_updates_strided_elements_without_touching_others() {
        let mut strided = [0.01, 0.77, 0.04, 0.88, 0.2, 0.99];
        Method::Holm
            .adjust_iter(strided.iter_mut().step_by(2))
            .expect("valid strided");
        assert_approx_eq(
            &[strided[0], strided[2], strided[4]],
            &[0.03, 0.08, 0.2],
            1e-15,
            "strided even",
        );
        assert_eq!(strided[1].to_bits(), 0.77_f64.to_bits());
        assert_eq!(strided[3].to_bits(), 0.88_f64.to_bits());
        assert_eq!(strided[5].to_bits(), 0.99_f64.to_bits());
    }

    #[test]
    fn adjust_iter_updates_nested_rows_via_flatten() {
        let mut matrix = [vec![0.04, 0.001], vec![0.2, 0.01, 0.05]];
        Method::BH
            .adjust_iter(matrix.iter_mut().flatten())
            .expect("valid flattened");
        assert_approx_eq(&matrix[0], &[0.0625, 0.005], 1e-15, "row 0");
        assert_approx_eq(&matrix[1], &[0.2, 0.025, 0.0625], 1e-15, "row 1");
    }

    fn unit_pvalues(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
        prop::collection::vec(0.0_f64..=1.0_f64, 0..=max_len)
    }

    fn pvalues_with_nans(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
        let elem = prop_oneof![
            8 => 0.0_f64..=1.0_f64,
            1 => (1_u64..=16_u64).prop_map(f64::from_bits),
            1 => Just(0.0_f64),
            1 => Just(1.0_f64),
            2 => Just(f64::NAN),
        ];
        prop::collection::vec(elem, 0..=max_len)
    }

    proptest! {
        #[test]
        fn adjusted_values_stay_within_method_bounds(
            p in unit_pvalues(64),
            extra_n in 0_usize..=20,
        ) {
            let n = p.len() + extra_n;
            for &method in Method::ALL {
                let adj = adjusted_with_n(&p, method, n).expect("valid");
                prop_assert_eq!(adj.len(), p.len());

                for (i, (&raw, &val)) in p.iter().zip(adj.iter()).enumerate() {
                    let lo = if matches!(
                        method,
                        Method::QValue(_) | Method::TwoStageBH | Method::TwoStageBKY
                    ) {
                        0.0
                    } else {
                        raw - 1e-15
                    };
                    prop_assert!(
                        val >= lo && val <= 1.0,
                        "method={method} i={i} raw={raw} adj={val}"
                    );
                }
            }
        }

        #[test]
        fn adjustment_preserves_p_value_order(
            p in unit_pvalues(64),
            extra_n in 0_usize..=20,
        ) {
            let n = p.len() + extra_n;
            for &method in Method::ALL {
                let adj = adjusted_with_n(&p, method, n).expect("valid");
                for i in 0..p.len() {
                    for j in 0..p.len() {
                        if p[i] <= p[j] {
                            prop_assert!(
                                adj[i] <= adj[j] + 1e-14,
                                "method={method} p[{i}]={} <= p[{j}]={} but adj {} > {}",
                                p[i], p[j], adj[i], adj[j]
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn inter_method_dominance_inequalities(
            p in unit_pvalues(48),
            extra_n in 0_usize..=16,
        ) {
            let n = p.len() + extra_n;
            let bonf = adjusted_with_n(&p, Method::Bonferroni, n).expect("valid");
            let holm = adjusted_with_n(&p, Method::Holm, n).expect("valid");
            let hoch = adjusted_with_n(&p, Method::Hochberg, n).expect("valid");
            let homm = adjusted_with_n(&p, Method::Hommel, n).expect("valid");
            let bh = adjusted_with_n(&p, Method::BH, n).expect("valid");
            let by = adjusted_with_n(&p, Method::BY, n).expect("valid");
            let qv_boot = adjusted_with_n(&p, Method::QValue(Pi0::bootstrap()), n).expect("valid");
            let qv_smooth = adjusted_with_n(&p, Method::QValue(Pi0::smoother()), n).expect("valid");
            let qv_lam =
                adjusted_with_n(&p, Method::QValue(Pi0::lambda(0.5).expect("valid")), n)
                    .expect("valid");
            let qv_fixed =
                adjusted_with_n(&p, Method::QValue(Pi0::fixed(0.7).expect("valid")), n)
                    .expect("valid");
            let tsbh = adjusted_with_n(&p, Method::TwoStageBH, n).expect("valid");
            let tsbky = adjusted_with_n(&p, Method::TwoStageBKY, n).expect("valid");
            let sidak = adjusted_with_n(&p, Method::Sidak, n).expect("valid");
            let holm_sidak = adjusted_with_n(&p, Method::HolmSidak, n).expect("valid");

            let eps = 1e-13;
            for i in 0..p.len() {
                prop_assert!(bonf[i] + eps >= holm[i], "bonf < holm at {i}");
                prop_assert!(holm[i] + eps >= hoch[i], "holm < hochberg at {i}");
                prop_assert!(hoch[i] + eps >= homm[i], "hochberg < hommel at {i}");
                prop_assert!(homm[i] + eps >= bh[i], "hommel < bh at {i}");
                prop_assert!(by[i] + eps >= bh[i], "by < bh at {i}");
                prop_assert!(bh[i] + eps >= qv_boot[i], "bh < qvalue(bootstrap) at {i}");
                prop_assert!(bh[i] + eps >= qv_smooth[i], "bh < qvalue(smoother) at {i}");
                prop_assert!(bh[i] + eps >= qv_lam[i], "bh < qvalue(lambda) at {i}");
                prop_assert!(bh[i] + eps >= qv_fixed[i], "bh < qvalue(fixed) at {i}");
                prop_assert!(bh[i] + eps >= tsbh[i], "bh < tsbh at {i}");
                let expected_bky = (tsbh[i] / (1.0 - tsbh[i])).min(1.0);
                prop_assert!((expected_bky - tsbky[i]).abs() <= eps, "tsbky at {i}");
                prop_assert!(bonf[i] + eps >= sidak[i], "bonf < sidak at {i}");
                prop_assert!(sidak[i] + eps >= holm_sidak[i], "sidak < holm_sidak at {i}");
                prop_assert!(holm[i] + eps >= holm_sidak[i], "holm < holm_sidak at {i}");
            }
        }

        #[test]
        fn default_count_equals_the_number_of_non_nan_values(
            p in pvalues_with_nans(40),
        ) {
            let n_non_nan = p.iter().filter(|x| !x.is_nan()).count();
            for &method in Method::ALL {
                let default = adjusted(&p, method).expect("valid");
                let explicit = adjusted_with_n(&p, method, n_non_nan).expect("valid");
                for (a, b) in default.iter().zip(explicit) {
                    prop_assert_eq!(a.to_bits(), b.to_bits(), "method={}", method);
                }
            }
        }

        #[test]
        fn reversing_the_input_reverses_the_adjusted_values(
            p in pvalues_with_nans(40),
        ) {
            let mut rev = p.clone();
            rev.reverse();

            for &method in Method::ALL {
                let fwd = adjusted(&p, method).expect("valid");
                let mut bwd = adjusted(&rev, method).expect("valid");
                bwd.reverse();

                for i in 0..p.len() {
                    if p[i].is_nan() {
                        prop_assert!(fwd[i].is_nan());
                        prop_assert!(bwd[i].is_nan());
                    } else {
                        prop_assert_eq!(fwd[i].to_bits(), bwd[i].to_bits(), "method={}", method);
                    }
                }
            }
        }

        #[test]
        fn monotonic_in_comparison_count_n(
            p in pvalues_with_nans(40),
            extra1 in 0_usize..=15,
            delta in 1_usize..=20,
        ) {
            let n_non_nan = p.iter().filter(|x| !x.is_nan()).count();
            let n1 = n_non_nan + extra1;
            let n2 = n1 + delta;

            for &method in Method::ALL {
                if matches!(method, Method::QValue(_)) {
                    continue;
                }
                let a1 = adjusted_with_n(&p, method, n1).expect("valid");
                let a2 = adjusted_with_n(&p, method, n2).expect("valid");
                for (i, (&v1, &v2)) in a1.iter().zip(a2.iter()).enumerate() {
                    if v1.is_nan() {
                        prop_assert!(v2.is_nan());
                    } else {
                        prop_assert!(
                            v2 + 1e-14 >= v1,
                            "method={method} i={i} n1={n1} n2={n2}: {v2} < {v1}"
                        );
                    }
                }
            }
        }

        #[test]
        fn adjust_iter_matches_adjust_bit_exact(
            p in pvalues_with_nans(150),
            extra_n in 0_usize..=20,
        ) {
            let n_non_nan = p.iter().filter(|x| !x.is_nan()).count();
            let n = n_non_nan + extra_n;

            for &method in Method::ALL {
                let mut via_slice = p.clone();
                method.adjust_with_n(&mut via_slice, n).expect("valid");

                let mut via_iter = p.clone();
                method.adjust_iter_with_n(&mut via_iter, n).expect("valid");

                for (i, (&a, &b)) in via_slice.iter().zip(via_iter.iter()).enumerate() {
                    if a.is_nan() {
                        prop_assert!(b.is_nan(), "method={method} idx={i}");
                    } else {
                        prop_assert_eq!(a.to_bits(), b.to_bits(), "method={} idx={}", method, i);
                    }
                }
            }
        }
    }
}
