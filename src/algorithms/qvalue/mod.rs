mod bootstrap;
mod fixed;
mod grid;
mod lambda;
mod smoother;

use core::hash::{Hash, Hasher};
use core::mem;

use crate::numeric::RoundTarget;
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use self::bootstrap::qvalue_bootstrap;
use self::fixed::qvalue_fixed;
use self::grid::count_at_least;
use self::lambda::qvalue_at_lambda;
use self::smoother::qvalue_smoother;

pub(crate) fn qvalue_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    mode: Pi0,
) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, |sorted, n| {
        qvalue_impl::<T::Round>(sorted, n, mode);
    })
}

pub(crate) fn qvalue<'a, T, I>(iter: I, explicit_n: Option<usize>, mode: Pi0) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, |sorted, n| {
        qvalue_impl::<T::Round>(sorted, n, mode);
    })
}

fn qvalue_impl<R: RoundTarget>(sorted: &mut [f64], n: usize, mode: Pi0) {
    if sorted.last().is_none_or(|&s| s == 0.0) || (n <= 1 && !matches!(mode.0, Pi0Kind::Fixed(_))) {
        return;
    }
    match mode.0 {
        Pi0Kind::Fixed(pi0) => qvalue_fixed::<R>(sorted, n, pi0),
        Pi0Kind::Lambda(lambda) => {
            let w = count_at_least(sorted, n, lambda);
            qvalue_at_lambda::<R>(sorted, n, w, lambda);
        }
        Pi0Kind::Bootstrap => qvalue_bootstrap::<R>(sorted, n),
        Pi0Kind::Smoother => qvalue_smoother::<R>(sorted, n),
    }
}

/// Validated estimator for the proportion of true null hypotheses `pi0` used
/// by [`Method::QValue`](crate::Method::QValue).
///
/// Constructors validate their arguments up front so every `Pi0` value is
/// guaranteed valid. If a data-driven estimate is nonpositive, the adjustment
/// falls back to [`Method::BH`](crate::Method::BH).
///
/// # Examples
///
/// ```
/// use padjust::{Method, Pi0};
///
/// # fn main() -> Result<(), padjust::Error> {
/// let mut p = [0.001_f64, 0.01, 0.04, 0.8];
/// Method::QValue(Pi0::lambda(0.5)?).adjust(&mut p)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Pi0(Pi0Kind);

#[derive(Debug, Clone, Copy)]
enum Pi0Kind {
    Bootstrap,
    Smoother,
    Lambda(f64),
    Fixed(f64),
}

impl Pi0 {
    /// Choose the estimate with the lowest mean squared error (MSE) over
    /// `lambda = 0.05, 0.10, ..., 0.95`. The bootstrap formula computes this
    /// error without resampling ([Storey, Taylor, & Siegmund, 2004](https://doi.org/10.1111/j.1467-9868.2004.00439.x)).
    /// See [`qvalue::pi0est`](https://bioconductor.org/packages/release/bioc/manuals/qvalue/man/qvalue.pdf#page=8)
    /// with `pi0.method = "bootstrap"`.
    ///
    /// If no p-value reaches `0.95`, the adjustment falls back to [`Method::BH`](crate::Method::BH).
    /// Implicit p-values of `1.0` count toward this threshold.
    #[inline]
    #[must_use]
    pub const fn bootstrap() -> Self {
        Self(Pi0Kind::Bootstrap)
    }

    /// Natural cubic smoothing spline with three degrees of freedom (`df = 3`) over
    /// `lambda = 0.05, 0.10, ..., 0.95` evaluated at `0.95`
    /// ([Storey & Tibshirani, 2003](https://doi.org/10.1073/pnas.1530509100);
    /// matches Bioconductor `qvalue` `pi0.method = "smoother"`).
    ///
    /// If no p-value reaches `0.95`, the adjustment falls back to [`Method::BH`](crate::Method::BH).
    /// Implicit p-values of `1.0` count toward this threshold.
    #[inline]
    #[must_use]
    pub const fn smoother() -> Self {
        Self(Pi0Kind::Smoother)
    }

    /// Creates a fixed-threshold estimator with `lambda` in `[0.0, 1.0)`
    /// ([Storey, 2002](https://doi.org/10.1111/1467-9868.00346)). Divide the
    /// fraction of p-values at or above `lambda` by `1 - lambda` and cap the
    /// result at 1.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLambda`] if `lambda` is `NaN` or outside
    /// `[0.0, 1.0)`.
    #[inline]
    pub fn lambda(lambda: f64) -> Result<Self, Error> {
        if (0.0..1.0).contains(&lambda) {
            // Normalize -0.0 to +0.0 so PartialEq, Eq, and Hash match bit equality.
            let normalized = if lambda == 0.0 { 0.0 } else { lambda };
            Ok(Self(Pi0Kind::Lambda(normalized)))
        } else {
            Err(Error::InvalidLambda { value: lambda })
        }
    }

    /// Creates a fixed estimator using a user-supplied `pi0` in `(0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPi0`] if `pi0` is `NaN` or outside `(0.0, 1.0]`.
    #[inline]
    pub fn fixed(pi0: f64) -> Result<Self, Error> {
        if pi0 > 0.0 && pi0 <= 1.0 {
            Ok(Self(Pi0Kind::Fixed(pi0)))
        } else {
            Err(Error::InvalidPi0 { value: pi0 })
        }
    }
}

impl Default for Pi0 {
    #[inline]
    fn default() -> Self {
        Self::bootstrap()
    }
}

impl PartialEq for Pi0 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self.0, other.0) {
            (Pi0Kind::Bootstrap, Pi0Kind::Bootstrap) | (Pi0Kind::Smoother, Pi0Kind::Smoother) => {
                true
            }
            (Pi0Kind::Lambda(a), Pi0Kind::Lambda(b)) | (Pi0Kind::Fixed(a), Pi0Kind::Fixed(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }
}

impl Eq for Pi0 {}

impl Hash for Pi0 {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        mem::discriminant(&self.0).hash(state);
        match self.0 {
            Pi0Kind::Bootstrap | Pi0Kind::Smoother => {}
            Pi0Kind::Lambda(v) | Pi0Kind::Fixed(v) => v.to_bits().hash(state),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi0_lambda_rejects_out_of_range_values() {
        for bad in [-0.1, 1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = Pi0::lambda(bad).expect_err("invalid lambda");
            assert!(matches!(err, Error::InvalidLambda { .. }));
        }
    }

    #[test]
    fn pi0_fixed_rejects_out_of_range_values() {
        for bad in [0.0, -0.5, 1.0 + f64::EPSILON, f64::NAN, f64::INFINITY] {
            let err = Pi0::fixed(bad).expect_err("invalid pi0");
            assert!(matches!(err, Error::InvalidPi0 { .. }));
        }
    }

    #[test]
    fn pi0_lambda_normalizes_negative_zero_and_defaults_to_bootstrap() {
        assert_eq!(
            Pi0::lambda(-0.0).expect("valid"),
            Pi0::lambda(0.0).expect("valid")
        );
        assert_eq!(Pi0::default(), Pi0::bootstrap());
    }

    #[test]
    fn qvalue_fixed_pi0_scales_bh_values() {
        let mut p = [0.005_f64, 0.03, 0.035, 0.04];
        qvalue(p.iter_mut(), None, Pi0::fixed(0.5).expect("valid")).expect("valid p-values");
        for (g, w) in p.iter().zip([0.01, 0.02, 0.02, 0.02]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_fixed_pi0_caps_padded_values_at_pi0() {
        let mut p = [0.04_f64, 0.5];
        qvalue(p.iter_mut(), Some(6), Pi0::fixed(0.5).expect("valid")).expect("valid p-values");
        assert!((p[0] - 0.12).abs() <= 1e-15);
        assert_eq!(p[1].to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn qvalue_fixed_pi0_scales_single_element() {
        let mut p = [0.2_f64];
        qvalue(p.iter_mut(), None, Pi0::fixed(0.5).expect("valid")).expect("valid p-values");
        assert!((p[0] - 0.1).abs() <= 1e-15);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn qvalue_keeps_the_full_total_and_tail_counts() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 1;
        let p = 0.05_f64 * f64::EPSILON / 2.0;
        let mut fixed = [2.0 * p];
        qvalue(fixed.iter_mut(), Some(n), Pi0::fixed(0.5).expect("valid")).expect("valid p-value");
        assert_eq!(fixed[0].to_bits(), 0.05_f64.to_bits() + 1);

        let mut tail = [p];
        let mode = Pi0::lambda(f64::EPSILON / 8.0).expect("valid");
        qvalue(tail.iter_mut(), Some(n + 1), mode).expect("valid p-value");
        assert_eq!(tail[0].to_bits(), 0.05_f64.to_bits() + 1);

        let mut shrunk = [1.110_223_024_625_156_6e-17_f64];
        qvalue(
            shrunk.iter_mut(),
            Some((1_usize << 56) + 5),
            Pi0::fixed(0.0625).expect("valid"),
        )
        .expect("valid p-value");
        assert_eq!(shrunk[0].to_bits(), 0.050_000_000_000_000_01_f64.to_bits());
    }

    #[test]
    fn qvalue_lambda_breaks_tiny_lambda_midpoint_upward() {
        // With `p_mid = 2^-7 * (1 + 3 * 2^-52)`, `3 * p_mid / 2` lands at an exact
        // midpoint whose lower neighbor has even LSB (so `3.0 * p_mid / 2.0` rounds
        // down), while `1 / (1 - 1e-300) > 1` pushes the exact value strictly above
        // the midpoint so it must round up.
        let p_mid = f64::from_bits(0x3f80_0000_0000_0003);
        let mut p = [0.0, p_mid, 0.5, 0.5];
        qvalue(p.iter_mut(), None, Pi0::lambda(1e-300).expect("valid")).expect("valid");
        let base_mid = (3.0 * p_mid) / 2.0;
        assert_eq!(p[1].to_bits(), base_mid.to_bits() + 1);
    }

    #[test]
    fn qvalue_fixed_pi0_matches_bioconductor_at_threshold() {
        let mut p = [0.0625_f64; 3];
        qvalue(p.iter_mut(), None, Pi0::fixed(0.8).expect("valid")).expect("valid p-values");
        assert_eq!(p.iter().filter(|&&x| x <= 0.05).count(), 3);
        assert_eq!(p.map(f64::to_bits), [0.05_f64.to_bits(); 3]);
    }

    #[test]
    fn qvalue_lambda_estimates_pi0_from_tail_fraction() {
        let mut p = [0.01_f64, 0.02, 0.06, 0.8];
        qvalue(p.iter_mut(), None, Pi0::lambda(0.5).expect("valid")).expect("valid p-values");
        for (g, w) in p.iter().zip([0.02, 0.02, 0.04, 0.4]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_lambda_zero_matches_fixed_one() {
        let mut by_lambda = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        qvalue(by_lambda.iter_mut(), None, Pi0::lambda(0.0).expect("valid"))
            .expect("valid p-values");

        let mut by_fixed = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        qvalue(by_fixed.iter_mut(), None, Pi0::fixed(1.0).expect("valid")).expect("valid p-values");

        assert_eq!(by_lambda.map(f64::to_bits), by_fixed.map(f64::to_bits));
        for (g, w) in by_lambda.iter().zip([0.0625, 0.005, 0.2, 0.025, 0.0625]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_falls_back_to_bh_when_pi0_estimate_is_zero() {
        for mode in [
            Pi0::lambda(0.5).expect("valid"),
            Pi0::bootstrap(),
            Pi0::smoother(),
        ] {
            let mut p = [0.05_f64; 3];
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(p.map(f64::to_bits), [0.05_f64.to_bits(); 3], "{mode:?}");
        }
    }

    #[test]
    fn qvalue_unit_pi0_preserves_exact_threshold() {
        for mode in [
            Pi0::fixed(1.0).expect("valid"),
            Pi0::lambda(0.0).expect("valid"),
        ] {
            let mut p = [0.05_f64; 3];
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(p.map(f64::to_bits), [0.05_f64.to_bits(); 3], "{mode:?}");
        }
    }

    #[test]
    fn qvalue_grid_estimators_fall_back_to_bh_when_max_p_below_final_grid_point() {
        let mut p = [0.01_f64; 20];
        p[19] = 0.91;

        let mut bh = p;
        super::super::benjamini_hochberg(bh.iter_mut(), None).expect("valid p-values");

        for mode in [Pi0::smoother(), Pi0::bootstrap()] {
            let mut got = p;
            qvalue(got.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(got.map(f64::to_bits), bh.map(f64::to_bits), "{mode:?}");
        }
    }

    #[test]
    fn qvalue_grid_estimators_run_when_max_p_reaches_0_95_or_is_padded() {
        let mut base = [0.01_f64; 20];
        base[19] = 0.95;

        let mut bh = base;
        super::super::benjamini_hochberg(bh.iter_mut(), None).expect("valid p-values");

        for mode in [Pi0::smoother(), Pi0::bootstrap()] {
            let mut at_boundary = base;
            let mut padded = [0.01_f64; 19];

            qvalue(at_boundary.iter_mut(), None, mode).expect("valid p-values");
            qvalue(padded.iter_mut(), Some(20), mode).expect("valid p-values");

            assert!(at_boundary[0] < bh[0], "{mode:?}");
            for (g, w) in padded.iter().zip(&at_boundary[..19]) {
                assert_eq!(g.to_bits(), w.to_bits(), "{mode:?}");
            }
        }
    }

    #[test]
    fn qvalue_bootstrap_matches_bioconductor_on_grid_boundary() {
        let mut p = [0.041_f64, 0.15, 1.0];
        qvalue(p.iter_mut(), None, Pi0::bootstrap()).expect("valid p-values");
        let want = [
            0.048_235_294_117_647_064,
            0.088_235_294_117_647_06,
            0.392_156_862_745_098_1,
        ];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g:.17e}, want {w:.17e}");
        }
    }

    #[test]
    fn qvalue_bootstrap_resolves_near_tied_mse_exactly() {
        let mut p = [0.0_f64; 60];
        p[..25].fill(0.037);
        p[25..32].fill(0.16);
        p[32..37].fill(0.26);
        p[37..41].fill(0.36);
        p[41..56].fill(0.81);
        p[56..60].fill(0.96);

        qvalue(p.iter_mut(), None, Pi0::bootstrap()).expect("valid p-values");
        assert_eq!(p.iter().filter(|&&q| q <= 0.05).count(), 25);
        assert_eq!(p[0].to_bits(), 0.048_628_571_428_571_424_f64.to_bits());
    }

    #[test]
    fn qvalue_estimators_recover_null_proportion_on_signal_null_mixture() {
        let mut mixture = [0.0_f64; 100];
        for (i, slot) in mixture[..40].iter_mut().enumerate() {
            *slot = 1e-4 * ((i + 1) as f64);
        }
        for (i, slot) in mixture[40..].iter_mut().enumerate() {
            *slot = ((i as f64) + 0.5) / 60.0;
        }

        for mode in [
            Pi0::bootstrap(),
            Pi0::smoother(),
            Pi0::lambda(0.5).expect("valid"),
        ] {
            let mut p = mixture;
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            let pi0 = p[99] / mixture[99];
            assert!((pi0 - 0.6).abs() < 0.05, "{mode:?}: pi0={pi0}");
        }
    }
}
