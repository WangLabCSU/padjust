use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use core::mem;

use crate::big_uint::BigUint;
use crate::exact::{TieBreak, cmp_prod_usize, decompose_pos, round_big_ratio, round_ratio_u128};
use crate::two_float::TwoFloat;
use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::benjamini_hochberg::benjamini_hochberg_sorted;
use super::{
    clamp_one, is_large_usize, lift_subnormal, lifted_upper_bound, min_non_nan,
    scale_f64_by_two_float_ziv, scale_ratio_u64, scale_two_float_by_f64_ziv,
    scale_two_float_by_f64_ziv_lifted, scale_two_float_ziv, subnormal_prefix_len, upper_bound,
    usize_to_f64,
};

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
    /// error without resampling (Storey, Taylor, & Siegmund, 2004).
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
    /// `lambda = 0.05, 0.10, ..., 0.95` evaluated at `0.95` (Storey &
    /// Tibshirani, 2003; matches Bioconductor `qvalue` `pi0.method = "smoother"`).
    ///
    /// If no p-value reaches `0.95`, the adjustment falls back to [`Method::BH`](crate::Method::BH).
    /// Implicit p-values of `1.0` count toward this threshold.
    #[inline]
    #[must_use]
    pub const fn smoother() -> Self {
        Self(Pi0Kind::Smoother)
    }

    /// Creates a fixed-threshold estimator with `lambda` in `[0.0, 1.0)`
    /// (Storey, 2002). Divide the fraction of p-values at or above `lambda`
    /// by `1 - lambda` and cap the result at 1.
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

/// Default 19-point tuning grid matching R's `seq(0.05, 0.95, 0.05)` bit-for-bit
/// (`0.05 + i * 0.05` for `i = 0..18`, with the endpoint exact at `0.95`).
const LAMBDA_GRID: [f64; 19] = {
    let mut grid = [0.0; 19];
    let mut i = 0;
    while i < 18 {
        grid[i] = 0.05 + (i as f64) * 0.05;
        i += 1;
    }
    grid[18] = 0.95;
    grid
};

/// Scale exponent `57` so every `LAMBDA_GRID[i] * 2^57` is an exact integer.
const GRID_SHIFT: i32 = 57;

/// Exact integers `D_j = (1 - LAMBDA_GRID[j]) * 2^57` for exact rational grid arithmetic.
const GRID_ONE_MINUS_SCALED: [u64; 19] = {
    let scale = (1_u64 << GRID_SHIFT) as f64;
    let one_scaled = 1_u64 << GRID_SHIFT;
    let mut out = [0_u64; 19];
    let mut i = 0;
    while i < 19 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "LAMBDA_GRID[i] * 2^57 is an exact positive integer below 2^57"
        )]
        let l_scaled = (LAMBDA_GRID[i] * scale) as u64;
        out[i] = one_scaled - l_scaled;
        i += 1;
    }
    out
};

/// Precomputed reciprocals `1 / (1 - LAMBDA_GRID[i])` in `TwoFloat` precision.
const INV_ONE_MINUS_LAMBDA: [TwoFloat; 19] = {
    let mut inv = [TwoFloat::ZERO; 19];
    let mut i = 0;
    while i < 19 {
        inv[i] = TwoFloat::ONE.div(TwoFloat::new_sub(1.0, LAMBDA_GRID[i]));
        i += 1;
    }
    inv
};

/// Linear smoother weights evaluating R's
/// `predict(smooth.spline(seq(0.05, 0.95, 0.05), pi0, df = 3), x = 0.95)$y`.
/// Treated as exact `f64` input constants for subsequent arithmetic.
const SMOOTHER_WEIGHTS: [f64; 19] = [
    -2.482_571_588_885_845_3e-3,
    -6.518_909_506_574_094e-3,
    -1.052_686_823_094_284_5e-2,
    -1.442_952_517_081_677e-2,
    -1.806_634_217_961_626_5e-2,
    -2.116_232_731_291_522_3e-2,
    -2.329_946_314_850_242e-2,
    -2.389_262_740_788_105e-2,
    -2.217_336_361_473_099e-2,
    -1.718_617_867_653_9e-2,
    -7.803_486_357_818_212e-3,
    7.233_220_941_485_174e-3,
    2.923_705_518_125_923_5e-2,
    5.945_435_836_702_709_5e-2,
    9.888_798_411_117_194e-2,
    1.480_555_524_115_715_3e-1,
    2.066_750_195_280_718_5e-1,
    2.732_738_571_700_622_5e-1,
    3.447_246_154_841_129e-1,
];

/// Threshold `2^-185` below which `1 / (1 - lambda)` shifts any `(p * w) / rank`
/// by less than the minimum possible nonzero distance from an `f64` midpoint.
const TINY_LAMBDA_THRESHOLD: f64 = f64::from_bits(((1023 - 185) as u64) << 52);

pub(crate) fn qvalue<'a, T, I>(iter: I, explicit_n: Option<usize>, mode: Pi0) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, |slots, n| {
        qvalue_impl(slots, n, mode);
    })
}

fn qvalue_impl<T: Float>(slots: &mut [&mut T], n: usize, mode: Pi0) {
    if slots.last().is_none_or(|s| **s == T::ZERO)
        || (n <= 1 && !matches!(mode.0, Pi0Kind::Fixed(_)))
    {
        return;
    }
    match mode.0 {
        Pi0Kind::Fixed(pi0) => qvalue_fixed(slots, n, pi0),
        Pi0Kind::Lambda(lambda) => {
            let w = count_at_least(slots, n, lambda);
            qvalue_at_lambda(slots, n, w, lambda);
        }
        Pi0Kind::Bootstrap => qvalue_bootstrap(slots, n),
        Pi0Kind::Smoother => qvalue_smoother(slots, n),
    }
}

/// Counts total hypotheses `>= lambda` across observed sorted `slots` plus the
/// `n - slots.len()` implicit trailing ones.
#[inline]
fn count_at_least<T: Float>(sorted: &[&mut T], n: usize, lambda: f64) -> usize {
    let idx = sorted.partition_point(|s| (**s).into() < lambda);
    n - idx
}

fn grid_counts<T: Float>(sorted: &[&mut T], n: usize) -> [usize; 19] {
    LAMBDA_GRID.map(|lambda| count_at_least(sorted, n, lambda))
}

fn qvalue_fixed<T: Float>(slots: &mut [&mut T], n: usize, pi0: f64) {
    #[cold]
    fn qvalue_fixed_large<T: Float>(slots: &mut [&mut T], n: usize, pi0: f64) {
        qvalue_fixed_impl::<T, true>(slots, n, pi0);
    }

    if pi0.to_bits() == 1.0_f64.to_bits() {
        return benjamini_hochberg_sorted(slots, n);
    }
    if is_large_usize(slots.len()) {
        qvalue_fixed_large(slots, n, pi0);
    } else {
        qvalue_fixed_impl::<T, false>(slots, n, pi0);
    }
}

#[inline(never)]
fn qvalue_fixed_impl<T: Float, const LARGE_RANK: bool>(slots: &mut [&mut T], n: usize, pi0: f64) {
    let scale = if is_large_usize(n) {
        TwoFloat::from(pi0) * TwoFloat::from(n)
    } else {
        TwoFloat::new_mul_with_fma(pi0, usize_to_f64::<false>(n))
    };
    let scale_hi = scale.hi();
    let lp = slots.len();
    let sub_end = subnormal_prefix_len(slots);
    let mut running_min = pi0;
    let mut bound = upper_bound(running_min);

    for (step, slot) in slots[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p: f64 = (**slot).into();
            let rank_f64 = usize_to_f64::<LARGE_RANK>(rank);
            if p * scale_hi <= bound * rank_f64 {
                let candidate = if LARGE_RANK {
                    scale_two_float_ziv(p, scale, TwoFloat::from(rank), 64.0)
                } else {
                    scale_two_float_by_f64_ziv(p, scale, rank_f64, 64.0)
                }
                .unwrap_or_else(|| qvalue_fixed_exact(p, pi0, n, rank));
                running_min = min_non_nan(running_min, candidate);
                bound = upper_bound(running_min);
            }
        }
        **slot = T::from_f64(running_min);
    }
    if sub_end > 0 {
        qvalue_fixed_subnormal_prefix::<T, LARGE_RANK>(
            &mut slots[..sub_end],
            n,
            pi0,
            scale,
            running_min,
        );
    }
}

#[cold]
fn qvalue_fixed_subnormal_prefix<T: Float, const LARGE_RANK: bool>(
    slots: &mut [&mut T],
    n: usize,
    pi0: f64,
    scale: TwoFloat,
    mut running_min: f64,
) {
    let scale_hi = scale.hi();
    let mut bound_lifted = lifted_upper_bound(running_min);
    let len = slots.len();
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = len - step;
            let p: f64 = (**slot).into();
            if p == 0.0 {
                running_min = p;
                bound_lifted = 0.0;
            } else {
                let p_lifted = lift_subnormal(p);
                let rank_f64 = usize_to_f64::<LARGE_RANK>(rank);
                if p_lifted * scale_hi <= bound_lifted * rank_f64 {
                    let candidate = if LARGE_RANK {
                        scale_two_float_ziv(p, scale, TwoFloat::from(rank), 64.0)
                    } else {
                        scale_two_float_by_f64_ziv_lifted(p_lifted, scale, rank_f64, 64.0)
                    }
                    .unwrap_or_else(|| qvalue_fixed_exact(p, pi0, n, rank));
                    running_min = min_non_nan(running_min, candidate);
                    bound_lifted = lifted_upper_bound(running_min);
                }
            }
        }
        **slot = T::from_f64(running_min);
    }
}

#[cold]
fn qvalue_fixed_exact(p: f64, pi0: f64, n: usize, rank: usize) -> f64 {
    if p == 0.0 {
        return p;
    }
    let (mp, ep) = decompose_pos(p);
    let (mpi, epi) = decompose_pos(pi0);
    let num = BigUint::from_u128(u128::from(mp) * (n as u128)).mul_u64(mpi);
    let den = BigUint::from_u64(rank as u64);
    round_big_ratio(&num, &den, ep + epi, TieBreak::ToEven)
}

fn qvalue_at_lambda<T: Float>(slots: &mut [&mut T], n: usize, w: usize, lambda: f64) {
    // Fallback to BH when w == 0 or exact `w / (n * (1 - lambda)) >= 1` (`lambda * n >= n - w`).
    if w == 0 || cmp_prod_usize(lambda, n, 1.0, n - w) != Ordering::Less {
        return benjamini_hochberg_sorted(slots, n);
    }

    let one_minus_l = TwoFloat::new_sub(1.0, lambda);
    let cap = qvalue_lambda_scale(1.0, w, n, lambda, one_minus_l);
    let lp = slots.len();

    // Fast hoisted loop for the common case (`w, lp <= 2^53` and `lambda >= EPSILON / 4`).
    if lambda >= f64::EPSILON / 4.0 && !is_large_usize(w.max(lp)) {
        let w_f64 = usize_to_f64::<false>(w);
        let mut running_min = cap;
        let mut bound = upper_bound(running_min * one_minus_l.hi());
        for (step, slot) in slots.iter_mut().rev().enumerate() {
            if running_min > 0.0_f64 {
                let rank = lp - step;
                let p: f64 = (**slot).into();
                let rank_f64 = usize_to_f64::<false>(rank);
                if p * w_f64 <= bound * rank_f64 {
                    let denom = one_minus_l * rank_f64;
                    let candidate = scale_f64_by_two_float_ziv(p, w_f64, denom, 64.0)
                        .unwrap_or_else(|| qvalue_lambda_exact(p, w, rank, lambda));
                    running_min = min_non_nan(running_min, candidate);
                    bound = upper_bound(running_min * one_minus_l.hi());
                }
            }
            **slot = T::from_f64(running_min);
        }
        return;
    }

    qvalue_at_lambda_slow(slots, w, lambda, one_minus_l, cap);
}

#[cold]
fn qvalue_at_lambda_slow<T: Float>(
    slots: &mut [&mut T],
    w: usize,
    lambda: f64,
    one_minus_l: TwoFloat,
    cap: f64,
) {
    let w_tf = TwoFloat::from(w);
    let lp = slots.len();
    let large_rank = is_large_usize(lp);
    let mut running_min = cap;
    let mut bound = upper_bound(running_min * one_minus_l.hi());

    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p: f64 = (**slot).into();
            let rank_f = if large_rank {
                rank as f64
            } else {
                usize_to_f64::<false>(rank)
            };
            if p * w_tf.hi() <= bound * rank_f {
                let candidate = qvalue_lambda_scale(p, w, rank, lambda, one_minus_l);
                running_min = min_non_nan(running_min, candidate);
                bound = upper_bound(running_min * one_minus_l.hi());
            }
        }
        **slot = T::from_f64(running_min);
    }
}

/// Exact IEEE 754 rounding of `(p * w) / (den_rank * (1 - lambda))` for `0 <= lambda < 1`.
#[inline]
fn qvalue_lambda_scale(
    p: f64,
    w: usize,
    den_rank: usize,
    lambda: f64,
    one_minus_l: TwoFloat,
) -> f64 {
    if p == 0.0 {
        return p;
    }
    if lambda == 0.0 {
        return if is_large_usize(w.max(den_rank)) {
            scale_ratio_u64::<true>(p, w, den_rank)
        } else {
            scale_ratio_u64::<false>(p, w, den_rank)
        };
    }
    if lambda >= f64::EPSILON / 4.0 && !is_large_usize(w.max(den_rank)) {
        let w_tf = TwoFloat::from(usize_to_f64::<false>(w));
        let denom = one_minus_l * usize_to_f64::<false>(den_rank);
        if let Some(val) = scale_two_float_ziv(p, w_tf, denom, 64.0) {
            return val;
        }
    }
    qvalue_lambda_exact(p, w, den_rank, lambda)
}

#[cold]
fn qvalue_lambda_exact(p: f64, w: usize, den_rank: usize, lambda: f64) -> f64 {
    let (mp, ep) = decompose_pos(p);
    let pw = u128::from(mp) * (w as u128);
    if lambda < TINY_LAMBDA_THRESHOLD {
        // Perturbation from `1 / (1 - lambda)` is `< 2^-184`, strictly smaller
        // than any nonzero distance of `(p * w) / den_rank` from an `f64` midpoint.
        return round_ratio_u128(pw, den_rank as u64, ep, TieBreak::Up);
    }
    let (ml, el) = decompose_pos(lambda);
    let one_minus_l_num = BigUint::from_u64(1)
        .shl_bits(el.unsigned_abs() as usize)
        .sub(&BigUint::from_u64(ml));
    let num = BigUint::from_u128(pw);
    let den = one_minus_l_num.mul_u64(den_rank as u64);
    round_big_ratio(&num, &den, ep - el, TieBreak::ToEven)
}

fn qvalue_bootstrap<T: Float>(slots: &mut [&mut T], n: usize) {
    let counts = grid_counts(slots, n);
    if counts[LAMBDA_GRID.len() - 1] == 0 {
        return benjamini_hochberg_sorted(slots, n);
    }

    // Fast certified plain-f64 selection of `best_j`: computes the 19-point
    // `pi0_grid` and MSE in f64 with rigorous error bounds, falling back to
    // exact integer selection only when a quantile or MSE near-tie occurs.
    let best_j =
        bootstrap_select_fast(&counts, n).unwrap_or_else(|| bootstrap_select_exact(&counts, n));

    qvalue_at_lambda(slots, n, counts[best_j], LAMBDA_GRID[best_j]);
}

/// Fast plain-`f64` certified selection of the bootstrap grid index minimizing MSE.
/// Returns `Some(best_j)` only when neither the 10% quantile order statistics
/// nor the minimum MSE can be flipped by `f64` rounding error.
fn bootstrap_select_fast(counts: &[usize; 19], n: usize) -> Option<usize> {
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let inv_n_cube = inv_n * inv_n * inv_n;

    let mut pi0_grid = [0.0_f64; 19];
    let mut min0 = (f64::INFINITY, 0_usize);
    let mut min1 = (f64::INFINITY, 0_usize);
    let mut min2 = (f64::INFINITY, 0_usize);
    for j in 0..19 {
        let p = (counts[j] as f64) * (inv_n * INV_ONE_MINUS_LAMBDA[j].hi());
        pi0_grid[j] = p;
        if p < min0.0 {
            min2 = min1;
            min1 = min0;
            min0 = (p, j);
        } else if p < min1.0 {
            min2 = min1;
            min1 = (p, j);
        } else if p < min2.0 {
            min2 = (p, j);
        }
    }

    // Ensure the 2nd and 3rd smallest indices are unambiguously determined.
    let tol_q = 16.0 * f64::EPSILON * min2.0;
    let (q_lo, q_hi) = if (min1.0 - min0.0) <= tol_q
        || (min2.0 - min1.0) <= tol_q
        || (0..19).any(|j| {
            j != min0.1 && j != min1.1 && j != min2.1 && (pi0_grid[j] - min2.0).abs() <= tol_q
        }) {
        bootstrap_exact_quantile_indices(counts)
    } else {
        (min1.1, min2.1)
    };

    let min_pi0 = 0.2 * pi0_grid[q_lo] + 0.8 * pi0_grid[q_hi];

    let mut mses = [0.0_f64; 19];
    let mut errs = [0.0_f64; 19];
    let mut best_j = 0_usize;
    let mut best_mse = f64::INFINITY;

    for j in 0..19 {
        let w = counts[j] as f64;
        let inv_oml = INV_ONE_MINUS_LAMBDA[j].hi();
        let var = (w * ((n - counts[j]) as f64)) * (inv_n_cube * (inv_oml * inv_oml));
        let bias = pi0_grid[j] - min_pi0;
        let mse = var + bias * bias;
        mses[j] = mse;
        let scale_mag = pi0_grid[j] + min_pi0;
        errs[j] = 64.0 * f64::EPSILON * (var + scale_mag * scale_mag);
        if mse < best_mse {
            best_mse = mse;
            best_j = j;
        }
    }

    let best_err = errs[best_j];
    for j in 0..19 {
        if j != best_j && mses[j] - best_mse <= errs[j] + best_err {
            return None;
        }
    }
    Some(best_j)
}

#[cold]
fn bootstrap_select_exact(counts: &[usize; 19], n: usize) -> usize {
    let (q_lo, q_hi) = bootstrap_exact_quantile_indices(counts);
    let inv_n = TwoFloat::ONE / n;
    let inv_n_cube = inv_n * inv_n * inv_n;
    let mut pi0_grid = [TwoFloat::ZERO; 19];
    for j in 0..19 {
        pi0_grid[j] = inv_n * counts[j] * INV_ONE_MINUS_LAMBDA[j];
    }
    let min_pi0 = if q_lo == q_hi || pi0_grid[q_lo] == pi0_grid[q_hi] {
        pi0_grid[q_lo]
    } else {
        (pi0_grid[q_lo] + 4.0 * pi0_grid[q_hi]) / 5.0
    };

    let mut mses = [TwoFloat::ZERO; 19];
    let mut errs = [0.0_f64; 19];
    let mut best_j = 0_usize;
    let mut best_mse = TwoFloat::from(f64::INFINITY);

    for j in 0..19 {
        let w = counts[j];
        let inv_oml = INV_ONE_MINUS_LAMBDA[j];
        let var = TwoFloat::from(w) * (n - w) * (inv_n_cube * (inv_oml * inv_oml));
        let bias = pi0_grid[j] - min_pi0;
        let mse = var + bias * bias;
        mses[j] = mse;
        let scale_mag = pi0_grid[j].hi() + min_pi0.hi();
        errs[j] = 128.0 * f64::EPSILON * f64::EPSILON * (var.hi() + scale_mag * scale_mag);
        if mse < best_mse {
            best_mse = mse;
            best_j = j;
        }
    }

    for j in 0..19 {
        if j == best_j {
            continue;
        }
        let gap = (mses[j] - mses[best_j]).hi();
        if gap <= errs[j] + errs[best_j] && bootstrap_j_beats_best(j, best_j, counts, n, q_lo, q_hi)
        {
            best_j = j;
        }
    }
    best_j
}

#[cold]
fn bootstrap_exact_quantile_indices(counts: &[usize; 19]) -> (usize, usize) {
    let mut order: [usize; 19] = core::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| {
        let lhs = (counts[a] as u128) * u128::from(GRID_ONE_MINUS_SCALED[b]);
        let rhs = (counts[b] as u128) * u128::from(GRID_ONE_MINUS_SCALED[a]);
        lhs.cmp(&rhs)
    });
    (order[1], order[2])
}

/// Exact integer comparison: returns `true` iff grid index `cand` strictly
/// beats `best` (smaller exact MSE, or equal exact MSE with smaller exact `pi0`,
/// or equal exact `pi0` with smaller index).
#[cold]
fn bootstrap_j_beats_best(
    cand: usize,
    best: usize,
    counts: &[usize; 19],
    n: usize,
    q_lo: usize,
    q_hi: usize,
) -> bool {
    let w_lo = counts[q_lo] as u128;
    let w_hi = counts[q_hi] as u128;
    let d_lo = u128::from(GRID_ONE_MINUS_SCALED[q_lo]);
    let d_hi = u128::from(GRID_ONE_MINUS_SCALED[q_hi]);

    // min_pi0 * (n / 2^57) = m_num / m_den
    let m_num = BigUint::from_u128(w_lo).mul(&BigUint::from_u128(d_hi)).add(
        &BigUint::from_u128(w_hi)
            .mul_u64(4)
            .mul(&BigUint::from_u128(d_lo)),
    );
    let m_den = BigUint::from_u128(d_lo)
        .mul(&BigUint::from_u128(d_hi))
        .mul_u64(5);
    let m_den_sq = m_den.mul(&m_den);
    let n_big = BigUint::from_u64(n as u64);

    let scaled_num = |j: usize| -> BigUint {
        let w = counts[j] as u64;
        let d = GRID_ONE_MINUS_SCALED[j];
        let var_term =
            BigUint::from_u128(u128::from(w) * u128::from((n - counts[j]) as u64)).mul(&m_den_sq);
        let lhs = m_den.mul_u64(w);
        let rhs = m_num.mul_u64(d);
        let diff = if lhs >= rhs {
            lhs.sub(&rhs)
        } else {
            rhs.sub(&lhs)
        };
        let bias_term = diff.mul(&diff).mul(&n_big);
        var_term.add(&bias_term)
    };

    let n_cand = scaled_num(cand);
    let n_best = scaled_num(best);
    let d_cand_sq = BigUint::from_u128(
        u128::from(GRID_ONE_MINUS_SCALED[cand]) * u128::from(GRID_ONE_MINUS_SCALED[cand]),
    );
    let d_best_sq = BigUint::from_u128(
        u128::from(GRID_ONE_MINUS_SCALED[best]) * u128::from(GRID_ONE_MINUS_SCALED[best]),
    );

    match n_cand.mul(&d_best_sq).cmp(&n_best.mul(&d_cand_sq)) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => {
            let pi0_cand = (counts[cand] as u128) * u128::from(GRID_ONE_MINUS_SCALED[best]);
            let pi0_best = (counts[best] as u128) * u128::from(GRID_ONE_MINUS_SCALED[cand]);
            match pi0_cand.cmp(&pi0_best) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => cand < best,
            }
        }
    }
}

fn qvalue_smoother<T: Float>(slots: &mut [&mut T], n: usize) {
    let counts = grid_counts(slots, n);
    if counts[LAMBDA_GRID.len() - 1] == 0 {
        return benjamini_hochberg_sorted(slots, n);
    }

    let mut pos_sum = TwoFloat::ZERO;
    let mut neg_sum = TwoFloat::ZERO;
    for j in 0..19 {
        let term = SMOOTHER_WEIGHTS[j] * (TwoFloat::from(counts[j]) * INV_ONE_MINUS_LAMBDA[j]);
        if SMOOTHER_WEIGHTS[j].is_sign_negative() {
            neg_sum -= term;
        } else {
            pos_sum += term;
        }
    }
    let raw_scale = pos_sum - neg_sum;
    let sum_abs = pos_sum.hi() + neg_sum.hi();
    // Bound cancellation and accumulation error rigorously in terms of `sum_abs`.
    let abs_err = 128.0 * f64::EPSILON * f64::EPSILON * sum_abs;
    let n_tf = TwoFloat::from(n);

    // Lazily populated exact rational `(num, den, exp)` for `pi0 * n = (num / den) * 2^exp`.
    let mut exact_cache: Option<Option<(BigUint, BigUint, i32)>> = None;

    // Check degenerate `<= 0` or capped `>= n` regimes.
    if raw_scale.hi() + abs_err <= 0.0 {
        return benjamini_hochberg_sorted(slots, n);
    }
    if (raw_scale - n_tf).hi() - abs_err >= 0.0 {
        return benjamini_hochberg_sorted(slots, n);
    }

    let use_exact_only = raw_scale.hi() - abs_err <= 0.0
        || (raw_scale - n_tf).hi() + abs_err >= 0.0
        || abs_err > raw_scale.hi() * (1e-25_f64);

    if use_exact_only {
        qvalue_smoother_exact_loop(slots, &counts, n);
        return;
    }

    let margin_factor = 128.0 * (sum_abs / raw_scale.hi()).max(1.0) + 64.0;
    let cap = scale_two_float_ziv(1.0, raw_scale, n_tf, margin_factor).unwrap_or_else(|| {
        let Some((num, den, exp)) = exact_cache
            .get_or_insert_with(|| smoother_exact_rational(&counts, n))
            .as_ref()
        else {
            return 1.0;
        };
        clamp_one(round_big_ratio(
            num,
            &den.mul_u64(n as u64),
            *exp,
            TieBreak::ToEven,
        ))
    });

    let lp = slots.len();
    let large_rank = is_large_usize(lp);
    let mut running_min = clamp_one(cap);
    let mut bound = upper_bound(running_min);

    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p: f64 = (**slot).into();
            let rank_f64 = if large_rank {
                rank as f64
            } else {
                usize_to_f64::<false>(rank)
            };
            if p * raw_scale.hi() <= bound * rank_f64 {
                let rank_exact = if large_rank {
                    TwoFloat::from(rank)
                } else {
                    TwoFloat::from(rank_f64)
                };
                let candidate = scale_two_float_ziv(p, raw_scale, rank_exact, margin_factor)
                    .unwrap_or_else(|| {
                        let Some((num, den, exp)) = exact_cache
                            .get_or_insert_with(|| smoother_exact_rational(&counts, n))
                            .as_ref()
                        else {
                            return 1.0;
                        };
                        let (mp, ep) = decompose_pos(p);
                        round_big_ratio(
                            &num.mul_u64(mp),
                            &den.mul_u64(rank as u64),
                            *exp + ep,
                            TieBreak::ToEven,
                        )
                    });
                running_min = min_non_nan(running_min, clamp_one(candidate));
                bound = upper_bound(running_min);
            }
        }
        **slot = T::from_f64(running_min);
    }
}

#[cold]
fn qvalue_smoother_exact_loop<T: Float>(slots: &mut [&mut T], counts: &[usize; 19], n: usize) {
    let Some((num, den, exp)) = smoother_exact_rational(counts, n) else {
        return benjamini_hochberg_sorted(slots, n);
    };
    let cap = clamp_one(round_big_ratio(
        &num,
        &den.mul_u64(n as u64),
        exp,
        TieBreak::ToEven,
    ));
    let mut running_min = cap;
    let lp = slots.len();
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p: f64 = (**slot).into();
            let candidate = if p == 0.0 {
                p
            } else {
                let (mp, ep) = decompose_pos(p);
                round_big_ratio(
                    &num.mul_u64(mp),
                    &den.mul_u64(rank as u64),
                    exp + ep,
                    TieBreak::ToEven,
                )
            };
            running_min = min_non_nan(running_min, clamp_one(candidate));
        }
        **slot = T::from_f64(running_min);
    }
}

/// Computes the exact rational `(num, den, exp)` for `pi0_smoother * n = (num / den) * 2^exp`.
/// Returns `None` if the exact value is `<= 0` or `>= n` (both trigger BH fallback).
#[cold]
fn smoother_exact_rational(counts: &[usize; 19], n: usize) -> Option<(BigUint, BigUint, i32)> {
    let mut common_den = BigUint::from_u64(1);
    for &d in &GRID_ONE_MINUS_SCALED {
        common_den = common_den.mul_u64(d);
    }

    let mut min_exp = i32::MAX;
    let mut decomp = [(0_u64, 0_i32, false); 19];
    for j in 0..19 {
        let w = SMOOTHER_WEIGHTS[j];
        let (mw, ew) = decompose_pos(w.abs());
        let term_exp = ew + GRID_SHIFT;
        if term_exp < min_exp {
            min_exp = term_exp;
        }
        decomp[j] = (mw, term_exp, w.is_sign_negative());
    }

    let mut pos_num = BigUint::zero();
    let mut neg_num = BigUint::zero();
    for j in 0..19 {
        let count = counts[j];
        if count == 0 {
            continue;
        }
        let (mw, term_exp, is_neg) = decomp[j];
        let (factor, rem) = common_den.div_rem_u64(GRID_ONE_MINUS_SCALED[j]);
        debug_assert_eq!(rem, 0, "D_j divides common_den");
        let term = factor
            .mul(&BigUint::from_u128(u128::from(mw) * (count as u128)))
            .shl_bits((term_exp - min_exp).unsigned_abs() as usize);
        if is_neg {
            neg_num = neg_num.add(&term);
        } else {
            pos_num = pos_num.add(&term);
        }
    }

    if pos_num <= neg_num {
        return None;
    }
    let total_num = pos_num.sub(&neg_num);
    let n_den = common_den.mul_u64(n as u64);

    // Check `total_num * 2^min_exp >= n * common_den`.
    let ge_n = if min_exp >= 0 {
        total_num.shl_bits(min_exp.unsigned_abs() as usize) >= n_den
    } else {
        total_num >= n_den.shl_bits(min_exp.unsigned_abs() as usize)
    };
    if ge_n {
        return None;
    }
    Some((total_num, common_den, min_exp))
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
        assert!((p[0] - 0.048_628_571_428_571_43).abs() <= 1e-15);
    }

    #[test]
    fn qvalue_smoother_exact_rational_matches_fast_path() {
        let mut mixture = [0.0_f64; 100];
        for (i, slot) in mixture[..40].iter_mut().enumerate() {
            *slot = 1e-4 * ((i + 1) as f64);
        }
        for (i, slot) in mixture[40..].iter_mut().enumerate() {
            *slot = ((i as f64) + 0.5) / 60.0;
        }
        let mut slots_copy = mixture;
        let mut refs: alloc::vec::Vec<&mut f64> = slots_copy.iter_mut().collect();
        refs.sort_unstable_by_key(|s| (**s).abs().to_bits());
        let counts = grid_counts(&refs, 100);
        let (num, den, exp) = smoother_exact_rational(&counts, 100).expect("valid smoother pi0");

        let mut expected = [0.0_f64; 100];
        let mut running_min = clamp_one(round_big_ratio(
            &num,
            &den.mul_u64(100),
            exp,
            TieBreak::ToEven,
        ));
        for i in (0..100).rev() {
            let (mp, ep) = decompose_pos(mixture[i]);
            let cand = round_big_ratio(
                &num.mul_u64(mp),
                &den.mul_u64((i + 1) as u64),
                exp + ep,
                TieBreak::ToEven,
            );
            running_min = running_min.min(cand);
            expected[i] = running_min;
        }

        let mut got = mixture;
        qvalue(got.iter_mut(), None, Pi0::smoother()).expect("valid");
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "mismatch at rank {}", i + 1);
        }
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
