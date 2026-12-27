use core::cmp::Ordering;

use crate::algorithms::benjamini_hochberg::benjamini_hochberg_sorted;
use crate::numeric::{BigUint, RoundTarget};

use super::grid::{
    GRID_LEN, GRID_ONE_MINUS_SCALED, INV_ONE_MINUS_LAMBDA, LAMBDA_GRID, grid_counts,
};
use super::lambda::qvalue_at_lambda;

pub(super) fn qvalue_bootstrap<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    let counts = grid_counts(sorted, n);
    if counts[GRID_LEN - 1] == 0 {
        return benjamini_hochberg_sorted::<R>(sorted, n);
    }
    let best_j =
        bootstrap_select_fast(&counts, n).unwrap_or_else(|| bootstrap_select_exact(&counts, n));
    qvalue_at_lambda::<R>(sorted, n, counts[best_j], LAMBDA_GRID[best_j]);
}

/// Fast plain-`f64` certified selection of the bootstrap grid index minimizing MSE.
/// Returns `Some(best_j)` only when neither the 10% quantile order statistics
/// nor the minimum MSE can be flipped by `f64` rounding error.
fn bootstrap_select_fast(counts: &[usize; GRID_LEN], n: usize) -> Option<usize> {
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let inv_n_cube = inv_n * inv_n * inv_n;

    let mut pi0_grid = [0.0_f64; GRID_LEN];
    let mut min0 = (f64::INFINITY, 0_usize);
    let mut min1 = (f64::INFINITY, 0_usize);
    let mut min2 = (f64::INFINITY, 0_usize);
    for j in 0..GRID_LEN {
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

    let tol_q = 16.0 * f64::EPSILON * min2.0;
    let (q_lo, q_hi) = if (min1.0 - min0.0) <= tol_q
        || (min2.0 - min1.0) <= tol_q
        || (0..GRID_LEN).any(|j| {
            j != min0.1 && j != min1.1 && j != min2.1 && (pi0_grid[j] - min2.0).abs() <= tol_q
        }) {
        bootstrap_exact_quantile_indices(counts)
    } else {
        (min1.1, min2.1)
    };

    let min_pi0 = 0.2 * pi0_grid[q_lo] + 0.8 * pi0_grid[q_hi];

    let mut mses = [0.0_f64; GRID_LEN];
    let mut errs = [0.0_f64; GRID_LEN];
    let mut best_j = 0_usize;
    let mut best_mse = f64::INFINITY;

    for j in 0..GRID_LEN {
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
    for j in 0..GRID_LEN {
        if j != best_j && mses[j] - best_mse <= errs[j] + best_err {
            return None;
        }
    }
    Some(best_j)
}

#[cold]
#[inline(never)]
fn bootstrap_exact_quantile_indices(counts: &[usize; GRID_LEN]) -> (usize, usize) {
    let mut order: [usize; GRID_LEN] = core::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| {
        let lhs = (counts[a] as u128) * u128::from(GRID_ONE_MINUS_SCALED[b]);
        let rhs = (counts[b] as u128) * u128::from(GRID_ONE_MINUS_SCALED[a]);
        lhs.cmp(&rhs)
    });
    (order[1], order[2])
}

/// Exact integer selection of the bootstrap grid index minimizing MSE
/// (tie-broken by smaller exact `pi0`, then smaller index).
#[cold]
#[inline(never)]
fn bootstrap_select_exact(counts: &[usize; GRID_LEN], n: usize) -> usize {
    let (q_lo, q_hi) = bootstrap_exact_quantile_indices(counts);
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
        var_term.add(&diff.mul(&diff).mul(&n_big))
    };

    let mut best_j = 0_usize;
    let mut best_num = scaled_num(0);
    let mut best_den_sq = BigUint::from_u128(
        u128::from(GRID_ONE_MINUS_SCALED[0]) * u128::from(GRID_ONE_MINUS_SCALED[0]),
    );

    for j in 1..GRID_LEN {
        let cand_num = scaled_num(j);
        let cand_den_sq = BigUint::from_u128(
            u128::from(GRID_ONE_MINUS_SCALED[j]) * u128::from(GRID_ONE_MINUS_SCALED[j]),
        );
        let ord = cand_num
            .mul(&best_den_sq)
            .cmp(&best_num.mul(&cand_den_sq))
            .then_with(|| {
                let pi0_cand = (counts[j] as u128) * u128::from(GRID_ONE_MINUS_SCALED[best_j]);
                let pi0_best = (counts[best_j] as u128) * u128::from(GRID_ONE_MINUS_SCALED[j]);
                pi0_cand.cmp(&pi0_best)
            });
        if ord == Ordering::Less {
            best_j = j;
            best_num = cand_num;
            best_den_sq = cand_den_sq;
        }
    }
    best_j
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;

    #[test]
    fn qvalue_bootstrap_matches_bioconductor_on_grid_boundary() {
        let mut sorted = [0.041_f64, 0.15, 1.0];
        qvalue_bootstrap::<RoundF64>(&mut sorted, 3);
        let want = [
            0.048_235_294_117_647_064,
            0.088_235_294_117_647_06,
            0.392_156_862_745_098_1,
        ];
        for (g, w) in sorted.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g:.17e}, want {w:.17e}");
        }
    }

    #[test]
    fn qvalue_bootstrap_resolves_near_tied_mse_exactly() {
        let mut sorted = [0.0_f64; 60];
        sorted[..25].fill(0.037);
        sorted[25..32].fill(0.16);
        sorted[32..37].fill(0.26);
        sorted[37..41].fill(0.36);
        sorted[41..56].fill(0.81);
        sorted[56..60].fill(0.96);

        qvalue_bootstrap::<RoundF64>(&mut sorted, 60);
        assert_eq!(sorted.iter().filter(|&&q| q <= 0.05).count(), 25);
        assert_eq!(sorted[0].to_bits(), 0.048_628_571_428_571_424_f64.to_bits());
    }
}
