use crate::numeric::TwoFloat;

/// Number of `lambda` grid points (`0.05, 0.10, ..., 0.95`).
pub(super) const GRID_LEN: usize = 19;

/// Default 19-point tuning grid matching R's `seq(0.05, 0.95, 0.05)` bit-for-bit
/// (`0.05 + i * 0.05` for `i = 0..18`, with the endpoint exact at `0.95`).
pub(super) const LAMBDA_GRID: [f64; GRID_LEN] = {
    let mut grid = [0.0; GRID_LEN];
    let mut i = 0;
    while i < GRID_LEN - 1 {
        grid[i] = 0.05 + (i as f64) * 0.05;
        i += 1;
    }
    grid[GRID_LEN - 1] = 0.95;
    grid
};

/// Scale exponent `57` so every `LAMBDA_GRID[i] * 2^57` is an exact integer.
pub(super) const GRID_SHIFT: i32 = 57;

/// Exact integers `D_j = (1 - LAMBDA_GRID[j]) * 2^57` for exact rational grid arithmetic.
pub(super) const GRID_ONE_MINUS_SCALED: [u64; GRID_LEN] = {
    let scale = (1_u64 << GRID_SHIFT) as f64;
    let one_scaled = 1_u64 << GRID_SHIFT;
    let mut out = [0_u64; GRID_LEN];
    let mut i = 0;
    while i < GRID_LEN {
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
pub(super) const INV_ONE_MINUS_LAMBDA: [TwoFloat; GRID_LEN] = {
    let mut inv = [TwoFloat::ZERO; GRID_LEN];
    let mut i = 0;
    while i < GRID_LEN {
        inv[i] = TwoFloat::ONE.div(TwoFloat::new_sub(1.0, LAMBDA_GRID[i]));
        i += 1;
    }
    inv
};

/// Counts total hypotheses `>= lambda` across observed ascending-sorted `sorted`
/// plus the `n - sorted.len()` implicit trailing ones.
#[inline]
pub(super) fn count_at_least(sorted: &[f64], n: usize, lambda: f64) -> usize {
    let idx = sorted.partition_point(|&s| s < lambda);
    n - idx
}

/// Counts total hypotheses `>= LAMBDA_GRID[j]` for every grid point `j`.
pub(super) fn grid_counts(sorted: &[f64], n: usize) -> [usize; GRID_LEN] {
    LAMBDA_GRID.map(|lambda| count_at_least(sorted, n, lambda))
}
