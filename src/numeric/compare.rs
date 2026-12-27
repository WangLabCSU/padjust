use core::cmp::Ordering;

use super::rounding::{bit_len_u128, decompose_pos};

/// Exact comparison of `v1 * 2^e1` against `v2 * 2^e2` for positive `v1, v2`.
#[inline]
fn cmp_u128_pow2(v1: u128, e1: i32, v2: u128, e2: i32) -> Ordering {
    let top1 = e1 + bit_len_u128(v1);
    let top2 = e2 + bit_len_u128(v2);
    top1.cmp(&top2)
        .then_with(|| (v1 << v1.leading_zeros()).cmp(&(v2 << v2.leading_zeros())))
}

/// Exact comparison of `x * a` against `y * b` for non-negative finite `x, y` and `usize` `a, b`.
pub(crate) fn cmp_prod_usize(x: f64, a: usize, y: f64, b: usize) -> Ordering {
    let lhs_zero = x == 0.0 || a == 0;
    let rhs_zero = y == 0.0 || b == 0;
    match (lhs_zero, rhs_zero) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => {
            let (mx, ex) = decompose_pos(x);
            let (my, ey) = decompose_pos(y);
            cmp_u128_pow2(
                u128::from(mx) * (a as u128),
                ex,
                u128::from(my) * (b as u128),
                ey,
            )
        }
    }
}
