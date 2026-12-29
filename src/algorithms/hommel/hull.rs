use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::numeric::compare::cmp_prod_usize;
use crate::numeric::rounding::decompose_pos;
use crate::numeric::subnormal::lift_subnormal;

/// Phase 1: builds the exact lower convex hull of `(x, y)` and records the
/// optimal `(denom, y_opt)` per window (`denom == 0` encodes `x_opt == n`).
pub(super) fn hommel_hull_caps<const SUBNORMAL: bool>(
    sorted: &[f64],
    n: usize,
) -> Vec<(usize, f64)> {
    let lp = sorted.len();
    let mut hull: Vec<(usize, f64)> = Vec::with_capacity(lp.min(256));
    let mut head = 0_usize;
    let mut opt_caps: Vec<(usize, f64)> = Vec::with_capacity(lp);

    for m in (0..lp).rev() {
        let x_new = m + 1;
        let y_new = if SUBNORMAL {
            lift_subnormal(sorted[m])
        } else {
            sorted[m]
        };

        if head >= 64 && hull.len() - head == 1 {
            hull[0] = hull[head];
            hull.truncate(1);
            head = 0;
        }

        while hull.len() - head >= 2 {
            let len = hull.len();
            let (x_a, y_a) = hull[len - 1];
            let (x_b, y_b) = hull[len - 2];
            if convex_ge(y_new, y_a, y_b, x_a - x_new, x_b - x_a) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push((x_new, y_new));

        while hull.len() - head >= 2 {
            let (x_back, y_back) = hull[head];
            let (x_prev, y_prev) = hull[head + 1];
            if tangent_ge(y_back, x_prev - m, y_prev, x_back - m) {
                head += 1;
            } else {
                break;
            }
        }

        let (x_opt, y_opt) = hull[head];
        let denom = if x_opt == n { 0 } else { x_opt - m };
        opt_caps.push((denom, y_opt));
    }
    opt_caps
}

/// Exact Hommel lower-convex-hull predicate: `(y_a - y_new) * dx_b >= (y_b - y_a) * dx_a`.
#[inline]
fn convex_ge(y_new: f64, y_a: f64, y_b: f64, dx_a: usize, dx_b: usize) -> bool {
    if y_new.to_bits() == y_a.to_bits() {
        return y_b.to_bits() == y_a.to_bits();
    }
    let lhs = (y_a - y_new) * (dx_b as f64);
    let rhs = (y_b - y_a) * (dx_a as f64);
    let tol = 8.0 * f64::EPSILON;
    if lhs > rhs * (1.0 + tol) {
        return true;
    }
    if rhs > lhs * (1.0 + tol) {
        return false;
    }
    hommel_convex_ge(y_new, y_a, y_b, dx_a, dx_b)
}

/// Exact tangent predicate: `y_back * dx_prev >= y_prev * dx_back`.
#[inline]
fn tangent_ge(y_back: f64, dx_prev: usize, y_prev: f64, dx_back: usize) -> bool {
    if y_back.to_bits() == y_prev.to_bits() {
        return y_back == 0.0 || dx_prev >= dx_back;
    }
    let lhs = y_back * (dx_prev as f64);
    let rhs = y_prev * (dx_back as f64);
    let tol = 4.0 * f64::EPSILON;
    if lhs > rhs * (1.0 + tol) {
        return true;
    }
    if rhs > lhs * (1.0 + tol) {
        return false;
    }
    tangent_ge_exact(y_back, dx_prev, y_prev, dx_back)
}

#[cold]
#[inline(never)]
fn tangent_ge_exact(y_back: f64, dx_prev: usize, y_prev: f64, dx_back: usize) -> bool {
    cmp_prod_usize(y_back, dx_prev, y_prev, dx_back) != Ordering::Less
}

/// Exact Hommel lower-convex-hull predicate:
/// returns whether `(y_a - y_new) * dx_b >= (y_b - y_a) * dx_a` for
/// `0 <= y_new <= y_a <= y_b <= 1` and positive `dx_a, dx_b`.
///
/// Rearranged to non-negative terms:
/// `y_a * (dx_a + dx_b) >= y_new * dx_b + y_b * dx_a`.
#[cold]
#[inline(never)]
fn hommel_convex_ge(y_new: f64, y_a: f64, y_b: f64, dx_a: usize, dx_b: usize) -> bool {
    let dx_sum = dx_a + dx_b;
    if y_a == 0.0 {
        return y_b == 0.0;
    }
    if y_new == 0.0 {
        return cmp_prod_usize(y_a, dx_sum, y_b, dx_a) != Ordering::Less;
    }

    let (ma, ea) = decompose_pos(y_a);
    let (m_new, e_new) = decompose_pos(y_new);
    let (mb, eb) = decompose_pos(y_b);

    let a = u128::from(ma) * (dx_sum as u128);
    let mut hi_rhs = u128::from(m_new) * (dx_b as u128);
    let mut hi_exp = e_new;
    let mut lo_rhs = u128::from(mb) * (dx_a as u128);
    let mut lo_exp = eb;

    #[expect(
        clippy::cast_possible_wrap,
        reason = "bit length of u128 is in 0..=128"
    )]
    let bit_len = |v: u128| (u128::BITS - v.leading_zeros()) as i32;

    let top_a = ea + bit_len(a);
    let mut top_hi = hi_exp + bit_len(hi_rhs);
    let mut top_lo = lo_exp + bit_len(lo_rhs);
    if top_lo > top_hi {
        core::mem::swap(&mut hi_rhs, &mut lo_rhs);
        core::mem::swap(&mut hi_exp, &mut lo_exp);
        core::mem::swap(&mut top_hi, &mut top_lo);
    }

    if top_a > top_hi + 1 {
        return true;
    }
    if top_a < top_hi {
        return false;
    }

    let min_e = ea.min(hi_exp);
    let lhs = shl_u128_to_u256(a, (ea - min_e).unsigned_abs());
    let mut rhs = shl_u128_to_u256(hi_rhs, (hi_exp - min_e).unsigned_abs());

    if lo_exp >= min_e {
        let lo_shifted = shl_u128_to_u256(lo_rhs, (lo_exp - min_e).unsigned_abs());
        rhs = add_u256(rhs, lo_shifted);
        cmp_u256(lhs, rhs) != Ordering::Less
    } else {
        let rshift = (min_e - lo_exp).unsigned_abs();
        let (lo_int, lo_sticky) = if rshift >= 128 {
            (0_u128, true)
        } else {
            let mask = (1_u128 << rshift) - 1;
            (lo_rhs >> rshift, (lo_rhs & mask) != 0)
        };
        rhs = add_u256(rhs, shl_u128_to_u256(lo_int, 0));
        match cmp_u256(lhs, rhs) {
            Ordering::Greater => true,
            Ordering::Equal => !lo_sticky,
            Ordering::Less => false,
        }
    }
}

#[inline]
fn shl_u128_to_u256(v: u128, shift: u32) -> [u64; 4] {
    let mut out = [0_u64; 4];
    let word = (shift / 64) as usize;
    let bits = shift % 64;
    #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
    let lo = v as u64;
    let hi = (v >> 64) as u64;
    if bits == 0 {
        out[word] = lo;
        if word + 1 < 4 {
            out[word + 1] = hi;
        }
    } else {
        out[word] = lo << bits;
        if word + 1 < 4 {
            out[word + 1] = (lo >> (64 - bits)) | (hi << bits);
        }
        if word + 2 < 4 {
            out[word + 2] = hi >> (64 - bits);
        }
    }
    out
}

#[inline]
fn add_u256(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0_u64; 4];
    let mut carry = 0_u128;
    for i in 0..4 {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
        {
            out[i] = sum as u64;
        }
        carry = sum >> 64;
    }
    out
}

#[inline]
fn cmp_u256(a: [u64; 4], b: [u64; 4]) -> Ordering {
    for i in (0..4).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    Ordering::Equal
}

#[cfg(test)]
mod tests {
    use super::{hommel_convex_ge, hommel_hull_caps};

    #[test]
    fn hommel_convex_ge_accepts_collinear_points() {
        assert!(hommel_convex_ge(0.1, 0.2, 0.3, 1, 1));
    }

    #[test]
    fn hommel_convex_ge_rejects_strictly_concave_point() {
        assert!(!hommel_convex_ge(0.1, 0.2, 0.5, 1, 1));
    }

    #[test]
    fn hommel_hull_caps_selects_the_minimum_ratio_in_each_suffix() {
        let sorted = [0.03125, 0.25, 0.375, 1.0];
        let caps = hommel_hull_caps::<false>(&sorted, sorted.len());

        // In the three-element suffix, 0.375 / 2 beats 0.25 and 1 / 3.
        assert_eq!(caps, [(0, 1.0), (1, 0.375), (2, 0.375), (1, 0.03125)]);
    }

    #[test]
    fn hommel_hull_caps_preserves_the_first_rank_across_compaction() {
        // Each new value is a quarter of the previous minimum. Rank one
        // wins every suffix, triggering compaction twice.
        let sorted: alloc::vec::Vec<_> = (0..160).rev().map(|i| 0.25_f64.powi(i)).collect();
        let caps = hommel_hull_caps::<false>(&sorted, sorted.len());

        assert_eq!(caps.len(), sorted.len());
        assert_eq!(caps[0], (0, 1.0));
        for (index, &cap) in caps.iter().enumerate().skip(1) {
            assert_eq!(
                cap,
                (1, sorted[sorted.len() - 1 - index]),
                "suffix length {}",
                index + 1
            );
        }
    }
}
