use core::cmp::Ordering;

use crate::big_uint::BigUint;

/// Tie-breaking rule when an exact value falls halfway between two adjacent `f64` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TieBreak {
    /// Standard IEEE 754 round-to-nearest-even.
    ToEven,
    /// Exact midpoints round up (true value lies strictly above the base rational).
    Up,
    /// Exact midpoints round down (true value lies strictly below the base rational).
    Down,
}

impl TieBreak {
    #[inline]
    fn should_round_up(self, cmp_half: Ordering, q_odd: bool) -> bool {
        match self {
            Self::ToEven => cmp_half == Ordering::Greater || (cmp_half == Ordering::Equal && q_odd),
            Self::Up => cmp_half != Ordering::Less,
            Self::Down => cmp_half == Ordering::Greater,
        }
    }
}

/// Decomposes a positive finite `f64` into `(m, e)` such that `x == m * 2^e` exactly.
#[inline]
pub(crate) fn decompose_pos(x: f64) -> (u64, i32) {
    debug_assert!(
        x > 0.0 && x.is_finite(),
        "expected positive finite f64, got {x}"
    );
    let bits = x.to_bits();
    let raw_exp = (bits >> 52) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    if raw_exp == 0 {
        (frac, -1074)
    } else {
        ((1_u64 << 52) | frac, raw_exp - 1075)
    }
}

#[inline]
fn bit_len_u128(v: u128) -> i32 {
    #[expect(
        clippy::cast_possible_wrap,
        reason = "bit length of u128 is in 0..=128"
    )]
    {
        (u128::BITS - v.leading_zeros()) as i32
    }
}

#[inline]
fn bit_len_u64(v: u64) -> i32 {
    #[expect(clippy::cast_possible_wrap, reason = "bit length of u64 is in 0..=64")]
    {
        (u64::BITS - v.leading_zeros()) as i32
    }
}

/// Rounds `sig * 2^exp` (`sig > 0`) to `f64` with the specified tie-breaking rule.
pub(crate) fn round_u128_pow2(sig: u128, exp: i32, tie: TieBreak) -> f64 {
    debug_assert!(sig > 0, "significand must be positive");
    let bits = bit_len_u128(sig);
    let e = exp + bits - 1;
    if e >= 1024 {
        return f64::INFINITY;
    }
    if e >= -1022 {
        let shift = bits - 53;
        if shift <= 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bits <= 53 so sig fits in u64"
            )]
            let q = (sig as u64) << (-shift);
            #[expect(clippy::cast_sign_loss, reason = "e >= -1022 guarantees e + 1022 >= 0")]
            return f64::from_bits((((e + 1022) as u64) << 52) + q);
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "sig >> (bits - 53) has exactly 53 bits"
        )]
        let mut q = (sig >> shift) as u64;
        let rem = sig & ((1_u128 << shift) - 1);
        let half = 1_u128 << (shift - 1);
        q += u64::from(tie.should_round_up(rem.cmp(&half), (q & 1) != 0));
        if e == 1023 && q == (1_u64 << 53) {
            return f64::INFINITY;
        }
        #[expect(clippy::cast_sign_loss, reason = "e >= -1022 guarantees e + 1022 >= 0")]
        return f64::from_bits((((e + 1022) as u64) << 52) + q);
    }

    // Subnormal / underflow range: result in units of 2^-1074.
    let shift = -1074 - exp;
    if shift <= 0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "subnormal result has at most 52 bits"
        )]
        let q = (sig as u64) << (-shift);
        return f64::from_bits(q);
    }
    if shift > 128 {
        return 0.0;
    }
    if shift == 128 {
        let half = 1_u128 << 127;
        return f64::from_bits(u64::from(tie.should_round_up(sig.cmp(&half), false)));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "e < -1022 implies sig >> (-1074 - exp) < 2^52"
    )]
    let q = (sig >> shift) as u64;
    let rem = sig & ((1_u128 << shift) - 1);
    let half = 1_u128 << (shift - 1);
    let round_up = tie.should_round_up(rem.cmp(&half), (q & 1) != 0);
    f64::from_bits(q + u64::from(round_up))
}

/// Exact IEEE 754 rounding of `x * count` for non-negative finite `x` and `usize` `count`.
#[inline]
pub(crate) fn round_mul_usize(x: f64, count: usize, tie: TieBreak) -> f64 {
    if x == 0.0 {
        return x;
    }
    if count == 0 {
        return 0.0;
    }
    let (m, e) = decompose_pos(x);
    round_u128_pow2(u128::from(m) * (count as u128), e, tie)
}

/// Exact IEEE 754 rounding of `(num / den) * 2^exp` for `num > 0`, `den > 0`.
pub(crate) fn round_ratio_u128(num: u128, den: u64, exp: i32, tie: TieBreak) -> f64 {
    debug_assert!(
        num > 0 && den > 0,
        "numerator and denominator must be positive"
    );
    let num_bits = bit_len_u128(num);
    let den_bits = bit_len_u64(den);
    let diff = num_bits - den_bits;
    let ge = if diff >= 0 {
        num >= (u128::from(den) << diff)
    } else {
        (num << (-diff)) >= u128::from(den)
    };
    let bin_exp = exp + diff - i32::from(!ge);
    if bin_exp >= 1024 {
        return f64::INFINITY;
    }
    if bin_exp < -1075 {
        return 0.0;
    }

    let shift = if bin_exp >= -1022 {
        exp - (bin_exp - 52)
    } else {
        exp + 1074
    };
    if shift < 0 && den_bits - shift > 128 {
        return round_big_ratio(&BigUint::from_u128(num), &BigUint::from_u64(den), exp, tie);
    }

    let (n_s, d_s) = if shift >= 0 {
        (num << shift, u128::from(den))
    } else {
        (num, u128::from(den) << (-shift))
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled quotient has at most 53 bits"
    )]
    let mut quot = (n_s / d_s) as u64;
    let rem = n_s % d_s;
    let round_up = tie.should_round_up(rem.cmp(&(d_s - rem)), (quot & 1) != 0);
    quot += u64::from(round_up);

    if bin_exp >= -1022 {
        if bin_exp == 1023 && quot == (1_u64 << 53) {
            return f64::INFINITY;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "bin_exp >= -1022 guarantees bin_exp + 1022 >= 0"
        )]
        f64::from_bits((((bin_exp + 1022) as u64) << 52) + quot)
    } else {
        f64::from_bits(quot)
    }
}

/// Exact IEEE 754 rounding of `(x * num) / den` for non-negative finite `x`, `num >= 0`, `den > 0`.
#[inline]
pub(crate) fn round_mul_div_u64(x: f64, num: usize, den: usize, tie: TieBreak) -> f64 {
    if x == 0.0 {
        return x;
    }
    if num == 0 {
        return 0.0;
    }
    let (m, e) = decompose_pos(x);
    round_ratio_u128(u128::from(m) * (num as u128), den as u64, e, tie)
}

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

/// Exact Hommel lower-convex-hull predicate:
/// returns whether `(y_a - y_new) * dx_b >= (y_b - y_a) * dx_a` for
/// `0 <= y_new <= y_a <= y_b <= 1` and positive `dx_a, dx_b`.
///
/// Rearranged to non-negative terms:
/// `y_a * (dx_a + dx_b) >= y_new * dx_b + y_b * dx_a`.
pub(crate) fn hommel_convex_ge(y_new: f64, y_a: f64, y_b: f64, dx_a: usize, dx_b: usize) -> bool {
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

    let top_a = ea + bit_len_u128(a);
    let mut top_hi = hi_exp + bit_len_u128(hi_rhs);
    let mut top_lo = lo_exp + bit_len_u128(lo_rhs);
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

    // Shift into a 256-bit fixed-point grid anchored at `min_e = min(ea, hi_exp)`.
    // Because `|top_a - top_hi| <= 1` and `bit_len <= 117`, both `ea - min_e` and
    // `hi_exp - min_e` are at most 118, so shifted values fit in `[u64; 4]`.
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

/// Exact IEEE 754 rounding of `(num / den) * 2^exp` to `f64` for positive `BigUint`s.
pub(crate) fn round_big_ratio(num: &BigUint, den: &BigUint, exp: i32, tie: TieBreak) -> f64 {
    debug_assert!(
        !num.is_zero() && !den.is_zero(),
        "num and den must be positive"
    );
    #[expect(clippy::cast_possible_wrap, reason = "bit length fits easily in i64")]
    let num_bits = num.bit_len() as i64;
    #[expect(clippy::cast_possible_wrap, reason = "bit length fits easily in i64")]
    let den_bits = den.bit_len() as i64;
    let diff = num_bits - den_bits;
    let ge = num.cmp_shifted(den, diff) != Ordering::Less;
    let bin_exp = i64::from(exp) + diff - i64::from(!ge);
    if bin_exp >= 1024 {
        return f64::INFINITY;
    }
    if bin_exp < -1075 {
        return 0.0;
    }

    let shift = if bin_exp >= -1022 {
        i64::from(exp) - (bin_exp - 52)
    } else {
        i64::from(exp) + 1074
    };
    let (q_big, rem, d_eff) = if shift >= 0 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "shift is non-negative and bounded by bit lengths"
        )]
        let shifted = num.shl_bits(shift as usize);
        let (quot_part, rem_part) = shifted.div_rem(den);
        (quot_part, rem_part, den.clone())
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "-shift is positive and bounded by bit lengths"
        )]
        let shifted = den.shl_bits((-shift) as usize);
        let (quot_part, rem_part) = num.div_rem(&shifted);
        (quot_part, rem_part, shifted)
    };

    let mut quot = q_big.limbs().first().copied().unwrap_or(0);
    let cmp_half = rem.shl_bits(1).cmp(&d_eff);
    quot += u64::from(tie.should_round_up(cmp_half, (quot & 1) != 0));

    if bin_exp >= -1022 {
        if bin_exp == 1023 && quot == (1_u64 << 53) {
            return f64::INFINITY;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "bin_exp >= -1022 guarantees bin_exp + 1022 >= 0"
        )]
        f64::from_bits((((bin_exp + 1022) as u64) << 52) + quot)
    } else {
        f64::from_bits(quot)
    }
}

/// Rounds a positive fixed-point integer `val / 2^frac_bits` to `f64` with the given tie rule.
pub(crate) fn round_fixed_point(val: &BigUint, frac_bits: usize, tie: TieBreak) -> f64 {
    if val.is_zero() {
        return 0.0;
    }
    #[expect(clippy::cast_possible_wrap, reason = "bit length fits easily in i64")]
    let bits = val.bit_len() as i64;
    #[expect(clippy::cast_possible_wrap, reason = "frac_bits fits easily in i64")]
    let exp = -(frac_bits as i64);
    let e = exp + bits - 1;
    if e >= 1024 {
        return f64::INFINITY;
    }
    if e < -1075 {
        return 0.0;
    }

    let shift = if e >= -1022 { bits - 53 } else { -1074 - exp };
    if shift <= 0 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "shift <= 0 implies val fits in 53 bits"
        )]
        let q = val.limbs().first().copied().unwrap_or(0) << (-shift) as u32;
        if e >= -1022 {
            #[expect(clippy::cast_sign_loss, reason = "e >= -1022")]
            return f64::from_bits((((e + 1022) as u64) << 52) + q);
        }
        return f64::from_bits(q);
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shift > 0"
    )]
    let shift_u = shift as usize;
    let q_big = val.shr_bits(shift_u);
    let mut q = q_big.limbs().first().copied().unwrap_or(0);

    // Compare the discarded `shift_u` bits against `1 << (shift_u - 1)`.
    let half_bit = shift_u - 1;
    let half_word = half_bit / 64;
    let half_in_word = half_bit % 64;
    let limbs = val.limbs();
    let bit_at_half = limbs
        .get(half_word)
        .is_some_and(|&w| ((w >> half_in_word) & 1) != 0);
    let lower_nonzero = if bit_at_half {
        let lower_in_word = limbs
            .get(half_word)
            .is_some_and(|&w| (w & ((1_u64 << half_in_word) - 1)) != 0);
        lower_in_word || limbs[..half_word.min(limbs.len())].iter().any(|&w| w != 0)
    } else {
        false
    };
    let cmp_half = if !bit_at_half {
        Ordering::Less
    } else if lower_nonzero {
        Ordering::Greater
    } else {
        Ordering::Equal
    };

    q += u64::from(tie.should_round_up(cmp_half, (q & 1) != 0));
    if e >= -1022 {
        if e == 1023 && q == (1_u64 << 53) {
            return f64::INFINITY;
        }
        #[expect(clippy::cast_sign_loss, reason = "e >= -1022")]
        f64::from_bits((((e + 1022) as u64) << 52) + q)
    } else {
        f64::from_bits(q)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn round_ratio_u128_handles_exact_midpoints_and_ties() {
        // 0.9771689497716894 * 219 / 214 == 1 - 2^-54 (exact midpoint, rounds to even 1.0).
        let x = 0.977_168_949_771_689_4_f64;
        assert_eq!(
            round_mul_div_u64(x, 219, 214, TieBreak::ToEven).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            round_mul_div_u64(x, 219, 214, TieBreak::Down).to_bits(),
            1.0_f64.to_bits() - 1
        );
        assert_eq!(
            round_mul_div_u64(x, 219, 214, TieBreak::Up).to_bits(),
            1.0_f64.to_bits()
        );
    }

    #[test]
    fn hommel_convex_ge_distinguishes_extreme_exponent_scales() {
        // y_a = 1.0 - 2^-52, y_b = 1.0, dx_a = 1, dx_b = 1, y_new = 1e-300:
        // (y_a - y_new) * 1 = 1 - 2^-52 - 1e-300 vs (y_b - y_a) * 1 = 2^-52 -> lhs >> rhs (true).
        // Now make (y_a - y_new) * 1 == (y_b - y_a) * 1 - 1e-300:
        // y_a = 0.5, y_b = 1.0, y_new = 1e-300, dx_a = 1, dx_b = 1:
        // lhs = (0.5 - 1e-300) * 1 < 0.5 * 1 = rhs -> must be false!
        assert!(!hommel_convex_ge(1e-300, 0.5, 1.0, 1, 1));
        assert!(hommel_convex_ge(0.0, 0.5, 1.0, 1, 1));
    }

    proptest! {
        #[test]
        fn round_ratio_u128_matches_round_big_ratio(
            p in 0.0_f64..=1.0_f64,
            num in 1_usize..=usize::MAX,
            den in 1_usize..=usize::MAX,
        ) {
            if p > 0.0 {
                let (m, e) = decompose_pos(p);
                let num128 = u128::from(m) * (num as u128);
                let got = round_ratio_u128(num128, den as u64, e, TieBreak::ToEven);
                let big = round_big_ratio(
                    &BigUint::from_u128(num128),
                    &BigUint::from_u64(den as u64),
                    e,
                    TieBreak::ToEven,
                );
                prop_assert_eq!(got.to_bits(), big.to_bits());
            }
        }
    }
}
