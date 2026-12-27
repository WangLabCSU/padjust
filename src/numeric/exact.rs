use core::cmp::Ordering;

use super::big_uint::BigUint;
use super::rounding::{TieBreak, bit_len_u64, bit_len_u128, decompose_pos, encode_raw_floor};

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
            return f64::from_bits(tie.apply(
                encode_raw_floor(i64::from(e), q),
                false,
                Ordering::Less,
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "sig >> (bits - 53) has exactly 53 bits"
        )]
        let q = (sig >> shift) as u64;
        let rem = sig & ((1_u128 << shift) - 1);
        let half = 1_u128 << (shift - 1);
        return f64::from_bits(tie.apply(
            encode_raw_floor(i64::from(e), q),
            rem != 0,
            rem.cmp(&half),
        ));
    }

    // Subnormal / underflow range: result in units of 2^-1074.
    let shift = -1074 - exp;
    if shift <= 0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "subnormal result has at most 52 bits"
        )]
        let q = (sig as u64) << (-shift);
        return f64::from_bits(tie.apply(q, false, Ordering::Less));
    }
    if shift > 128 {
        return tie.underflow_pos();
    }
    if shift == 128 {
        let half = 1_u128 << 127;
        return f64::from_bits(tie.apply(0, true, sig.cmp(&half)));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "e < -1022 implies sig >> (-1074 - exp) < 2^52"
    )]
    let q = (sig >> shift) as u64;
    let rem = sig & ((1_u128 << shift) - 1);
    let half = 1_u128 << (shift - 1);
    f64::from_bits(tie.apply(q, rem != 0, rem.cmp(&half)))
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
        return tie.underflow_pos();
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
    let quot = (n_s / d_s) as u64;
    let rem = n_s % d_s;
    let raw = encode_raw_floor(i64::from(bin_exp), quot);
    f64::from_bits(tie.apply(raw, rem != 0, rem.cmp(&(d_s - rem))))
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
        return tie.underflow_pos();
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

    let quot = q_big.low_u64();
    let cmp_half = rem.shl_bits(1).cmp(&d_eff);
    let raw = encode_raw_floor(bin_exp, quot);
    f64::from_bits(tie.apply(raw, !rem.is_zero(), cmp_half))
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
        return tie.underflow_pos();
    }

    let shift = if e >= -1022 { bits - 53 } else { -1074 - exp };
    if shift <= 0 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "shift <= 0 implies val fits in 53 bits"
        )]
        let q = val.low_u64() << (-shift) as u32;
        return f64::from_bits(tie.apply(encode_raw_floor(e, q), false, Ordering::Less));
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shift > 0"
    )]
    let shift_u = shift as usize;
    let q = val.shr_bits(shift_u).low_u64();
    let (rem_nonzero, cmp_half) = val.cmp_low_bits_half(shift_u);

    let raw = encode_raw_floor(e, q);
    f64::from_bits(tie.apply(raw, rem_nonzero, cmp_half))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_big_ratio_handles_exact_midpoints_and_ties() {
        // 0.9771689497716894 * 219 / 214 == 1 - 2^-54 (exact midpoint, rounds to even 1.0).
        let (m, e) = decompose_pos(0.977_168_949_771_689_4_f64);
        let num = BigUint::from_u128(u128::from(m) * 219);
        let den = BigUint::from_u64(214);
        assert_eq!(
            round_big_ratio(&num, &den, e, TieBreak::ToEven).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            round_big_ratio(&num, &den, e, TieBreak::ToEvenDown).to_bits(),
            1.0_f64.to_bits() - 1
        );
        assert_eq!(
            round_big_ratio(&num, &den, e, TieBreak::ToEvenUp).to_bits(),
            1.0_f64.to_bits()
        );
    }

    #[test]
    fn round_u128_pow2_to_odd_breaks_normal_f32_midpoints() {
        // Exact f32 midpoint `0.5 + 2^-25` (even f32 neighbor below = 0.5, odd above = 0.5 + 2^-24).
        let mid_bits = (0.5_f64 + f64::from_bits(((1023 - 25) as u64) << 52)).to_bits();
        let exact_sig = ((1_u128 << 24) + 1) << 31;
        assert_eq!(
            round_u128_pow2(exact_sig, -56, TieBreak::ToOdd).to_bits(),
            mid_bits
        );
        assert_eq!(
            round_u128_pow2(exact_sig, -56, TieBreak::ToOddUp).to_bits(),
            mid_bits + 1
        );
        assert_eq!(
            round_u128_pow2(exact_sig, -56, TieBreak::ToOddDown).to_bits(),
            mid_bits - 1
        );
        // `mid + 2^-56` (within 0.5 ulp_f64 of `mid`): ToOdd rounds UP to `mid + 1`,
        // so `as f32` rounds UP to odd `0x3f00_0001`.
        let above = round_u128_pow2(exact_sig + 1, -56, TieBreak::ToOdd);
        assert_eq!(above.to_bits(), mid_bits + 1);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "verify single rounding to f32"
        )]
        let above_f32 = above as f32;
        assert_eq!(above_f32.to_bits(), 0x3f00_0001);
    }

    #[test]
    fn round_u128_pow2_to_odd_breaks_subnormal_f32_midpoints() {
        // Smallest f32 subnormal midpoint `2^-150`: `2^-150 + 2^-205` rounds UP to `f32::from_bits(1)`.
        let sub_above = round_u128_pow2((1_u128 << 55) + 1, -205, TieBreak::ToOdd);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "verify subnormal f32 single rounding"
        )]
        let sub_f32 = sub_above as f32;
        assert_eq!(sub_f32.to_bits(), 1);

        // `2^-150` exact rounds to even `0.0_f32`.
        let sub_exact = round_u128_pow2(1_u128 << 55, -205, TieBreak::ToOdd);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "verify subnormal f32 midpoint tie"
        )]
        let sub_exact_f32 = sub_exact as f32;
        assert_eq!(sub_exact_f32.to_bits(), 0);
    }

    #[test]
    fn round_fixed_point_to_odd_breaks_f32_midpoint() {
        let mid_bits = (0.5_f64 + f64::from_bits(((1023 - 25) as u64) << 52)).to_bits();
        let fp = BigUint::from_u128(((1_u128 << 24) + 1) << 39).add(&BigUint::from_u64(1));
        assert_eq!(
            round_fixed_point(&fp, 64, TieBreak::ToOdd).to_bits(),
            mid_bits + 1
        );
    }
}
