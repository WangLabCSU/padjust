use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Arbitrary-precision non-negative integer stored in little-endian `u64` limbs
/// with no trailing zero limbs (`0` is represented by an empty `Vec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    #[inline]
    pub(crate) const fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    #[inline]
    pub(crate) fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    #[inline]
    pub(crate) fn from_u128(v: u128) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
            let lo = v as u64;
            let hi = (v >> 64) as u64;
            if hi == 0 {
                Self { limbs: vec![lo] }
            } else {
                Self {
                    limbs: vec![lo, hi],
                }
            }
        }
    }

    #[inline]
    pub(crate) fn from_limbs(mut limbs: Vec<u64>) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        Self { limbs }
    }

    #[inline]
    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub(crate) fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    #[inline]
    pub(crate) fn bit_len(&self) -> usize {
        let Some(&top) = self.limbs.last() else {
            return 0;
        };
        (self.limbs.len() - 1) * 64 + (u64::BITS - top.leading_zeros()) as usize
    }

    #[inline]
    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub(crate) fn shl_bits(&self, shift: usize) -> Self {
        if self.is_zero() || shift == 0 {
            return self.clone();
        }
        let word_shift = shift / 64;
        #[expect(clippy::cast_possible_truncation, reason = "shift % 64 is in 0..64")]
        let bit_shift = (shift % 64) as u32;
        let mut out = vec![0_u64; self.limbs.len() + word_shift + usize::from(bit_shift != 0)];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0_u64;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        Self::from_limbs(out)
    }

    pub(crate) fn shr_bits(&self, shift: usize) -> Self {
        if self.is_zero() || shift == 0 {
            return self.clone();
        }
        let word_shift = shift / 64;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        #[expect(clippy::cast_possible_truncation, reason = "shift % 64 is in 0..64")]
        let bit_shift = (shift % 64) as u32;
        let new_len = self.limbs.len() - word_shift;
        let mut out = vec![0_u64; new_len];
        if bit_shift == 0 {
            out.copy_from_slice(&self.limbs[word_shift..]);
        } else {
            for (i, slot) in out.iter_mut().enumerate() {
                let lo = self.limbs[word_shift + i] >> bit_shift;
                let hi = if word_shift + i + 1 < self.limbs.len() {
                    self.limbs[word_shift + i + 1] << (64 - bit_shift)
                } else {
                    0
                };
                *slot = lo | hi;
            }
        }
        Self::from_limbs(out)
    }

    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let max_len = self.limbs.len().max(rhs.limbs.len());
        let mut out = Vec::with_capacity(max_len + 1);
        let mut carry = 0_u128;
        for i in 0..max_len {
            let a = u128::from(*self.limbs.get(i).unwrap_or(&0));
            let b = u128::from(*rhs.limbs.get(i).unwrap_or(&0));
            let sum = a + b + carry;
            #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            #[expect(clippy::cast_possible_truncation, reason = "carry is 1")]
            out.push(carry as u64);
        }
        Self::from_limbs(out)
    }

    /// Computes `self - rhs`, requiring `self >= rhs`.
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        debug_assert!(self >= rhs, "BigUint::sub underflow");
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0_u64;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i];
            let b = *rhs.limbs.get(i).unwrap_or(&0);
            let (d1, b1) = a.overflowing_sub(b);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out.push(d2);
            borrow = u64::from(b1 || b2);
        }
        debug_assert_eq!(borrow, 0, "BigUint::sub final borrow");
        Self::from_limbs(out)
    }

    pub(crate) fn mul_u64(&self, rhs: u64) -> Self {
        if self.is_zero() || rhs == 0 {
            return Self::zero();
        }
        if rhs == 1 {
            return self.clone();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0_u128;
        let r = u128::from(rhs);
        for &w in &self.limbs {
            let prod = u128::from(w) * r + carry;
            #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
            out.push(prod as u64);
            carry = prod >> 64;
        }
        if carry != 0 {
            #[expect(clippy::cast_possible_truncation, reason = "carry fits in u64")]
            out.push(carry as u64);
        }
        Self { limbs: out }
    }

    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0_u64; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u128;
            let a128 = u128::from(a);
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let sum = a128 * u128::from(b) + u128::from(out[i + j]) + carry;
                #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
                {
                    out[i + j] = sum as u64;
                }
                carry = sum >> 64;
            }
            #[expect(clippy::cast_possible_truncation, reason = "carry fits in u64")]
            {
                out[i + rhs.limbs.len()] = carry as u64;
            }
        }
        Self::from_limbs(out)
    }

    pub(crate) fn div_rem_u64(&self, rhs: u64) -> (Self, u64) {
        debug_assert!(rhs > 0, "division by zero");
        if self.is_zero() {
            return (Self::zero(), 0);
        }
        let mut q = vec![0_u64; self.limbs.len()];
        let mut rem = 0_u128;
        let d = u128::from(rhs);
        for i in (0..self.limbs.len()).rev() {
            let cur = (rem << 64) | u128::from(self.limbs[i]);
            #[expect(clippy::cast_possible_truncation, reason = "rem < d so cur / d < 2^64")]
            {
                q[i] = (cur / d) as u64;
            }
            rem = cur % d;
        }
        #[expect(clippy::cast_possible_truncation, reason = "rem < rhs fits in u64")]
        (Self::from_limbs(q), rem as u64)
    }

    /// Knuth Algorithm D (base `2^64`) returning `(quotient, remainder)`.
    pub(crate) fn div_rem(&self, rhs: &Self) -> (Self, Self) {
        debug_assert!(!rhs.is_zero(), "division by zero");
        match self.cmp(rhs) {
            Ordering::Less => return (Self::zero(), self.clone()),
            Ordering::Equal => return (Self::from_u64(1), Self::zero()),
            Ordering::Greater => {}
        }
        if rhs.limbs.len() == 1 {
            let (q, r) = self.div_rem_u64(rhs.limbs[0]);
            return (q, Self::from_u64(r));
        }

        let n = rhs.limbs.len();
        let m = self.limbs.len() - n;
        let shift = rhs.limbs[n - 1].leading_zeros() as usize;

        let vn = rhs.shl_bits(shift).limbs;
        let mut un = self.shl_bits(shift).limbs;
        un.resize(m + n + 1, 0);

        let v1 = u128::from(vn[n - 1]);
        let v2 = u128::from(vn[n - 2]);
        let mut q = vec![0_u64; m + 1];

        for j in (0..=m).rev() {
            let num = (u128::from(un[j + n]) << 64) | u128::from(un[j + n - 1]);
            let mut qhat = num / v1;
            let mut rhat = num % v1;
            if qhat > u128::from(u64::MAX) {
                qhat = u128::from(u64::MAX);
                rhat = num - qhat * v1;
            }
            while rhat < (1_u128 << 64) && qhat * v2 > ((rhat << 64) | u128::from(un[j + n - 2])) {
                qhat -= 1;
                rhat += v1;
            }

            let mut borrow = 0_u128;
            for i in 0..n {
                let sub = qhat * u128::from(vn[i]) + borrow;
                #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
                let lo = sub as u64;
                let hi = sub >> 64;
                let (diff, b) = un[j + i].overflowing_sub(lo);
                un[j + i] = diff;
                borrow = hi + u128::from(b);
            }
            #[expect(clippy::cast_possible_truncation, reason = "final borrow fits in u64")]
            let (diff, underflow) = un[j + n].overflowing_sub(borrow as u64);
            un[j + n] = diff;

            if underflow {
                qhat -= 1;
                let mut carry = 0_u128;
                for i in 0..n {
                    let sum = u128::from(un[j + i]) + u128::from(vn[i]) + carry;
                    #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
                    {
                        un[j + i] = sum as u64;
                    }
                    carry = sum >> 64;
                }
                #[expect(clippy::cast_possible_truncation, reason = "carry is 0 or 1")]
                {
                    un[j + n] = un[j + n].wrapping_add(carry as u64);
                }
            }
            #[expect(clippy::cast_possible_truncation, reason = "qhat <= u64::MAX")]
            {
                q[j] = qhat as u64;
            }
        }

        un.truncate(n);
        let rem = Self::from_limbs(un).shr_bits(shift);
        let mut quot = Self { limbs: q };
        quot.normalize();
        (quot, rem)
    }

    /// Compares `self` against `rhs * 2^shift` for signed `shift`.
    pub(crate) fn cmp_shifted(&self, rhs: &Self, shift: i64) -> Ordering {
        if shift >= 0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "shift is non-negative and bounded by bit lengths"
            )]
            self.cmp(&rhs.shl_bits(shift as usize))
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "-shift is positive and bounded by bit lengths"
            )]
            self.shl_bits((-shift) as usize).cmp(rhs)
        }
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs.len().cmp(&other.limbs.len()).then_with(|| {
            for (a, b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
                match a.cmp(b) {
                    Ordering::Equal => {}
                    ord => return ord,
                }
            }
            Ordering::Equal
        })
    }
}

impl PartialOrd for BigUint {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn biguint_div_rem_handles_knuth_edge_cases() {
        // Trigger qhat == 2^64 and Knuth's add-back step.
        let divisor = BigUint::from_limbs(vec![u64::MAX, 1_u64 << 63]);
        let dividend = BigUint::from_limbs(vec![0, u64::MAX - 1, 1_u64 << 63]);
        let (q, r) = dividend.div_rem(&divisor);
        assert_eq!(q.mul(&divisor).add(&r), dividend);
        assert!(r < divisor);

        // Another add-back trigger: v = [1, u64::MAX, 1<<63], u = [0, 0, u64::MAX - 1, 1<<63].
        let v = BigUint::from_limbs(vec![1, u64::MAX, 1_u64 << 63]);
        let u = BigUint::from_limbs(vec![0, 0, u64::MAX - 1, 1_u64 << 63]);
        let (q2, r2) = u.div_rem(&v);
        assert_eq!(q2.mul(&v).add(&r2), u);
        assert!(r2 < v);
    }

    proptest! {
        #[test]
        fn biguint_div_rem_satisfies_euclidean_identity(
            a_limbs in prop::collection::vec(any::<u64>(), 0..=8),
            b_limbs in prop::collection::vec(any::<u64>(), 1..=5),
        ) {
            let a = BigUint::from_limbs(a_limbs);
            let mut b = BigUint::from_limbs(b_limbs);
            if b.is_zero() {
                b = BigUint::from_u64(1);
            }
            let (q, r) = a.div_rem(&b);
            prop_assert!(r < b);
            prop_assert_eq!(q.mul(&b).add(&r), a);
        }
    }
}
