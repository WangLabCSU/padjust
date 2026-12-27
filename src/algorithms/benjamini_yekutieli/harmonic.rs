use alloc::vec::Vec;

use crate::algorithms::scan::clamp_one;
use crate::numeric::exact::round_big_ratio;
use crate::numeric::fma::fma;
use crate::numeric::rounding::decompose_pos;
use crate::numeric::scale::{is_large_usize, usize_to_f64};
use crate::numeric::{BigUint, RoundTarget, TwoFloat};

const DIRECT_SUM_LIMIT: usize = 64;

/// Exact 640-bit floor of the Euler–Mascheroni constant `gamma * 2^640` (LSB first).
const GAMMA_640: [u64; 10] = [
    0xdbe7_bf38_154b_36cf_u64,
    0x58de_b878_cc86_d733_u64,
    0xe43b_4673_d74b_afea_u64,
    0x1056_ae91_3213_5a08_u64,
    0xd064_9ccb_6210_57d1_u64,
    0x8e4b_59fa_03a9_f0ee_u64,
    0x0c03_df34_709a_ffbd_u64,
    0xa1ce_cc3a_f65c_c019_u64,
    0xd1be_3f81_0152_cb56_u64,
    0x93c4_67e3_7db0_c7a4_u64,
];

/// Precomputed harmonic scaling context `n * H_n` with its Ziv error margin
/// and exact fallback evaluator.
pub(super) struct Harmonic {
    n: usize,
    scale: TwoFloat,
    margin_factor: f64,
}

impl Harmonic {
    pub(super) fn new(n: usize) -> Self {
        if n <= DIRECT_SUM_LIMIT {
            Self {
                n,
                scale: SMALL_SCALE_TF[n],
                margin_factor: 64.0,
            }
        } else {
            let scale = if is_large_usize(n) {
                harmonic_asymptotic(n) * TwoFloat::from(n)
            } else {
                harmonic_asymptotic(n) * usize_to_f64::<false>(n)
            };
            // `scale` has relative error < 2^-101; margin `128 * EPSILON^2 = 2^-97`
            // strictly encloses both approximation and rounding error.
            Self {
                n,
                scale,
                margin_factor: 128.0,
            }
        }
    }

    #[inline]
    pub(super) fn scale(&self) -> TwoFloat {
        self.scale
    }

    #[inline]
    pub(super) fn margin_factor(&self) -> f64 {
        self.margin_factor
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exact<R: RoundTarget>(&self, p: f64, rank: usize) -> f64 {
        if self.n <= DIRECT_SUM_LIMIT {
            let (num, den) = SMALL_SCALE[self.n];
            by_small_exact::<R>(p, num, den, rank)
        } else {
            by_large_exact_ziv::<R>(p, self.n, rank)
        }
    }
}

#[cold]
#[inline(never)]
fn by_small_exact<R: RoundTarget>(p: f64, num: u128, den: u128, rank: usize) -> f64 {
    if p == 0.0 {
        return p;
    }
    let (m, e) = decompose_pos(p);
    let num_big = BigUint::from_u128(num).mul_u64(m);
    let den_big = BigUint::from_u128(den).mul_u64(rank as u64);
    clamp_one(round_big_ratio(&num_big, &den_big, e, R::TIE))
}

/// Exact reduced rational `(num, den)` for `n * H_n` (`1 <= n <= 64`).
/// Numerators fit in 90 bits and denominators in 82 bits.
const SMALL_SCALE: [(u128, u128); DIRECT_SUM_LIMIT + 1] = {
    const fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    let mut ratios = [(0_u128, 1_u128); DIRECT_SUM_LIMIT + 1];
    let mut num = 0_u128;
    let mut den = 1_u128;
    let mut k = 1_usize;
    while k <= DIRECT_SUM_LIMIT {
        let ku = k as u128;
        let g = gcd(den, ku);
        let step = ku / g;
        let next_num = num * step + den / g;
        let next_den = den * step;
        let g2 = gcd(next_num, next_den);
        num = next_num / g2;
        den = next_den / g2;

        let gk = gcd(ku, den);
        ratios[k] = (num * (ku / gk), den / gk);
        k += 1;
    }
    ratios
};

/// Precomputed `TwoFloat` values of `n * H_n` for `1 <= n <= 64` (~105-bit precision).
const SMALL_SCALE_TF: [TwoFloat; DIRECT_SUM_LIMIT + 1] = {
    const fn u128_to_two_float(value: u128) -> TwoFloat {
        const LOW_BITS: u32 = f64::MANTISSA_DIGITS - 1;
        const LOW_MASK: u128 = (1_u128 << LOW_BITS) - 1;
        const SCALE: f64 = (1_u64 << LOW_BITS) as f64;
        let hi = ((value >> LOW_BITS) as f64) * SCALE;
        let lo = (value & LOW_MASK) as f64;
        TwoFloat::new_add(hi, lo)
    }

    let mut out = [TwoFloat::ZERO; DIRECT_SUM_LIMIT + 1];
    let mut k = 1_usize;
    while k <= DIRECT_SUM_LIMIT {
        let (num, den) = SMALL_SCALE[k];
        out[k] = u128_to_two_float(num).div(u128_to_two_float(den));
        k += 1;
    }
    out
};

/// Fast ~106-bit Euler–Maclaurin approximation of `H_n` for `n > 64`,
/// keeping terms through `1 / n^16` (relative error `< 2^-103`).
fn harmonic_asymptotic(n: usize) -> TwoFloat {
    const GAMMA: TwoFloat = TwoFloat::new_add(0.577_215_664_901_532_9, -4.942_915_152_430_645e-18);
    const NEG_INV_12: TwoFloat = TwoFloat::new_div(-1.0, 12.0);
    const INV_120: TwoFloat = TwoFloat::new_div(1.0, 120.0);
    const NEG_INV_252: TwoFloat = TwoFloat::new_div(-1.0, 252.0);

    let x = TwoFloat::from(n);
    let inv = TwoFloat::ONE / x;
    let inv2 = inv * inv;
    let inv4 = inv2 * inv2;
    let inv6 = inv4 * inv2;
    let inv2_hi = inv2.hi();
    let first = 0.5 * inv;
    let second = inv2 * NEG_INV_12;
    let third = inv4 * INV_120;
    let fourth = inv6 * NEG_INV_252;
    let tail = fma(-inv2_hi, 3617.0 / 8160.0, 1.0 / 12.0)
        .and_then(|t| fma(-inv2_hi, t, 691.0 / 32_760.0))
        .and_then(|t| fma(-inv2_hi, t, 1.0 / 132.0))
        .and_then(|t| fma(-inv2_hi, t, 1.0 / 240.0))
        .unwrap_or(
            1.0 / 240.0
                - inv2_hi
                    * (1.0 / 132.0
                        - inv2_hi
                            * (691.0 / 32_760.0
                                - inv2_hi * (1.0 / 12.0 - inv2_hi * (3617.0 / 8160.0)))),
        );
    let rest = inv4.hi() * inv4.hi() * tail;
    x.ln() + GAMMA + (first + second + (third + fourth + rest))
}

/// Unbounded adaptive-precision Ziv evaluation of `min(1, (p * n * H_n) / rank)`
/// for `n >= 65`.
///
/// For `n >= 65`, the odd part of `denom(H_n)` strictly exceeds `n * 2^53`, so
/// `(p * n * H_n) / rank` is never a dyadic rational (and never an exact `f64`
/// or `f32` midpoint). Increasing precision until the rigorous enclosure
/// `[lo, hi]` collapses to one target float is therefore guaranteed to terminate.
#[cold]
#[inline(never)]
fn by_large_exact_ziv<R: RoundTarget>(p: f64, n: usize, rank: usize) -> f64 {
    if p == 0.0 {
        return p;
    }
    let (m, e) = decompose_pos(p);
    let num_factor = BigUint::from_u128(u128::from(m) * (n as u128));
    let den = BigUint::from_u64(rank as u64);

    let mut prec_bits = 256_usize;
    loop {
        let (h_lo, h_hi, frac_bits) = harmonic_interval(n, prec_bits);
        #[expect(
            clippy::cast_possible_wrap,
            clippy::cast_possible_truncation,
            reason = "frac_bits fits easily in i32"
        )]
        let exp = e - (frac_bits as i32);
        let lo = round_big_ratio(&num_factor.mul(&h_lo), &den, exp, R::TIE).min(1.0);
        let hi = round_big_ratio(&num_factor.mul(&h_hi), &den, exp, R::TIE).min(1.0);
        if let Some(val) = R::ziv_accept(lo, hi) {
            return val;
        }
        prec_bits *= 2;
    }
}

/// Computes a rigorous fixed-point enclosure `(lo, hi, frac_bits)` such that
/// `lo / 2^frac_bits <= H_n <= hi / 2^frac_bits` with width `<< 2^-prec_bits`.
fn harmonic_interval(n: usize, prec_bits: usize) -> (BigUint, BigUint, usize) {
    let frac_bits = prec_bits + 64;
    // Choose shift target `target >= 0.12 * (frac_bits + 16)` so the minimum
    // Euler–Maclaurin term `~ sqrt(1 / target) * e^(-2*pi*target) < 2^-(frac_bits + 16)`.
    let min_target = ((frac_bits + 16) * 12).div_ceil(100) as u64;
    let n_u64 = n as u64;
    let target = n_u64.max(min_target);

    // 1. ln(target)
    let (ln_val, ln_err) = ln_u64_fixed(target, frac_bits);
    // 2. Euler–Mascheroni constant gamma
    let (gamma_val, gamma_err) = gamma_fixed(frac_bits);
    // 3. 1 / (2 * target)
    let unit = BigUint::from_u64(1).shl_bits(frac_bits);
    let (half_inv, _) = unit.div_rem(&BigUint::from_u128(2 * u128::from(target)));
    let half_inv_err = 1_u64;

    let mut val = ln_val.add(&gamma_val).add(&half_inv);
    let base_err = u128::from(ln_err) + u128::from(gamma_err) + u128::from(half_inv_err);

    // 4. Euler–Maclaurin Bernoulli tail using streaming Knuth–Buckholtz tangent numbers:
    //    `|B_{2m}| / (2m) = T_m / (2^(2m) * (2^(2m) - 1))`.
    //    Computing T_m on demand avoids precomputing unused high-order terms and
    //    guarantees reaching the turning point at any `prec_bits`.
    //    The alternating remainder is strictly bounded by the first omitted term.
    let mut tangents = TangentIter::new();
    let target_sq = BigUint::from_u128(u128::from(target) * u128::from(target));
    let mut target_pow = target_sq.clone();
    let mut prev_term: Option<BigUint> = None;

    for m in 1_usize.. {
        let t_m = tangents.next_tangent();
        let two_m = 2 * m;
        // denom = 2^(2m) * (2^(2m) - 1) * target^(2m)
        let two_pow_minus_one = BigUint::from_u64(1)
            .shl_bits(two_m)
            .sub(&BigUint::from_u64(1));
        let denom = target_pow.mul(&two_pow_minus_one).shl_bits(two_m);
        let (term, _) = t_m.shl_bits(frac_bits).div_rem(&denom);

        if term.is_zero() || prev_term.as_ref().is_some_and(|p| term >= *p) {
            // Remainder is strictly bounded by `term + 1` ULPs of `2^-frac_bits`.
            let err = base_err + ((m - 1) as u128);
            let rem_bound = term.add(&BigUint::from_u64(1));
            let err_big = if let Some(rem_u64) = rem_bound.to_u64() {
                BigUint::from_u128(err + u128::from(rem_u64))
            } else {
                BigUint::from_u128(err).add(&rem_bound)
            };
            return finish_shifted_harmonic(val, err_big, n_u64, target, frac_bits);
        }

        if m % 2 == 1 {
            val = val.sub(&term);
        } else {
            val = val.add(&term);
        }
        prev_term = Some(term);
        target_pow = target_pow.mul(&target_sq);
    }
    unreachable!("Euler-Maclaurin terms strictly increase past m ~ pi * target")
}

fn finish_shifted_harmonic(
    mut val: BigUint,
    mut err: BigUint,
    n: u64,
    target: u64,
    frac_bits: usize,
) -> (BigUint, BigUint, usize) {
    if target > n {
        let unit = BigUint::from_u64(1).shl_bits(frac_bits);
        let mut shift_sum = BigUint::zero();
        for k in (n + 1)..=target {
            let (q, _) = unit.div_rem_u64(k);
            shift_sum = shift_sum.add(&q);
        }
        val = val.sub(&shift_sum);
        err = err.add(&BigUint::from_u64(target - n));
    }
    let lo = if val > err {
        val.sub(&err)
    } else {
        BigUint::zero()
    };
    let hi = val.add(&err);
    (lo, hi, frac_bits)
}

/// Streaming Knuth–Buckholtz (1967) tangent-number generator yielding `T_1, T_2, ...`
/// on demand in `O(m)` operations per step without precomputing unused terms.
struct TangentIter {
    col: Vec<BigUint>,
    j: usize,
}

impl TangentIter {
    fn new() -> Self {
        Self {
            col: Vec::new(),
            j: 0,
        }
    }

    fn next_tangent(&mut self) -> &BigUint {
        self.j += 1;
        let j = self.j;
        if j == 1 {
            self.col.push(BigUint::zero());
            self.col.push(BigUint::from_u64(1));
            return &self.col[1];
        }
        // Column recurrence of Knuth–Buckholtz:
        // `T[1][j] = (j - 1) * T[1][j - 1]`
        // `T[k][j] = (j - k) * T[k][j - 1] + (j - k + 2) * T[k - 1][j]` for `2 <= k < j`
        // `T[j][j] = 2 * T[j - 1][j]`
        self.col[1] = self.col[1].mul_u64((j - 1) as u64);
        for k in 2..j {
            let left = self.col[k].mul_u64((j - k) as u64);
            let right = self.col[k - 1].mul_u64((j - k + 2) as u64);
            self.col[k] = left.add(&right);
        }
        let diag = self.col[j - 1].shl_bits(1);
        self.col.push(diag);
        &self.col[j]
    }
}

/// Computes `ln(2) * 2^frac_bits` with rigorous error bound in ULPs of `2^-frac_bits`.
fn ln2_fixed(frac_bits: usize) -> (BigUint, u64) {
    let unit = BigUint::from_u64(1).shl_bits(frac_bits);
    let mut sum = BigUint::zero();
    let (mut pow, _) = unit.div_rem_u64(3);
    let mut k = 0_u64;
    while !pow.is_zero() {
        let (term, _) = pow.div_rem_u64(2 * k + 1);
        sum = sum.add(&term);
        let (next_pow, _) = pow.div_rem_u64(9);
        pow = next_pow;
        k += 1;
    }
    // Each power step loses < 1 (geometric sum <= 2), each division loses < 1,
    // and the omitted tail is < 2. Multiply by 2 for `2 * artanh(1/3)`.
    (sum.shl_bits(1), 6 * k + 8)
}

/// Computes `ln(n) * 2^frac_bits` for `n >= 1` with rigorous error bound.
fn ln_u64_fixed(n: u64, frac_bits: usize) -> (BigUint, u64) {
    let (ln2, ln2_err) = ln2_fixed(frac_bits);
    let k = u64::from(u64::BITS - 1 - n.leading_zeros());
    let p2 = 1_u64 << k;
    let base = ln2.mul_u64(k);
    let base_err = ln2_err.saturating_mul(k);
    if n == p2 {
        return (base, base_err);
    }

    // `t = (n - 2^k) / (n + 2^k) < 1/3`, so `t^2 < 1/9`.
    let num = BigUint::from_u64(n - p2).shl_bits(frac_bits);
    let den = BigUint::from_u128(u128::from(n) + u128::from(p2));
    let (t, _) = num.div_rem(&den);
    let t2 = t.mul(&t).shr_bits(frac_bits);

    let mut sum = BigUint::zero();
    let mut tp = t;
    let mut j = 0_u64;
    while !tp.is_zero() {
        let (term, _) = tp.div_rem_u64(2 * j + 1);
        sum = sum.add(&term);
        tp = tp.mul(&t2).shr_bits(frac_bits);
        j += 1;
    }
    // Error in `t^(2j+1)` stays <= 4 ULPs (`t^2 < 1/9`), plus 1 for dividing by `2j+1`.
    let series_err = 2 * (5 * j + 8);
    (
        base.add(&sum.shl_bits(1)),
        base_err.saturating_add(series_err),
    )
}

/// Computes `gamma * 2^frac_bits` with rigorous error bound in ULPs of `2^-frac_bits`.
fn gamma_fixed(frac_bits: usize) -> (BigUint, u64) {
    if frac_bits <= 640 {
        let g = BigUint::from_le_limbs(&GAMMA_640).shr_bits(640 - frac_bits);
        return (g, 2);
    }
    gamma_brent_mcmillan(frac_bits)
}

/// Computes Euler–Mascheroni `gamma` to arbitrary precision `frac_bits` via
/// Brent–McMillan's Bessel algorithm (all-positive recurrence).
fn gamma_brent_mcmillan(frac_bits: usize) -> (BigUint, u64) {
    let f2 = frac_bits + 64;
    // Choose `param >= (frac_bits + 16) * ln(2) / 4 + 4` so `pi * e^(-4*param) < 2^-(frac_bits + 16)`.
    let param = (((frac_bits + 16) * 18).div_ceil(100) + 4) as u64;
    let param_sq = BigUint::from_u128(u128::from(param) * u128::from(param));

    let unit = BigUint::from_u64(1).shl_bits(f2);
    let mut b_term = unit.clone();
    let mut c_term = BigUint::zero();
    let mut denom_sum = unit;
    let mut numer_sum = BigUint::zero();
    let mut step = 1_u64;

    while !b_term.is_zero() || !c_term.is_zero() {
        let step_sq = BigUint::from_u128(u128::from(step) * u128::from(step));
        let (next_b, _) = b_term.mul(&param_sq).div_rem(&step_sq);
        let (scaled_c, _) = c_term.mul(&param_sq).div_rem(&step_sq);
        let (b_over_step, _) = next_b.div_rem_u64(step);
        let next_c = scaled_c.add(&b_over_step);

        denom_sum = denom_sum.add(&next_b);
        numer_sum = numer_sum.add(&next_c);
        b_term = next_b;
        c_term = next_c;
        step += 1;
    }

    let (ratio, _) = numer_sum.shl_bits(f2).div_rem(&denom_sum);
    let (ln_param, _) = ln_u64_fixed(param, f2);
    let gamma_out = ratio.sub(&ln_param).shr_bits(64);
    (gamma_out, 8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::RoundF64;
    use crate::numeric::exact::round_fixed_point;
    use crate::numeric::rounding::TieBreak;
    use crate::numeric::scale::scale_two_float_ziv;

    #[test]
    fn harmonic_asymptotic_matches_high_precision_values() {
        for (n, expected) in [
            (65, 4.759_275_519_090_385_f64),
            (116, 5.335_110_007_857_328),
            (703, 7.133_283_625_645_956),
            (1041, 7.525_632_964_014_845),
            (1085, 7.567_011_689_581_245),
            (1260, 7.716_479_437_753_754),
            (15_024, 10.194_653_146_065_585),
        ] {
            assert_eq!(
                harmonic_asymptotic(n).hi().to_bits(),
                expected.to_bits(),
                "n={n}"
            );
        }
    }

    #[test]
    fn harmonic_interval_matches_exact_small_ratio_at_boundary() {
        // Check `harmonic_interval` at n = 64 (requiring shift when prec > 512) and n = 65.
        let (num64, den64) = SMALL_SCALE[64];
        let exact_h64 = round_big_ratio(
            &BigUint::from_u128(num64),
            &BigUint::from_u128(den64).mul_u64(64),
            0,
            TieBreak::ToEven,
        );
        for prec in [256, 600] {
            let (lo, hi, frac) = harmonic_interval(64, prec);
            let lo_f = round_fixed_point(&lo, frac, TieBreak::ToEven);
            let hi_f = round_fixed_point(&hi, frac, TieBreak::ToEven);
            assert_eq!(lo_f.to_bits(), exact_h64.to_bits(), "prec={prec}");
            assert_eq!(hi_f.to_bits(), exact_h64.to_bits(), "prec={prec}");
        }

        // Verify interval width remains strictly `<< 2^-prec_bits` at high precision
        // where a fixed `m_cap` previously truncated the Euler–Maclaurin tail early.
        let (lo, hi, frac) = harmonic_interval(5000, 2048);
        let width = hi.sub(&lo);
        let max_width = BigUint::from_u64(1).shl_bits(frac - 2048);
        assert!(width < max_width, "width exceeded 2^-2048 at n=5000");
    }

    #[test]
    fn brent_mcmillan_matches_precomputed_gamma_640() {
        let (computed, err) = gamma_brent_mcmillan(640);
        let table = BigUint::from_le_limbs(&GAMMA_640);
        let diff = if computed >= table {
            computed.sub(&table)
        } else {
            table.sub(&computed)
        };
        assert!(diff <= BigUint::from_u64(err), "diff={diff:?}, err={err}");
    }

    #[test]
    fn by_large_exact_ziv_matches_fast_path_and_resolves_midpoints() {
        for &(n, p, rank) in &[
            (65_usize, 0.001_f64, 1_usize),
            (65, 0.01, 1),
            (1000, 1e-5, 1),
            (15_024, 1e-6, 7),
        ] {
            let got = by_large_exact_ziv::<RoundF64>(p, n, rank);
            let fast = scale_two_float_ziv::<RoundF64>(
                p,
                harmonic_asymptotic(n) * TwoFloat::from(n),
                TwoFloat::from(rank as f64),
                128.0,
            )
            .expect("not near midpoint")
            .min(1.0);
            assert_eq!(got.to_bits(), fast.to_bits());
        }
    }
}
