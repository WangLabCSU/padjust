use alloc::vec;
use alloc::vec::Vec;

use crate::big_uint::BigUint;
use crate::exact::{TieBreak, decompose_pos, round_fixed_point, round_mul_usize};
use crate::fma::fma;
use crate::two_float::TwoFloat;
use crate::utils::{apply_unsorted_iter, apply_unsorted_slice};
use crate::{Error, Float};

use super::NORMAL_SAFE;

// Since `(1 - p)^exp <= e^(-p * exp)` and `e^(-37.5) < 2^-54 = 0.5 * ulp(1.0-)`,
// any input with `p * exp > 37.5` rounds to `1.0` in `f64`.
const SATURATE: f64 = 37.5;

/// `ln(2) / 64` split so `LN2_OVER_64_HI` has 16 trailing zero mantissa bits,
/// making `k * LN2_OVER_64_HI` bit-exact for all `|k| < 65536`.
const LN2_OVER_64_HI: f64 = 0.010_830_424_696_223_417;
const LN2_OVER_64_LO: f64 = 2.572_804_622_327_669e-14;

/// Exact 106-bit `(hi, lo)` values of `2^(j / 64)` for `j = 0..64`.
const EXP2_TABLE: [(f64, f64); 64] = [
    (1.0, 0.0),
    (1.010_889_286_051_700_5, -1.523_477_860_336_857_7e-17),
    (1.021_897_148_654_116_6, 5.109_225_028_973_444e-17),
    (1.033_024_879_021_228_4, 7.600_838_874_027_088e-18),
    (1.044_273_782_427_413_8, 8.551_889_705_537_965e-17),
    (1.055_645_178_360_557_2, 1.759_325_738_772_092e-18),
    (1.067_140_400_676_823_7, -7.899_853_966_841_582e-17),
    (1.078_760_797_757_119_9, -6.656_660_436_056_593e-17),
    (1.090_507_732_665_257_7, -3.046_782_079_812_471e-17),
    (1.102_382_583_307_841, 5.266_036_871_570_694_4e-17),
    (1.114_386_742_595_892_4, 1.041_027_845_684_557_1e-16),
    (1.126_521_618_608_241_8, 5.165_856_758_795_457e-17),
    (1.138_788_634_756_691_6, 8.912_812_676_025_408e-17),
    (1.151_189_229_952_982_7, 3.250_710_218_863_827e-17),
    (1.163_724_858_777_577_5, 3.829_204_836_924_093_5e-17),
    (1.176_396_991_650_281_2, 5.554_203_254_218_079e-17),
    (1.189_207_115_002_721, 3.982_015_231_465_646e-17),
    (1.202_156_731_452_703, 6.644_981_499_252_301e-17),
    (1.215_247_359_980_469, -7.712_630_692_681_488e-17),
    (1.228_480_536_106_87, -1.898_781_631_302_53e-17),
    (1.241_857_812_073_484, 4.658_027_591_836_937e-17),
    (1.255_380_757_024_691, -6.711_389_821_296_878_4e-18),
    (1.269_050_957_191_733_2, 2.667_932_131_342_186e-18),
    (1.282_870_016_078_778_3, 1.713_594_918_243_561e-17),
    (1.296_839_554_651_009_6, 2.538_250_279_488_831_5e-17),
    (1.310_961_211_524_764_4, -7.181_536_135_519_454e-17),
    (1.325_236_643_159_741_3, -2.858_731_210_038_861_4e-17),
    (1.339_667_524_053_303, 8.927_282_594_831_732e-17),
    (1.354_255_546_936_892_7, 7.700_948_379_802_99e-17),
    (1.369_002_422_974_590_5, 9.593_797_919_118_849e-17),
    (1.383_909_881_963_832, -6.770_511_658_794_786e-17),
    (1.398_979_672_538_311_2, -9.614_213_209_051_323e-17),
    (core::f64::consts::SQRT_2, -9.667_293_313_452_913e-17),
    (1.429_613_338_391_97, -1.203_164_248_905_365_5e-17),
    (1.445_180_806_977_046_7, -3.023_758_134_993_987_3e-17),
    (1.460_917_794_180_647, -5.600_377_186_075_216e-17),
    (1.476_826_145_939_499_3, -3.483_994_556_892_796e-17),
    (1.492_907_728_291_264_8, 1.419_292_015_428_403_6e-17),
    (1.509_164_427_593_422_8, -1.016_455_327_754_295e-16),
    (1.525_598_150_744_538_4, -1.102_494_171_234_256_1e-16),
    (1.542_210_825_407_940_7, 7.949_834_809_697_621e-17),
    (1.559_004_400_237_837, 3.781_207_053_357_527_5e-17),
    (1.575_980_845_107_886_5, -1.013_691_647_127_830_4e-17),
    (1.593_142_151_342_267, -1.009_440_654_231_196_4e-16),
    (1.610_490_331_949_254_3, 2.470_719_256_979_788_8e-17),
    (1.628_027_421_857_347_8, -6.712_955_084_707_084e-17),
    (1.645_755_478_153_965, -1.012_567_991_367_477_3e-16),
    (1.663_676_580_326_736_4, 5.890_992_696_713_1e-17),
    (1.681_792_830_507_429, 8.199_010_020_581_497e-17),
    (1.700_106_353_718_523_5, -8.023_719_370_397_7e-18),
    (1.718_619_298_122_478, -1.851_380_418_263_111e-17),
    (1.737_333_835_273_706_2, 3.164_389_299_292_957e-17),
    (1.756_252_160_373_299_5, 2.960_140_695_448_873e-17),
    (1.775_376_492_526_521_2, 6.429_731_796_556_572e-17),
    (1.794_709_075_003_107_2, 1.822_745_842_791_208_7e-17),
    (1.814_252_175_500_398_9, -9.969_531_538_920_349e-17),
    (1.834_008_086_409_342_4, 3.283_107_224_245_627e-17),
    (1.853_979_125_083_385_5, 9.761_887_490_727_594e-17),
    (1.874_167_634_110_3, -6.122_763_413_004_143e-17),
    (1.894_575_981_586_965_6, 3.403_403_535_216_529_7e-17),
    (1.915_206_561_397_147_4, -1.061_994_605_619_596_3e-16),
    (1.936_061_793_492_294_3, 1.033_238_596_067_632_6e-16),
    (1.957_144_124_175_400_2, 8.960_767_791_036_668e-17),
    (1.978_456_026_387_951, 4.038_875_310_927_816_7e-17),
];

pub(crate) fn sidak<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_unsorted_slice(p, explicit_n, |p, n, _| {
        let saturate_p = saturate_threshold(n);
        for x in p.iter_mut() {
            sidak_scale_element(x, n, saturate_p);
        }
    })
}

pub(crate) fn sidak_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        let saturate_p = saturate_threshold(n);
        for slot in slots {
            sidak_scale_element(*slot, n, saturate_p);
        }
    })
}

#[inline]
fn saturate_threshold(n: usize) -> f64 {
    (SATURATE / (n as f64)) * (1.0 + 4.0 * f64::EPSILON)
}

#[inline]
fn sidak_scale_element<T: Float>(p: &mut T, n: usize, saturate_p: f64) {
    let value: f64 = (*p).into();
    if value > saturate_p {
        *p = T::ONE;
    } else if value > 0.0 {
        *p = T::from_f64(sidak_scale(value, n));
    }
}

/// Exact IEEE 754 rounding of `1 - (1 - p)^exp` for `p` in `[0.0, 1.0]` and
/// integer `exp >= 1`.
///
/// Uses a fast `(1 - p)^exp` double-double path when `p * exp >= 0.01` and
/// `exp <= 2^24` (pre-splitting `1 - p` once and using `FastTwoSum`), a
/// cancellation-free `1 - (1 - p)^e` loop for smaller `p` or larger `exp`, a
/// tiny-product shortcut, and an unbounded adaptive-precision Ziv fallback.
pub(super) fn sidak_scale(p: f64, exp: usize) -> f64 {
    if p == 0.0 || exp <= 1 {
        return p;
    }
    // Bypass subnormal FP multiplication completely: for subnormal `p < 2^-1022`
    // and `exp <= 2^53`, `p * exp^2 < 2^-916 << 2^-55`, so `sidak_tiny` is exact.
    if p < f64::MIN_POSITIVE && (exp as u128) <= (1_u128 << f64::MANTISSA_DIGITS) {
        return sidak_tiny(p, exp);
    }
    let exp_f = exp as f64;
    let product = p * exp_f;
    if p >= 1.0 || product > SATURATE {
        return 1.0;
    }

    // Fast path for moderate-to-large `p * exp` (`>= 0.01`):
    // - For `p <= 2^-7` and `exp <= 2^53`, evaluate `1 - exp(exp * ln(1 - p))`
    //   via a 64-entry `2^(j/64)` table (~15 ns vs ~120 ns binary exponentiation).
    // - Otherwise, fall back to `sidak_pow_complement` (`exp <= 2^24`).
    if product >= 0.01 {
        if p <= 0.007_812_5 && (exp as u128) <= (1_u128 << f64::MANTISSA_DIGITS) {
            if let Some(val) = sidak_exp_table(p, exp_f) {
                return val;
            }
        }
        if exp <= (1 << 24) {
            return sidak_pow_complement(p, exp, exp_f);
        }
    }

    // When `p * exp^2 < 2^-55`, `0 < exp * p - (1 - (1 - p)^exp) < (exp * p)^2 / 2`
    // is strictly smaller than the minimum nonzero distance of `exp * p` to any
    // `f64` midpoint, so rounding `exp * p` with ties broken downward is exact.
    if product * exp_f < f64::EPSILON / 8.0 {
        return sidak_tiny(p, exp);
    }

    // Fast alternating binomial series for `product < 0.01` (`exp >= 9`, `exp <= 2^53`).
    if (NORMAL_SAFE..0.01).contains(&product)
        && exp >= 9
        && (exp as u128) <= (1_u128 << f64::MANTISSA_DIGITS)
    {
        if let Some(val) = sidak_taylor_small(p, exp_f, product) {
            return val;
        }
    }

    sidak_direct_loop(p, exp)
}

/// Fast table-driven evaluation of `1 - (1 - p)^exp = 1 - exp(exp * ln(1 - p))`
/// for `0 < p <= 2^-7`, `0.01 <= p * exp <= 37.5`, `exp <= 2^53`.
/// Returns `None` if the Ziv enclosure cannot certify exact rounding.
#[inline]
fn sidak_exp_table(p: f64, exp_f: f64) -> Option<f64> {
    const INV_LN2_64: f64 = 64.0 / core::f64::consts::LN_2;
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    const ERR_Z_SCALE: f64 = f64::from_bits(((1023 - 63) as u64) << 52);
    const ERR_EXP_SCALE: f64 = f64::from_bits(((1023 - 69) as u64) << 52);

    // 1. `-ln(1 - p) = p + p^2/2 + p^3/3 + ... + p^10/10` (relative error < 2^-65).
    let p2 = TwoFloat::new_mul_with_fma(p, p);
    let head = TwoFloat::fast_add(p, 0.5 * p2.hi());
    let tail = (p * p2.hi())
        * (1.0 / 3.0
            + p * (0.25
                + p * (0.2
                    + p * (1.0 / 6.0
                        + p * (1.0 / 7.0 + p * (0.125 + p * (1.0 / 9.0 + p * 0.1)))))));
    let neg_ln = TwoFloat::fast_add(head.hi(), head.lo() + (0.5 * p2.lo() + tail));

    // 2. `mag = -exp * ln(1 - p) in [0.01, 37.7]`.
    let mag_hi = TwoFloat::new_mul_with_fma(exp_f, neg_ln.hi());
    let mag = TwoFloat::fast_add(mag_hi.hi(), mag_hi.lo() + exp_f * neg_ln.lo());
    let arg = -mag;

    // 3. Range reduction: `arg = step * (ln(2)/64) + rem`, `|rem| <= ln(2)/128`.
    let step_f = (arg.hi() * INV_LN2_64 + MAGIC) - MAGIC;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "arg is in [-38, 0], so |step| < 3600 fits in i32"
    )]
    let step = step_f as i32;
    let hi_sub = TwoFloat::new_sub(arg.hi(), step_f * LN2_OVER_64_HI);
    let rem = TwoFloat::fast_add(
        hi_sub.hi(),
        hi_sub.lo() + (arg.lo() - step_f * LN2_OVER_64_LO),
    );

    // 4. Degree-7 `expm1(rem)` with `rem^2/2` in `TwoFloat` (absolute error < 2^-72).
    let rem_hi = rem.hi();
    let rem2 = TwoFloat::new_mul_with_fma(rem_hi, rem_hi);
    let poly_rest = (rem_hi * rem2.hi())
        * (1.0 / 6.0
            + rem_hi
                * (1.0 / 24.0
                    + rem_hi * (1.0 / 120.0 + rem_hi * (1.0 / 720.0 + rem_hi * (1.0 / 5040.0)))));
    let expm1_hi = TwoFloat::new_add(rem_hi, 0.5 * rem2.hi());
    let expm1_lo = expm1_hi.lo() + rem.lo() + 0.5 * rem2.lo() + rem_hi * rem.lo() + poly_rest;

    // 5. Reconstruct `comp = 2^exp2 * 2^(idx/64) * (1 + expm1(rem))`.
    #[expect(clippy::cast_sign_loss, reason = "step & 63 is always in 0..64")]
    let idx = (step & 63) as usize;
    let exp2 = step >> 6;
    let (t_hi, t_lo) = EXP2_TABLE[idx];
    let t_mul = TwoFloat::new_mul_with_fma(t_hi, expm1_hi.hi());
    let sum_hi = TwoFloat::fast_add(t_hi, t_mul.hi());
    let sum_lo = sum_hi.lo() + t_mul.lo() + t_lo + t_hi * expm1_lo + t_lo * expm1_hi.hi();
    let comp_unscaled = TwoFloat::fast_add(sum_hi.hi(), sum_lo);
    #[expect(
        clippy::cast_sign_loss,
        reason = "arg >= -38 guarantees exp2 >= -56, so 1023 + exp2 >= 967"
    )]
    let scale_2m = f64::from_bits(((1023 + exp2) as u64) << 52);
    let comp = TwoFloat::new(comp_unscaled.hi() * scale_2m, comp_unscaled.lo() * scale_2m);

    // 6. Ziv certification for `1 - comp`.
    let adjusted = TwoFloat::ONE - comp;
    let margin = comp.hi() * (mag.hi() * ERR_Z_SCALE + ERR_EXP_SCALE)
        + adjusted.hi() * (16.0 * f64::EPSILON * f64::EPSILON);
    let lower = adjusted.hi() + (adjusted.lo() - margin);
    let upper = adjusted.hi() + (adjusted.lo() + margin);
    if lower.to_bits() == upper.to_bits() {
        Some(lower)
    } else {
        None
    }
}

/// Fast alternating binomial-series Ziv evaluation of `1 - (1 - p)^exp` for
/// `NORMAL_SAFE <= p * exp < 0.01` and `9 <= exp <= 2^53`.
#[inline]
fn sidak_taylor_small(p: f64, exp_f: f64, product: f64) -> Option<f64> {
    let t1 = TwoFloat::new_mul_with_fma(p, exp_f);
    if product < 1e-6 {
        let t2 = 0.5 * ((exp_f - 1.0) * p) * product;
        let t3 = ((exp_f - 2.0) * p) * (1.0 / 3.0) * t2;
        let t4 = ((exp_f - 3.0) * p) * 0.25 * t3;
        let corr = t1.lo() + (-t2 + (t3 - t4));
        let margin = 16.0 * f64::EPSILON * t2
            + 0.5 * product * t4
            + 16.0 * f64::EPSILON * f64::EPSILON * t1.hi();
        let lower = t1.hi() + (corr - margin);
        let upper = t1.hi() + (corr + margin);
        if lower.to_bits() == upper.to_bits() {
            return Some(lower);
        }
        return None;
    }

    let p_nm1 = TwoFloat::new_mul_with_fma(p, exp_f - 1.0);
    let t2 = (0.5 * t1) * p_nm1;
    let s = t1 - t2;
    let t3 = ((exp_f - 2.0) * p) * (1.0 / 3.0) * t2.hi();
    let t4 = ((exp_f - 3.0) * p) * 0.25 * t3;
    let t5 = ((exp_f - 4.0) * p) * 0.2 * t4;
    let t6 = ((exp_f - 5.0) * p) * (1.0 / 6.0) * t5;
    let t7 = ((exp_f - 6.0) * p) * (1.0 / 7.0) * t6;
    let t8 = ((exp_f - 7.0) * p) * 0.125 * t7;
    let corr = s.lo() + (((t3 - t4) + (t5 - t6)) + (t7 - t8));
    let margin = 32.0 * f64::EPSILON * t3
        + 0.25 * product * t8
        + 64.0 * f64::EPSILON * f64::EPSILON * s.hi();
    let lower = s.hi() + (corr - margin);
    let upper = s.hi() + (corr + margin);
    if lower.to_bits() == upper.to_bits() {
        Some(lower)
    } else {
        None
    }
}

/// Fast `TwoFloat` evaluation of `1 - (1 - p)^exp` via `q = (1 - p)^exp`.
#[inline]
fn sidak_pow_complement(p: f64, exp: usize, exp_f: f64) -> f64 {
    const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;

    let base = TwoFloat::new_sub(1.0, p);
    let base_hi = base.hi();
    let base_lo = base.lo();
    // Pre-split `base_hi` once outside the bit loop for the non-FMA Dekker path.
    let cb = SPLIT * base_hi;
    let b_hi = cb - (cb - base_hi);
    let b_lo = base_hi - b_hi;

    let mut q = base;
    for bit in (0..exp.ilog2()).rev() {
        // Fast squaring: only one Veltkamp split and FastTwoSum.
        let qh_val = q.hi();
        let sq = qh_val * qh_val;
        let sq_err = fma(qh_val, qh_val, -sq).unwrap_or_else(|| {
            let cq = SPLIT * qh_val;
            let q_hi = cq - (cq - qh_val);
            let q_lo = qh_val - q_hi;
            ((q_hi * q_hi - sq) + 2.0 * q_hi * q_lo) + q_lo * q_lo
        });
        let sq_low = fma(2.0 * qh_val, q.lo(), sq_err).unwrap_or(sq_err + 2.0 * qh_val * q.lo());
        q = TwoFloat::fast_add(sq, sq_low);

        if exp & (1 << bit) != 0 {
            let qh_val = q.hi();
            let prod = qh_val * base_hi;
            let prod_err = fma(qh_val, base_hi, -prod).unwrap_or_else(|| {
                let cq = SPLIT * qh_val;
                let q_hi = cq - (cq - qh_val);
                let q_lo = qh_val - q_hi;
                ((q_hi * b_hi - prod) + q_lo * b_hi + q_hi * b_lo) + q_lo * b_lo
            });
            let prod_low = fma(qh_val, base_lo, prod_err)
                .and_then(|acc| fma(q.lo(), base_hi, acc))
                .unwrap_or(prod_err + qh_val * base_lo + q.lo() * base_hi);
            q = TwoFloat::fast_add(prod, prod_low);
        }

        // `(1 - p)^exp <= (1 - p)^e < 1e-18 << 2^-54` guarantees rounding to 1.0.
        if q.hi() < 1e-18 {
            return 1.0;
        }
    }

    let adjusted = TwoFloat::ONE - q;
    let margin = q.hi() * (16.0 * exp_f * f64::EPSILON * f64::EPSILON)
        + adjusted.hi() * (8.0 * f64::EPSILON * f64::EPSILON);
    let lower = adjusted.hi() + (adjusted.lo() - margin);
    let upper = adjusted.hi() + (adjusted.lo() + margin);
    if lower.to_bits() == upper.to_bits() {
        lower
    } else {
        sidak_exact_ziv(p, exp)
    }
}

/// Cancellation-free `TwoFloat` loop updating `adjusted = 1 - (1 - p)^e` directly
/// for small `p * exp < 0.01` or large `exp > 2^24`.
#[inline]
fn sidak_direct_loop(p: f64, exp: usize) -> f64 {
    const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;

    let mut adjusted = TwoFloat::from(p);
    for bit in (0..exp.ilog2()).rev() {
        let ah = adjusted.hi();
        let twice = 2.0 * ah;
        let sq = ah * ah;
        let sq_err = fma(ah, ah, -sq).unwrap_or_else(|| {
            let ca = SPLIT * ah;
            let a_hi = ca - (ca - ah);
            let a_lo = ah - a_hi;
            ((a_hi * a_hi - sq) + 2.0 * a_hi * a_lo) + a_lo * a_lo
        });
        let difference = twice - sq;
        let residual = ((twice - difference) - sq) - sq_err;
        let low = fma(2.0 - twice, adjusted.lo(), residual)
            .unwrap_or(residual + (2.0 - twice) * adjusted.lo());
        adjusted = TwoFloat::fast_add(difference, low);

        if exp & (1 << bit) != 0 {
            adjusted += p * (1.0 - adjusted);
        }
    }

    let margin = adjusted.hi() * (64.0 * f64::from(usize::BITS) * f64::EPSILON * f64::EPSILON);
    let lower = adjusted.hi() + (adjusted.lo() - margin);
    let upper = adjusted.hi() + (adjusted.lo() + margin);
    if lower.to_bits() == upper.to_bits() {
        lower
    } else {
        sidak_exact_ziv(p, exp)
    }
}

#[cold]
fn sidak_tiny(p: f64, exp: usize) -> f64 {
    round_mul_usize(p, exp, TieBreak::Down)
}

/// Adaptive-precision Ziv fixed-point evaluation of `1 - (1 - p)^exp`.
///
/// Tracks an exact upper bound `err` (in units of `2^(-64*words)`) on the
/// downward truncation of `(1 - p)^exp` so `[hi_val - err, hi_val]` rigorously
/// encloses the exact result. Doubles precision until both endpoints round to
/// the same `f64` (terminates immediately whenever `err == 0`, which includes
/// every possible exact `f64` midpoint).
#[cold]
fn sidak_exact_ziv(p: f64, exp: usize) -> f64 {
    /// Multiplies two `words`-limb fractions in `[0, 1)` (units of `2^(-64*words)`),
    /// returning the truncated top `words` limbs and whether any discarded bit was nonzero.
    fn mul_fixed_trunc(left: &[u64], right: &[u64], words: usize) -> (Vec<u64>, bool) {
        let mut prod = vec![0_u64; 2 * words];
        for (i, &a) in left.iter().enumerate() {
            let mut carry = 0_u128;
            let a128 = u128::from(a);
            for (j, &b) in right.iter().enumerate() {
                let sum = a128 * u128::from(b) + u128::from(prod[i + j]) + carry;
                #[expect(clippy::cast_possible_truncation, reason = "extract low 64 bits")]
                {
                    prod[i + j] = sum as u64;
                }
                carry = sum >> 64;
            }
            #[expect(clippy::cast_possible_truncation, reason = "carry fits in u64")]
            {
                prod[i + words] = carry as u64;
            }
        }
        let truncated = prod[..words].iter().any(|&w| w != 0);
        (prod[words..].to_vec(), truncated)
    }

    /// Computes `2^(64*words) - value` for a nonzero `words`-limb fraction `value < 2^(64*words)`.
    fn one_minus_fixed(value: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(value.len());
        let mut carry = true;
        for &w in value {
            let (res, next_carry) = (!w).overflowing_add(u64::from(carry));
            out.push(res);
            carry = next_carry;
        }
        out
    }

    let (m, e) = decompose_pos(p);
    // `e <= 0` because `0 < p < 1`. Ensure `w_bits > -e` so `p` is exact.
    let min_bits = e.unsigned_abs() as usize + 64;
    let mut words = (min_bits.div_ceil(64)).max(6);

    loop {
        let w_bits = words * 64;
        let shift = w_bits - (e.unsigned_abs() as usize);
        let p_big = BigUint::from_u64(m).shl_bits(shift);
        let mut p_limbs = p_big.limbs().to_vec();
        p_limbs.resize(words, 0);

        let base = one_minus_fixed(&p_limbs);
        let mut power = base.clone();
        let mut err = 0_u128;
        for bit in (0..exp.ilog2()).rev() {
            let (sq, trunc) = mul_fixed_trunc(&power, &power, words);
            power = sq;
            err = 2 * err + u128::from(trunc);
            if exp & (1 << bit) != 0 {
                let (next, trunc) = mul_fixed_trunc(&power, &base, words);
                power = next;
                err += u128::from(trunc);
            }
        }

        let one = BigUint::from_u64(1).shl_bits(w_bits);
        let power_lo = BigUint::from_limbs(power);
        let err_big = BigUint::from_u128(err);
        let power_hi = power_lo.add(&err_big);

        let hi_val = one.sub(&power_lo);
        let lo_val = if power_hi >= one {
            BigUint::zero()
        } else {
            one.sub(&power_hi)
        };

        let lo_f64 = round_fixed_point(&lo_val, w_bits, TieBreak::ToEven).min(1.0);
        let hi_f64 = round_fixed_point(&hi_val, w_bits, TieBreak::ToEven).min(1.0);
        if lo_f64.to_bits() == hi_f64.to_bits() {
            return lo_f64;
        }
        words *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidak_distinguishes_near_and_exact_midpoints() {
        let below_half = f64::from_bits(0.5_f64.to_bits() - 1);
        assert_eq!(sidak_scale(below_half, 2).to_bits(), 0.75_f64.to_bits() - 1);

        let above_quarter = f64::from_bits(0.25_f64.to_bits() + 1);
        assert_eq!(
            sidak_scale(above_quarter, 2).to_bits(),
            0.4375_f64.to_bits() + 1
        );

        let tie = 1.0 - 1.0 / f64::from(1_u32 << 27);
        assert_eq!(sidak_scale(tie, 2).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn sidak_exact_ziv_matches_exact_integer_powers() {
        for exp in 2..=31 {
            let denominator = 16_u128.pow(exp);
            for numerator in 1..16_u128 {
                let p = numerator as f64 / 16.0;
                let adjusted = denominator - (16 - numerator).pow(exp);
                let expected = adjusted as f64 / denominator as f64;
                let got = sidak_exact_ziv(p, exp as usize);
                assert_eq!(got.to_bits(), expected.to_bits(), "p = {p}, exp = {exp}");
            }
        }
    }

    #[test]
    fn sidak_retains_small_corrections_across_power_steps() {
        for (p, exp, expected) in [
            (3.0 / 16.0, 27, 0.996_325_223_075_634_4_f64),
            (5.0 / 32.0, 13, 0.890_155_272_474_487_4),
            (8.881_784_197_001_256e-16, 5, 4.440_892_098_500_621e-15),
            (8.881_784_197_001_268e-16, 14, 1.243_449_787_580_170_4e-14),
        ] {
            assert_eq!(sidak_scale(p, exp).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn sidak_breaks_product_ties_toward_the_smaller_value() {
        for p in [
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
            f64::from_bits(0x3b80_0000_0000_0001),
        ] {
            assert_eq!(sidak_scale(p, 3).to_bits(), (3.0 * p).to_bits() - 1);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sidak_keeps_low_bits_of_large_exponents() {
        let count = 1_usize << f64::MANTISSA_DIGITS;
        let p = f64::from_bits(0x394f_ffff_ffff_ffff);
        assert_eq!(sidak_scale(p, count + 1).to_bits(), 0x3c9f_ffff_ffff_ffff);
        assert_eq!(
            sidak_scale(f64::from_bits(1), count + 3).to_bits(),
            0x0020_0000_0000_0001
        );
    }

    #[test]
    fn sidak_large_count_scales_small_p() {
        let n = usize::MAX;
        let got = sidak_scale(1.0 / n as f64, n);
        let want = -((-1.0 / n as f64).ln_1p() * n as f64).exp_m1();
        assert!((got - want).abs() < 1e-12);
    }

    #[test]
    fn sidak_slice_matches_iter_across_chunk_boundaries() {
        let mut slice = [0.9_f64; 130];
        slice[64] = f64::from_bits(0x7ff8_0000_0000_0042);
        slice[128] = f64::from_bits(0x394f_ffff_ffff_ffff);
        slice[129] = -0.0;
        let mut iter = slice;

        sidak(&mut slice, None).unwrap();
        sidak_iter(iter.iter_mut(), None).unwrap();
        assert_eq!(slice.map(f64::to_bits), iter.map(f64::to_bits));
        assert_eq!(slice[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(slice[64].to_bits(), 0x7ff8_0000_0000_0042);
        assert_eq!(slice[129].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn sidak_matches_closed_form() {
        let input = [0.0_f64, 0.2, 0.5, 1.0];
        let want = [0.0, 0.5904, 0.9375, 1.0];

        let mut via_iter = input;
        sidak_iter(via_iter.iter_mut(), None).expect("valid p-values");
        for (g, w) in via_iter.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut via_slice = input;
        sidak(&mut via_slice, None).expect("valid p-values");
        for (g, w) in via_slice.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn sidak_slice_preserves_nans() {
        let mut p = [0.5_f64, f64::NAN, 0.2];
        sidak(&mut p, None).expect("valid p-values");
        assert!((p[0] - 0.75).abs() <= 1e-15);
        assert!(p[1].is_nan());
        assert!((p[2] - 0.36).abs() <= 1e-15);
    }

    #[test]
    fn sidak_avoids_small_p_cancellation_f64() {
        let mut p = [1e-12_f64];
        sidak(&mut p, Some(10)).expect("valid p-values");
        let want = 9.999_999_999_955e-12_f64;
        assert!(
            (p[0] - want).abs() <= 1e-26,
            "got {:.17e}, want {:.17e}",
            p[0],
            want
        );
    }

    #[test]
    fn sidak_avoids_small_p_underflow_f32() {
        let mut p = [1e-9_f32];
        sidak(&mut p, Some(10)).expect("valid f32");
        assert!((p[0] - 1e-8_f32).abs() <= 1e-14_f32, "got {:.8e}", p[0]);
    }

    #[test]
    fn sidak_table_and_taylor_fast_paths_match_exact_ziv() {
        let cases: &[(f64, usize)] = &[
            // `sidak_taylor_small` (< 1e-6)
            (1e-12, 85_927),
            (1e-14, 100_000),
            (3.7e-11, 10_000),
            // `sidak_taylor_small` ([1e-6, 0.01))
            (1e-9, 85_927),
            (1e-8, 85_927),
            (1e-7, 85_927),
            // `sidak_exp_table` ([0.01, 37.5], p <= 2^-7)
            (1.2e-7, 85_927),
            (1e-6, 85_927),
            (1e-5, 85_927),
            (1e-4, 85_927),
            (4.3e-4, 85_927),
            (0.005, 100),
            (0.007_812_5, 1_000),
        ];
        for &(p, exp) in cases {
            let got = sidak_scale(p, exp);
            let want = sidak_exact_ziv(p, exp);
            assert_eq!(got.to_bits(), want.to_bits(), "p={p:e}, exp={exp}");
        }
    }
}
