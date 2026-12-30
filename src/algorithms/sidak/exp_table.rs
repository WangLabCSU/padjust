use crate::numeric::{RoundTarget, TwoFloat};

/// `ln(2) / 64` split so `LN2_OVER_64_HI` has 17 trailing zero mantissa bits,
/// making `k * LN2_OVER_64_HI` bit-exact for all `|k| < 131072`.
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

const INV_LN2_64: f64 = 64.0 / core::f64::consts::LN_2;
const MAGIC: f64 = 6_755_399_441_055_744.0;

/// Fast table-driven evaluation of `1 - (1 - p)^exp = 1 - exp(exp * ln(1 - p))`
/// for `0 < p <= 2^-7`, `0.01 <= p * exp <= sidak_saturate::<R>()`, `exp <= 2^53`.
/// Returns `None` if the Ziv enclosure cannot certify exact rounding.
#[inline]
pub(super) fn sidak_exp_table<R: RoundTarget>(p: f64, exp_f: f64) -> Option<f64> {
    if R::MANTISSA_BITS <= f32::MANTISSA_DIGITS {
        #[cold]
        #[inline(never)]
        fn fallback<R: RoundTarget>(p: f64, exp_f: f64) -> Option<f64> {
            sidak_exp_table_two_float::<R>(p, exp_f)
        }

        if let Some(val) = sidak_exp_table_fast::<R>(p, exp_f) {
            return Some(val);
        }
        return fallback::<R>(p, exp_f);
    }
    sidak_exp_table_two_float::<R>(p, exp_f)
}

/// Pure `f64` Ziv fast path for `f32` targets (29 guard bits over 24-bit `f32`).
/// Certifies inputs whose Ziv enclosure stays clear of `f32` midpoints and
/// returns `None` near midpoints so callers fall back to `TwoFloat`.
#[inline]
fn sidak_exp_table_fast<R: RoundTarget>(p: f64, exp_f: f64) -> Option<f64> {
    // 1. Degree-7 `-ln(1 - p)` via Estrin's scheme (truncation < 2^-51.9 * p, rounding < 8u).
    let p2 = p * p;
    let neg_ln = p
        * ((1.0 + 0.5 * p)
            + p2 * ((1.0 / 3.0 + 0.25 * p) + p2 * ((0.2 + (1.0 / 6.0) * p) + (1.0 / 7.0) * p2)));

    // 2. `arg = exp * ln(1 - p) in [-17.7, -0.01]`.
    let arg = -(exp_f * neg_ln);

    // 3. Range reduction: `arg = step * (ln(2)/64) + rem`. Rounding `arg * INV_LN2_64`
    //    in `f64` leaves `|rem| < ln(2)/128 + 2^-47` (still well within degree-5 accuracy).
    let step_f = (arg * INV_LN2_64 + MAGIC) - MAGIC;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "arg is in [-18, 0], so |step| < 1700 fits in i32"
    )]
    let step = step_f as i32;
    let rem = (arg - step_f * LN2_OVER_64_HI) - step_f * LN2_OVER_64_LO;

    // 4. Degree-5 `expm1(rem)` via Estrin's scheme (truncation < 2^-54.4 < 0.4u).
    let r2 = rem * rem;
    let expm1 = rem + r2 * ((0.5 + (1.0 / 6.0) * rem) + r2 * (1.0 / 24.0 + (1.0 / 120.0) * rem));

    // 5. Reconstruct `comp = 2^exp2 * 2^(idx/64) * (1 + expm1(rem))`.
    #[expect(clippy::cast_sign_loss, reason = "step & 63 is always in 0..64")]
    let idx = (step & 63) as usize;
    let exp2 = step >> 6;
    let t_hi = EXP2_TABLE[idx].0;
    #[expect(
        clippy::cast_sign_loss,
        reason = "arg >= -18 guarantees exp2 >= -26, so 1023 + exp2 >= 997"
    )]
    let scale_2m = f64::from_bits(((1023 + exp2) as u64) << 52);
    let comp = (t_hi + t_hi * expm1) * scale_2m;

    // 6. Ziv certification for `1 - comp` with generous 4x safety factor.
    let adjusted = 1.0 - comp;
    let margin = comp * ((32.0 * (-arg) + 32.0) * f64::EPSILON) + adjusted * (4.0 * f64::EPSILON);
    R::ziv_enclose(adjusted, 0.0, margin)
}

#[inline]
fn sidak_exp_table_two_float<R: RoundTarget>(p: f64, exp_f: f64) -> Option<f64> {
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

    // 3. Range reduction: `arg = step * (ln(2)/64) + rem`. Rounding `arg.hi() * INV_LN2_64`
    //    in `f64` leaves `|rem| < ln(2)/128 + 2^-45` (still well within degree-7 accuracy).
    let step_f = (arg.hi() * INV_LN2_64 + MAGIC) - MAGIC;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "arg is in [-38, 0], so |step| < 3600 fits in i32"
    )]
    let step = step_f as i32;
    let hi_sub = TwoFloat::new_sub(arg.hi(), step_f * LN2_OVER_64_HI);
    let rem = TwoFloat::new_add(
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
    R::ziv_enclose(adjusted.hi(), adjusted.lo(), margin)
}

#[cfg(test)]
mod tests {
    use super::{sidak_exp_table, sidak_exp_table_fast};
    use crate::algorithms::sidak::exact::sidak_exact_ziv;
    use crate::numeric::{RoundF32, RoundF64};

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round certified f64 intermediates to final f32 outputs for comparison"
    )]
    fn exp_table_fast_path_matches_exact_for_f32() {
        let cases: &[(f32, usize)] = &[
            (1e-7, 100_000),      // product ≈ 0.01 (lower boundary)
            (1e-5, 100_000),      // product ≈ 1.0
            (1.7e-4, 100_000),    // product ≈ 17.0 (near f32 saturation)
            (0.007_812_5, 1_000), // p == 2^-7 (upper p boundary)
            (3.125e-5, 50_000),   // product ≈ 1.56
        ];

        for &(p32, exp) in cases {
            let p = f64::from(p32);
            let want = sidak_exact_ziv::<RoundF32>(p, exp) as f32;
            let got = sidak_exp_table::<RoundF32>(p, exp as f64)
                .expect("table path certifies concrete f32 input") as f32;
            assert_eq!(got.to_bits(), want.to_bits(), "p={p32:e}, exp={exp}");

            let fast = sidak_exp_table_fast::<RoundF32>(p, exp as f64)
                .expect("f32 fast path certifies concrete non-midpoint input")
                as f32;
            assert_eq!(
                fast.to_bits(),
                want.to_bits(),
                "f32 fast path p={p32:e}, exp={exp}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round certified f64 intermediates to final f32 outputs for comparison"
    )]
    fn exp_table_falls_back_to_two_float_near_f32_midpoint() {
        let p = f64::from(f32::from_bits(0x3424_2a79));
        let exp = 65_536_usize;
        assert_eq!(sidak_exp_table_fast::<RoundF32>(p, exp as f64), None);

        let want = sidak_exact_ziv::<RoundF32>(p, exp) as f32;
        let got = sidak_exp_table::<RoundF32>(p, exp as f64)
            .expect("TwoFloat fallback certifies near-midpoint f32 input") as f32;
        assert_eq!(got.to_bits(), want.to_bits());
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round certified f64 intermediate to final f32 output for comparison"
    )]
    fn exp_table_handles_range_reduction_half_step_boundaries_exactly() {
        // Inputs whose `arg` lands within 1 ULP of a half-integer multiple of `ln(2)/64`,
        // pushing `|rem|` slightly above `ln(2)/128` while staying well within Ziv margins.
        let p32 = 1.866_487_764_345_947_7e-8_f64;
        let exp32 = 53_673_766_usize;
        let want32 = sidak_exact_ziv::<RoundF32>(p32, exp32) as f32;
        let got32 = sidak_exp_table_fast::<RoundF32>(p32, exp32 as f64)
            .expect("f32 fast path certifies half-step boundary") as f32;
        assert_eq!(got32.to_bits(), want32.to_bits());

        let p64 = 0.007_442_785_682_277_128_f64;
        let exp64 = 137_usize;
        let want64 = sidak_exact_ziv::<RoundF64>(p64, exp64);
        let got64 = sidak_exp_table::<RoundF64>(p64, exp64 as f64)
            .expect("f64 TwoFloat path certifies half-step boundary");
        assert_eq!(got64.to_bits(), want64.to_bits());
    }
}
