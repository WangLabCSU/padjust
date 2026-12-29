//! Shared exact rational reference oracle for `f32` and `f64` rounding tests.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use padjust::{Method, Pi0};
use proptest::{
    prelude::Rng,
    test_runner::{Config, RngSeed, TestRunner},
};

pub(crate) fn seeded_runner() -> TestRunner {
    let mut config = Config::default();
    if config.rng_seed == RngSeed::Random {
        config.rng_seed = RngSeed::Fixed(TestRunner::default().rng().random());
    }
    eprintln!("PROPTEST_RNG_SEED={}", config.rng_seed);
    TestRunner::new(config)
}

fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).expect("finite float")
}

fn count(k: usize) -> BigRational {
    BigRational::from_integer(k.into())
}

/// Exact single IEEE 754 round-to-nearest-even conversion of a non-negative
/// rational in `[0, 1]` to `f32` (never double-rounds through `f64`).
#[allow(dead_code)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "exponent and mantissa bounds are guaranteed by IEEE 754 f32"
)]
pub(crate) fn round_to_f32(value: &BigRational) -> f32 {
    if value.is_zero() {
        return 0.0;
    }
    let num = value.numer();
    let den = value.denom();
    if num >= den {
        return 1.0;
    }

    let mut exp = (num.bits() as i64) - (den.bits() as i64);
    let shift = (-exp) as u64;
    if (num << shift) < *den {
        exp -= 1;
    }

    let q_exp = (exp - 23).max(-149);
    let scaled = num << ((-q_exp) as u64);
    let quot = &scaled / den;
    let rem = &scaled - &quot * den;
    let twice_rem = &rem << 1;
    let is_odd = quot.bit(0);
    let round_up = twice_rem > *den || (twice_rem == *den && is_odd);
    let mut sig = quot.to_u32().expect("f32 significand fits in u32") + u32::from(round_up);

    if sig == 0 {
        return 0.0;
    }
    if q_exp == -149 {
        // Handles both subnormals (`sig < 2^23`) and carry into `f32::MIN_POSITIVE` (`sig == 2^23`).
        return f32::from_bits(sig);
    }
    if sig == (1 << 24) {
        sig >>= 1;
        exp += 1;
    }
    if exp >= 0 {
        return 1.0;
    }
    let biased_exp = (exp + 127) as u32;
    f32::from_bits((biased_exp << 23) | (sig & 0x007f_ffff))
}

fn sidak(p: &BigRational, n: usize) -> BigRational {
    // For p = a/b the numerator is b^n - (b-a)^n. The fraction stays reduced.
    let n = u32::try_from(n).expect("n fits in u32");
    let den = p.denom().pow(n);
    let complement = (p.denom() - p.numer()).pow(n);
    BigRational::new_raw(&den - complement, den)
}

fn hommel(p: &[BigRational]) -> Vec<BigRational> {
    let n = p.len();
    let mut adjusted = p.to_vec();
    for size in 2..=n {
        // The largest Simes value uses the largest possible other p-values.
        // For a fixed size, only the first entry depends on the hypothesis.
        let start = n - size;
        let tail = p[start + 1..]
            .iter()
            .enumerate()
            .map(|(j, x)| x * BigRational::new(size.into(), (j + 2).into()))
            .min()
            .expect("nonempty tail");
        let scale = BigRational::from_integer(size.into());
        for (i, best) in adjusted.iter_mut().enumerate() {
            let simes = (&p[i.min(start)] * &scale).min(tail.clone());
            if simes > *best {
                *best = simes;
            }
        }
    }
    adjusted
}

fn two_stage(bh: &[BigRational]) -> Vec<BigRational> {
    let n = bh.len();
    let mut adjusted = bh.to_vec();
    // With at least k first-stage rejections, both thresholds must be met.
    // The initial BH values already cover k = 0 and k >= the target rank.
    for (j, first) in bh.iter().enumerate() {
        let k = j + 1;
        let scale = BigRational::new((n - k).into(), n.into());
        for (level, best) in bh.iter().zip(&mut adjusted).skip(k) {
            let needed = (level * &scale).max(first.clone());
            if needed < *best {
                *best = needed;
            }
        }
    }
    adjusted
}

fn bootstrap(p: &[BigRational]) -> BigRational {
    if p.last().expect("nonempty") < &exact(0.95) {
        return BigRational::one();
    }
    let n = count(p.len());
    let mut estimates = Vec::new();
    for j in 0..19 {
        let lambda = exact((0.05 + f64::from(j) * 0.05).min(0.95));
        let w = count(p.iter().filter(|&x| x >= &lambda).count());
        let denom = &n * (BigRational::one() - lambda);
        let variance = &w * (&n - &w) / (&n * denom.pow(2));
        estimates.push((w / denom, variance));
    }
    estimates.sort_by(|a, b| a.0.cmp(&b.0));
    // The 10th percentile interpolates between the second and third estimates.
    let target = (&estimates[1].0 + count(4) * &estimates[2].0) / count(5);
    estimates
        .into_iter()
        .min_by_key(|(pi, var)| var + (pi - &target).pow(2))
        .expect("nonempty grid")
        .0
        .min(BigRational::one())
}

const SMOOTHER_WEIGHTS: [f64; 19] = [
    -2.482_571_588_885_845_3e-3,
    -6.518_909_506_574_094e-3,
    -1.052_686_823_094_284_5e-2,
    -1.442_952_517_081_677e-2,
    -1.806_634_217_961_626_5e-2,
    -2.116_232_731_291_522_3e-2,
    -2.329_946_314_850_242e-2,
    -2.389_262_740_788_105e-2,
    -2.217_336_361_473_099e-2,
    -1.718_617_867_653_9e-2,
    -7.803_486_357_818_212e-3,
    7.233_220_941_485_174e-3,
    2.923_705_518_125_923_5e-2,
    5.945_435_836_702_709_5e-2,
    9.888_798_411_117_194e-2,
    1.480_555_524_115_715_3e-1,
    2.066_750_195_280_718_5e-1,
    2.732_738_571_700_622_5e-1,
    3.447_246_154_841_129e-1,
];

fn smoother(p: &[BigRational]) -> BigRational {
    if p.last().expect("nonempty") < &exact(0.95) {
        return BigRational::one();
    }
    let n = count(p.len());
    let mut pi0 = BigRational::zero();
    for (j, &weight) in SMOOTHER_WEIGHTS.iter().enumerate() {
        let lambda = if j < 18 {
            exact(0.05 + f64::from(u8::try_from(j).expect("j < 18")) * 0.05)
        } else {
            exact(0.95)
        };
        let w = count(p.iter().filter(|&x| x >= &lambda).count());
        pi0 += exact(weight) * w / (&n * (BigRational::one() - lambda));
    }
    if pi0 <= BigRational::zero() || pi0 >= BigRational::one() {
        BigRational::one()
    } else {
        pi0
    }
}

/// Evaluates every supported method configuration in exact rational arithmetic
/// on sorted ascending inputs padded to `n` with `1.0`, invoking `check` with
/// each `(method, sorted_exact_outputs)`.
pub(crate) fn for_each_exact_reference(
    sorted_input: &[f64],
    n: usize,
    mut check: impl FnMut(Method, &[BigRational]),
) {
    let mut p: Vec<BigRational> = sorted_input.iter().map(|&x| exact(x)).collect();
    p.resize(n, BigRational::one());

    check(Method::None, &p);
    let map = |f: &dyn Fn(&BigRational, usize) -> BigRational| {
        p.iter()
            .enumerate()
            .map(|(i, x)| f(x, i))
            .collect::<Vec<_>>()
    };
    check(Method::Bonferroni, &map(&|x, _| x * count(n)));
    check(Method::Sidak, &map(&|x, _| sidak(x, n)));

    let mut holm = map(&|x, i| x * count(n - i));
    let mut hs = map(&|x, i| sidak(x, n - i));
    let mut hochberg = holm.clone();
    let mut bh = map(&|x, i| x * BigRational::new(n.into(), (i + 1).into()));
    for values in [&mut holm, &mut hs] {
        for i in 1..n {
            values[i] = values[i].clone().max(values[i - 1].clone());
        }
    }
    for values in [&mut hochberg, &mut bh] {
        for i in (0..n - 1).rev() {
            values[i] = values[i].clone().min(values[i + 1].clone());
        }
    }
    check(Method::Holm, &holm);
    check(Method::HolmSidak, &hs);
    check(Method::Hochberg, &hochberg);
    check(Method::Hommel, &hommel(&p));
    check(Method::BH, &bh);

    let scaled = |scale: BigRational| bh.iter().map(|x| x * &scale).collect::<Vec<_>>();
    let harmonic = (1..=n).map(|j| count(j).recip()).sum();
    check(Method::BY, &scaled(harmonic));

    let two = two_stage(&bh);
    check(Method::TwoStageBH, &two);
    let bky: Vec<_> = two
        .iter()
        .map(|x| {
            if x >= &exact(0.5) {
                BigRational::one()
            } else {
                x / (BigRational::one() - x)
            }
        })
        .collect();
    check(Method::TwoStageBKY, &bky);

    for pi in [0.6, f64::MIN_POSITIVE] {
        check(Method::QValue(Pi0::fixed(pi).unwrap()), &scaled(exact(pi)));
    }
    for lambda in [0.5, 1e-300] {
        let threshold = exact(lambda);
        let w = p.iter().filter(|&x| x >= &threshold).count();
        let pi = if w == 0 {
            BigRational::one()
        } else {
            (count(w) / (count(n) * (BigRational::one() - threshold))).min(BigRational::one())
        };
        check(Method::QValue(Pi0::lambda(lambda).unwrap()), &scaled(pi));
    }
    check(Method::QValue(Pi0::bootstrap()), &scaled(bootstrap(&p)));
    check(Method::QValue(Pi0::smoother()), &scaled(smoother(&p)));
}
