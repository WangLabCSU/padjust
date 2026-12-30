//! Check every `f32` output bit against exact arithmetic.
//!
//! By default runs randomized `f32` families against exact rational arithmetic
//! (replay with `PROPTEST_RNG_SEED=<seed> cargo test --test f32_rounding`),
//! boundary families, and double-rounding adversarial cases.
//!
//! Run the exhaustive sweep over every `f32` in `[0.0, 1.0]` with:
//! `cargo test --release --test f32_rounding -- --ignored`.
//!
//! The full sweep checks zero separately and each positive f32 through 1 once
//! per configuration. No family crosses an exponent boundary, so its inputs
//! form an arithmetic progression. Each positive value has just one rank.

mod common;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use padjust::{Method, Pi0};
use proptest::prelude::Rng;

const WIDTH: u32 = 1 << 16;
const N: usize = WIDTH as usize;
const END: u32 = 1.0_f32.to_bits();

// Sum the floors of 2^80 / k. The discarded tail is below N / 2^80.
fn harmonic() -> f64 {
    const UNIT: u128 = 1 << 80;
    let sum: u128 = (1..=N).map(|k| UNIT / k as u128).sum();
    sum as f64 / UNIT as f64
}

// Each use below has at most two rounded f64 operations, plus the small
// truncation in harmonic(). Require both bounds to round to the same f32.
#[expect(
    clippy::cast_possible_truncation,
    reason = "round interval endpoints to f32"
)]
fn rounded(x: f64) -> f32 {
    let margin = 8.0 * f64::EPSILON;
    let lo = (x * (1.0 - margin)) as f32;
    let hi = (x * (1.0 + margin)) as f32;
    assert_eq!(lo.to_bits(), hi.to_bits(), "ambiguous reference for {x:e}");
    lo
}

// Independent fixed-point evaluation of 1 - (1 - p)^N.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "positive exact fixed-point input and final rounding to f32"
)]
fn sidak(p: f32) -> f32 {
    const UNIT: u128 = 1 << 96;

    let linear = p * N as f32;
    if linear < 2.0_f32.powi(-26) {
        // The correction is below linear^2 / 2. Scaling by N is exact.
        return linear;
    }
    if linear >= 32.0 {
        // The complement is at most exp(-32), below half a step at 1.
        return 1.0;
    }

    // In this range p >= 2^-42, so p * 2^96 is an exact integer.
    let mut x = UNIT - (p * UNIT as f32) as u128;
    for _ in 0..N.ilog2() {
        // floor(x^2 / 2^96), splitting x = hi * 2^32 + lo to fit u128.
        let hi = x >> 32;
        let lo = x & u128::from(u32::MAX);
        let cross = 2 * hi * lo + ((lo * lo) >> 32);
        x = (hi * hi + (cross >> 32)) >> 32;
    }
    // Each squaring at most doubles earlier errors and drops < 1 unit.
    let upper = UNIT - x;
    let lower = upper - (N as u128 - 1);
    let lo = lower as f32 / UNIT as f32;
    let hi = upper as f32 / UNIT as f32;
    assert_eq!(
        lo.to_bits(),
        hi.to_bits(),
        "ambiguous Šidák reference for {p:e}"
    );
    lo
}

fn check(
    method: Method,
    input: &[f32],
    output: &mut [f32],
    mut expected: impl FnMut(usize, f32) -> f32,
) {
    output.copy_from_slice(input);
    method.adjust(output).unwrap();
    for (i, (&p, &actual)) in input.iter().zip(output.iter()).enumerate() {
        let want = expected(i, p);
        assert_eq!(
            actual.to_bits(),
            want.to_bits(),
            "{method:?}, p={:#010x}, rank={}: got {actual:e}, expected {want:e}",
            p.to_bits(),
            i + 1
        );
    }
}

fn check_family(input: &[f32], output: &mut [f32], h: f64) {
    let first = input[0];
    let last = input[N - 1];
    let max_p = f64::from(last);
    check(Method::Bonferroni, input, output, |_, p| {
        (p * N as f32).min(1.0)
    });
    check(Method::Sidak, input, output, |_, p| sidak(p));

    // For p_i = (a + i) * step, i = 1..N, p_i / i is nonincreasing.
    // BH rejects everything at last and nothing below it, so the second
    // stage cannot lower this level. BKY inverts alpha / (1 + alpha).
    // Hochberg's minimum is last. For Hommel the global Simes test gives
    // last, and no subset's Simes p-value can exceed its maximum.
    let bky = if last >= 0.5 {
        1.0
    } else {
        rounded(max_p / (1.0 - max_p))
    };
    let by = rounded((h * max_p).min(1.0));
    let fixed = rounded(0.7 * max_p);
    // Only the family ending at 0.5 has exactly one p >= lambda.
    let lambda = if last.to_bits() == 0.5_f32.to_bits() {
        1.0 / N as f32
    } else {
        last
    };
    for (method, expected) in [
        (Method::BH, last),
        (Method::BY, by),
        (Method::Hochberg, last),
        (Method::Hommel, last),
        (Method::TwoStageBH, last),
        (Method::TwoStageBKY, bky),
        (Method::QValue(Pi0::fixed(0.7).unwrap()), fixed),
        (Method::QValue(Pi0::lambda(0.5).unwrap()), lambda),
        // Below 0.95 both grid estimators fall back to BH. Otherwise all
        // p exceed 0.9 and at least 79% reach 0.95, so both estimates cap at 1.
        (Method::QValue(Pi0::bootstrap()), last),
        (Method::QValue(Pi0::smoother()), last),
    ] {
        check(method, input, output, |_, _| expected);
    }

    if first.to_bits() == 1 {
        check_first_family(input, output);
    } else {
        // After the first family, (N-i+1)*p_i peaks at i=1. The same
        // holds for (N-i+1)*-ln(1-p_i) when last <= 0.5, since
        // N*step/(1-first) <= first. Above 0.5 both round to 1 at i=1.
        let holm = (first * N as f32).min(1.0);
        let hs = sidak(first);
        check(Method::Holm, input, output, |_, _| holm);
        check(Method::HolmSidak, input, output, |_, _| hs);
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "round the exact product or its lower neighbor"
)]
fn check_first_family(input: &[f32], output: &mut [f32]) {
    // Here p_i = i * 2^-149. The prefix maximum stops at the vertex of
    // i*(N+1-i). Šidák's correction is positive and smaller than one f64
    // step, so only exact f32 midpoints need to be nudged down.
    for method in [Method::Holm, Method::HolmSidak] {
        check(method, input, output, |i, _| {
            let k = i.min(N / 2 - 1);
            let product = f64::from(input[k]) * (N - k) as f64;
            let lower = method == Method::HolmSidak;
            f64::from_bits(product.to_bits() - u64::from(lower)) as f32
        });
    }
}

fn check_batches(ends: impl IntoIterator<Item = u32>) {
    let h = harmonic();
    let mut input = vec![0.0; N];
    let mut output = vec![0.0; N];
    check_family(&input, &mut output, h);
    for end in ends {
        for (p, bits) in input.iter_mut().zip(end - WIDTH + 1..=end) {
            *p = f32::from_bits(bits);
        }
        check_family(&input, &mut output, h);
    }
}

/// Exact single IEEE 754 round-to-nearest-even conversion of a non-negative
/// rational in `[0, 1]` to `f32` (never double-rounds through `f64`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "exponent and mantissa bounds are guaranteed by IEEE 754 f32"
)]
fn round_to_f32(value: &BigRational) -> f32 {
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

fn check_exact_f32_family(input: &[f32], n: usize) {
    let mut order: Vec<_> = (0..input.len()).collect();
    order.sort_by(|&i, &j| input[i].total_cmp(&input[j]));
    let sorted: Vec<f64> = order.iter().map(|&i| f64::from(input[i])).collect();

    common::for_each_exact_reference(&sorted, n, |method, want| {
        let mut actual = input.to_vec();
        method.adjust_with_n(&mut actual, n).unwrap();
        for (rank, &i) in order.iter().enumerate() {
            let expected = round_to_f32(&want[rank]);
            assert_eq!(
                actual[i].to_bits(),
                expected.to_bits(),
                "{method:?}, n={n}, input={input:?}, index={i}, got {:e}, expected {expected:e}",
                actual[i]
            );
        }
    });
}

#[test]
fn random_families() {
    let mut runner = common::seeded_runner();
    let rng = runner.rng();
    let normal = f32::MIN_POSITIVE.to_bits();
    let one = 1.0_f32.to_bits();
    for case in 0..32 {
        let n = rng.random_range(3..=8);
        let input: Vec<_> = (0..n)
            .map(|i| match (case % 4, i) {
                (0, _) => rng.random_range(0.0_f32..=1.0_f32),
                (1, _) => f32::from_bits(rng.random_range(1..normal)),
                (2, _) => f32::from_bits(rng.random_range(normal..=one)),
                (_, 0) => f32::from_bits(rng.random_range(normal - 32..=normal + 32)),
                (_, 1) => f32::from_bits(rng.random_range(one - 32..=one)),
                (_, _) => f32::from_bits(rng.random_range(0..=one)),
            })
            .collect();
        check_exact_f32_family(&input, n);
    }
}

#[test]
fn random_non_degenerate_smoother_families() {
    let mut runner = common::seeded_runner();
    let rng = runner.rng();
    for _ in 0..16 {
        let n = rng.random_range(22..=28);
        let mut input: Vec<f32> = (0..n - 1)
            .map(|i| {
                if i % 2 == 0 {
                    rng.random_range(0.0_f32..0.05_f32)
                } else {
                    rng.random_range(0.05_f32..0.80_f32)
                }
            })
            .collect();
        // `0.95_f32` widens to `0.949999988079071_f64 < 0.95_f64`, so start at
        // the smallest `f32` strictly above `0.95_f64`. With `n >= 22`, one
        // value in `[lower, 1.0]`, and at most half the rest in `[0.05, 0.80)`,
        // the smoother pi0 is provably bounded in `(0.10, 0.92)`.
        let lower = f32::from_bits(0.95_f32.to_bits() + 1);
        input.push(rng.random_range(lower..=1.0_f32));

        let mut bh = input.clone();
        let mut sm = input.clone();
        Method::BH.adjust(&mut bh).unwrap();
        Method::QValue(Pi0::smoother()).adjust(&mut sm).unwrap();
        assert!(
            sm[n - 1] < bh[n - 1],
            "expected non-degenerate smoother pi0 < 1 for input={input:?}"
        );

        check_exact_f32_family(&input, n);
    }
}

#[test]
fn rounding_boundaries() {
    check_batches([WIDTH, (1.0 / N as f32).to_bits(), 0.5_f32.to_bits(), END]);
}

fn assert_f32_avoids_double_rounding(
    method: Method,
    input: &[f32],
    n: usize,
    idx: usize,
    want_f32: u32,
    dbl_f32: u32,
) {
    let mut p32 = input.to_vec();
    method.adjust_with_n(&mut p32, n).expect("valid f32 slice");
    assert_eq!(
        p32[idx].to_bits(),
        want_f32,
        "{method:?} slice f32 double-rounding failure: got 0x{:08x}, want 0x{want_f32:08x}",
        p32[idx].to_bits()
    );

    let mut p32_iter = input.to_vec();
    method
        .adjust_iter_with_n(p32_iter.iter_mut(), n)
        .expect("valid f32 iter");
    assert_eq!(
        p32_iter[idx].to_bits(),
        want_f32,
        "{method:?} iter f32 double-rounding failure: got 0x{:08x}, want 0x{want_f32:08x}",
        p32_iter[idx].to_bits()
    );

    // Confirm that naive `adjust_f64 as f32` really would double-round wrongly here.
    let mut p64: Vec<f64> = input.iter().map(|&x| f64::from(x)).collect();
    method.adjust_with_n(&mut p64, n).expect("valid f64");
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verify double-rounding baseline"
    )]
    let naive = p64[idx] as f32;
    assert_eq!(
        naive.to_bits(),
        dbl_f32,
        "{method:?} expected double-rounded f64->f32 to be 0x{dbl_f32:08x}, got 0x{:08x}",
        naive.to_bits()
    );
    assert_ne!(want_f32, dbl_f32);
}

#[test]
fn adversarial_f32_eliminates_double_rounding() {
    // Each case lands within 0.5 f64 ULP of an f32 midpoint on the side
    // opposite its even f32 neighbor, so `RN_f32(RN_f64(exact))` is off by
    // 1 ULP while `RN_f32(RTO_f64(exact))` produces the exact single-rounded f32.
    let check = assert_f32_avoids_double_rounding;

    // Sidak and Holm-Sidak (`exp = 3`): normal Ziv path and `sidak_tiny` (`ToOddDown`).
    for bits in [0x2380_0001_u32, 0x2180_0001_u32] {
        let want = bits + 0x00c0_0000;
        let dbl = want + 1;
        for method in [Method::Sidak, Method::HolmSidak] {
            check(method, &[f32::from_bits(bits)], 3, 0, want, dbl);
        }
    }

    // Benjamini-Yekutieli (`n = 750`, `rank = 1`): normal p-value near f32 midpoint.
    check(
        Method::BY,
        &[f32::from_bits(0x3856_5007)],
        750,
        0,
        0x3e8d_3afb,
        0x3e8d_3afc,
    );

    // Two-stage BKY (`n = 3`, `rank = 1`): `w / (1 - w)` slightly above an f32 midpoint.
    check(
        Method::TwoStageBKY,
        &[f32::from_bits(0x2380_0003)],
        3,
        0,
        0x2440_0005,
        0x2440_0004,
    );

    // QValue(Fixed): `p_f32 * pi0_f64` slightly below an f32 midpoint.
    check(
        Method::QValue(Pi0::fixed(f64::from_bits(0x3fe0_0000_0fff_ffe0)).expect("valid pi0")),
        &[f32::from_bits(0x3e80_0001)],
        1,
        0,
        0x3e00_0001,
        0x3e00_0002,
    );

    // QValue(Lambda): tiny `lambda = 2^-55` pushes exact `3 * p / (1 - lambda)`
    // strictly above an f32 midpoint (`ToOddUp`).
    check(
        Method::QValue(Pi0::lambda(f64::from_bits(((1023 - 55) as u64) << 52)).expect("valid")),
        &[f32::from_bits(0x2380_0003), 0.5, 0.5, 0.5],
        4,
        0,
        0x2440_0005,
        0x2440_0004,
    );

    // QValue(Smoother): spline-weighted exact product lands just above an f32 midpoint
    // whose nearest f64 is the exact midpoint (`0x3f24_8506_1000_0000`).
    let mut smoother_f32 = [0.001_f32; 25];
    smoother_f32[0] = f32::from_bits(0x3742_8de0);
    smoother_f32[15..].copy_from_slice(&[0.1, 0.2, 0.2, 0.5, 0.5, 0.6, 0.6, 0.7, 0.9, 0.96]);
    check(
        Method::QValue(Pi0::smoother()),
        &smoother_f32,
        25,
        0,
        0x3924_2831,
        0x3924_2830,
    );

    // Large-count integer scaling (`n > 2^29`) across integer-ratio methods.
    #[cfg(target_pointer_width = "64")]
    for method in [
        Method::Bonferroni,
        Method::Holm,
        Method::Hochberg,
        Method::Hommel,
        Method::BH,
        Method::TwoStageBH,
    ] {
        check(
            method,
            &[f32::from_bits(0x2f05_f645)],
            4_103_821_594,
            0,
            0x3f00_0005,
            0x3f00_0004,
        );
    }
}

#[test]
#[ignore = "full f32 sweep, run in release mode"]
fn every_f32_from_zero_to_one() {
    assert_eq!(END % WIDTH, 0);
    check_batches((WIDTH..=END).step_by(N));
}
