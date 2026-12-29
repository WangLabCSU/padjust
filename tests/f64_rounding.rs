//! Check every `f64` output bit against exact rational arithmetic.
//! Replay a run with `PROPTEST_RNG_SEED=<seed> cargo test --test f64_rounding`.

mod common;

use num_traits::ToPrimitive;
use padjust::{Method, Pi0};
use proptest::prelude::Rng;

fn check_family(input: &[f64], n: usize) {
    let mut order: Vec<_> = (0..input.len()).collect();
    order.sort_by(|&i, &j| input[i].total_cmp(&input[j]));
    let sorted: Vec<f64> = order.iter().map(|&i| input[i]).collect();

    common::for_each_exact_reference(&sorted, n, |method, want| {
        let mut actual = input.to_vec();
        method.adjust_with_n(&mut actual, n).unwrap();
        for (rank, &i) in order.iter().enumerate() {
            let expected = want[rank].to_f64().unwrap().min(1.0);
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
    let normal = f64::MIN_POSITIVE.to_bits();
    let one = 1.0_f64.to_bits();
    for case in 0..32 {
        let n = rng.random_range(3..=8);
        let input: Vec<_> = (0..n)
            .map(|i| match (case % 4, i) {
                (0, _) => rng.random_range(0.0..=1.0),
                (1, _) => f64::from_bits(rng.random_range(1..normal)),
                (2, _) => f64::from_bits(rng.random_range(normal..=one)),
                (_, 0) => f64::from_bits(rng.random_range(normal - 32..=normal + 32)),
                (_, 1) => f64::from_bits(rng.random_range(one - 32..=one)),
                (_, _) => f64::from_bits(rng.random_range(0..=one)),
            })
            .collect();
        check_family(&input, n);
    }
}

#[test]
fn random_non_degenerate_smoother_families() {
    let mut runner = common::seeded_runner();
    let rng = runner.rng();
    for _ in 0..16 {
        let n = rng.random_range(22..=28);
        let mut input: Vec<f64> = (0..n - 1)
            .map(|i| {
                if i % 2 == 0 {
                    rng.random_range(0.0..0.05)
                } else {
                    rng.random_range(0.05..0.80)
                }
            })
            .collect();
        // With `n >= 22`, one value in `[0.95, 1.0]`, and at most half the rest
        // in `[0.05, 0.80)`, the smoother pi0 is provably bounded in `(0.10, 0.92)`.
        input.push(rng.random_range(0.95..=1.0));

        let mut bh = input.clone();
        let mut sm = input.clone();
        Method::BH.adjust(&mut bh).unwrap();
        Method::QValue(Pi0::smoother()).adjust(&mut sm).unwrap();
        assert!(
            sm[n - 1] < bh[n - 1],
            "expected non-degenerate smoother pi0 < 1 for input={input:?}"
        );

        check_family(&input, n);
    }
}

#[test]
fn rounding_boundaries() {
    check_family(&[0.001, 0.01, 0.04, 0.2, 0.96], 8);
    check_family(
        &[
            f64::MIN_POSITIVE,
            1e-300,
            1e-200,
            0.5,
            0.5 + f64::EPSILON / 2.0,
            1.0,
        ],
        6,
    );
    check_family(&[0.001, 0.0023, 0.009, 0.015, 0.05, 0.2, 0.96], 65);
    check_family(
        &[
            f64::from_bits(0.5_f64.to_bits() - 1),
            f64::from_bits(0.25_f64.to_bits() + 1),
            0.999_999_992_549_419_4,
            1e-16,
        ],
        4,
    );
}

#[test]
fn by_resolves_sub_105_bit_midpoints_exactly() {
    // Constructed via continued fractions to land within 105..107 bits of an f64 midpoint,
    // forcing the small-n exact rational and large-n adaptive Ziv fallbacks.
    for &(n, p_bits, want_bits) in &[
        (
            64_usize,
            0x3f38_e8bb_bf4e_d5e6_u64,
            0x3fbd_8aa1_c2ca_8a6a_u64,
        ),
        (65, 0x3f39_ccfe_3958_1d98, 0x3fbf_2d89_d0eb_d6ef),
        (100, 0x3f21_df0b_b5db_a7a6, 0x3fb2_1b40_78bd_e88c),
        (1000, 0x3f19_3e8f_7f5d_bf4f, 0x3fe7_1130_64af_af01),
    ] {
        let mut p = [f64::from_bits(p_bits)];
        Method::BY.adjust_with_n(&mut p, n).expect("valid");
        assert_eq!(
            p[0].to_bits(),
            want_bits,
            "BY sub-105-bit midpoint failed for n={n}: got 0x{:016x}, want 0x{want_bits:016x}",
            p[0].to_bits()
        );
    }
}

#[test]
fn qvalue_smoother_resolves_sub_105_bit_midpoint_exactly() {
    let mut smoother_p = [0.01_f64; 25];
    smoother_p[0] = f64::from_bits(0x3eed_a95c_c463_0d36);
    smoother_p[15..].copy_from_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96]);
    Method::QValue(Pi0::smoother())
        .adjust(&mut smoother_p)
        .expect("valid");
    assert_eq!(smoother_p[0].to_bits(), 0x3f2b_a8cd_942e_93d9);
}
