//! Exact-rational oracle regression tests verifying bit-exact IEEE 754
//! round-to-nearest-even results on normal `f64` inputs across all methods.

use padjust::{Method, Pi0};

struct OracleCase {
    name: &'static str,
    n: usize,
    input: &'static [u64],
    expected: &'static [(Method, &'static [u64])],
}

fn check_oracle(case: &OracleCase) {
    for &(method, want_bits) in case.expected {
        let mut buf: Vec<f64> = case.input.iter().map(|&b| f64::from_bits(b)).collect();
        method
            .adjust_with_n(&mut buf, case.n)
            .expect("valid normal p-values");
        let got_bits: Vec<u64> = buf.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            got_bits, want_bits,
            "mismatch in {} for {method:?} (n={})",
            case.name, case.n
        );
    }
}

const MIXED_NORMAL_PADDED_INPUT: &[u64] = &[
    0x3f50_624d_d2f1_a9fc,
    0x3f84_7ae1_47ae_147b,
    0x3fa4_7ae1_47ae_147b,
    0x3fc9_9999_9999_999a,
    0x3fee_b851_eb85_1eb8,
];
const MIXED_NORMAL_PADDED_CASE: OracleCase = OracleCase {
    name: "mixed_normal_padded",
    n: 8,
    input: MIXED_NORMAL_PADDED_INPUT,
    expected: &[
        (
            Method::None,
            &[
                0x3f50_624d_d2f1_a9fc,
                0x3f84_7ae1_47ae_147b,
                0x3fa4_7ae1_47ae_147b,
                0x3fc9_9999_9999_999a,
                0x3fee_b851_eb85_1eb8,
            ],
        ),
        (
            Method::Bonferroni,
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fb4_7ae1_47ae_147b,
                0x3fd4_7ae1_47ae_147b,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Holm,
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fb1_eb85_1eb8_51ec,
                0x3fce_b851_eb85_1eb8,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Hochberg,
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fb1_eb85_1eb8_51ec,
                0x3fce_b851_eb85_1eb8,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Hommel,
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fb1_eb85_1eb8_51ec,
                0x3fce_b851_eb85_1eb8,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::BH,
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fa4_7ae1_47ae_147b,
                0x3fbb_4e81_b4e8_1b4f,
                0x3fd9_9999_9999_999a,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::BY,
            &[
                0x3f96_43c2_7166_9357,
                0x3fbb_d4b3_0dc0_382d,
                0x3fd2_8dcc_b3d5_7ac8,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Sidak,
            &[
                0x3f80_53a7_3c03_046a,
                0x3fb3_c700_f2df_e3ce,
                0x3fd1_d4c0_cda5_b5e0,
                0x3fea_a19c_4773_dcf2,
                0x3fef_ffff_ffff_196a,
            ],
        ),
        (
            Method::HolmSidak,
            &[
                0x3f80_53a7_3c03_046a,
                0x3fb1_642a_5501_2e82,
                0x3fcb_ce97_be48_80eb,
                0x3fe5_83a5_3b8e_4b88,
                0x3fef_fffa_a19c_4774,
            ],
        ),
        (
            Method::TwoStageBH,
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fa1_eb85_1eb8_51ec,
                0x3fb4_7ae1_47ae_147b,
                0x3fd0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
        ),
        (
            Method::TwoStageBKY,
            &[
                0x3f80_8421_0842_1084,
                0x3fa2_91e8_1fd5_8dee,
                0x3fb6_42c8_590b_2164,
                0x3fd5_5555_5555_5556,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::bootstrap()),
            &[
                0x3f75_8ed2_3081_58ed,
                0x3f9a_f286_bca1_af29,
                0x3fb1_f704_7dc1_1f70,
                0x3fd0_d794_35e5_0d7a,
                0x3fe5_0d79_435e_50d8,
            ],
        ),
        (
            Method::QValue(Pi0::smoother()),
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fa4_7ae1_47ae_147b,
                0x3fbb_4e81_b4e8_1b4f,
                0x3fd9_9999_9999_999a,
                0x3ff0_0000_0000_0000,
            ],
        ),
    ],
};

#[test]
fn oracle_mixed_normal_padded() {
    check_oracle(&MIXED_NORMAL_PADDED_CASE);
    let runtime_cases: &[(Method, &[u64])] = &[
        (
            Method::QValue(Pi0::fixed(0.6).expect("valid")),
            &[
                0x3f73_a92a_3055_3261,
                0x3f98_9374_bc6a_7efa,
                0x3fb0_624d_d2f1_a9fc,
                0x3fce_b851_eb85_1eb8,
                0x3fe3_3333_3333_3333,
            ],
        ),
        (
            Method::QValue(Pi0::fixed(f64::MIN_POSITIVE).expect("valid")),
            &[
                0x0000_20c4_9ba5_e354,
                0x0000_a3d7_0a3d_70a4,
                0x0001_b4e8_1b4e_81b5,
                0x0006_6666_6666_6666,
                0x0010_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(0.5).expect("valid")),
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fa4_7ae1_47ae_147b,
                0x3fbb_4e81_b4e8_1b4f,
                0x3fd9_9999_9999_999a,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(1e-300).expect("valid")),
            &[
                0x3f80_624d_d2f1_a9fc,
                0x3fa4_7ae1_47ae_147b,
                0x3fbb_4e81_b4e8_1b4f,
                0x3fd9_9999_9999_999a,
                0x3ff0_0000_0000_0000,
            ],
        ),
    ];
    for &(method, want_bits) in runtime_cases {
        let mut buf: Vec<f64> = MIXED_NORMAL_PADDED_INPUT
            .iter()
            .map(|&b| f64::from_bits(b))
            .collect();
        method.adjust_with_n(&mut buf, 8).expect("valid");
        let got_bits: Vec<u64> = buf.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            got_bits, want_bits,
            "mismatch in mixed_normal_padded for {method:?}"
        );
    }
}

const EXTREME_EXPONENTS_INPUT: &[u64] = &[
    0x0010_0000_0000_0000,
    0x01a5_6e1f_c2f8_f359,
    0x1668_7e92_154e_f7ac,
    0x3fe0_0000_0000_0000,
    0x3fe0_0000_0000_0001,
    0x3ff0_0000_0000_0000,
];
const EXTREME_EXPONENTS_CASE: OracleCase = OracleCase {
    name: "extreme_exponents",
    n: 6,
    input: EXTREME_EXPONENTS_INPUT,
    expected: &[
        (
            Method::None,
            &[
                0x0010_0000_0000_0000,
                0x01a5_6e1f_c2f8_f359,
                0x1668_7e92_154e_f7ac,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0001,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Bonferroni,
            &[
                0x0038_0000_0000_0000,
                0x01d0_1297_d23a_b683,
                0x1692_5eed_8ffb_39c1,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Holm,
            &[
                0x0038_0000_0000_0000,
                0x01ca_c9a7_b3b7_302f,
                0x1688_7e92_154e_f7ac,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Hochberg,
            &[
                0x0038_0000_0000_0000,
                0x01ca_c9a7_b3b7_302f,
                0x1688_7e92_154e_f7ac,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Hommel,
            &[
                0x0038_0000_0000_0000,
                0x01ca_c9a7_b3b7_302f,
                0x1688_7e92_154e_f7ac,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::BH,
            &[
                0x0038_0000_0000_0000,
                0x01c0_1297_d23a_b683,
                0x1678_7e92_154e_f7ac,
                0x3fe3_3333_3333_3334,
                0x3fe3_3333_3333_3334,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::BY,
            &[
                0x004d_6666_6666_6666,
                0x01d3_b060_6187_ec60,
                0x168e_0172_f3b3_ef66,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Sidak,
            &[
                0x0038_0000_0000_0000,
                0x01d0_1297_d23a_b683,
                0x1692_5eed_8ffb_39c1,
                0x3fef_8000_0000_0000,
                0x3fef_8000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::HolmSidak,
            &[
                0x0038_0000_0000_0000,
                0x01ca_c9a7_b3b7_302f,
                0x1688_7e92_154e_f7ac,
                0x3fec_0000_0000_0000,
                0x3fec_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::TwoStageBH,
            &[
                0x0038_0000_0000_0000,
                0x01ba_c9a7_b3b7_302f,
                0x1670_5461_6389_fa73,
                0x3fd3_3333_3333_3334,
                0x3fd3_3333_3333_3334,
                0x3fe0_0000_0000_0000,
            ],
        ),
        (
            Method::TwoStageBKY,
            &[
                0x0038_0000_0000_0000,
                0x01ba_c9a7_b3b7_302f,
                0x1670_5461_6389_fa73,
                0x3fdb_6db6_db6d_b6de,
                0x3fdb_6db6_db6d_b6de,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::bootstrap()),
            &[
                0x0029_435e_50d7_9436,
                0x01b0_eb26_8c73_b2a5,
                0x1669_c899_c596_7df8,
                0x3fd4_35e5_0d79_4360,
                0x3fd4_35e5_0d79_4360,
                0x3fe0_d794_35e5_0d79,
            ],
        ),
        (
            Method::QValue(Pi0::smoother()),
            &[
                0x0038_0000_0000_0000,
                0x01c0_1297_d23a_b683,
                0x1678_7e92_154e_f7ac,
                0x3fe3_3333_3333_3334,
                0x3fe3_3333_3333_3334,
                0x3ff0_0000_0000_0000,
            ],
        ),
    ],
};

#[test]
fn oracle_extreme_exponents() {
    check_oracle(&EXTREME_EXPONENTS_CASE);
    let runtime_cases: &[(Method, &[u64])] = &[
        (
            Method::QValue(Pi0::fixed(0.6).expect("valid")),
            &[
                0x002c_cccc_cccc_cccc,
                0x01b3_4982_fc46_749d,
                0x166d_64af_4cc5_2934,
                0x3fd7_0a3d_70a3_d70b,
                0x3fd7_0a3d_70a3_d70b,
                0x3fe3_3333_3333_3333,
            ],
        ),
        (
            Method::QValue(Pi0::fixed(f64::MIN_POSITIVE).expect("valid")),
            &[
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x0009_9999_9999_999a,
                0x0009_9999_9999_999a,
                0x0010_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(0.5).expect("valid")),
            &[
                0x0038_0000_0000_0000,
                0x01c0_1297_d23a_b683,
                0x1678_7e92_154e_f7ac,
                0x3fe3_3333_3333_3334,
                0x3fe3_3333_3333_3334,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(1e-300).expect("valid")),
            &[
                0x0034_0000_0000_0000,
                0x01ba_c9a7_b3b7_302f,
                0x1674_6979_bc6c_790f,
                0x3fe0_0000_0000_0001,
                0x3fe0_0000_0000_0001,
                0x3fea_aaaa_aaaa_aaab,
            ],
        ),
    ];
    for &(method, want_bits) in runtime_cases {
        let mut buf: Vec<f64> = EXTREME_EXPONENTS_INPUT
            .iter()
            .map(|&b| f64::from_bits(b))
            .collect();
        method.adjust_with_n(&mut buf, 6).expect("valid");
        let got_bits: Vec<u64> = buf.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            got_bits, want_bits,
            "mismatch in extreme_exponents for {method:?}"
        );
    }
}

const BY_65_NORMAL_INPUT: &[u64] = &[
    0x3f50_624d_d2f1_a9fc,
    0x3f62_d773_18fc_5048,
    0x3f82_6e97_8d4f_df3b,
    0x3f8e_b851_eb85_1eb8,
    0x3fa9_9999_9999_999a,
    0x3fc9_9999_9999_999a,
    0x3fee_b851_eb85_1eb8,
];
const BY_65_NORMAL_CASE: OracleCase = OracleCase {
    name: "by_65_normal",
    n: 65,
    input: BY_65_NORMAL_INPUT,
    expected: &[
        (
            Method::None,
            &[
                0x3f50_624d_d2f1_a9fc,
                0x3f62_d773_18fc_5048,
                0x3f82_6e97_8d4f_df3b,
                0x3f8e_b851_eb85_1eb8,
                0x3fa9_9999_9999_999a,
                0x3fc9_9999_9999_999a,
                0x3fee_b851_eb85_1eb8,
            ],
        ),
        (
            Method::Bonferroni,
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fc3_22d0_e560_4189,
                0x3fe2_b851_eb85_1eb8,
                0x3fef_3333_3333_3333,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Holm,
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fc2_d773_18fc_5048,
                0x3fe2_24dd_2f1a_9fbe,
                0x3fed_c28f_5c28_f5c2,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Hochberg,
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fc2_d773_18fc_5048,
                0x3fe2_24dd_2f1a_9fbe,
                0x3fed_c28f_5c28_f5c2,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Hommel,
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fc2_d773_18fc_5048,
                0x3fe1_db22_d0e5_6041,
                0x3fed_c28f_5c28_f5c2,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::BH,
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fb3_22d0_e560_4189,
                0x3fc8_f5c2_8f5c_28f5,
                0x3fcf_3333_3333_3333,
                0x3fe4_cccc_cccc_cccd,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::BY,
            &[
                0x3fd3_cc70_247d_badf,
                0x3fd6_c4b4_29f6_fd4d,
                0x3fed_b2a8_36bc_984d,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::Sidak,
            &[
                0x3fb0_1e58_09b1_ffc7,
                0x3fc1_cb12_f435_78be,
                0x3fdc_7084_e9f0_f191,
                0x3fe4_04c7_aebb_acee,
                0x3fee_dbf8_de1a_0ad0,
                0x3fef_fffe_f266_895a,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::HolmSidak,
            &[
                0x3fb0_1e58_09b1_ffc7,
                0x3fc1_8a08_e352_df32,
                0x3fdb_ca6a_e456_cf25,
                0x3fe3_7682_2ace_6b20,
                0x3fee_9977_65c0_8a1d,
                0x3fef_fffc_c93f_6aaa,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::TwoStageBH,
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fb2_d773_18fc_5048,
                0x3fc8_3126_e978_d4fd,
                0x3fcd_c28f_5c28_f5c2,
                0x3fe3_851e_b851_eb85,
                0x3fed_89d8_9d89_d89e,
                0x3fed_89d8_9d89_d89e,
            ],
        ),
        (
            Method::TwoStageBKY,
            &[
                0x3fb1_cbfa_8629_11cc,
                0x3fb4_56a8_e5e9_e496,
                0x3fcd_d470_5ff5_e61d,
                0x3fd3_633b_3488_c175,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::bootstrap()),
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fb3_22d0_e560_4189,
                0x3fc8_f5c2_8f5c_28f5,
                0x3fcf_3333_3333_3333,
                0x3fe4_cccc_cccc_cccd,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::smoother()),
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fb3_22d0_e560_4189,
                0x3fc8_f5c2_8f5c_28f5,
                0x3fcf_3333_3333_3333,
                0x3fe4_cccc_cccc_cccd,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
    ],
};

#[test]
fn oracle_by_65_normal() {
    check_oracle(&BY_65_NORMAL_CASE);
    let runtime_cases: &[(Method, &[u64])] = &[
        (
            Method::QValue(Pi0::fixed(0.6).expect("valid")),
            &[
                0x3fa3_f7ce_d916_872b,
                0x3fa6_f694_4673_81d8,
                0x3fbd_f3b6_45a1_cac0,
                0x3fc2_b851_eb85_1eb8,
                0x3fd8_f5c2_8f5c_28f6,
                0x3fe3_3333_3333_3333,
                0x3fe3_3333_3333_3333,
            ],
        ),
        (
            Method::QValue(Pi0::fixed(f64::MIN_POSITIVE).expect("valid")),
            &[
                0x0001_0a3d_70a3_d70a,
                0x0001_322d_0e56_0419,
                0x0003_1eb8_51eb_851f,
                0x0003_e666_6666_6666,
                0x000a_6666_6666_6667,
                0x0010_0000_0000_0000,
                0x0010_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(0.5).expect("valid")),
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fb3_22d0_e560_4189,
                0x3fc8_f5c2_8f5c_28f5,
                0x3fcf_3333_3333_3333,
                0x3fe4_cccc_cccc_cccd,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(1e-300).expect("valid")),
            &[
                0x3fb0_a3d7_0a3d_70a4,
                0x3fb3_22d0_e560_4189,
                0x3fc8_f5c2_8f5c_28f5,
                0x3fcf_3333_3333_3333,
                0x3fe4_cccc_cccc_cccd,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ],
        ),
    ];
    for &(method, want_bits) in runtime_cases {
        let mut buf: Vec<f64> = BY_65_NORMAL_INPUT
            .iter()
            .map(|&b| f64::from_bits(b))
            .collect();
        method.adjust_with_n(&mut buf, 65).expect("valid");
        let got_bits: Vec<u64> = buf.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            got_bits, want_bits,
            "mismatch in by_65_normal for {method:?}"
        );
    }
}

const SIDAK_MIDPOINTS_INPUT: &[u64] = &[
    0x3fdf_ffff_ffff_ffff,
    0x3fd0_0000_0000_0001,
    0x3fef_ffff_fc00_0000,
    0x3c9c_d2b2_97d8_89bc,
];
const SIDAK_MIDPOINTS_CASE: OracleCase = OracleCase {
    name: "sidak_midpoints",
    n: 4,
    input: SIDAK_MIDPOINTS_INPUT,
    expected: &[
        (
            Method::None,
            &[
                0x3fdf_ffff_ffff_ffff,
                0x3fd0_0000_0000_0001,
                0x3fef_ffff_fc00_0000,
                0x3c9c_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::Bonferroni,
            &[
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::Holm,
            &[
                0x3fef_ffff_ffff_ffff,
                0x3fe8_0000_0000_0002,
                0x3fef_ffff_ffff_ffff,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::Hochberg,
            &[
                0x3fef_ffff_fc00_0000,
                0x3fe8_0000_0000_0002,
                0x3fef_ffff_fc00_0000,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::Hommel,
            &[
                0x3fef_ffff_fc00_0000,
                0x3fe7_ffff_ffff_ffff,
                0x3fef_ffff_fc00_0000,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::BH,
            &[
                0x3fe5_5555_5555_5555,
                0x3fe0_0000_0000_0001,
                0x3fef_ffff_fc00_0000,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::BY,
            &[
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x3cce_0624_b381_8f79,
            ],
        ),
        (
            Method::Sidak,
            &[
                0x3fee_0000_0000_0000,
                0x3fe5_e000_0000_0001,
                0x3ff0_0000_0000_0000,
                0x3cbc_d2b2_97d8_89bb,
            ],
        ),
        (
            Method::HolmSidak,
            &[
                0x3fe7_ffff_ffff_ffff,
                0x3fe2_8000_0000_0001,
                0x3fef_ffff_fc00_0000,
                0x3cbc_d2b2_97d8_89bb,
            ],
        ),
        (
            Method::TwoStageBH,
            &[
                0x3fdf_ffff_ffff_ffff,
                0x3fd8_0000_0000_0002,
                0x3fe0_0000_0000_0001,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::TwoStageBKY,
            &[
                0x3fef_ffff_ffff_fffe,
                0x3fe3_3333_3333_3335,
                0x3ff0_0000_0000_0000,
                0x3cbc_d2b2_97d8_89bf,
            ],
        ),
        (
            Method::QValue(Pi0::bootstrap()),
            &[
                0x3fe0_d794_35e5_0d79,
                0x3fd9_435e_50d7_9437,
                0x3fe9_435e_4daf_286c,
                0x3cb6_c149_a04c_a2a2,
            ],
        ),
        (
            Method::QValue(Pi0::smoother()),
            &[
                0x3fe5_5555_5555_5555,
                0x3fe0_0000_0000_0001,
                0x3fef_ffff_fc00_0000,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
    ],
};

#[test]
fn oracle_sidak_midpoints() {
    check_oracle(&SIDAK_MIDPOINTS_CASE);
    let runtime_cases: &[(Method, &[u64])] = &[
        (
            Method::QValue(Pi0::fixed(0.6).expect("valid")),
            &[
                0x3fd9_9999_9999_9999,
                0x3fd3_3333_3333_3334,
                0x3fe3_3333_30cc_cccd,
                0x3cb1_4b37_f4b5_1f71,
            ],
        ),
        (
            Method::QValue(Pi0::fixed(f64::MIN_POSITIVE).expect("valid")),
            &[
                0x000a_aaaa_aaaa_aaaa,
                0x0008_0000_0000_0000,
                0x000f_ffff_fe00_0000,
                0x0000_0000_0000_0002,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(0.5).expect("valid")),
            &[
                0x3fd5_5555_5555_5555,
                0x3fd0_0000_0000_0001,
                0x3fdf_ffff_fc00_0000,
                0x3cac_d2b2_97d8_89bc,
            ],
        ),
        (
            Method::QValue(Pi0::lambda(1e-300).expect("valid")),
            &[
                0x3fe5_5555_5555_5555,
                0x3fe0_0000_0000_0001,
                0x3fef_ffff_fc00_0000,
                0x3cbc_d2b2_97d8_89bc,
            ],
        ),
    ];
    for &(method, want_bits) in runtime_cases {
        let mut buf: Vec<f64> = SIDAK_MIDPOINTS_INPUT
            .iter()
            .map(|&b| f64::from_bits(b))
            .collect();
        method.adjust_with_n(&mut buf, 4).expect("valid");
        let got_bits: Vec<u64> = buf.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            got_bits, want_bits,
            "mismatch in sidak_midpoints for {method:?}"
        );
    }
}

#[test]
fn adversarial_sub_105_bit_midpoints_match_exact_oracle() {
    // BY at n = 64, 65, 100, 1000 constructed via continued fractions to land
    // within 105..107 bits (4.6e-17 .. 2.5e-16 ULP) of an f64 midpoint,
    // forcing the exact small-n rational and adaptive-precision Ziv fallbacks.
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

    // QValue(Smoother) constructed via continued fractions to land 1.72e-16 ULP
    // (~105.4 bits) above an f64 midpoint, forcing the exact BigUint rational fallback.
    let mut smoother_p = [0.01_f64; 25];
    smoother_p[0] = f64::from_bits(0x3eed_a95c_c463_0d36);
    smoother_p[15..].copy_from_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96]);
    Method::QValue(Pi0::smoother())
        .adjust(&mut smoother_p)
        .expect("valid");
    assert_eq!(
        smoother_p[0].to_bits(),
        0x3f2b_a8cd_942e_93d9,
        "QValue(Smoother) 105-bit midpoint failed: got 0x{:016x}",
        smoother_p[0].to_bits()
    );

    // Sidak and Holm-Sidak at 2^-108 below a midpoint and at an exact midpoint.
    let below_half = f64::from_bits(0.5_f64.to_bits() - 1);
    let mut s = [below_half];
    Method::Sidak.adjust_with_n(&mut s, 2).expect("valid");
    assert_eq!(s[0].to_bits(), 0.75_f64.to_bits() - 1);

    let mut hs = [below_half, 0.9];
    Method::HolmSidak.adjust(&mut hs).expect("valid");
    assert_eq!(hs[0].to_bits(), 0.75_f64.to_bits() - 1);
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
    // Each case below is constructed so the exact mathematical result lands
    // within 0.5 ULP of `f64` from an `f32` midpoint on the side opposite its
    // even `f32` neighbor, meaning `RN_f32(RN_f64(exact))` is WRONG by 1 ULP
    // while `RN_f32(RTO_f64(exact))` produces the exact single-rounded `f32`.
    let check = assert_f32_avoids_double_rounding;

    // Sidak and Holm-Sidak (`exp = 3`): both normal Ziv path and `sidak_tiny` (`ToOddDown`).
    check(
        Method::Sidak,
        &[f32::from_bits(0x2380_0001)],
        3,
        0,
        0x2440_0001,
        0x2440_0002,
    );
    check(
        Method::HolmSidak,
        &[f32::from_bits(0x2380_0001)],
        3,
        0,
        0x2440_0001,
        0x2440_0002,
    );
    check(
        Method::Sidak,
        &[f32::from_bits(0x2180_0001)],
        3,
        0,
        0x2240_0001,
        0x2240_0002,
    );
    check(
        Method::HolmSidak,
        &[f32::from_bits(0x2180_0001)],
        3,
        0,
        0x2240_0001,
        0x2240_0002,
    );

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

    // Large-count integer scaling (`n > 2^29`) across Bonferroni, Holm, Hochberg,
    // Hommel, BH, and TwoStageBH.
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
