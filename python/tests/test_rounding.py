from fractions import Fraction
import math
import os
import random
import struct
import sys

import numpy as np
import pytest

from padjust import Method, Pi0


def _seeded_rng() -> tuple[int, random.Random]:
    env_seed = os.environ.get("PADJUST_TEST_SEED")
    seed = int(env_seed) if env_seed is not None else random.SystemRandom().getrandbits(64)
    return seed, random.Random(seed)


def _f32_from_bits(bits: int) -> np.float32:
    return np.frombuffer(struct.pack("<I", bits), dtype="<f4")[0].astype(np.float32)


def _f32_to_bits(val: np.float32) -> int:
    return int(np.array(val, dtype=np.float32).view(np.uint32))


def _f64_from_bits(bits: int) -> np.float64:
    return np.frombuffer(struct.pack("<Q", bits), dtype="<f8")[0].astype(np.float64)


def _f64_to_bits(val: np.float64) -> int:
    return int(np.array(val, dtype=np.float64).view(np.uint64))


def _round_fraction_to_f64(value: Fraction) -> np.float64:
    if value <= 0:
        return np.float64(0.0)
    if value >= 1:
        return np.float64(1.0)
    # Python's float(Fraction) computes the correctly rounded IEEE 754 binary64 value.
    return np.float64(float(value))


def _round_fraction_to_f32(value: Fraction) -> np.float32:
    if value <= 0:
        return np.float32(0.0)
    if value >= 1:
        return np.float32(1.0)
    num, den = value.numerator, value.denominator
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if num < (den << exp):
            exp -= 1
    else:
        if (num << (-exp)) < den:
            exp -= 1
    lsb = max(exp - 23, -149)
    quot, rem = divmod(num << (-lsb), den)
    twice_rem = rem << 1
    if twice_rem > den or (twice_rem == den and (quot & 1) == 1):
        quot += 1
    return np.float32(math.ldexp(quot, lsb))


_SMOOTHER_WEIGHTS = (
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
)

_LAMBDA_GRID = tuple(
    Fraction.from_float(0.95 if j == 18 else 0.05 + j * 0.05) for j in range(19)
)


def _exact_sidak(p: Fraction, exp: int) -> Fraction:
    den = p.denominator**exp
    comp = (p.denominator - p.numerator) ** exp
    return Fraction(den - comp, den)


def _exact_bootstrap_pi0(padded: list[Fraction]) -> Fraction:
    one = Fraction(1)
    if padded[-1] < _LAMBDA_GRID[-1]:
        return one
    n = Fraction(len(padded))
    estimates = []
    for lam in _LAMBDA_GRID:
        w = Fraction(sum(1 for x in padded if x >= lam))
        denom = n * (one - lam)
        var = w * (n - w) / (n * denom * denom)
        estimates.append((w / denom, var))
    estimates.sort(key=lambda item: item[0])
    target = (estimates[1][0] + 4 * estimates[2][0]) / 5
    best_pi0, _ = min(estimates, key=lambda item: item[1] + (item[0] - target) ** 2)
    return min(best_pi0, one)


def _exact_smoother_pi0(padded: list[Fraction]) -> Fraction:
    one = Fraction(1)
    if padded[-1] < _LAMBDA_GRID[-1]:
        return one
    n = Fraction(len(padded))
    pi0 = Fraction(0)
    for lam, weight in zip(_LAMBDA_GRID, _SMOOTHER_WEIGHTS):
        w = Fraction(sum(1 for x in padded if x >= lam))
        pi0 += Fraction.from_float(weight) * w / (n * (one - lam))
    if pi0 <= 0 or pi0 >= one:
        return one
    return pi0


def _exact_rational_adjust(
    sorted_p: list[Fraction], n: int, include_sidak: bool = True
) -> list[tuple[Method, list[Fraction]]]:
    m = len(sorted_p)
    one = Fraction(1)
    padded = sorted_p + [one] * (n - m)

    bonf = [min(p * n, one) for p in sorted_p]

    holm = []
    running = Fraction(0)
    for i, p in enumerate(sorted_p):
        running = max(running, p * (n - i))
        holm.append(min(running, one))

    hoch = [Fraction(0)] * m
    running = one
    for i in range(m - 1, -1, -1):
        running = min(running, sorted_p[i] * (n - i))
        hoch[i] = running

    bh = [Fraction(0)] * m
    running = one
    for i in range(m - 1, -1, -1):
        running = min(running, sorted_p[i] * n / (i + 1))
        bh[i] = running

    harmonic = sum((Fraction(1, k) for k in range(1, n + 1)), Fraction(0))
    by = [Fraction(0)] * m
    running = one
    for i in range(m - 1, -1, -1):
        running = min(running, sorted_p[i] * n * harmonic / (i + 1))
        by[i] = running

    # Exact Hommel via Meijer, Krebs & Goeman (2019) Theorem 1.
    c = [one] * (n + 1)
    for j in range(1, n + 1):
        best = one
        for k in range(1, j + 1):
            pk = padded[n - j + k - 1]
            best = min(best, pk * j / k)
        c[j] = best
    s = [Fraction(0)] * (n + 2)
    for j in range(n, 0, -1):
        s[j] = max(s[j + 1], c[j])
    hommel = [
        min(min(max(s[h + 1], p * h) for h in range(0, n + 1)), one)
        for p in sorted_p
    ]

    pi0_fixed = Fraction.from_float(0.7)
    q_fixed = [min(v * pi0_fixed, one) for v in bh]

    lam = Fraction(1, 2)
    above = sum(1 for p in padded if p >= lam)
    pi0_lam = one if above == 0 else min(Fraction(above, n) / (one - lam), one)
    q_lam = [min(v * pi0_lam, one) for v in bh]

    pi0_boot = _exact_bootstrap_pi0(padded)
    q_boot = [min(v * pi0_boot, one) for v in bh]

    pi0_smooth = _exact_smoother_pi0(padded)
    q_smooth = [min(v * pi0_smooth, one) for v in bh]

    tsbh = []
    for i in range(m):
        best = bh[i]
        for r1 in range(1, m + 1):
            t_first = bh[r1 - 1]
            cand = t_first if r1 == n else max(t_first, bh[i] * (n - r1) / n)
            best = min(best, cand)
        tsbh.append(min(best, one))

    tsbky = [one if b >= one else min(b / (one - b), one) for b in tsbh]

    results = [
        (Method.Bonferroni, bonf),
        (Method.Holm, holm),
        (Method.Hochberg, hoch),
        (Method.Hommel, hommel),
        (Method.BH, bh),
        (Method.BY, by),
        (Method.QValue(Pi0.fixed(0.7)), q_fixed),
        (Method.QValue(Pi0.from_lambda(0.5)), q_lam),
        (Method.QValue(Pi0.bootstrap()), q_boot),
        (Method.QValue(Pi0.smoother()), q_smooth),
        (Method.TwoStageBH, tsbh),
        (Method.TwoStageBKY, tsbky),
    ]
    if include_sidak:
        sidak = [_exact_sidak(p, n) for p in sorted_p]
        holm_sidak = []
        running = Fraction(0)
        for i, p in enumerate(sorted_p):
            running = max(running, _exact_sidak(p, n - i))
            holm_sidak.append(min(running, one))
        results.extend([(Method.Sidak, sidak), (Method.HolmSidak, holm_sidak)])
    return results


# ---------------------------------------------------------------------------
# f32 double-rounding elimination (mirrors tests/f32_rounding.rs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", [Method.Sidak, Method.HolmSidak])
@pytest.mark.parametrize("bits", [0x2380_0001, 0x2180_0001])
def test_f32_sidak_and_holm_sidak_avoid_double_rounding(method, bits):
    want = bits + 0x00C0_0000
    raw = np.array([_f32_from_bits(bits)], dtype=np.float32)

    got_copy = method.adjust(raw, n=3)
    assert got_copy.dtype == np.float32
    assert _f32_to_bits(got_copy[0]) == want

    buf = raw.copy()
    method.adjust(buf, n=3, inplace=True)
    assert _f32_to_bits(buf[0]) == want


def test_f32_by_avoids_double_rounding():
    raw = np.array([_f32_from_bits(0x3856_5007)], dtype=np.float32)
    got = Method.BY.adjust(raw, n=750)
    assert _f32_to_bits(got[0]) == 0x3E8D_3AFB


def test_f32_two_stage_bky_avoids_double_rounding():
    raw = np.array([_f32_from_bits(0x2380_0003)], dtype=np.float32)
    got = Method.TwoStageBKY.adjust(raw, n=3)
    assert _f32_to_bits(got[0]) == 0x2440_0005


def test_f32_qvalue_fixed_avoids_double_rounding():
    pi0 = float(_f64_from_bits(0x3FE0_0000_0FFF_FFE0))
    raw = np.array([_f32_from_bits(0x3E80_0001)], dtype=np.float32)
    got = Method.QValue(Pi0.fixed(pi0)).adjust(raw, n=1)
    assert _f32_to_bits(got[0]) == 0x3E00_0001


def test_f32_qvalue_lambda_avoids_double_rounding():
    lam = float(_f64_from_bits((1023 - 55) << 52))
    raw = np.array([_f32_from_bits(0x2380_0003), 0.5, 0.5, 0.5], dtype=np.float32)
    got = Method.QValue(Pi0.from_lambda(lam)).adjust(raw, n=4)
    assert _f32_to_bits(got[0]) == 0x2440_0005


def test_f32_qvalue_smoother_avoids_double_rounding():
    raw = np.full(25, 0.001, dtype=np.float32)
    raw[0] = _f32_from_bits(0x3742_8DE0)
    raw[15:] = [0.1, 0.2, 0.2, 0.5, 0.5, 0.6, 0.6, 0.7, 0.9, 0.96]

    got_copy = Method.QValue(Pi0.smoother()).adjust(raw)
    assert got_copy.dtype == np.float32
    assert _f32_to_bits(got_copy[0]) == 0x3924_2831

    buf = raw.copy()
    Method.QValue(Pi0.smoother()).adjust(buf, inplace=True)
    assert _f32_to_bits(buf[0]) == 0x3924_2831


@pytest.mark.skipif(sys.maxsize < 4_103_821_594, reason="requires 64-bit usize")
@pytest.mark.parametrize(
    "method",
    [
        Method.Bonferroni,
        Method.Holm,
        Method.Hochberg,
        Method.Hommel,
        Method.BH,
        Method.TwoStageBH,
    ],
)
def test_f32_large_n_integer_ratio_methods_avoid_double_rounding(method):
    raw = np.array([_f32_from_bits(0x2F05_F645)], dtype=np.float32)
    got = method.adjust(raw, n=4_103_821_594)
    assert _f32_to_bits(got[0]) == 0x3F00_0005


# ---------------------------------------------------------------------------
# f64 sub-105-bit midpoints (mirrors tests/f64_rounding.rs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "p_bits", "want_bits"),
    [
        (64, 0x3F38_E8BB_BF4E_D5E6, 0x3FBD_8AA1_C2CA_8A6A),
        (65, 0x3F39_CCFE_3958_1D98, 0x3FBF_2D89_D0EB_D6EF),
        (100, 0x3F21_DF0B_B5DB_A7A6, 0x3FB2_1B40_78BD_E88C),
        (1000, 0x3F19_3E8F_7F5D_BF4F, 0x3FE7_1130_64AF_AF01),
    ],
)
def test_f64_by_resolves_sub_105_bit_midpoints_exactly(n, p_bits, want_bits):
    raw = np.array([_f64_from_bits(p_bits)], dtype=np.float64)

    got_copy = Method.BY.adjust(raw, n=n)
    assert _f64_to_bits(got_copy[0]) == want_bits

    buf = raw.copy()
    Method.BY.adjust(buf, n=n, inplace=True)
    assert _f64_to_bits(buf[0]) == want_bits


def test_f64_qvalue_smoother_resolves_sub_105_bit_midpoint_exactly():
    raw = np.full(25, 0.01, dtype=np.float64)
    raw[0] = _f64_from_bits(0x3EED_A95C_C463_0D36)
    raw[15:] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96]

    got = Method.QValue(Pi0.smoother()).adjust(raw)
    assert _f64_to_bits(got[0]) == 0x3F2B_A8CD_942E_93D9


# ---------------------------------------------------------------------------
# Subnormals and signed zeros across f32 and f64
# ---------------------------------------------------------------------------


def test_f64_sidak_preserves_subnormals_and_tiny_values():
    raw = np.array([_f64_from_bits(1), 1e-20], dtype=np.float64)
    got = Method.Sidak.adjust(raw)
    assert _f64_to_bits(got[0]) == 2
    assert _f64_to_bits(got[1]) == _f64_to_bits(np.float64(2e-20))


def test_f32_sidak_preserves_subnormals():
    raw = np.array([_f32_from_bits(1), _f32_from_bits(2)], dtype=np.float32)
    got = Method.Sidak.adjust(raw)
    assert _f32_to_bits(got[0]) == 2
    assert _f32_to_bits(got[1]) == 4


_ALL_CONFIGURATIONS = (
    Method.Bonferroni,
    Method.Sidak,
    Method.Holm,
    Method.HolmSidak,
    Method.Hochberg,
    Method.Hommel,
    Method.BH,
    Method.BY,
    Method.TwoStageBH,
    Method.TwoStageBKY,
    Method.QValue(Pi0.bootstrap()),
    Method.QValue(Pi0.smoother()),
    Method.QValue(Pi0.fixed(0.5)),
    Method.QValue(Pi0.from_lambda(0.5)),
)


def test_f64_signed_zero_bits_preserved_across_methods():
    raw = np.array([-0.0, 0.0, 0.25], dtype=np.float64)
    for method in _ALL_CONFIGURATIONS:
        got = method.adjust(raw)
        assert _f64_to_bits(got[0]) == 0x8000_0000_0000_0000, method
        assert _f64_to_bits(got[1]) == 0x0000_0000_0000_0000, method


def test_f32_signed_zero_bits_preserved_across_methods():
    raw = np.array([-0.0, 0.0, 0.25], dtype=np.float32)
    for method in _ALL_CONFIGURATIONS:
        got = method.adjust(raw)
        assert _f32_to_bits(got[0]) == 0x8000_0000, method
        assert _f32_to_bits(got[1]) == 0x0000_0000, method


# ---------------------------------------------------------------------------
# Randomized bit-exact rational verification (f32 and f64, copy and inplace)
# ---------------------------------------------------------------------------


def test_f64_random_families_match_exact_rational_bit_for_bit():
    seed, rng = _seeded_rng()
    normal = _f64_to_bits(np.finfo(np.float64).tiny)
    one = _f64_to_bits(np.float64(1.0))

    for case in range(24):
        m = rng.randint(3, 7)
        n = m + (case % 3)
        raw_vals = []
        for i in range(m):
            bucket = case % 4
            if bucket == 0:
                val = np.float64(rng.random())
            elif bucket == 1:
                val = _f64_from_bits(rng.randint(1, normal - 1))
            elif bucket == 2:
                val = _f64_from_bits(rng.randint(normal, one))
            elif i == 0:
                val = _f64_from_bits(rng.randint(normal - 32, normal + 32))
            elif i == 1:
                val = _f64_from_bits(rng.randint(one - 32, one))
            else:
                val = _f64_from_bits(rng.randint(0, one))
            raw_vals.append(val)

        raw = np.array(raw_vals, dtype=np.float64)
        order = sorted(range(m), key=lambda idx: float(raw[idx]))
        sorted_fracs = [Fraction.from_float(float(raw[idx])) for idx in order]

        for method, exact_sorted in _exact_rational_adjust(sorted_fracs, n):
            expected = np.empty(m, dtype=np.float64)
            for rank, idx in enumerate(order):
                expected[idx] = _round_fraction_to_f64(exact_sorted[rank])

            got_copy = method.adjust(raw, n=n)
            np.testing.assert_array_equal(
                got_copy.view(np.uint64),
                expected.view(np.uint64),
                err_msg=f"PADJUST_TEST_SEED={seed} f64 copy mismatch for {method} n={n} case={case}",
            )

            buf = raw.copy()
            method.adjust(buf, n=n, inplace=True)
            np.testing.assert_array_equal(
                buf.view(np.uint64),
                expected.view(np.uint64),
                err_msg=f"PADJUST_TEST_SEED={seed} f64 inplace mismatch for {method} n={n} case={case}",
            )


def test_f32_random_families_match_exact_rational_bit_for_bit():
    seed, rng = _seeded_rng()
    normal = _f32_to_bits(np.finfo(np.float32).tiny)
    one = _f32_to_bits(np.float32(1.0))

    for case in range(24):
        m = rng.randint(3, 7)
        n = m + (case % 3)
        raw_vals = []
        for i in range(m):
            bucket = case % 4
            if bucket == 0:
                val = np.float32(rng.random())
            elif bucket == 1:
                val = _f32_from_bits(rng.randint(1, normal - 1))
            elif bucket == 2:
                val = _f32_from_bits(rng.randint(normal, one))
            elif i == 0:
                val = _f32_from_bits(rng.randint(normal - 32, normal + 32))
            elif i == 1:
                val = _f32_from_bits(rng.randint(one - 32, one))
            else:
                val = _f32_from_bits(rng.randint(0, one))
            raw_vals.append(val)

        raw = np.array(raw_vals, dtype=np.float32)
        order = sorted(range(m), key=lambda idx: float(raw[idx]))
        sorted_fracs = [Fraction.from_float(float(raw[idx])) for idx in order]

        for method, exact_sorted in _exact_rational_adjust(sorted_fracs, n):
            expected = np.empty(m, dtype=np.float32)
            for rank, idx in enumerate(order):
                expected[idx] = _round_fraction_to_f32(exact_sorted[rank])

            got_copy = method.adjust(raw, n=n)
            assert got_copy.dtype == np.float32
            np.testing.assert_array_equal(
                got_copy.view(np.uint32),
                expected.view(np.uint32),
                err_msg=f"PADJUST_TEST_SEED={seed} f32 copy mismatch for {method} n={n} case={case}",
            )

            buf = raw.copy()
            method.adjust(buf, n=n, inplace=True)
            np.testing.assert_array_equal(
                buf.view(np.uint32),
                expected.view(np.uint32),
                err_msg=f"PADJUST_TEST_SEED={seed} f32 inplace mismatch for {method} n={n} case={case}",
            )


def test_f64_non_degenerate_smoother_families_match_exact_rational_bit_for_bit():
    seed, rng = _seeded_rng()
    for case in range(8):
        n = rng.randint(22, 28)
        vals = [
            rng.uniform(0.0, 0.05) if i % 2 == 0 else rng.uniform(0.05, 0.80)
            for i in range(n - 1)
        ]
        vals.append(rng.uniform(0.95, 1.0))
        raw = np.array(vals, dtype=np.float64)

        bh = Method.BH.adjust(raw)
        sm = Method.QValue(Pi0.smoother()).adjust(raw)
        assert sm[-1] < bh[-1]

        order = sorted(range(n), key=lambda idx: float(raw[idx]))
        sorted_fracs = [Fraction.from_float(float(raw[idx])) for idx in order]
        for method, exact_sorted in _exact_rational_adjust(
            sorted_fracs, n, include_sidak=False
        ):
            expected = np.empty(n, dtype=np.float64)
            for rank, idx in enumerate(order):
                expected[idx] = _round_fraction_to_f64(exact_sorted[rank])
            got = method.adjust(raw)
            np.testing.assert_array_equal(
                got.view(np.uint64),
                expected.view(np.uint64),
                err_msg=f"PADJUST_TEST_SEED={seed} f64 smoother family mismatch for {method} case={case}",
            )


def test_f32_non_degenerate_smoother_families_match_exact_rational_bit_for_bit():
    seed, rng = _seeded_rng()
    lower = float(_f32_from_bits(_f32_to_bits(np.float32(0.95)) + 1))
    for case in range(8):
        n = rng.randint(22, 28)
        vals = [
            np.float32(rng.uniform(0.0, 0.05))
            if i % 2 == 0
            else np.float32(rng.uniform(0.05, 0.80))
            for i in range(n - 1)
        ]
        vals.append(np.float32(rng.uniform(lower, 1.0)))
        raw = np.array(vals, dtype=np.float32)

        bh = Method.BH.adjust(raw)
        sm = Method.QValue(Pi0.smoother()).adjust(raw)
        assert sm[-1] < bh[-1]

        order = sorted(range(n), key=lambda idx: float(raw[idx]))
        sorted_fracs = [Fraction.from_float(float(raw[idx])) for idx in order]
        for method, exact_sorted in _exact_rational_adjust(
            sorted_fracs, n, include_sidak=False
        ):
            expected = np.empty(n, dtype=np.float32)
            for rank, idx in enumerate(order):
                expected[idx] = _round_fraction_to_f32(exact_sorted[rank])
            got = method.adjust(raw)
            assert got.dtype == np.float32
            np.testing.assert_array_equal(
                got.view(np.uint32),
                expected.view(np.uint32),
                err_msg=f"PADJUST_TEST_SEED={seed} f32 smoother family mismatch for {method} case={case}",
            )
