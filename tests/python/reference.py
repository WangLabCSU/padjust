"""Generate live reference rows for the Rust differential tests."""

import os
import random
import sys

import numpy as np


def statsmodels(p):
    from statsmodels.stats.multitest import multipletests

    for method in ("bonferroni", "sidak", "holm", "holm-sidak",
                   "simes-hochberg", "hommel", "fdr_bh", "fdr_by"):
        # The Sidak formulas evaluate log1p(-1) for p = 1.
        with np.errstate(divide="ignore"):
            adjusted = multipletests(p, method=method)[1]
        yield method, adjusted

    # The two-stage adjusted values depend on alpha. Compare decisions.
    for method in ("fdr_tsbh", "fdr_tsbky"):
        for alpha in (0.01, 0.05, 0.1):
            rejected = multipletests(p, alpha=alpha, method=method, maxiter=1)[0]
            yield f"{method}@{alpha}", rejected


def py_qvalue(p):
    from py_qvalue import qvalue

    yield "fixed", qvalue(p, pi0=0.6, lfdr_out=False)["qvalues"]
    # A single bootstrap candidate gives the fixed-lambda estimate.
    single = qvalue(p, lambda_=np.array([0.5]), pi0_method="bootstrap", lfdr_out=False)
    yield "lambda", single["qvalues"]
    for method in ("bootstrap", "smoother"):
        result = qvalue(p, pi0_method=method, lfdr_out=False)
        yield f"{method}@{result['pi0']:.17g}", result["qvalues"]


def csv(values):
    return ",".join(format(x, ".17g") for x in values)


env_seed = os.environ.get("PADJUST_TEST_SEED")
seed = int(env_seed) if env_seed is not None else random.SystemRandom().getrandbits(64)
print(f"PADJUST_TEST_SEED={seed}", file=sys.stderr)
rng = np.random.default_rng(seed)
cases = [
    ("uniform", rng.random(100), 100),
    ("mixture", np.r_[rng.beta(0.2, 5, 120), rng.random(180)], 300),
    ("padded", rng.random(30), 50),
    ("ties", np.array([0.003, 0.47, 1, 0, 0.003, 0.031, 0, 0.47, 1, 0.031]), 10),
    ("subnormals", np.array([1, 3, 2, 1, 5, 8]) * np.nextafter(0.0, 1.0), 10),
    ("nan_mix", np.array([0.8, np.nan, 0.0001, 0.97, np.nan, 0.2, 0.04]), 5),
]
reference = {"statsmodels": statsmodels, "py-qvalue": py_qvalue}[sys.argv[1]]
for name, raw, n in cases:
    valid = ~np.isnan(raw)
    observed = raw[valid]
    padded = np.r_[observed, np.ones(n - observed.size)]
    for label, values in reference(padded):
        expected = np.full_like(raw, np.nan)
        expected[valid] = values[:observed.size]
        print(name, label, n, csv(raw), csv(expected), sep="|")
