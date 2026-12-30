# padjust (Python)

<!-- badges: start -->
[![Python Package](https://github.com/WangLabCSU/padjust/actions/workflows/python.yml/badge.svg)](https://github.com/WangLabCSU/padjust/actions/workflows/python.yml)
[![PyPI version](https://img.shields.io/pypi/v/padjust.svg)](https://pypi.org/project/padjust/)
[![Python versions](https://img.shields.io/pypi/pyversions/padjust.svg)](https://pypi.org/project/padjust/)
[![crates.io](https://img.shields.io/crates/v/padjust.svg)](https://crates.io/crates/padjust)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Project Status: Active – The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/WangLabCSU/padjust)
<!-- badges: end -->

Python bindings for [`padjust`](https://crates.io/crates/padjust) — fast,
correctly rounded IEEE 754 multiple-testing p-value adjustment for both
`float64` and `float32`, mirroring the Rust `Method` / `Pi0` API.

## Installation

```bash
pip install padjust
```

For local development with [`uv`](https://docs.astral.sh/uv/) and
[`maturin`](https://www.maturin.rs/):

```bash
uv sync
uv run maturin develop --release
uv run pytest
```

## Usage

```python
import numpy as np
from padjust import Method, Pi0, padjust

# Rust-style enum/object API
p = np.array([0.2, 0.001, 0.045, 0.01])
q = Method.BH.adjust(p)

# In-place adjustment (zero-copy for contiguous float64 / float32 arrays,
# and supports strided views as well)
Method.Holm.adjust(p, inplace=True)

# Preserves float32 dtype with single-rounding accuracy
p32 = np.array([0.01, 0.04], dtype=np.float32)
q32 = Method.BY.adjust(p32)

# Explicit total number of tests (NaNs are preserved and excluded from default n)
subset = np.array([0.01, np.nan, 0.05])
adj = Method.Bonferroni.adjust(subset, n=10)

# Storey's q-value with typed Pi0 estimators
qv_boot = Method.QValue().adjust(p)                         # default: Pi0.bootstrap()
qv_smooth = Method.QValue(Pi0.smoother()).adjust(p)
qv_fixed = Method.QValue(Pi0.fixed(0.5)).adjust(p)
qv_lam = Method.QValue(Pi0.from_lambda(0.5)).adjust(p)

# Parse method names / aliases (case-insensitive)
method = Method.parse("fdr_by")
assert method == Method.BY
assert str(method) == "BY"

# Top-level function accepts either Method or str (defaults to Method.BH)
padjust(p, Method.QValue(Pi0.smoother()))
padjust(p, "BH")
```

## Supported Methods

Inspect `Method.ALL` (tuple of `Method` instances) or `padjust.METHODS` (tuple of canonical names):

- `Method.Holm` (`"holm"`)
- `Method.Hochberg` (`"hochberg"`, aliases: `"simes-hochberg"`, `"simes_hochberg"`)
- `Method.Hommel` (`"hommel"`)
- `Method.Bonferroni` (`"bonferroni"`)
- `Method.BenjaminiHochberg` / `Method.BH` / `Method.FDR` (`"BH"`, aliases: `"fdr"`, `"fdr_bh"`, `"fdr-bh"`, `"benjamini-hochberg"`, `"benjamini_hochberg"`)
- `Method.BenjaminiYekutieli` / `Method.BY` (`"BY"`, aliases: `"fdr_by"`, `"fdr-by"`, `"benjamini-yekutieli"`, `"benjamini_yekutieli"`)
- `Method.Sidak` (`"sidak"`)
- `Method.HolmSidak` (`"holm-sidak"`, alias: `"holm_sidak"`)
- `Method.QValue(Pi0)` (`"qvalue"`, aliases: `"storey"`, `"q-value"`, `"q_value"`)
- `Method.TwoStageBH` (`"tsbh"`, aliases: `"fdr_tsbh"`, `"fdr-tsbh"`, `"two-stage-bh"`, `"two_stage_bh"`)
- `Method.TwoStageBKY` (`"tsbky"`, aliases: `"fdr_tsbky"`, `"fdr-tsbky"`, `"fdr_twostage"`, `"two-stage-bky"`, `"two_stage_bky"`)
