# padjust (R)

R bindings for [`padjust`](https://crates.io/crates/padjust) — fast,
correctly rounded IEEE 754 multiple-testing p-value adjustment powered by Rust.

## Installation

Requires Rust (`cargo` / `rustc >= 1.85`):

```r
# Install from a local checkout
install.packages(".", repos = NULL, type = "source")
```

## Usage

```r
library(padjust)

p <- c(a = 0.2, b = 0.001, c = 0.045, d = 0.01)
padjust(p)                  # default: "holm" (matches stats::p.adjust)
padjust(p, method = "BH")

# Preserves NA and NaN payloads and excludes them from default n
padjust(c(0.01, NA, 0.05, NaN), method = "bonferroni", n = 10)

# Storey's q-value with configurable pi0 estimation
padjust(c(0.001, 0.01, 0.03, 0.8), method = "qvalue")                # bootstrap
padjust(c(0.001, 0.01, 0.03, 0.8), method = "qvalue", pi0 = "smoother")
padjust(c(0.001, 0.01, 0.03, 0.8), method = "qvalue", pi0 = 0.5)
padjust(c(0.001, 0.01, 0.03, 0.8), method = "qvalue", lambda = 0.5)
```

## Supported Methods

See `PADJUST_METHODS` (matched via `match.arg()`):

- `"holm"` (default)
- `"hochberg"`
- `"hommel"`
- `"bonferroni"`
- `"BH"` / `"fdr"`
- `"BY"`
- `"sidak"`
- `"holm-sidak"`
- `"qvalue"`
- `"tsbh"`
- `"tsbky"`
