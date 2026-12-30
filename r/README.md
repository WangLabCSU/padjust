# padjust (R)

<!-- badges: start -->
[![R-CMD-check](https://github.com/WangLabCSU/padjust/actions/workflows/r.yml/badge.svg)](https://github.com/WangLabCSU/padjust/actions/workflows/r.yml)
[![R-universe](https://wanglabcsu.r-universe.dev/padjust/badges/version)](https://wanglabcsu.r-universe.dev/padjust)
[![crates.io](https://img.shields.io/crates/v/padjust.svg)](https://crates.io/crates/padjust)
[![Project Status: Active – The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/WangLabCSU/padjust)
<!-- badges: end -->

R bindings for [`padjust`](https://crates.io/crates/padjust) — fast,
correctly rounded IEEE 754 multiple-testing p-value adjustment powered by Rust.

## Installation

Install prebuilt binaries from [R-universe](https://wanglabcsu.r-universe.dev)
(no Rust toolchain required):

```r
install.packages(
  "padjust",
  repos = c("https://wanglabcsu.r-universe.dev", "https://cloud.r-project.org")
)
```

Or install the development version from GitHub (requires Rust `cargo` /
`rustc >= 1.85`):

```r
# Using pak
pak::pak("WangLabCSU/padjust/r")

# Or using remotes
remotes::install_github("WangLabCSU/padjust", subdir = "r")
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
