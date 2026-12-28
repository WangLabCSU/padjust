# padjust

[<img alt="github" src="https://img.shields.io/badge/github-Yunuuuu/padjust-8da0cb?style=for-the-badge&labelColor=555555&logo=github" height="20">](https://github.com/Yunuuuu/padjust)
[<img alt="crates.io" src="https://img.shields.io/crates/v/padjust.svg?style=for-the-badge&color=fc8d62&logo=rust" height="20">](https://crates.io/crates/padjust)
[<img alt="docs.rs" src="https://img.shields.io/badge/docs.rs-padjust-66c2a5?style=for-the-badge&labelColor=555555&logo=docs.rs" height="20">](https://docs.rs/padjust)
[<img alt="build status" src="https://img.shields.io/github/actions/workflow/status/Yunuuuu/padjust/ci.yml?branch=main&style=for-the-badge" height="20">](https://github.com/Yunuuuu/padjust/actions?query=branch%3Amain)

`padjust` is a fast Rust library for multiple testing correction that computes
**correctly rounded IEEE 754 adjusted p-values** for both `f64` and `f32`.
For selected `f64` inputs, tests compare adjusted values or rejection decisions
with results from R (`stats::p.adjust`, Bioconductor `multtest` and `qvalue`)
and Python (`statsmodels`, `py-qvalue`).

All methods work in place on slices or iterators of mutable references,
leaving `NaN` values untouched and excluded from the default `n`. On slices,
`Bonferroni`, `Sidak`, and `None` need no heap allocation on the fast path.

## `no_std`

`padjust` supports `#![no_std]` (requiring `alloc`) on Rust 1.85 or later. To
use it without the standard library, disable the default `std` feature:

```toml
[dependencies]
padjust = { version = "0.1", default-features = false }
```

The default `std` feature enables runtime CPU feature detection for hardware
FMA instructions (`x86`/`x86_64` FMA and `AArch64` NEON). Without `std`,
hardware FMA is used only when enabled at compile time via target features (for
example, `-C target-feature=+fma` or `-C target-cpu=native`).

## Methods

| Variant                      | Target   | Time complexity                   |
| ---------------------------- | -------- | --------------------------------- |
| `Method::Bonferroni`         | FWER     | *O*(*n*)                          |
| `Method::Sidak`              | FWER     | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::Holm`               | FWER     | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::HolmSidak`          | FWER     | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::Hochberg`           | FWER     | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::Hommel`             | FWER     | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::BenjaminiHochberg`  | FDR      | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::BenjaminiYekutieli` | FDR      | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::QValue(Pi0)`        | FDR      | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::TwoStageBH`         | FDR      | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::TwoStageBKY`        | FDR      | *O*(*n*) (worst *O*(*n* log *n*)) |
| `Method::None`               | —        | *O*(*n*)                          |

## Precision

Every adjusted p-value is **correctly rounded** (round-to-nearest-even, ≤ 0.5 ULP)
for all finite inputs in `[0.0, 1.0]`, including subnormals, for both `f64` and
`f32`. In other words, each output is the exact floating-point value you would
get by evaluating the formula in infinite precision and rounding once to the
target type—avoiding the intermediate rounding drift that standard
floating-point implementations can accumulate on extreme p-values or large
comparison counts.

```rust
use padjust::Method;

// BH: exact `0.375 * 6 / 5 = 0.45` (`0.375 = 3/8` is exact in `f64`).
// R (`stats::p.adjust`) and Python (`statsmodels`) both return `0.44999999999999996`.
let mut bh = [0.375_f64; 5];
Method::BH.adjust_with_n(&mut bh, 6).unwrap();
assert_eq!(bh[4], 0.45);

// Šidák: exact `1 - (1 - 1e-12)^10` rounds to `9.999999999955e-12`.
// R (`multtest`) returns `9.999778782798785e-12`;
// Python (`statsmodels`) returns `9.999999999954999e-12`.
let mut sidak = [1e-12_f64];
Method::Sidak.adjust_with_n(&mut sidak, 10).unwrap();
assert_eq!(sidak[0], 9.999_999_999_955e-12);
```

## Usage

```rust
use padjust::Method;

// Adjust in place with `n` defaulting to the number of non-NaN values
let mut p = [0.001_f64, 0.01, 0.04, 0.2];
Method::BH.adjust(&mut p).unwrap();

// Keep the original values and produce a new adjusted `Vec`
let raw = [0.001_f64, 0.01, 0.04, 0.2];
let mut adjusted = raw.to_vec();
Method::BH.adjust(&mut adjusted).unwrap();

// Also works with `f32`
let mut p32 = [0.01_f32, 0.04];
Method::BH.adjust(&mut p32).unwrap();

// Explicit total number of comparisons `n` (>= count of non-NaN values)
let mut subset = [0.01_f64, 0.05];
Method::Bonferroni.adjust_with_n(&mut subset, 10).unwrap();
assert_eq!(subset, [0.1, 0.5]);

// Arbitrary iterators yielding `&mut T`
let mut strided = [0.01_f64, 0.99, 0.04, 0.99];
Method::Bonferroni.adjust_iter(strided.iter_mut().step_by(2)).unwrap();

// Parse method names and aliases (case-insensitive)
let method: Method = "fdr".parse().unwrap();
assert_eq!(method, Method::BenjaminiHochberg);
assert_eq!(method.to_string(), "BH");
```
