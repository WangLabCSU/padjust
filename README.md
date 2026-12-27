# padjust

[<img alt="github" src="https://img.shields.io/badge/github-Yunuuuu/padjust-8da0cb?style=for-the-badge&labelColor=555555&logo=github" height="20">](https://github.com/Yunuuuu/padjust)
[<img alt="crates.io" src="https://img.shields.io/crates/v/padjust.svg?style=for-the-badge&color=fc8d62&logo=rust" height="20">](https://crates.io/crates/padjust)
[<img alt="docs.rs" src="https://img.shields.io/badge/docs.rs-padjust-66c2a5?style=for-the-badge&labelColor=555555&logo=docs.rs" height="20">](https://docs.rs/padjust)
[<img alt="build status" src="https://img.shields.io/github/actions/workflow/status/Yunuuuu/padjust/ci.yml?branch=main&style=for-the-badge" height="20">](https://github.com/Yunuuuu/padjust/actions?query=branch%3Amain)

`padjust` is a Rust library for multiple testing correction that computes
**correctly rounded IEEE 754 adjusted p-values (round-to-nearest-even,
≤ 0.5 ULP)** for both `f64` and `f32` across all supported methods while
maintaining high performance.

All methods work in place on slices or iterators of mutable references.
On slices, `Bonferroni`, `Sidak`, and `None` need no heap allocation on the
fast path.

## Methods

| Variant                      | Controls | Time complexity              |
| ---------------------------- | -------- | ---------------------------- |
| `Method::Bonferroni`         | FWER     | $O(n)$                       |
| `Method::Sidak`              | FWER     | $O(n)$ (worst $O(n \log n)$) |
| `Method::Holm`               | FWER     | $O(n)$ (worst $O(n \log n)$) |
| `Method::HolmSidak`          | FWER     | $O(n)$ (worst $O(n \log n)$) |
| `Method::Hochberg`           | FWER     | $O(n)$ (worst $O(n \log n)$) |
| `Method::Hommel`             | FWER     | $O(n)$ (worst $O(n \log n)$) |
| `Method::BenjaminiHochberg`  | FDR      | $O(n)$ (worst $O(n \log n)$) |
| `Method::BenjaminiYekutieli` | FDR      | $O(n)$ (worst $O(n \log n)$) |
| `Method::QValue(Pi0)`        | FDR      | $O(n)$ (worst $O(n \log n)$) |
| `Method::TwoStageBH`         | FDR      | $O(n)$ (worst $O(n \log n)$) |
| `Method::TwoStageBKY`        | FDR      | $O(n)$ (worst $O(n \log n)$) |
| `Method::None`               | —        | $O(n)$                       |

Every method guarantees **correctly rounded IEEE 754 output** (round-to-nearest-even,
≤ 0.5 ULP) over all finite inputs in `[0.0, 1.0]` (both normal and subnormal,
for both `f64` and `f32`).

## `no_std`

`padjust` is `#![no_std]` (requiring `alloc`) out of the box on Rust 1.85 or later.

## R compatibility

Methods shared with R's `stats::p.adjust` and Bioconductor's `qvalue` agree up
to R's floating-point rounding (where R can drift by 1 or more ULP on extreme
p-values or ill-conditioned ratios, `padjust` returns the correctly rounded
`f64` value). `NaN` values stay in place and do not count toward the default `n`.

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

// Parse from R or full method names (case-insensitive)
let method: Method = "fdr".parse().unwrap();
assert_eq!(method, Method::BenjaminiHochberg);
assert_eq!(method.to_string(), "BH");
```
