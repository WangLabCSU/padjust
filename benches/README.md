# Benchmarks

Criterion benchmarks for `padjust` live in [`padjust.rs`](padjust.rs).

## Running

Run the full suite with default input sizes (`100`, `1_000`, `10_000`, `100_000`):

```sh
cargo bench --bench padjust
```

Override input sizes with `PADJUST_BENCH_SIZES` (comma-separated):

```sh
PADJUST_BENCH_SIZES=10000,1000000 cargo bench --bench padjust
```

Filter by method name or size using Criterion's regex filter after `--`:

```sh
cargo bench --bench padjust -- BH
cargo bench --bench padjust -- 'holm/100000'
```

## Comparing changes

Save a baseline before making edits, then compare against it afterward:

```sh
cargo bench --bench padjust -- --save-baseline before
# ... make changes ...
cargo bench --bench padjust -- --baseline before
```

On x86-64 with FMA support, use the default `no_std` fallback as the baseline.
Then compare runtime detection with `std` and compile-time FMA without `std`.

```sh
RUSTFLAGS="-C target-feature=-fma" cargo bench --bench padjust -- --save-baseline fallback
RUSTFLAGS="-C target-feature=-fma" cargo bench --bench padjust --features std -- --baseline fallback
RUSTFLAGS="-C target-feature=+fma" cargo bench --bench padjust -- --baseline fallback
```

## What is measured

- **Inputs**: deterministic uniform `f64` p-values in `[0, 1)` generated with a
  fixed-seed `xorshift64*` PRNG. Input cloning runs outside the timed region
  via Criterion's `iter_batched`.
- **Methods**: `bonferroni`, `sidak`, `holm`, `holm-sidak`, `hochberg`,
  `hommel`, `BH`, `BY`, `qvalue` (`Pi0::bootstrap()`), `tsbh`, and `tsbky`.
- **Throughput**: reported in elements per second (`Throughput::Elements`).
- **Reports**: Criterion writes HTML reports under `target/criterion/padjust/`.
