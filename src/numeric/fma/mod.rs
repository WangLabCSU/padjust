// Exclude NEON kernels on soft-float AArch64 targets, which disallow
// `#[target_feature(enable = "neon")]` (rust-lang/rust#134375).
#[cfg(all(target_arch = "aarch64", not(target_abi = "softfloat")))]
mod aarch64;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

/// Evaluates `a * b + c` with a single IEEE 754 rounding using a hardware FMA
/// instruction when available, or returns `None` so callers can take their
/// fast non-FMA path without software-FMA overhead.
///
/// With the `std` feature enabled, detects `x86`/`x86_64` FMA and `AArch64`
/// NEON at runtime. Without `std`, relies on compile-time `target_feature`
/// flags.
#[inline]
#[allow(
    clippy::unnecessary_wraps,
    reason = "returns Some when hardware FMA is available and None otherwise"
)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> Option<f64> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(feature = "std")]
        let has_fma = std::is_x86_feature_detected!("fma");
        #[cfg(not(feature = "std"))]
        let has_fma = cfg!(target_feature = "fma");

        if has_fma {
            // SAFETY: `has_fma` verified FMA support.
            Some(unsafe { x86::fma(a, b, c) })
        } else {
            None
        }
    }

    #[cfg(all(target_arch = "aarch64", not(target_abi = "softfloat")))]
    {
        #[cfg(feature = "std")]
        let has_neon = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(not(feature = "std"))]
        let has_neon = cfg!(target_feature = "neon");

        if has_neon {
            // SAFETY: `has_neon` verified AArch64 NEON/FP support.
            Some(unsafe { aarch64::fma(a, b, c) })
        } else {
            None
        }
    }

    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(target_abi = "softfloat")),
    )))]
    {
        let _ = (a, b, c);
        None
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::fma;

    #[test]
    fn fma_matches_std_mul_add_when_available() {
        let cases = [
            (0.0, 0.0, 0.0),
            (-0.0, 1.0, -0.0),
            (0.3, 10.0, -3.0),
            (0.040_817_161_985_489_49, 0.612_487_463_211_859_4, -0.025),
            (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
            (1.0 / 3.0, 3.0, -1.0),
            (core::f64::consts::PI, core::f64::consts::LN_2, -2.0),
            (1e-100, 1e100, -1.0),
            (1e308, 2.0, -1.5e308),
        ];

        for (a, b, c) in cases {
            if let Some(got) = fma(a, b, c) {
                let want = a.mul_add(b, c);
                assert_eq!(got.to_bits(), want.to_bits(), "a={a}, b={b}, c={c}");
            }
        }
    }
}
