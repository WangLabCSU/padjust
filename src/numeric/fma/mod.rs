// Exclude NEON kernels on soft-float AArch64 targets, which disallow
// `#[target_feature(enable = "neon")]` (rust-lang/rust#134375).
#[cfg(all(target_arch = "aarch64", not(target_abi = "softfloat")))]
mod aarch64;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

/// Returns `a * b + c` rounded once with hardware FMA, or `None` for the
/// caller's non-FMA fallback. A target with FMA always returns `Some`, so
/// inlining lets the compiler discard the fallback. Only generic `std`
/// builds need a runtime feature check.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "expose the constant Option discriminant to callers when the target fixes FMA support"
)]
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
            // SAFETY: the target enables FMA or runtime detection verified it.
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
            // SAFETY: the target enables NEON or runtime detection verified it.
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

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn x86_uses_fma_when_the_target_or_runtime_supports_it() {
        let available = cfg!(target_feature = "fma")
            || (cfg!(feature = "std") && std::is_x86_feature_detected!("fma"));
        assert_eq!(fma(2.0, 3.0, 4.0), available.then_some(10.0));
    }

    #[cfg(all(target_arch = "aarch64", not(target_abi = "softfloat")))]
    #[test]
    fn aarch64_uses_fma_when_the_target_or_runtime_supports_neon() {
        let available = cfg!(target_feature = "neon")
            || (cfg!(feature = "std") && std::arch::is_aarch64_feature_detected!("neon"));
        assert_eq!(fma(2.0, 3.0, 4.0), available.then_some(10.0));
    }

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
