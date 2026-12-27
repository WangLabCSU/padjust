/// Lower threshold above which `TwoFloat` intermediates and `EPSILON^2` Ziv
/// margins stay strictly normal (`2^-900`).
pub(crate) const NORMAL_SAFE: f64 = f64::from_bits(((1023 - 900) as u64) << 52);

/// Exact power-of-two lift (`2^768`) moving every positive `f64` down to the
/// smallest subnormal (`2^-1074`) into strictly normal space (`>= 2^-306`).
pub(super) const TINY_LIFT: f64 = f64::from_bits(((1023 + 768) as u64) << 52);
pub(super) const INV_TINY_LIFT: f64 = f64::from_bits(((1023 - 768) as u64) << 52);

/// `f64::MIN_POSITIVE * TINY_LIFT` (`2^-254`): boundary between normal and
/// subnormal unlifted outputs.
pub(super) const MIN_NORMAL_LIFTED: f64 = f64::from_bits(((1023 - 254) as u64) << 52);

/// Upper threshold (`2^-256`) below which `running_min * TINY_LIFT` stays safely
/// finite (`< 2^512`) for lifted subnormal pruning bounds.
pub(crate) const LIFT_BOUND_MAX: f64 = f64::from_bits(((1023 - 256) as u64) << 52);

/// Exact power-of-two lift `x * 2^768` for non-negative subnormal `f64`
/// (`0.0 <= x < f64::MIN_POSITIVE`) avoiding x86 subnormal FP microcode assists.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "two-instruction subnormal lift used inside hot subnormal loops"
)]
pub(crate) fn lift_subnormal(x: f64) -> f64 {
    f64::from_bits(MIN_NORMAL_LIFTED.to_bits() | x.abs().to_bits()) - MIN_NORMAL_LIFTED
}

/// Exact inverse of [`lift_subnormal`] (`y * 2^-768`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "two-instruction inverse of lift_subnormal"
)]
pub(crate) fn unlift_subnormal(y: f64) -> f64 {
    f64::from_bits((MIN_NORMAL_LIFTED + y).to_bits() - MIN_NORMAL_LIFTED.to_bits())
}

/// Exact power-of-two lift `x * 2^768` for any non-negative `f64`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "small helper shared by lifted Ziv paths"
)]
pub(crate) fn lift_by_tiny(x: f64) -> f64 {
    let bits = x.abs().to_bits();
    if bits < f64::MIN_POSITIVE.to_bits() {
        f64::from_bits(MIN_NORMAL_LIFTED.to_bits() | bits) - MIN_NORMAL_LIFTED
    } else {
        x * TINY_LIFT
    }
}

/// Returns a value strictly above `x` (`8 * EPSILON` relative, plus 2 subnormal
/// steps) so cheap `f64` product filters never falsely skip a value `<= x`.
#[inline]
pub(crate) fn upper_bound(x: f64) -> f64 {
    x * (1.0 + 8.0 * f64::EPSILON) + f64::from_bits(2)
}

/// Returns the upper bound of `running_min * factor * 2^768` in strictly normal
/// lifted space (never triggering subnormal FP assists).
#[inline]
pub(crate) fn lifted_upper_bound_scaled(running_min: f64, factor: f64) -> f64 {
    if running_min >= LIFT_BOUND_MAX {
        f64::INFINITY
    } else {
        upper_bound(lift_by_tiny(running_min) * factor)
    }
}

/// Returns the upper bound of `running_min * 2^768` in strictly normal lifted space.
#[inline]
pub(crate) fn lifted_upper_bound(running_min: f64) -> f64 {
    lifted_upper_bound_scaled(running_min, 1.0)
}

/// Returns the count of leading subnormal entries (`< f64::MIN_POSITIVE`) in
/// an ascending-sorted slice of non-negative validated p-values.
#[inline]
pub(crate) fn prefix_len(sorted: &[f64]) -> usize {
    if sorted.is_empty() || sorted[0] >= f64::MIN_POSITIVE {
        return 0;
    }
    if sorted[sorted.len() - 1] < f64::MIN_POSITIVE {
        return sorted.len();
    }
    sorted.partition_point(|&v| v < f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lift_and_unlift_subnormal_roundtrip_exactly() {
        for bits in [
            0_u64,
            1,
            2,
            3885,
            1_u64 << 25,
            f64::MIN_POSITIVE.to_bits() - 2,
            f64::MIN_POSITIVE.to_bits() - 1,
        ] {
            let x = f64::from_bits(bits);
            let lifted = lift_subnormal(x);
            assert_eq!(lifted.to_bits(), (x * TINY_LIFT).to_bits());
            assert_eq!(unlift_subnormal(lifted).to_bits(), bits);
        }
        assert_eq!(lift_subnormal(-0.0).to_bits(), 0);
    }
}
