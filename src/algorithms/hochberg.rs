use crate::exact::{TieBreak, round_mul_usize};
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use super::{is_large_usize, min_non_nan, mul_usize_exact, subnormal_prefix_len};

pub(crate) fn hochberg_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, hochberg_sorted)
}

pub(crate) fn hochberg<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hochberg_sorted)
}

fn hochberg_sorted(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if is_large_usize(n) {
        hochberg_impl::<true>(sorted, n);
    } else {
        hochberg_impl::<false>(sorted, n);
    }
}

pub(super) fn hochberg_impl<const LARGE: bool>(sorted: &mut [f64], n: usize) {
    let lp = sorted.len();
    let base = n - lp + 1;
    let sub_end = subnormal_prefix_len(sorted);
    let mut running_min = 1.0_f64;
    // Hochberg (1988): step-up reverse cumulative min of `factor * p` (capped at `1.0`),
    // where `factor = (n - lp + 1) + step` grows toward `n` as rank decreases.
    for (step, slot) in sorted[sub_end..].iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let p = *slot;
            running_min = min_non_nan(running_min, mul_usize_exact::<LARGE>(p, base + step));
        }
        *slot = running_min;
    }
    if sub_end > 0 {
        hochberg_subnormal_prefix(&mut sorted[..sub_end], n - sub_end + 1, running_min);
    }
}

#[cold]
fn hochberg_subnormal_prefix(sorted: &mut [f64], base: usize, mut running_min: f64) {
    for (step, slot) in sorted.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let p = *slot;
            let scaled = round_mul_usize(p, base + step, TieBreak::ToEven);
            running_min = min_non_nan(running_min, scaled);
        }
        *slot = running_min;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hochberg_enforces_step_up_cummin() {
        // Reverse pass: 1 * 0.05 = 0.05; 2 * 0.04 = 0.08 -> pulled to 0.05; 3 * 0.01 = 0.03
        let mut got = [0.01_f64, 0.04, 0.05];
        hochberg(got.iter_mut(), None).expect("valid p-values");
        let want = [0.03, 0.05, 0.05];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn hochberg_supports_n_greater_than_len() {
        // Multipliers are 4 for largest, 5 for smallest.
        let mut padded = [0.05_f64, 0.3];
        hochberg(padded.iter_mut(), Some(5)).expect("valid p-values");
        assert!((padded[0] - 0.25).abs() <= 1e-15);
        assert_eq!(padded[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn hochberg_f32_uses_n_beyond_f32_integer_precision() {
        // n = 2^24 + 1 truncates to 2^24 in f32 (0.1875); f64 arithmetic keeps +1 (0.18750001).
        let n = (1 << 24) + 1;
        let mut p = [3.0_f32 * 2.0_f32.powi(-28)];
        hochberg(p.iter_mut(), Some(n)).expect("valid f32");
        assert_eq!(p[0].to_bits(), 0.187_500_01_f32.to_bits());
    }
}
