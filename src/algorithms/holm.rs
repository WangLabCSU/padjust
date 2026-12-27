use crate::numeric::RoundTarget;
use crate::numeric::exact::round_mul_usize;
use crate::numeric::scale::mul_usize_exact;
use crate::numeric::subnormal::prefix_len as subnormal_prefix_len;
use crate::utils::{apply_sorted_iter, apply_sorted_slice};
use crate::{Error, Float};

use super::scan::{clamp_one, max_non_nan};

pub(crate) fn holm_slice<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_sorted_slice(p, explicit_n, holm_sorted::<T::Round>)
}

pub(crate) fn holm<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, holm_sorted::<T::Round>)
}

fn holm_sorted<R: RoundTarget>(sorted: &mut [f64], n: usize) {
    if sorted.last().is_none_or(|&s| s == 0.0) {
        return;
    }
    if R::is_large_mul_usize(n) {
        holm_impl::<true, R>(sorted, n);
    } else {
        holm_impl::<false, R>(sorted, n);
    }
}

fn holm_impl<const LARGE: bool, R: RoundTarget>(sorted: &mut [f64], n: usize) {
    // Holm (1979): step-down cumulative max of `factor * p` (`factor = n - step`), capped at `1.0`.
    let sub_end = subnormal_prefix_len(sorted);
    let mut running_max = if sub_end > 0 {
        holm_subnormal_prefix::<R>(&mut sorted[..sub_end], n)
    } else {
        0.0_f64
    };
    for (step, slot) in sorted[sub_end..].iter_mut().enumerate() {
        if running_max < 1.0 {
            let scaled = mul_usize_exact::<LARGE, R>(*slot, n - (sub_end + step));
            running_max = max_non_nan(running_max, clamp_one(scaled));
        }
        *slot = running_max;
    }
}

#[cold]
#[inline(never)]
fn holm_subnormal_prefix<R: RoundTarget>(sorted: &mut [f64], n: usize) -> f64 {
    let mut running_max = 0.0_f64;
    for (step, slot) in sorted.iter_mut().enumerate() {
        if running_max < 1.0 {
            let scaled = round_mul_usize(*slot, n - step, R::TIE);
            running_max = max_non_nan(running_max, clamp_one(scaled));
        }
        *slot = running_max;
    }
    running_max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holm_enforces_step_down_cummax() {
        // 3 * 0.01 = 0.03; 2 * 0.012 = 0.024 -> held at 0.03; 1 * 0.04 = 0.04
        let mut got = [0.01_f64, 0.012, 0.04];
        holm(got.iter_mut(), None).expect("valid p-values");
        let want = [0.03, 0.03, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn holm_supports_n_greater_than_len() {
        // 5 * 0.1 = 0.5, 4 * 0.3 = 1.2 -> 1.0
        let mut padded = [0.1_f64, 0.3];
        holm(padded.iter_mut(), Some(5)).expect("valid p-values");
        assert!((padded[0] - 0.5).abs() <= 1e-15);
        assert_eq!(padded[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn holm_f32_uses_n_beyond_f32_integer_precision() {
        // n = 2^24 + 1 truncates to 2^24 in f32 (0.1875); f64 arithmetic keeps +1 (0.18750001).
        let n = (1 << 24) + 1;
        let mut p = [3.0_f32 * 2.0_f32.powi(-28)];
        holm(p.iter_mut(), Some(n)).expect("valid f32");
        assert_eq!(p[0].to_bits(), 0.187_500_01_f32.to_bits());
    }
}
