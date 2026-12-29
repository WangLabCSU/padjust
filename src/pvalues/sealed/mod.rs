mod sort;

use alloc::vec::Vec;

use crate::numeric::{RoundF32, RoundF64, RoundTarget};

use super::validate::Order;

use self::sort::{
    with_sorted_f32_slice, with_sorted_f32_slots, with_sorted_f64_slice, with_sorted_f64_slots,
};

#[allow(unreachable_pub)] // Required to be `pub` by `Float: Sealed`; Rust 1.85–1.86 warns `unreachable_pub`.
pub trait Sealed: Copy + PartialOrd + Into<f64> {
    type Round: RoundTarget;

    const ZERO: Self;
    const ONE: Self;

    fn from_f64(x: f64) -> Self;
    fn is_nan(self) -> bool;

    /// Counts elements satisfying `pred` using an accumulator matched to
    /// `Self`'s SIMD lane width (`u32` chunks for `f32`, `usize` for `f64`).
    fn count_slice(slice: &[Self], pred: impl FnMut(Self) -> bool) -> usize;

    /// Runs `f` on an ascending `f64` view of a non-empty mutable slice with
    /// known [`Order`] and writes modified values back into `p`.
    fn with_sorted_slice(p: &mut [Self], m: usize, order: Order, f: impl FnOnce(&mut [f64]));

    /// Runs `f` on an ascending `f64` view of non-empty non-`NaN` slots with
    /// known [`Order`] and writes modified values back into `slots`.
    fn with_sorted_slots(slots: Vec<&mut Self>, order: Order, f: impl FnOnce(&mut [f64]));
}

impl Sealed for f32 {
    type Round = RoundF32;

    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round the final adjusted p-value to f32 for storage"
    )]
    fn from_f64(x: f64) -> Self {
        x as Self
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.is_nan()
    }

    #[inline]
    fn count_slice(slice: &[Self], mut pred: impl FnMut(Self) -> bool) -> usize {
        let mut total = 0_usize;
        for chunk in slice.chunks(1 << 20) {
            let mut count = 0_u32;
            for &value in chunk {
                count += u32::from(pred(value));
            }
            total += count as usize;
        }
        total
    }

    #[inline]
    fn with_sorted_slice(p: &mut [Self], m: usize, order: Order, f: impl FnOnce(&mut [f64])) {
        with_sorted_f32_slice(p, m, order, f);
    }

    #[inline]
    fn with_sorted_slots(slots: Vec<&mut Self>, order: Order, f: impl FnOnce(&mut [f64])) {
        with_sorted_f32_slots(slots, order, f);
    }
}

impl Sealed for f64 {
    type Round = RoundF64;

    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn from_f64(x: f64) -> Self {
        x
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.is_nan()
    }

    #[inline]
    fn count_slice(slice: &[Self], mut pred: impl FnMut(Self) -> bool) -> usize {
        let mut total = 0_usize;
        for &value in slice {
            total += usize::from(pred(value));
        }
        total
    }

    #[inline]
    fn with_sorted_slice(p: &mut [Self], m: usize, order: Order, f: impl FnOnce(&mut [f64])) {
        with_sorted_f64_slice(p, m, order, f);
    }

    #[inline]
    fn with_sorted_slots(slots: Vec<&mut Self>, order: Order, f: impl FnOnce(&mut [f64])) {
        with_sorted_f64_slots(slots, order, f);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn f32_count_slice_sums_across_chunks() {
        let mut data = vec![0.5_f32; (1 << 20) + 3];
        data[0] = 0.1;
        data[1 << 20] = 0.1;
        data[(1 << 20) + 2] = 0.1;
        assert_eq!(f32::count_slice(&data, |v| v <= 0.2), 3);
    }

    #[test]
    fn f64_count_slice_counts_matching_elements() {
        let data = [0.1_f64, 0.5, 0.2, f64::NAN, 0.0];
        assert_eq!(f64::count_slice(&data, |v| v <= 0.2), 3);
    }
}
