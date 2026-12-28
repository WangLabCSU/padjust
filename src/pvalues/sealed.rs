use alloc::vec::Vec;
use core::borrow::Borrow;

use crate::numeric::{RoundF32, RoundF64, RoundTarget};

use super::Float;
use super::sort::{SMALL_SORT_LIMIT, Sorted};

/// Result of radix-ordering `m` finite elements whose original indices fit in `u32`.
#[allow(unreachable_pub)] // Required to be `pub` by `Sealed::radix_order`; Rust 1.85–1.86 warns `unreachable_pub`.
#[derive(Debug)]
pub enum RadixOrder {
    AllZero,
    Uniform(f64),
    Sorted {
        order: Vec<(u32, u32)>,
        values: Vec<f64>,
    },
}

#[allow(unreachable_pub)] // Required to be `pub` by `Float: Sealed`; Rust 1.85–1.86 warns `unreachable_pub`.
pub trait Sealed: Copy + PartialOrd + Into<f64> {
    type Bits: Ord + radsort::Key;
    type Round: RoundTarget;

    const ZERO: Self;
    const ONE: Self;

    fn from_f64(x: f64) -> Self;
    fn is_nan(self) -> bool;
    fn abs(self) -> Self;
    fn to_bits(self) -> Self::Bits;

    /// Counts elements satisfying `pred` using an accumulator matched to
    /// `Self`'s SIMD lane width (`u32` chunks for `f32`, `usize` for `f64`).
    fn count_slice(slice: &[Self], pred: impl FnMut(Self) -> bool) -> usize;

    /// Builds a [`Sorted`] view from a non-empty, non-zero ascending slice.
    fn sorted_from_ascending(p: &mut [Self]) -> Sorted<'_, Self>
    where
        Self: Float;

    /// Builds a [`Sorted`] view from a non-empty, non-zero descending slice.
    fn sorted_from_descending(p: &mut [Self]) -> Sorted<'_, Self>
    where
        Self: Float;

    /// Computes ascending radix ordering for `m` finite elements in `slots`
    /// (`slots.len() <= u32::MAX`).
    fn radix_order<S: Borrow<Self>>(slots: &[S], m: usize) -> RadixOrder;
}

impl Sealed for f32 {
    type Bits = u32;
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
    fn abs(self) -> Self {
        self.abs()
    }

    #[inline]
    fn to_bits(self) -> u32 {
        self.to_bits()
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
    fn sorted_from_ascending(p: &mut [Self]) -> Sorted<'_, Self> {
        let values: Vec<f64> = p.iter().map(|&v| f64::from(v)).collect();
        Sorted::from_vec_slice(values, p)
    }

    #[inline]
    fn sorted_from_descending(p: &mut [Self]) -> Sorted<'_, Self> {
        // `f32` already copies into `Vec<f64>`, so read and write back in
        // reverse order without reversing `p` at all.
        let values: Vec<f64> = p.iter().rev().map(|&v| f64::from(v)).collect();
        Sorted::from_vec_reversed_slice(values, p)
    }

    fn radix_order<S: Borrow<Self>>(slots: &[S], m: usize) -> RadixOrder {
        let mut order: Vec<(u32, u32)> = if m == slots.len() {
            // Use `enumerate()` rather than `zip(0_u32..)` so the iterator stays
            // `TrustedLen` and `collect()` writes directly without per-element growth checks.
            slots
                .iter()
                .enumerate()
                .map(|(i, slot)| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "caller verified slots.len() fits in u32"
                    )]
                    ((*slot.borrow()).to_bits(), i as u32)
                })
                .collect()
        } else {
            // Branchless `NaN` compaction: `.filter(|p| !p.is_nan())` branches per
            // element and incurs heavy branch-misprediction penalties on random
            // `NaN`s (~10%–50%). Writing every element unconditionally and advancing
            // `out` only on non-`NaN` avoids branches; the extra `+ 1` slot absorbs
            // any trailing `NaN`s written once `out == m` and is dropped by `truncate`.
            // `zip(0_u32..)` avoids `i as u32` truncation casts since this manual
            // loop does not need `TrustedLen`.
            let mut buf = alloc::vec![(0_u32, 0_u32); m + 1];
            let mut out = 0_usize;
            for (slot, i) in slots.iter().zip(0_u32..) {
                let value = *slot.borrow();
                buf[out] = (value.to_bits(), i);
                out += usize::from(!value.is_nan());
            }
            debug_assert_eq!(out, m);
            buf.truncate(m);
            buf
        };

        // Validated p-values are nonnegative. Masking off the sign bit makes -0 and
        // +0 tie while keeping each entry's original bits intact for `f32::from_bits`.
        radsort::sort_by_key(&mut order, |&(bits, _)| bits & 0x7fff_ffff);

        if order
            .last()
            .is_none_or(|&(bits, _)| f32::from_bits(bits) == 0.0)
        {
            return RadixOrder::AllZero;
        }
        let values: Vec<f64> = order
            .iter()
            .map(|&(bits, _)| f64::from(f32::from_bits(bits)))
            .collect();
        RadixOrder::Sorted { order, values }
    }
}

impl Sealed for f64 {
    type Bits = u64;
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
    fn abs(self) -> Self {
        self.abs()
    }

    #[inline]
    fn to_bits(self) -> u64 {
        self.to_bits()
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
    fn sorted_from_ascending(p: &mut [Self]) -> Sorted<'_, Self> {
        Sorted::in_place(p)
    }

    #[inline]
    fn sorted_from_descending(p: &mut [Self]) -> Sorted<'_, Self> {
        // Reverse the `f64` slice in place so the algorithm mutates the
        // caller's buffer directly without allocating a pointer array;
        // `SortedBuf::Reversed`'s `Drop` reverses it back to original indices.
        p.reverse();
        Sorted::reversed(p)
    }

    /// Dynamic 32-bit inline radix sorting for `f64` slices/iterators up to `u32::MAX`.
    ///
    /// Packs `(key32, idx)` into 8 bytes so `radsort` runs at most 4 inline byte
    /// passes with zero pointer chasing, selecting the 32-bit window starting at
    /// the highest differing bit across all finite values. Any equal-key runs are
    /// refined by their remaining lower bits (which always fit in `u32` since
    /// `shift <= 31`), preserving stability for ties and signed zeros.
    fn radix_order<S: Borrow<Self>>(slots: &[S], m: usize) -> RadixOrder {
        let (first, diff) = if m == slots.len() {
            let Some((head, tail)) = slots.split_first() else {
                return RadixOrder::AllZero;
            };
            let first = (*head.borrow()).abs().to_bits();
            let mut diff = 0_u64;
            for slot in tail {
                let bits = (*slot.borrow()).abs().to_bits();
                diff |= bits ^ first;
            }
            (first, diff)
        } else {
            let Some(first_idx) = slots.iter().position(|slot| !slot.borrow().is_nan()) else {
                return RadixOrder::AllZero;
            };
            let first = (*slots[first_idx].borrow()).abs().to_bits();
            let mut diff = 0_u64;
            for slot in &slots[first_idx + 1..] {
                let value = *slot.borrow();
                let bits = value.abs().to_bits();
                // Branchless mask (`0` for `NaN`, `u64::MAX` for finite values)
                // avoids branch mispredictions on random `NaN`s.
                let mask = 0_u64.wrapping_sub(u64::from(!value.is_nan()));
                diff |= (bits ^ first) & mask;
            }
            (first, diff)
        };

        // All non-`NaN` elements have identical magnitude (e.g. equal values
        // interleaved with `NaN`s): skip sorting completely.
        if diff == 0 {
            return if first == 0 {
                RadixOrder::AllZero
            } else {
                RadixOrder::Uniform(f64::from_bits(first))
            };
        }

        let highest_bit = diff.ilog2();
        let shift = highest_bit.saturating_sub(31);

        let mut order: Vec<(u32, u32)> = if m == slots.len() {
            // Use `enumerate()` rather than `zip(0_u32..)` so the iterator stays
            // `TrustedLen` and `collect()` writes directly without growth checks.
            slots
                .iter()
                .enumerate()
                .map(|(i, slot)| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "extracts the 32-bit key window at `shift`; caller verified slots.len() fits in u32"
                    )]
                    (((*slot.borrow()).abs().to_bits() >> shift) as u32, i as u32)
                })
                .collect()
        } else {
            // Branchless `NaN` compaction (same strategy as `f32::radix_order`).
            let mut buf = alloc::vec![(0_u32, 0_u32); m + 1];
            let mut out = 0_usize;
            for (slot, i) in slots.iter().zip(0_u32..) {
                let value = *slot.borrow();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "extracts the 32-bit key window at `shift`"
                )]
                let key = (value.abs().to_bits() >> shift) as u32;
                buf[out] = (key, i);
                out += usize::from(!value.is_nan());
            }
            debug_assert_eq!(out, m);
            buf.truncate(m);
            buf
        };

        radsort::sort_by_key(&mut order, |&(key, _)| key);

        if shift > 0 {
            let mut start = 0_usize;
            while start < order.len() {
                let key = order[start].0;
                let mut end = start + 1;
                while end < order.len() && order[end].0 == key {
                    end += 1;
                }
                if end - start > 1 {
                    refine_tied_f64_run(slots, &mut order[start..end]);
                }
                start = end;
            }
        }

        let values: Vec<f64> = order
            .iter()
            .map(|&(_, i)| *slots[i as usize].borrow())
            .collect();
        if values.last().is_none_or(|&v| v == 0.0) {
            RadixOrder::AllZero
        } else {
            RadixOrder::Sorted { order, values }
        }
    }
}

/// Refines a contiguous run of elements sharing the same upper `64 - shift`
/// bits (`1 <= shift <= 31`). All remaining distinguishing bits fit in `u32`,
/// and `run` is already stably ordered by original index from stage 1.
#[inline]
fn refine_tied_f64_run<S: Borrow<f64>>(slots: &[S], run: &mut [(u32, u32)]) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "upper bits are identical in this run and shift <= 31, so lower 32 bits determine exact order"
    )]
    let low_bits = |idx: u32| (*slots[idx as usize].borrow()).abs().to_bits() as u32;

    if run.len() == 2 {
        if low_bits(run[0].1) > low_bits(run[1].1) {
            run.swap(0, 1);
        }
        return;
    }

    let mut prev = low_bits(run[0].1);
    run[0].0 = prev;
    let mut sorted = true;
    for entry in &mut run[1..] {
        let low = low_bits(entry.1);
        entry.0 = low;
        sorted &= prev <= low;
        prev = low;
    }
    if sorted {
        return;
    }
    if run.len() <= SMALL_SORT_LIMIT {
        // Original index `idx` preserves stability without allocating a merge buffer.
        run.sort_unstable_by_key(|&(low, idx)| (low, idx));
    } else {
        // Inline 8-byte `(low32, idx)` radix sort: zero pointer chasing and stable.
        radsort::sort_by_key(run, |&(low, _)| low);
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

    #[test]
    fn f32_radix_order_preserves_signed_zero_bits_and_tie_order() {
        let input = [0.5_f32, -0.0, 0.0, 0.25];
        let RadixOrder::Sorted { order, values } = f32::radix_order(&input, 4) else {
            panic!("expected sorted f32 radix order");
        };
        let indices: Vec<u32> = order.iter().map(|&(_, idx)| idx).collect();
        assert_eq!(indices, [1, 2, 3, 0]);
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [-0.0_f64, 0.0, 0.25, 0.5].map(f64::to_bits)
        );
    }

    #[test]
    fn f64_radix_order_returns_all_zero_for_signed_zeros_and_nans() {
        assert!(matches!(
            f64::radix_order(&[-0.0_f64, 0.0, f64::NAN], 2),
            RadixOrder::AllZero
        ));
    }

    #[test]
    fn f64_radix_order_returns_uniform_when_all_finite_values_match() {
        match f64::radix_order(&[0.25_f64, f64::NAN, 0.25], 2) {
            RadixOrder::Uniform(v) => assert_eq!(v.to_bits(), 0.25_f64.to_bits()),
            other => panic!("expected Uniform(0.25), got {other:?}"),
        }
    }
}
