use alloc::vec::Vec;
use core::borrow::BorrowMut;

use crate::Float;

use super::RawStorage;
use super::validate::Order;

/// Small inputs use an unstable index sort instead of radix sorting.
const SMALL_SORT_LIMIT: usize = 512;

/// Ascending-sorted `f64` view of finite p-values that automatically writes
/// modified values back into the original storage when dropped.
pub(crate) struct Sorted<'a, T: Float> {
    buf: SortedBuf<'a, T>,
}

enum SortedBuf<'a, T> {
    /// Ascending `f64` slice: mutated directly in place.
    InPlace(&'a mut [f64]),
    /// Descending `f64` slice reversed in place so the algorithm can mutate it
    /// directly in ascending order with zero heap allocation. Because this
    /// swaps the caller's own elements rather than a pointer array, `Drop`
    /// must reverse the slice back to restore every element's original index.
    Reversed(&'a mut [f64]),
    /// Owned `f64` values written back to `target` on `Drop`.
    Owned {
        values: Vec<f64>,
        target: WriteBack<'a, T>,
    },
}

enum WriteBack<'a, T> {
    /// `RawStorage` is already in ascending order (`Slice` or `Slots`, no `NaN`s).
    Sequential(RawStorage<'a, T>),
    /// Descending `f32` slice left in its original order: values were widened
    /// in reverse (`iter().rev()`) and are written back via `iter_mut().rev()`,
    /// avoiding any in-place slice reversal.
    ReversedSlice(&'a mut [T]),
    /// Small unsorted storage with `usize` index permutation (`m <= SMALL_SORT_LIMIT`).
    Indexed {
        storage: RawStorage<'a, T>,
        order: Vec<usize>,
    },
    /// Radix-sorted `f32` storage with `(T, u32)` pairs.
    F32Pairs {
        storage: RawStorage<'a, T>,
        order: Vec<(T, u32)>,
    },
    /// Radix-sorted `f64` storage with `(u32, u32)` pairs.
    U32Pairs {
        storage: RawStorage<'a, T>,
        order: Vec<(u32, u32)>,
    },
    /// Slice where all non-`NaN` elements share the same magnitude (`diff == 0`).
    UniformSlice(&'a mut [T]),
}

impl<'a, T: Float> Sorted<'a, T> {
    pub(super) fn from_storage(storage: RawStorage<'a, T>, m: usize, order: Order) -> Option<Self> {
        if m == 0 {
            return None;
        }
        match storage {
            RawStorage::Slice(p) => sort_slice(p, m, order),
            RawStorage::Slots(slots) => sort_slots(slots, order),
        }
    }

    /// Mutable ascending slice of finite p-values widened to `f64`.
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        match &mut self.buf {
            SortedBuf::InPlace(values) | SortedBuf::Reversed(values) => values,
            SortedBuf::Owned { values, .. } => values,
        }
    }
}

impl<T: Float> Drop for Sorted<'_, T> {
    fn drop(&mut self) {
        match &mut self.buf {
            SortedBuf::InPlace(_) => {}
            SortedBuf::Reversed(values) => values.reverse(),
            SortedBuf::Owned { values, target } => match target {
                WriteBack::Sequential(RawStorage::Slice(slice)) => {
                    for (slot, &value) in slice.iter_mut().zip(values.iter()) {
                        *slot = T::from_f64(value);
                    }
                }
                WriteBack::Sequential(RawStorage::Slots(slots)) => {
                    for (slot, &value) in slots.iter_mut().zip(values.iter()) {
                        **slot = T::from_f64(value);
                    }
                }
                WriteBack::ReversedSlice(slice) => {
                    for (slot, &value) in slice.iter_mut().rev().zip(values.iter()) {
                        *slot = T::from_f64(value);
                    }
                }
                WriteBack::Indexed { storage, order } => match storage {
                    RawStorage::Slice(slice) => {
                        for (&i, &value) in order.iter().zip(values.iter()) {
                            slice[i] = T::from_f64(value);
                        }
                    }
                    RawStorage::Slots(slots) => {
                        for (&i, &value) in order.iter().zip(values.iter()) {
                            *slots[i] = T::from_f64(value);
                        }
                    }
                },
                WriteBack::F32Pairs { storage, order } => match storage {
                    RawStorage::Slice(slice) => {
                        for (&(_, i), &value) in order.iter().zip(values.iter()) {
                            slice[i as usize] = T::from_f64(value);
                        }
                    }
                    RawStorage::Slots(slots) => {
                        for (&(_, i), &value) in order.iter().zip(values.iter()) {
                            *slots[i as usize] = T::from_f64(value);
                        }
                    }
                },
                WriteBack::U32Pairs { storage, order } => match storage {
                    RawStorage::Slice(slice) => {
                        for (&(_, i), &value) in order.iter().zip(values.iter()) {
                            slice[i as usize] = T::from_f64(value);
                        }
                    }
                    RawStorage::Slots(slots) => {
                        for (&(_, i), &value) in order.iter().zip(values.iter()) {
                            *slots[i as usize] = T::from_f64(value);
                        }
                    }
                },
                WriteBack::UniformSlice(slice) => {
                    let mut out = values.iter().copied();
                    for slot in slice.iter_mut() {
                        if !slot.is_nan() {
                            if let Some(value) = out.next() {
                                *slot = T::from_f64(value);
                            }
                        }
                    }
                }
            },
        }
    }
}

fn sort_slice<'a, T: Float>(p: &'a mut [T], m: usize, order: Order) -> Option<Sorted<'a, T>> {
    match order {
        Order::Ascending => {
            // Ordered p-values are nonnegative, so a final zero means all are
            // zero. Returning `None` preserves each zero's sign without copying.
            if p.last().is_none_or(|&last| last == T::ZERO) {
                return None;
            }
            if core::mem::size_of::<T>() == core::mem::size_of::<f64>() {
                let values = T::as_f64_slice_mut(p)?;
                Some(Sorted {
                    buf: SortedBuf::InPlace(values),
                })
            } else {
                let values: Vec<f64> = p.iter().map(|&v| v.into()).collect();
                Some(Sorted {
                    buf: SortedBuf::Owned {
                        values,
                        target: WriteBack::Sequential(RawStorage::Slice(p)),
                    },
                })
            }
        }
        Order::Descending => {
            // Descending non-negative values have their maximum at index 0.
            if p.first().is_none_or(|&first| first == T::ZERO) {
                return None;
            }
            if core::mem::size_of::<T>() == core::mem::size_of::<f64>() {
                // Reverse the `f64` slice in place so the algorithm mutates the
                // caller's buffer directly without allocating a pointer array;
                // `SortedBuf::Reversed`'s `Drop` reverses it back to original indices.
                p.reverse();
                let values = T::as_f64_slice_mut(p)?;
                Some(Sorted {
                    buf: SortedBuf::Reversed(values),
                })
            } else {
                // `f32` already copies into `Vec<f64>`, so read and write back in
                // reverse order without reversing `p` at all.
                let values: Vec<f64> = p.iter().rev().map(|&v| v.into()).collect();
                Some(Sorted {
                    buf: SortedBuf::Owned {
                        values,
                        target: WriteBack::ReversedSlice(p),
                    },
                })
            }
        }
        Order::Unsorted if m <= SMALL_SORT_LIMIT => sort_small(RawStorage::Slice(p), m),
        Order::Unsorted => {
            if u32::try_from(p.len()).is_ok() {
                if core::mem::size_of::<T>() == core::mem::size_of::<u32>() {
                    sort_radix_f32(RawStorage::Slice(p), m)
                } else {
                    sort_radix_f64(RawStorage::Slice(p), m)
                }
            } else {
                let mut refs: Vec<&'a mut T> = if m == p.len() {
                    p.iter_mut().collect()
                } else {
                    let mut buf = Vec::with_capacity(m);
                    buf.extend(p.iter_mut().filter(|value| !value.is_nan()));
                    buf
                };
                // Validated p-values are nonnegative. Using the magnitude as the key
                // makes -0 and +0 tie without changing their original bits.
                radsort::sort_by_key(&mut refs, |slot| slot.abs().to_bits());
                from_ordered_slots(refs)
            }
        }
    }
}

fn sort_slots<T: Float>(mut slots: Vec<&mut T>, order: Order) -> Option<Sorted<'_, T>> {
    match order {
        Order::Ascending => from_ordered_slots(slots),
        Order::Descending => {
            // Reversing the `&mut T` pointer vector puts values in ascending
            // order while write-back still writes directly to each original
            // address, so no second reverse is needed on drop.
            slots.reverse();
            from_ordered_slots(slots)
        }
        Order::Unsorted if slots.len() <= SMALL_SORT_LIMIT => {
            let m = slots.len();
            sort_small(RawStorage::Slots(slots), m)
        }
        Order::Unsorted => {
            let m = slots.len();
            if u32::try_from(m).is_ok() {
                if core::mem::size_of::<T>() == core::mem::size_of::<u32>() {
                    sort_radix_f32(RawStorage::Slots(slots), m)
                } else {
                    sort_radix_f64(RawStorage::Slots(slots), m)
                }
            } else {
                // Sort the collected `&mut T` references directly (8 bytes/element on
                // 64-bit targets) instead of allocating 16-byte `(f64, u32)` pairs.
                radsort::sort_by_key(&mut slots, |slot| slot.abs().to_bits());
                from_ordered_slots(slots)
            }
        }
    }
}

fn from_ordered_slots<T: Float>(slots: Vec<&mut T>) -> Option<Sorted<'_, T>> {
    if slots.last().is_none_or(|last| **last == T::ZERO) {
        return None;
    }
    let values: Vec<f64> = slots.iter().map(|slot| (**slot).into()).collect();
    Some(Sorted {
        buf: SortedBuf::Owned {
            values,
            target: WriteBack::Sequential(RawStorage::Slots(slots)),
        },
    })
}

fn sort_small<T: Float>(storage: RawStorage<'_, T>, m: usize) -> Option<Sorted<'_, T>> {
    let (order, values) = match &storage {
        RawStorage::Slice(slice) => sort_indices::<T, _>(slice, m),
        RawStorage::Slots(slots) => sort_indices::<T, _>(slots, m),
    };
    if values.last().is_none_or(|&v| v == 0.0) {
        return None;
    }
    Some(Sorted {
        buf: SortedBuf::Owned {
            values,
            target: WriteBack::Indexed { storage, order },
        },
    })
}

/// Keep the original position so ties, including signed zeros, retain input order.
fn sort_indices<T: Float, S: BorrowMut<T>>(slots: &[S], m: usize) -> (Vec<usize>, Vec<f64>) {
    let mut order = Vec::with_capacity(m);
    order.extend(
        slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| !S::borrow(slot).is_nan())
            .map(|(i, _)| i),
    );
    order.sort_unstable_by_key(|&i| (slots[i].borrow().abs().to_bits(), i));
    let values: Vec<f64> = order.iter().map(|&i| (*slots[i].borrow()).into()).collect();
    (order, values)
}

fn sort_radix_f32<T: Float>(storage: RawStorage<'_, T>, m: usize) -> Option<Sorted<'_, T>> {
    let order = match &storage {
        RawStorage::Slice(slice) => radix_order_f32::<T, _>(slice, m),
        RawStorage::Slots(slots) => radix_order_f32::<T, _>(slots, m),
    };
    if order.last().is_none_or(|&(value, _)| value == T::ZERO) {
        return None;
    }
    let values: Vec<f64> = order.iter().map(|&(value, _)| value.into()).collect();
    Some(Sorted {
        buf: SortedBuf::Owned {
            values,
            target: WriteBack::F32Pairs { storage, order },
        },
    })
}

fn radix_order_f32<T: Float, S: BorrowMut<T>>(slots: &[S], m: usize) -> Vec<(T, u32)> {
    let mut order: Vec<(T, u32)> = if m == slots.len() {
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
                (*slot.borrow(), i as u32)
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
        let mut buf = alloc::vec![(T::ZERO, 0_u32); m + 1];
        let mut out = 0_usize;
        for (slot, i) in slots.iter().zip(0_u32..) {
            let value = *slot.borrow();
            buf[out] = (value, i);
            out += usize::from(!value.is_nan());
        }
        debug_assert_eq!(out, m);
        buf.truncate(m);
        buf
    };

    // Validated p-values are nonnegative. Using the magnitude as the key
    // makes -0 and +0 tie without changing their original bits.
    radsort::sort_by_key(&mut order, |(value, _)| value.abs().to_bits());
    order
}

enum RadixF64 {
    AllZero,
    Uniform(f64),
    Sorted {
        order: Vec<(u32, u32)>,
        values: Vec<f64>,
    },
}

fn sort_radix_f64<T: Float>(storage: RawStorage<'_, T>, m: usize) -> Option<Sorted<'_, T>> {
    let outcome = match &storage {
        RawStorage::Slice(slice) => radix_order_f64::<T, _>(slice, m),
        RawStorage::Slots(slots) => radix_order_f64::<T, _>(slots, m),
    };
    match outcome {
        RadixF64::AllZero => None,
        RadixF64::Uniform(value) => {
            let values = alloc::vec![value; m];
            let target = match storage {
                RawStorage::Slice(slice) if m == slice.len() => {
                    WriteBack::Sequential(RawStorage::Slice(slice))
                }
                RawStorage::Slice(slice) => WriteBack::UniformSlice(slice),
                RawStorage::Slots(slots) => WriteBack::Sequential(RawStorage::Slots(slots)),
            };
            Some(Sorted {
                buf: SortedBuf::Owned { values, target },
            })
        }
        RadixF64::Sorted { order, values } => Some(Sorted {
            buf: SortedBuf::Owned {
                values,
                target: WriteBack::U32Pairs { storage, order },
            },
        }),
    }
}

/// Dynamic 32-bit inline radix sorting for `f64` slices/iterators up to `u32::MAX`.
///
/// Packs `(key32, idx)` into 8 bytes so `radsort` runs at most 4 inline byte
/// passes with zero pointer chasing, selecting the 32-bit window starting at
/// the highest differing bit across all finite values. Any equal-key runs are
/// refined by their remaining lower bits (which always fit in `u32` since
/// `shift <= 31`), preserving stability for ties and signed zeros.
fn radix_order_f64<T: Float, S: BorrowMut<T>>(slots: &[S], m: usize) -> RadixF64 {
    let (first, diff) = if m == slots.len() {
        let Some((head, tail)) = slots.split_first() else {
            return RadixF64::AllZero;
        };
        let first = (*head.borrow()).into().abs().to_bits();
        let mut diff = 0_u64;
        for slot in tail {
            let bits = (*slot.borrow()).into().abs().to_bits();
            diff |= bits ^ first;
        }
        (first, diff)
    } else {
        let Some(first_idx) = slots.iter().position(|slot| !slot.borrow().is_nan()) else {
            return RadixF64::AllZero;
        };
        let first = (*slots[first_idx].borrow()).into().abs().to_bits();
        let mut diff = 0_u64;
        for slot in &slots[first_idx + 1..] {
            let value: f64 = (*slot.borrow()).into();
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
            RadixF64::AllZero
        } else {
            RadixF64::Uniform(f64::from_bits(first))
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
                (
                    ((*slot.borrow()).into().abs().to_bits() >> shift) as u32,
                    i as u32,
                )
            })
            .collect()
    } else {
        // Branchless `NaN` compaction (same strategy as `radix_order_f32`).
        let mut buf = alloc::vec![(0_u32, 0_u32); m + 1];
        let mut out = 0_usize;
        for (slot, i) in slots.iter().zip(0_u32..) {
            let value: f64 = (*slot.borrow()).into();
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
        .map(|&(_, i)| (*slots[i as usize].borrow()).into())
        .collect();
    if values.last().is_none_or(|&v| v == 0.0) {
        RadixF64::AllZero
    } else {
        RadixF64::Sorted { order, values }
    }
}

/// Refines a contiguous run of elements sharing the same upper `64 - shift`
/// bits (`1 <= shift <= 31`). All remaining distinguishing bits fit in `u32`,
/// and `run` is already stably ordered by original index from stage 1.
#[inline]
fn refine_tied_f64_run<T: Float, S: BorrowMut<T>>(slots: &[S], run: &mut [(u32, u32)]) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "upper bits are identical in this run and shift <= 31, so lower 32 bits determine exact order"
    )]
    let low_bits = |idx: u32| (*slots[idx as usize].borrow()).into().abs().to_bits() as u32;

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

    fn run_slice<T: Float>(p: &mut [T], order: Order, f: impl FnOnce(&mut [f64], usize)) {
        let m = p.iter().filter(|v| !v.is_nan()).count();
        if let Some(mut sorted) = Sorted::from_storage(RawStorage::Slice(p), m, order) {
            f(sorted.as_mut_slice(), m);
        }
    }

    fn run_slots<T: Float>(p: &mut [T], order: Order, f: impl FnOnce(&mut [f64], usize)) {
        let slots: Vec<&mut T> = p.iter_mut().filter(|v| !v.is_nan()).collect();
        let m = slots.len();
        if let Some(mut sorted) = Sorted::from_storage(RawStorage::Slots(slots), m, order) {
            f(sorted.as_mut_slice(), m);
        }
    }

    #[test]
    fn sort_slots_preserves_signed_zero_order() {
        let mut values = [0.2_f64, -0.0, 0.0, 0.01, 1.0];
        let mut ordered = Vec::new();
        run_slots(&mut values, Order::Unsorted, |sorted, _| {
            ordered = sorted.to_vec();
        });

        assert_eq!(ordered[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(ordered[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            ordered[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.01_f64, 0.2, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn sort_slice_distinguishes_adjacent_f64_values() {
        let base = 0.5_f64.to_bits();
        for len in [128_u64, 512, 513, 700] {
            let mut values: Vec<_> = (0..len).rev().map(|i| f64::from_bits(base + i)).collect();
            run_slice(&mut values, Order::Unsorted, |sorted, _| {
                assert!(sorted.iter().map(|v| v.to_bits()).eq(base..base + len));
            });
        }
    }

    #[test]
    fn sort_slice_preserves_interleaved_and_trailing_nans() {
        let mut slice_vals: Vec<f64> = (0..1200_usize)
            .map(|i| {
                if i >= 1190 || (i >= 10 && i % 2 == 1) {
                    f64::NAN
                } else {
                    ((1200 - i) as f64) / 1200.0
                }
            })
            .collect();
        let mut iter_vals = slice_vals.clone();
        let transform = |sorted: &mut [f64], n: usize| {
            assert_eq!(n, 600);
            assert_eq!(sorted.len(), 600);
            for (rank, slot) in sorted.iter_mut().enumerate() {
                *slot = ((*slot) * (n as f64) / ((rank + 1) as f64)).min(1.0);
            }
        };
        run_slice(&mut slice_vals, Order::Unsorted, transform);
        run_slots(&mut iter_vals, Order::Unsorted, transform);
        assert_eq!(
            slice_vals.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            iter_vals.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sort_slice_already_ascending_runs_in_place() {
        let mut sorted_in = [0.0_f64, 0.01, 0.2, 0.5, 1.0];
        let mut seen = Vec::new();
        run_slice(&mut sorted_in, Order::Ascending, |sorted, _| {
            seen = sorted.to_vec();
        });
        assert_eq!(seen, [0.0, 0.01, 0.2, 0.5, 1.0]);
    }

    #[test]
    fn sort_descending_preserves_order_ties_and_signed_zeros() {
        let transform = |sorted: &mut [f64], _| {
            for slot in sorted.iter_mut() {
                if *slot != 0.0 {
                    *slot = (*slot * 0.5).min(1.0);
                }
            }
        };

        let mut slice64 = vec![1.0_f64, 0.8, 0.5, 0.5, 0.2, -0.0, 0.0];
        let mut iter64 = slice64.clone();
        run_slice(&mut slice64, Order::Descending, transform);
        run_slots(&mut iter64, Order::Descending, transform);
        assert_eq!(
            slice64.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.5_f64, 0.4, 0.25, 0.25, 0.1, -0.0, 0.0].map(f64::to_bits)
        );
        assert_eq!(
            slice64.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            iter64.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let mut slice32: Vec<f32> = (0..3000_usize).rev().map(|i| (i as f32) / 3000.0).collect();
        slice32[2998] = -0.0;
        slice32[2999] = 0.0;
        let mut iter32 = slice32.clone();
        run_slice(&mut slice32, Order::Descending, transform);
        run_slots(&mut iter32, Order::Descending, transform);
        assert_eq!(slice32[2998].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(slice32[2999].to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            slice32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            iter32.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sort_descending_all_zeros_preserves_signed_zero_positions() {
        let mut slice64 = [-0.0_f64, 0.0, -0.0];
        assert!(
            Sorted::from_storage(RawStorage::Slice(&mut slice64), 3, Order::Descending).is_none()
        );
        assert_eq!(
            slice64.map(f64::to_bits),
            [-0.0_f64, 0.0, -0.0].map(f64::to_bits)
        );

        let mut slice32 = [-0.0_f32, 0.0, -0.0];
        assert!(
            Sorted::from_storage(RawStorage::Slice(&mut slice32), 3, Order::Descending).is_none()
        );
        assert_eq!(
            slice32.map(f32::to_bits),
            [-0.0_f32, 0.0, -0.0].map(f32::to_bits)
        );
    }

    #[test]
    fn sort_slice_matches_slots_with_repeated_values_and_signed_zeros() {
        let palettes: &[&[f64]] = &[
            &[0.9, 0.01, -0.0, 0.5, 0.0, 0.001, 1.0],
            &[0.9, 0.01, 0.0, 0.5, -0.0, 0.001, 1.0],
            &[0.0, -0.0],
            &[0.9, 0.01, -0.0, 0.5, 0.001, 1.0],
        ];
        let transform = |sorted: &mut [f64], n: usize| {
            for (i, slot) in sorted.iter_mut().enumerate() {
                if *slot != 0.0 {
                    *slot = ((i + 1) as f64) / (n as f64);
                }
            }
        };

        for &palette in palettes {
            for len in [699_usize, 700] {
                let base: Vec<f64> = (0..len).map(|i| palette[i % palette.len()]).collect();
                let mut slice_out = base.clone();
                let mut iter_out = base.clone();
                run_slice(&mut slice_out, Order::Unsorted, transform);
                run_slots(&mut iter_out, Order::Unsorted, transform);
                assert_eq!(
                    slice_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    iter_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "slice vs slots mismatch (len={len})"
                );
            }
        }
    }

    #[test]
    fn sort_slice_restores_stable_ranks_for_ties_and_signed_zeros() {
        for len in [512, 513] {
            let mut values = vec![1.0_f64; len];
            values[..5].copy_from_slice(&[0.5, 0.0, -0.0, 0.5, 0.25]);
            run_slice(&mut values, Order::Unsorted, |sorted, _| {
                for (rank, slot) in sorted.iter_mut().enumerate() {
                    *slot = rank as f64;
                }
            });
            assert_eq!(&values[..5], &[3.0, 0.0, 1.0, 4.0, 2.0]);
            assert!(values[5..].iter().copied().eq((5..len).map(|i| i as f64)));
        }
    }

    #[test]
    fn sort_slice_restores_f32_subnormal_ranks_around_nans() {
        let nan = f32::from_bits(0x7fc0_0042);
        let mut values = vec![1.0_f32; 520];
        values[..5].copy_from_slice(&[
            f32::from_bits(2),
            nan,
            f32::from_bits(1),
            0.0,
            f32::MIN_POSITIVE,
        ]);
        run_slice(&mut values, Order::Unsorted, |sorted, n| {
            assert_eq!(n, 519);
            sorted[..4].copy_from_slice(&[0.125, 0.25, 0.5, 0.75]);
        });
        assert_eq!(values[1].to_bits(), nan.to_bits());
        assert_eq!(
            [values[0], values[2], values[3], values[4]].map(f32::to_bits),
            [0.5, 0.25, 0.125, 0.75].map(f32::to_bits)
        );
    }

    #[test]
    fn radix_f64_u32_sorts_shared_upper_bits_stably() {
        let base = 0.5_f64.to_bits();
        let mut values: Vec<f64> = (0..700_u64)
            .map(|i| f64::from_bits(base | (((i / 2) ^ 0x155) * 17)))
            .collect();
        let mut expected_sorted = values.clone();
        expected_sorted.sort_by_key(|v| v.to_bits());

        let mut seen = Vec::new();
        run_slice(&mut values, Order::Unsorted, |sorted, _| {
            seen = sorted.to_vec();
            for (rank, slot) in sorted.iter_mut().enumerate() {
                *slot = rank as f64;
            }
        });

        assert_eq!(
            seen.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_sorted
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        for pair in values.chunks_exact(2) {
            assert_eq!((pair[0] + 1.0).to_bits(), pair[1].to_bits());
        }
    }

    #[test]
    fn radix_f64_u32_refines_two_medium_and_large_tied_runs() {
        let base_a = 1e-10_f64.to_bits();
        let base_b = 0.01_f64.to_bits();
        let base_c = 0.75_f64.to_bits();
        let mut values = Vec::with_capacity(652);
        for i in (0..600_u64).rev() {
            values.push(f64::from_bits(base_a + (i % 200)));
        }
        for i in (0..50_u64).rev() {
            values.push(f64::from_bits(base_b + i));
        }
        values.push(f64::from_bits(base_c + 2));
        values.push(f64::from_bits(base_c + 1));

        let mut iter_values = values.clone();
        let assign_rank = |sorted: &mut [f64], _| {
            assert!(sorted.windows(2).all(|w| w[0].to_bits() <= w[1].to_bits()));
            for (rank, slot) in sorted.iter_mut().enumerate() {
                *slot = rank as f64;
            }
        };
        run_slice(&mut values, Order::Unsorted, assign_rank);
        run_slots(&mut iter_values, Order::Unsorted, assign_rank);

        assert_eq!(values[0].to_bits(), 597.0_f64.to_bits());
        assert_eq!(values[200].to_bits(), 598.0_f64.to_bits());
        assert_eq!(values[400].to_bits(), 599.0_f64.to_bits());
        assert_eq!(values[600].to_bits(), 649.0_f64.to_bits());
        assert_eq!(values[649].to_bits(), 600.0_f64.to_bits());
        assert_eq!(values[650].to_bits(), 651.0_f64.to_bits());
        assert_eq!(values[651].to_bits(), 650.0_f64.to_bits());
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            iter_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn radix_f64_u32_orders_subnormals_around_nans_and_signed_zeros() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values: Vec<f64> = (0..650_u64)
            .map(|i| match i {
                0 => -0.0,
                1 => 0.0,
                i if i % 11 == 0 => nan,
                _ => f64::from_bits(700 - i),
            })
            .collect();
        let mut iter_values = values.clone();

        let scale = |sorted: &mut [f64], _| {
            assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(sorted[0].to_bits(), (-0.0_f64).to_bits());
            assert_eq!(sorted[1].to_bits(), 0.0_f64.to_bits());
            assert_eq!(sorted[2].to_bits(), 52_u64);
            for slot in sorted.iter_mut() {
                if *slot != 0.0 {
                    *slot = (*slot * 2.0).min(1.0);
                }
            }
        };
        run_slice(&mut values, Order::Unsorted, scale);
        run_slots(&mut iter_values, Order::Unsorted, scale);

        assert_eq!(values[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(values[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(values[11].to_bits(), nan.to_bits());
        assert_eq!(values[648].to_bits(), 104_u64);
        assert_eq!(values[649].to_bits(), nan.to_bits());
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            iter_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn radix_f64_u32_skips_sorting_when_all_finite_values_are_equal() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = vec![0.25_f64; 600];
        values[10] = nan;
        values[300] = nan;

        run_slice(&mut values, Order::Unsorted, |sorted, n| {
            assert_eq!(n, 598);
            assert_eq!(sorted.len(), 598);
            sorted.fill(0.5);
        });

        assert_eq!(values[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(values[10].to_bits(), nan.to_bits());
        assert_eq!(values[300].to_bits(), nan.to_bits());
        assert_eq!(values[599].to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn radix_f64_u32_preserves_signed_zeros_when_all_finite_values_are_zero() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = vec![0.0_f64; 600];
        values[0] = -0.0;
        values[5] = nan;

        assert!(
            Sorted::from_storage(RawStorage::Slice(&mut values), 599, Order::Unsorted).is_none()
        );

        assert_eq!(values[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(values[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(values[5].to_bits(), nan.to_bits());
    }
}
