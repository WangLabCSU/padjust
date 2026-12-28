use alloc::vec::Vec;
use core::borrow::Borrow;

use super::sealed::RadixOrder;
use super::validate::Order;
use super::{Float, RawStorage};

/// Small inputs use an unstable index sort instead of radix sorting.
pub(super) const SMALL_SORT_LIMIT: usize = 512;

/// Ascending-sorted `f64` view of finite p-values that automatically writes
/// modified values back into the original storage when dropped.
#[derive(Debug)]
#[allow(unreachable_pub)] // Required to be `pub` by `Sealed::sorted_from_*`; Rust 1.85–1.86 warns `unreachable_pub`.
pub struct Sorted<'a, T: Float> {
    buf: SortedBuf<'a, T>,
}

#[derive(Debug)]
enum SortedBuf<'a, T> {
    /// Ascending `f64` slice: mutated directly in place.
    InPlace(&'a mut [f64]),
    /// Descending `f64` slice reversed in place so the algorithm can mutate it
    /// directly in ascending order with zero heap allocation. Because this
    /// swaps the caller's own elements rather than a pointer array, `Drop`
    /// must reverse the slice back to restore every element's original index.
    Reversed(&'a mut [f64]),
    /// Owned `f64` values written back according to `policy` on `Drop`.
    Owned {
        values: Vec<f64>,
        policy: WritePolicy<'a, T>,
    },
}

#[derive(Debug)]
enum WritePolicy<'a, T> {
    /// Storage already in ascending order (`Slice` or `Slots`, no `NaN`s).
    Sequential(RawStorage<'a, T>),
    /// Descending `f32` slice left in its original order: values were widened
    /// in reverse (`iter().rev()`) and are written back via `iter_mut().rev()`,
    /// avoiding any in-place slice reversal.
    ReversedSlice(&'a mut [T]),
    /// Slice containing `NaN`s where all finite entries are written sequentially.
    SparseSlice(&'a mut [T]),
    /// Small unsorted storage written by `usize` index permutation (`m <= SMALL_SORT_LIMIT`).
    Indexed {
        storage: RawStorage<'a, T>,
        order: Vec<usize>,
    },
    /// Radix-sorted storage written by `(key_or_bits, original_idx)` pairs.
    Radix {
        storage: RawStorage<'a, T>,
        order: Vec<(u32, u32)>,
    },
}

impl<T: Float> WritePolicy<'_, T> {
    fn write_back(&mut self, values: &[f64]) {
        #[inline]
        fn scatter<T: Float>(
            storage: &mut RawStorage<'_, T>,
            indices: impl Iterator<Item = usize>,
            values: &[f64],
        ) {
            match storage {
                RawStorage::Slice(slice) => {
                    for (i, &value) in indices.zip(values.iter()) {
                        slice[i] = T::from_f64(value);
                    }
                }
                RawStorage::Slots(slots) => {
                    for (i, &value) in indices.zip(values.iter()) {
                        *slots[i] = T::from_f64(value);
                    }
                }
            }
        }

        match self {
            Self::Sequential(RawStorage::Slice(slice)) => {
                for (slot, &value) in slice.iter_mut().zip(values.iter()) {
                    *slot = T::from_f64(value);
                }
            }
            Self::Sequential(RawStorage::Slots(slots)) => {
                for (slot, &value) in slots.iter_mut().zip(values.iter()) {
                    **slot = T::from_f64(value);
                }
            }
            Self::ReversedSlice(slice) => {
                for (slot, &value) in slice.iter_mut().rev().zip(values.iter()) {
                    *slot = T::from_f64(value);
                }
            }
            Self::SparseSlice(slice) => {
                let mut out = values.iter().copied();
                for slot in slice.iter_mut() {
                    if !slot.is_nan() {
                        if let Some(value) = out.next() {
                            *slot = T::from_f64(value);
                        }
                    }
                }
            }
            Self::Indexed { storage, order } => {
                scatter(storage, order.iter().copied(), values);
            }
            Self::Radix { storage, order } => {
                scatter(storage, order.iter().map(|&(_, i)| i as usize), values);
            }
        }
    }
}

impl<'a, T: Float> Sorted<'a, T> {
    #[inline]
    pub(super) fn from_storage(storage: RawStorage<'a, T>, m: usize, order: Order) -> Option<Self> {
        if m == 0 {
            return None;
        }
        match storage {
            RawStorage::Slice(p) => sort_slice(p, m, order),
            RawStorage::Slots(slots) => sort_slots(slots, order),
        }
    }

    #[inline]
    pub(super) fn from_vec_slice(values: Vec<f64>, target: &'a mut [T]) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::Sequential(RawStorage::Slice(target)),
            },
        }
    }

    #[inline]
    pub(super) fn from_vec_reversed_slice(values: Vec<f64>, target: &'a mut [T]) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::ReversedSlice(target),
            },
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

impl<'a> Sorted<'a, f64> {
    #[inline]
    pub(super) fn in_place(values: &'a mut [f64]) -> Self {
        Self {
            buf: SortedBuf::InPlace(values),
        }
    }

    #[inline]
    pub(super) fn reversed(values: &'a mut [f64]) -> Self {
        Self {
            buf: SortedBuf::Reversed(values),
        }
    }
}

impl<T: Float> Drop for Sorted<'_, T> {
    fn drop(&mut self) {
        match &mut self.buf {
            SortedBuf::InPlace(_) => {}
            SortedBuf::Reversed(values) => values.reverse(),
            SortedBuf::Owned { values, policy } => policy.write_back(values),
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
            Some(T::sorted_from_ascending(p))
        }
        Order::Descending => {
            // Descending non-negative values have their maximum at index 0.
            if p.first().is_none_or(|&first| first == T::ZERO) {
                return None;
            }
            Some(T::sorted_from_descending(p))
        }
        Order::Unsorted if m <= SMALL_SORT_LIMIT => sort_small(RawStorage::Slice(p), m),
        Order::Unsorted => {
            if u32::try_from(p.len()).is_ok() {
                sort_radix(RawStorage::Slice(p), m)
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
                sort_radix(RawStorage::Slots(slots), m)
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
            policy: WritePolicy::Sequential(RawStorage::Slots(slots)),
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
            policy: WritePolicy::Indexed { storage, order },
        },
    })
}

/// Keep the original position so ties, including signed zeros, retain input order.
fn sort_indices<T: Float, S: Borrow<T>>(slots: &[S], m: usize) -> (Vec<usize>, Vec<f64>) {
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

fn sort_radix<T: Float>(storage: RawStorage<'_, T>, m: usize) -> Option<Sorted<'_, T>> {
    let outcome = match &storage {
        RawStorage::Slice(slice) => T::radix_order(slice, m),
        RawStorage::Slots(slots) => T::radix_order(slots, m),
    };
    match outcome {
        RadixOrder::AllZero => None,
        RadixOrder::Uniform(value) => {
            let values = alloc::vec![value; m];
            let policy = match storage {
                RawStorage::Slice(slice) if m == slice.len() => {
                    WritePolicy::Sequential(RawStorage::Slice(slice))
                }
                RawStorage::Slice(slice) => WritePolicy::SparseSlice(slice),
                RawStorage::Slots(slots) => WritePolicy::Sequential(RawStorage::Slots(slots)),
            };
            Some(Sorted {
                buf: SortedBuf::Owned { values, policy },
            })
        }
        RadixOrder::Sorted { order, values } => Some(Sorted {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::Radix { storage, order },
            },
        }),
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
