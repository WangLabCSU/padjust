use alloc::vec::Vec;

use super::validate::Order;
use super::{Float, RawStorage};

/// Ascending-sorted `f64` view of finite p-values that automatically writes
/// modified values back into the original storage when dropped.
#[derive(Debug)]
#[allow(unreachable_pub)] // Required to be `pub` by `Sealed::sort_*`; Rust 1.85–1.86 warns `unreachable_pub`.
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
    /// Small unsorted storage written by pre-packed `(key << 32) | idx` entries.
    Packed {
        storage: RawStorage<'a, T>,
        order: Vec<u64>,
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
            Self::Packed { storage, order } => {
                scatter(
                    storage,
                    order.iter().map(|&entry| (entry & 0xffff_ffff) as usize),
                    values,
                );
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
            RawStorage::Slice(p) => T::sort_slice(p, m, order),
            RawStorage::Slots(slots) => T::sort_slots(slots, order),
        }
    }

    #[inline]
    pub(super) fn sequential(storage: RawStorage<'a, T>, values: Vec<f64>) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::Sequential(storage),
            },
        }
    }

    #[inline]
    pub(super) fn reversed_slice(slice: &'a mut [T], values: Vec<f64>) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::ReversedSlice(slice),
            },
        }
    }

    #[inline]
    pub(super) fn sparse_slice(slice: &'a mut [T], values: Vec<f64>) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::SparseSlice(slice),
            },
        }
    }

    #[inline]
    pub(super) fn packed(storage: RawStorage<'a, T>, order: Vec<u64>, values: Vec<f64>) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::Packed { storage, order },
            },
        }
    }

    #[inline]
    pub(super) fn radix(
        storage: RawStorage<'a, T>,
        order: Vec<(u32, u32)>,
        values: Vec<f64>,
    ) -> Self {
        Self {
            buf: SortedBuf::Owned {
                values,
                policy: WritePolicy::Radix { storage, order },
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

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn from_storage_returns_none_when_finite_count_is_zero() {
        let mut p = [f64::NAN, f64::NAN];
        assert!(Sorted::from_storage(RawStorage::Slice(&mut p), 0, Order::Unsorted).is_none());
    }

    #[test]
    fn in_place_mutates_target_slice_directly() {
        let mut p = [0.1_f64, 0.2, 0.5];
        {
            let mut sorted = Sorted::in_place(&mut p);
            sorted.as_mut_slice().copy_from_slice(&[0.3, 0.4, 1.0]);
        }
        assert_eq!(p.map(f64::to_bits), [0.3, 0.4, 1.0].map(f64::to_bits));
    }

    #[test]
    fn reversed_restores_original_order_on_drop() {
        let mut p = [0.1_f64, 0.2, 0.5];
        {
            let mut sorted = Sorted::reversed(&mut p);
            sorted.as_mut_slice().copy_from_slice(&[0.25, 0.5, 0.75]);
        }
        assert_eq!(p.map(f64::to_bits), [0.75, 0.5, 0.25].map(f64::to_bits));
    }

    #[test]
    fn sequential_slice_writes_back_values_on_drop() {
        let mut p = [0.1_f32, 0.2, 0.5];
        {
            let mut sorted = Sorted::sequential(RawStorage::Slice(&mut p), vec![0.1, 0.2, 0.5]);
            sorted.as_mut_slice().copy_from_slice(&[0.25, 0.5, 1.0]);
        }
        assert_eq!(p.map(f32::to_bits), [0.25_f32, 0.5, 1.0].map(f32::to_bits));
    }

    #[test]
    fn sequential_slots_writes_back_in_slot_order_on_drop() {
        let mut p = [0.5_f32, f32::NAN, 0.1];
        let nan_bits = p[1].to_bits();
        {
            let slots: Vec<&mut f32> = p.iter_mut().filter(|v| !v.is_nan()).collect();
            let mut sorted = Sorted::sequential(RawStorage::Slots(slots), vec![0.5, 0.1]);
            sorted.as_mut_slice().copy_from_slice(&[0.75, 0.25]);
        }
        assert_eq!(p[0].to_bits(), 0.75_f32.to_bits());
        assert_eq!(p[1].to_bits(), nan_bits);
        assert_eq!(p[2].to_bits(), 0.25_f32.to_bits());
    }

    #[test]
    fn reversed_slice_writes_back_in_reverse_order_on_drop() {
        let mut p = [0.5_f32, 0.2, -0.0];
        {
            let mut sorted = Sorted::reversed_slice(&mut p, vec![-0.0, 0.2, 0.5]);
            sorted.as_mut_slice()[1] = 0.4;
            sorted.as_mut_slice()[2] = 1.0;
        }
        assert_eq!(p.map(f32::to_bits), [1.0_f32, 0.4, -0.0].map(f32::to_bits));
    }

    #[test]
    fn sparse_slice_writes_only_non_nan_positions_on_drop() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut p = [0.25_f64, nan, 0.25, nan];
        {
            let mut sorted = Sorted::sparse_slice(&mut p, vec![0.25, 0.25]);
            sorted.as_mut_slice().copy_from_slice(&[0.5, 0.75]);
        }
        assert_eq!(
            p.map(f64::to_bits),
            [0.5_f64, nan, 0.75, nan].map(f64::to_bits)
        );
    }

    #[test]
    fn packed_slice_scatters_by_low_32_bit_indices_on_drop() {
        let mut p = [0.5_f64, 0.1, 0.3];
        let order = vec![(1_u64 << 32) | 1, (2_u64 << 32) | 2, 3_u64 << 32];
        {
            let mut sorted = Sorted::packed(RawStorage::Slice(&mut p), order, vec![0.1, 0.3, 0.5]);
            sorted.as_mut_slice().copy_from_slice(&[0.2, 0.6, 1.0]);
        }
        assert_eq!(p.map(f64::to_bits), [1.0_f64, 0.2, 0.6].map(f64::to_bits));
    }

    #[test]
    fn packed_slots_scatters_by_low_32_bit_indices_on_drop() {
        let mut p = [0.5_f32, 0.1, 0.3];
        let order = vec![(1_u64 << 32) | 1, (2_u64 << 32) | 2, 3_u64 << 32];
        {
            let slots: Vec<&mut f32> = p.iter_mut().collect();
            let mut sorted = Sorted::packed(RawStorage::Slots(slots), order, vec![0.1, 0.3, 0.5]);
            sorted.as_mut_slice().copy_from_slice(&[0.25, 0.5, 1.0]);
        }
        assert_eq!(p.map(f32::to_bits), [1.0_f32, 0.25, 0.5].map(f32::to_bits));
    }

    #[test]
    fn radix_scatters_by_pair_indices_on_drop() {
        let mut p = [0.8_f64, 0.2, 0.4];
        let order = vec![(10_u32, 1_u32), (20, 2), (30, 0)];
        {
            let mut sorted = Sorted::radix(RawStorage::Slice(&mut p), order, vec![0.2, 0.4, 0.8]);
            sorted.as_mut_slice().copy_from_slice(&[0.3, 0.6, 1.0]);
        }
        assert_eq!(p.map(f64::to_bits), [1.0_f64, 0.3, 0.6].map(f64::to_bits));
    }
}
