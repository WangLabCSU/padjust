use alloc::vec::Vec;
use core::mem;

use super::validate::{Order, slots_order};
use super::{Float, RawStorage, Sortable, StorageRef};

/// Small unsorted inputs already sort fast without a pre-filtering scan.
const PREFILL_MIN_LEN: usize = 512;

impl<'a, T: Float> Sortable<'a, T> {
    /// Optionally fills finite p-values strictly above `threshold` with `fill`
    /// in place and narrows `self` to the remaining candidates (`<= threshold`)
    /// whenever the input is large, unsorted, and at most `max_remaining`
    /// (capped at `3/4` of `self.len()`) candidates remain.
    ///
    /// Leaves `self` unchanged if pre-filling is skipped, or reduces
    /// `self.len()` to `0` when every finite p-value was filled.
    pub(crate) fn prefill_above(&mut self, threshold: f64, max_remaining: usize, fill: T) {
        if self.len() <= PREFILL_MIN_LEN || !self.is_unsorted() || threshold >= 1.0 {
            return;
        }
        // `T::from_f64` is monotone and exact on every `T`, so
        // `v <= threshold` implies `v <= T::from_f64(threshold)`; thus any
        // filled `v > tau` strictly satisfies `f64::from(v) > threshold`.
        let tau = T::from_f64(threshold);
        if tau >= T::ONE {
            return;
        }
        let m = self.len();
        let limit = max_remaining.min(m - (m / 4));
        let candidate_count = count_at_most(self.storage(), tau);
        if candidate_count > limit {
            return;
        }

        if candidate_count == 0 {
            match &mut self.pvalues.storage {
                RawStorage::Slice(p) if m == p.len() => p.fill(fill),
                RawStorage::Slice(p) => {
                    for slot in p.iter_mut() {
                        if !slot.is_nan() {
                            *slot = fill;
                        }
                    }
                }
                RawStorage::Slots(slots) => {
                    for slot in slots.iter_mut() {
                        **slot = fill;
                    }
                    slots.clear();
                }
            }
            self.pvalues.m = 0;
            self.order = Order::Ascending;
            return;
        }

        let slots = match mem::replace(&mut self.pvalues.storage, RawStorage::Slice(&mut [])) {
            RawStorage::Slice(p) => {
                let mut candidates: Vec<&'a mut T> = Vec::with_capacity(candidate_count);
                if m == p.len() {
                    for slot in p.iter_mut() {
                        if *slot <= tau {
                            candidates.push(slot);
                        } else {
                            *slot = fill;
                        }
                    }
                } else {
                    for slot in p.iter_mut() {
                        let value = *slot;
                        if value <= tau {
                            candidates.push(slot);
                        } else if value > tau {
                            *slot = fill;
                        }
                    }
                }
                debug_assert_eq!(candidates.len(), candidate_count);
                candidates
            }
            RawStorage::Slots(mut slots) => {
                let mut kept = 0_usize;
                for i in 0..slots.len() {
                    if *slots[i] <= tau {
                        slots.swap(kept, i);
                        kept += 1;
                    } else {
                        *slots[i] = fill;
                    }
                }
                debug_assert_eq!(kept, candidate_count);
                slots.truncate(kept);
                slots
            }
        };
        self.order = slots_order(&slots);
        self.pvalues.m = slots.len();
        self.pvalues.storage = RawStorage::Slots(slots);
    }
}

fn count_at_most<T: Float>(storage: StorageRef<'_, '_, T>, threshold: T) -> usize {
    match storage {
        StorageRef::DenseSlice(p) | StorageRef::SparseSlice(p) => {
            T::count_slice(p, |value| value <= threshold)
        }
        StorageRef::Slots(slots) => {
            let mut total = 0_usize;
            for slot in slots {
                total += usize::from(**slot <= threshold);
            }
            total
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn prefill_above_dense_slice_fills_all_values_when_zero_candidates_remain() {
        let mut values = vec![0.5_f64; 600];
        values[0] = 0.8;
        values[1] = 0.3;

        let mut input = Sortable::try_from_slice(&mut values, None).expect("valid dense slice");
        input.prefill_above(0.1, 300, 1.0);
        assert_eq!(input.len(), 0);
        assert_eq!(input.n(), 600);
        assert!(values.iter().all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }

    #[test]
    fn prefill_above_sparse_slice_fills_only_finite_values_when_zero_candidates_remain() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0055);
        let mut values = vec![0.5_f64; 600];
        values[0] = 0.8;
        values[1] = 0.3;
        values[7] = nan;

        let mut input = Sortable::try_from_slice(&mut values, None).expect("valid sparse slice");
        input.prefill_above(0.1, 300, 1.0);
        assert_eq!(input.len(), 0);
        assert_eq!(input.n(), 599);

        assert_eq!(values[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(values[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(values[7].to_bits(), nan.to_bits());
        assert!(
            values
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != 7)
                .all(|(_, v)| v.to_bits() == 1.0_f64.to_bits())
        );
    }

    #[test]
    fn prefill_above_slots_fills_all_finite_values_when_zero_candidates_remain() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0055);
        let mut values = vec![0.5_f64; 600];
        values[0] = 0.8;
        values[1] = 0.3;
        values[7] = nan;

        let mut input = Sortable::try_from_iter(values.iter_mut(), None).expect("valid slots");
        input.prefill_above(0.1, 300, 1.0);
        assert_eq!(input.len(), 0);
        assert_eq!(input.n(), 599);

        assert_eq!(values[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(values[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(values[7].to_bits(), nan.to_bits());
        assert!(
            values
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != 7)
                .all(|(_, v)| v.to_bits() == 1.0_f64.to_bits())
        );
    }

    #[test]
    fn prefill_above_sparse_slice_retains_candidates_and_fills_excluded() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0099);
        let mut values = vec![0.8_f64; 600];
        values[0] = 0.05;
        values[1] = -0.0;
        values[2] = nan;
        values[3] = 0.02;
        values[4] = 0.0;

        let mut input = Sortable::try_from_slice(&mut values, None).expect("valid sparse slice");
        input.prefill_above(0.1, 300, 1.0);
        assert_eq!(input.len(), 4);
        assert_eq!(input.n(), 599);

        let StorageRef::Slots(slots) = input.storage() else {
            panic!("prefilled candidates should be stored as slots");
        };
        assert_eq!(
            slots.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            [0.05_f64, -0.0, 0.02, 0.0].map(f64::to_bits)
        );
        assert_eq!(values[2].to_bits(), nan.to_bits());
        assert!(values[5..].iter().all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }

    #[test]
    fn prefill_above_slots_retains_candidates_and_fills_excluded() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0099);
        let mut values = vec![0.8_f64; 600];
        values[0] = 0.05;
        values[1] = -0.0;
        values[2] = nan;
        values[3] = 0.02;
        values[4] = 0.0;

        let mut input = Sortable::try_from_iter(values.iter_mut(), None).expect("valid slots");
        input.prefill_above(0.1, 300, 1.0);
        assert_eq!(input.len(), 4);
        assert_eq!(input.n(), 599);

        let StorageRef::Slots(slots) = input.storage() else {
            panic!("prefilled candidates should be stored as slots");
        };
        assert_eq!(
            slots.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            [0.05_f64, -0.0, 0.02, 0.0].map(f64::to_bits)
        );
        assert_eq!(values[2].to_bits(), nan.to_bits());
        assert!(values[5..].iter().all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }

    #[test]
    fn prefill_above_leaves_input_unchanged_when_candidates_exceed_limit() {
        let mut values: Vec<f64> = (0..600_usize)
            .map(|i| if i % 2 == 0 { 0.01 } else { 0.02 })
            .collect();
        let mut input = Sortable::try_from_slice(&mut values, None).expect("valid slice");
        input.prefill_above(0.1, 100, 1.0);
        assert_eq!(input.len(), 600);
        assert!(matches!(input.storage(), StorageRef::DenseSlice(_)));
    }
}
