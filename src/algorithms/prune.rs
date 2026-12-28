use alloc::vec::Vec;

use crate::Float;
use crate::pvalues::{Sortable, Storage, StorageRef};

/// Small unsorted inputs already sort fast without a pre-filtering scan.
const PRUNE_MIN_LEN: usize = 512;

/// Fills finite p-values strictly above `threshold` with `fill` and excludes
/// them from subsequent sorting whenever the input is large, unsorted, and at
/// most `max_remaining` (capped at `3/4` of `input.len()`) finite values lie
/// at or below the rounded threshold.
///
/// Returns `None` when every finite p-value was excluded and filled, or
/// `Some(remaining)` with the reduced (or unchanged) [`Sortable`] to sort.
pub(super) fn prune_above<'a, T: Float>(
    input: Sortable<'a, T>,
    threshold: f64,
    max_remaining: usize,
    fill: T,
) -> Option<Sortable<'a, T>> {
    if input.len() <= PRUNE_MIN_LEN || !input.is_unsorted() || threshold >= 1.0 {
        return Some(input);
    }
    let tau = T::ceil_from_f64(threshold);
    if tau >= T::ONE {
        return Some(input);
    }
    let m = input.len();
    let n = input.n();
    let limit = max_remaining.min(m - (m / 4));
    let candidate_count = count_at_most(input.storage(), tau);
    if candidate_count > limit {
        return Some(input);
    }

    match input.into_storage() {
        Storage::DenseSlice(p) => {
            if candidate_count == 0 {
                p.fill(fill);
                return None;
            }
            let mut candidates: Vec<&'a mut T> = Vec::with_capacity(candidate_count);
            for slot in p.iter_mut() {
                if *slot <= tau {
                    candidates.push(slot);
                } else {
                    *slot = fill;
                }
            }
            debug_assert_eq!(candidates.len(), candidate_count);
            Some(Sortable::from_slots(candidates, n))
        }
        Storage::SparseSlice(p) => {
            if candidate_count == 0 {
                for slot in p.iter_mut() {
                    if !slot.is_nan() {
                        *slot = fill;
                    }
                }
                return None;
            }
            let mut candidates: Vec<&'a mut T> = Vec::with_capacity(candidate_count);
            for slot in p.iter_mut() {
                let value = *slot;
                if value <= tau {
                    candidates.push(slot);
                } else if value > tau {
                    *slot = fill;
                }
            }
            debug_assert_eq!(candidates.len(), candidate_count);
            Some(Sortable::from_slots(candidates, n))
        }
        Storage::Slots(mut slots) => {
            if candidate_count == 0 {
                for slot in slots {
                    *slot = fill;
                }
                return None;
            }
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
            Some(Sortable::from_slots(slots, n))
        }
    }
}

fn count_at_most<T: Float>(storage: StorageRef<'_, '_, T>, threshold: T) -> usize {
    match storage {
        StorageRef::DenseSlice(p) | StorageRef::SparseSlice(p) => {
            if core::mem::size_of::<T>() == core::mem::size_of::<u32>() {
                let mut total = 0_usize;
                for chunk in p.chunks(1 << 20) {
                    let mut count = 0_u32;
                    for &value in chunk {
                        count += u32::from(value <= threshold);
                    }
                    total += count as usize;
                }
                total
            } else {
                let mut total = 0_usize;
                for &value in p {
                    total += usize::from(value <= threshold);
                }
                total
            }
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
    fn prune_above_fills_all_finite_values_when_zero_candidates_remain() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0055);
        let mut values = vec![0.5_f64; 600];
        values[0] = 0.8;
        values[1] = 0.3;
        values[7] = nan;
        let mut iter_values = values.clone();

        let slice_in = Sortable::try_from_slice(&mut values, None).expect("valid slice");
        assert!(prune_above(slice_in, 0.1, 300, 1.0).is_none());

        let iter_in = Sortable::try_from_iter(iter_values.iter_mut(), None).expect("valid iter");
        assert!(prune_above(iter_in, 0.1, 300, 1.0).is_none());

        assert_eq!(values[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(values[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(values[7].to_bits(), nan.to_bits());
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            iter_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn prune_above_retains_only_candidates_and_matches_iter() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0099);
        let mut values = vec![0.8_f64; 600];
        values[0] = 0.05;
        values[1] = -0.0;
        values[2] = nan;
        values[3] = 0.02;
        values[4] = 0.0;
        let mut iter_values = values.clone();

        let slice_in = Sortable::try_from_slice(&mut values, None).expect("valid slice");
        let remaining = prune_above(slice_in, 0.1, 300, 1.0).expect("4 candidates");
        assert_eq!(remaining.len(), 4);
        assert_eq!(remaining.n(), 599);
        {
            let mut sorted = remaining.sort().expect("non-zero candidates");
            let vals = sorted.as_mut_slice();
            assert_eq!(vals.len(), 4);
            assert_eq!(vals[0].to_bits(), (-0.0_f64).to_bits());
            assert_eq!(vals[1].to_bits(), 0.0_f64.to_bits());
            assert_eq!(vals[2].to_bits(), 0.02_f64.to_bits());
            assert_eq!(vals[3].to_bits(), 0.05_f64.to_bits());
            vals[2] = 0.25;
            vals[3] = 0.5;
        }

        let iter_in = Sortable::try_from_iter(iter_values.iter_mut(), None).expect("valid iter");
        let remaining_iter = prune_above(iter_in, 0.1, 300, 1.0).expect("4 candidates");
        assert_eq!(remaining_iter.len(), 4);
        assert_eq!(remaining_iter.n(), 599);
        {
            let mut sorted = remaining_iter.sort().expect("non-zero candidates");
            let vals = sorted.as_mut_slice();
            vals[2] = 0.25;
            vals[3] = 0.5;
        }

        assert_eq!(values[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(values[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(values[2].to_bits(), nan.to_bits());
        assert_eq!(values[3].to_bits(), 0.25_f64.to_bits());
        assert_eq!(values[4].to_bits(), 0.0_f64.to_bits());
        assert_eq!(values[5].to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            iter_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn prune_above_returns_full_input_when_candidates_exceed_limit() {
        let mut values: Vec<f64> = (0..600_usize)
            .map(|i| if i % 2 == 0 { 0.01 } else { 0.02 })
            .collect();
        let input = Sortable::try_from_slice(&mut values, None).expect("valid slice");
        let remaining = prune_above(input, 0.1, 100, 1.0).expect("full input");
        assert_eq!(remaining.len(), 600);
    }
}
