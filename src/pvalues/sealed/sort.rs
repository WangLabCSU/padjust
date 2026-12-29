use alloc::vec::Vec;
use core::borrow::Borrow;
use core::mem::MaybeUninit;

use super::super::validate::Order;
use super::super::{Float, RawStorage};
use super::Sealed;

/// Stack-backed buffer capacity (2 KiB for `values` + `order`).
/// Above 128 finite elements, `radsort`'s 8-bit radix sort is faster.
const STACK_LIMIT: usize = 128;

#[inline]
pub(super) fn with_sorted_f32_slice(
    p: &mut [f32],
    m: usize,
    order: Order,
    f: impl FnOnce(&mut [f64]),
) {
    match order {
        Order::Ascending => {
            if p.last().is_none_or(|&last| last == 0.0) {
                return;
            }
            with_ordered_f32_slice(p, f);
        }
        Order::Descending => {
            if p.first().is_none_or(|&first| first == 0.0) {
                return;
            }
            // `f32` already widens into `f64`, so read and write back in
            // reverse order without reversing `p` at all.
            with_reversed_f32_slice(p, f);
        }
        Order::Unsorted if u32::try_from(p.len()).is_ok() => {
            if m <= STACK_LIMIT {
                with_small_slice(p, m, sort_small_f32, f);
            } else {
                let radix = radix_order_f32(p, m);
                with_radix(RawStorage::Slice(p), m, radix, f);
            }
        }
        Order::Unsorted => {
            let mut refs = sort_huge_slice(p, m, f32_slot_key);
            with_ordered_heap_slots(&mut refs, f);
        }
    }
}

#[inline]
pub(super) fn with_sorted_f32_slots(
    mut slots: Vec<&mut f32>,
    order: Order,
    f: impl FnOnce(&mut [f64]),
) {
    match order {
        Order::Ascending => with_ordered_slots(&mut slots, f),
        Order::Descending => {
            slots.reverse();
            with_ordered_slots(&mut slots, f);
        }
        Order::Unsorted if slots.len() <= STACK_LIMIT => {
            with_small_slots(&mut slots, sort_small_f32, f);
        }
        Order::Unsorted => {
            let m = slots.len();
            if u32::try_from(m).is_ok() {
                let radix = radix_order_f32(&slots, m);
                with_radix(RawStorage::Slots(slots), m, radix, f);
            } else {
                sort_huge_slots(&mut slots, f32_slot_key);
                with_ordered_heap_slots(&mut slots, f);
            }
        }
    }
}

#[inline]
pub(super) fn with_sorted_f64_slice(
    p: &mut [f64],
    m: usize,
    order: Order,
    f: impl FnOnce(&mut [f64]),
) {
    /// Restores an in-place reversed `f64` slice on both normal return and unwind.
    struct ReverseGuard<'a>(&'a mut [f64]);

    impl Drop for ReverseGuard<'_> {
        #[inline]
        fn drop(&mut self) {
            self.0.reverse();
        }
    }

    match order {
        Order::Ascending => {
            // Ordered p-values are nonnegative, so a final zero means all are
            // zero. Skipping `f` preserves each zero's sign without copying.
            if p.last().is_none_or(|&last| last == 0.0) {
                return;
            }
            f(p);
        }
        Order::Descending => {
            // Descending non-negative values have their maximum at index 0.
            if p.first().is_none_or(|&first| first == 0.0) {
                return;
            }
            // Reverse the `f64` slice in place so `f` mutates the caller's
            // buffer directly without allocating; `ReverseOnDrop` restores
            // original indices on both normal return and unwind.
            p.reverse();
            let guard = ReverseGuard(p);
            f(guard.0);
        }
        Order::Unsorted if u32::try_from(p.len()).is_ok() => {
            if m <= STACK_LIMIT {
                with_small_slice(p, m, sort_small_f64, f);
            } else {
                let radix = radix_order_f64(p, m);
                with_radix(RawStorage::Slice(p), m, radix, f);
            }
        }
        Order::Unsorted => {
            let mut refs = sort_huge_slice(p, m, f64_slot_key);
            with_ordered_heap_slots(&mut refs, f);
        }
    }
}

#[inline]
pub(super) fn with_sorted_f64_slots(
    mut slots: Vec<&mut f64>,
    order: Order,
    f: impl FnOnce(&mut [f64]),
) {
    match order {
        Order::Ascending => with_ordered_slots(&mut slots, f),
        Order::Descending => {
            // Reversing the `&mut T` pointer vector puts values in ascending
            // order while write-back still writes directly to each original
            // address, so no second reverse is needed afterward.
            slots.reverse();
            with_ordered_slots(&mut slots, f);
        }
        Order::Unsorted if slots.len() <= STACK_LIMIT => {
            with_small_slots(&mut slots, sort_small_f64, f);
        }
        Order::Unsorted => {
            let m = slots.len();
            if u32::try_from(m).is_ok() {
                let radix = radix_order_f64(&slots, m);
                with_radix(RawStorage::Slots(slots), m, radix, f);
            } else {
                sort_huge_slots(&mut slots, f64_slot_key);
                with_ordered_heap_slots(&mut slots, f);
            }
        }
    }
}

#[inline]
fn with_ordered_f32_slice(p: &mut [f32], f: impl FnOnce(&mut [f64])) {
    let m = p.len();
    if m <= STACK_LIMIT {
        let mut values = [MaybeUninit::<f64>::uninit(); STACK_LIMIT];
        for (dst, &v) in values[..m].iter_mut().zip(p.iter()) {
            dst.write(f64::from(v));
        }
        // SAFETY: All `m` entries of `values[..m]` were initialized above.
        let vals = unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<f64>(), m) };
        f(vals);
        for (slot, &value) in p.iter_mut().zip(vals.iter()) {
            *slot = f32::from_f64(value);
        }
    } else {
        let mut values: Vec<f64> = p.iter().map(|&v| f64::from(v)).collect();
        f(&mut values);
        for (slot, &value) in p.iter_mut().zip(values.iter()) {
            *slot = f32::from_f64(value);
        }
    }
}

#[inline]
fn with_reversed_f32_slice(p: &mut [f32], f: impl FnOnce(&mut [f64])) {
    let m = p.len();
    if m <= STACK_LIMIT {
        let mut values = [MaybeUninit::<f64>::uninit(); STACK_LIMIT];
        for (dst, &v) in values[..m].iter_mut().zip(p.iter().rev()) {
            dst.write(f64::from(v));
        }
        // SAFETY: All `m` entries of `values[..m]` were initialized above.
        let vals = unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<f64>(), m) };
        f(vals);
        for (slot, &value) in p.iter_mut().rev().zip(vals.iter()) {
            *slot = f32::from_f64(value);
        }
    } else {
        let mut values: Vec<f64> = p.iter().rev().map(|&v| f64::from(v)).collect();
        f(&mut values);
        for (slot, &value) in p.iter_mut().rev().zip(values.iter()) {
            *slot = f32::from_f64(value);
        }
    }
}

#[inline]
fn f32_slot_key(slot: &&mut f32) -> u32 {
    slot.abs().to_bits()
}

#[inline]
fn f64_slot_key(slot: &&mut f64) -> u64 {
    slot.abs().to_bits()
}

#[inline]
fn with_ordered_slots<T: Float>(slots: &mut [&mut T], f: impl FnOnce(&mut [f64])) {
    if slots.len() <= STACK_LIMIT {
        if slots.last().is_none_or(|last| **last == T::ZERO) {
            return;
        }
        let m = slots.len();
        let mut values = [MaybeUninit::<f64>::uninit(); STACK_LIMIT];
        for (dst, slot) in values[..m].iter_mut().zip(slots.iter()) {
            dst.write((**slot).into());
        }
        // SAFETY: All `m` entries of `values[..m]` were initialized above.
        let vals = unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<f64>(), m) };
        f(vals);
        for (slot, &value) in slots.iter_mut().zip(vals.iter()) {
            **slot = T::from_f64(value);
        }
    } else {
        with_ordered_heap_slots(slots, f);
    }
}

fn with_ordered_heap_slots<T: Float>(slots: &mut [&mut T], f: impl FnOnce(&mut [f64])) {
    if slots.last().is_none_or(|last| **last == T::ZERO) {
        return;
    }
    let mut values: Vec<f64> = slots.iter().map(|slot| (**slot).into()).collect();
    f(&mut values);
    for (slot, &value) in slots.iter_mut().zip(values.iter()) {
        **slot = T::from_f64(value);
    }
}

#[inline]
fn with_small_slice<T: Float>(
    p: &mut [T],
    m: usize,
    sort: impl for<'o, 'v> FnOnce(
        &[T],
        &'o mut [MaybeUninit<u64>],
        &'v mut [MaybeUninit<f64>],
    ) -> Option<(&'o [u64], &'v mut [f64])>,
    f: impl FnOnce(&mut [f64]),
) {
    debug_assert!(m <= STACK_LIMIT);
    let mut order_uninit = [MaybeUninit::<u64>::uninit(); STACK_LIMIT];
    let mut values_uninit = [MaybeUninit::<f64>::uninit(); STACK_LIMIT];
    let Some((order, vals)) = sort(p, &mut order_uninit[..m], &mut values_uninit[..m]) else {
        return;
    };
    f(vals);
    let ptr = p.as_mut_ptr();
    for (&entry, &value) in order.iter().zip(vals.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..p.len()`.
        unsafe { *ptr.add(idx) = T::from_f64(value) };
    }
}

#[inline]
fn with_small_slots<'a, T: Float>(
    slots: &mut [&'a mut T],
    sort: impl for<'o, 'v> FnOnce(
        &[&'a mut T],
        &'o mut [MaybeUninit<u64>],
        &'v mut [MaybeUninit<f64>],
    ) -> Option<(&'o [u64], &'v mut [f64])>,
    f: impl FnOnce(&mut [f64]),
) {
    let m = slots.len();
    debug_assert!(m <= STACK_LIMIT);
    let mut order_uninit = [MaybeUninit::<u64>::uninit(); STACK_LIMIT];
    let mut values_uninit = [MaybeUninit::<f64>::uninit(); STACK_LIMIT];
    let Some((order, vals)) = sort(slots, &mut order_uninit[..m], &mut values_uninit[..m]) else {
        return;
    };
    f(vals);
    for (&entry, &value) in order.iter().zip(vals.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..slots.len()`.
        unsafe { **slots.get_unchecked_mut(idx) = T::from_f64(value) };
    }
}

/// Result of radix-ordering `m` finite elements whose original indices fit in `u32`.
#[derive(Debug)]
enum RadixOrder {
    AllZero,
    Uniform(f64),
    Sorted {
        order: Vec<(u32, u32)>,
        values: Vec<f64>,
    },
}

fn with_radix<T: Float>(
    storage: RawStorage<'_, T>,
    m: usize,
    radix: RadixOrder,
    f: impl FnOnce(&mut [f64]),
) {
    match radix {
        RadixOrder::AllZero => {}
        RadixOrder::Uniform(value) => {
            let mut values = alloc::vec![value; m];
            f(&mut values);
            match storage {
                RawStorage::Slice(slice) if m == slice.len() => {
                    for (slot, &v) in slice.iter_mut().zip(values.iter()) {
                        *slot = T::from_f64(v);
                    }
                }
                RawStorage::Slice(slice) => {
                    let mut out = values.iter().copied();
                    for slot in slice.iter_mut() {
                        if !slot.is_nan() {
                            if let Some(v) = out.next() {
                                *slot = T::from_f64(v);
                            }
                        }
                    }
                }
                RawStorage::Slots(mut slots) => {
                    for (slot, &v) in slots.iter_mut().zip(values.iter()) {
                        **slot = T::from_f64(v);
                    }
                }
            }
        }
        RadixOrder::Sorted { order, mut values } => {
            f(&mut values);
            match storage {
                RawStorage::Slice(slice) => {
                    for (&(_, i), &v) in order.iter().zip(values.iter()) {
                        slice[i as usize] = T::from_f64(v);
                    }
                }
                RawStorage::Slots(mut slots) => {
                    for (&(_, i), &v) in order.iter().zip(values.iter()) {
                        *slots[i as usize] = T::from_f64(v);
                    }
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
fn sort_huge_slice<'a, T: Float, K: radsort::Key>(
    p: &'a mut [T],
    m: usize,
    key: impl FnMut(&&'a mut T) -> K,
) -> Vec<&'a mut T> {
    let mut refs: Vec<&'a mut T> = if m == p.len() {
        p.iter_mut().collect()
    } else {
        let mut buf = Vec::with_capacity(m);
        buf.extend(p.iter_mut().filter(|value| !value.is_nan()));
        buf
    };
    sort_huge_slots(&mut refs, key);
    refs
}

#[cold]
#[inline(never)]
fn sort_huge_slots<'a, T: Float, K: radsort::Key>(
    slots: &mut [&'a mut T],
    key: impl FnMut(&&'a mut T) -> K,
) {
    // Validated p-values are nonnegative. Using the magnitude as the key
    // makes -0 and +0 tie without changing their original bits.
    radsort::sort_by_key(slots, key);
}

/// Pre-packs `(key << 32) | idx` into `order_uninit` for all `m` finite entries
/// so `sort_unstable()` sorts bare integers with zero heap allocation and
/// preserves input order on ties (including signed zeros) via the low 32-bit index.
#[inline]
fn pack_stack<'a, T: Float, S: Borrow<T>>(
    slots: &[S],
    order_uninit: &'a mut [MaybeUninit<u64>],
    mut key: impl FnMut(T) -> u32,
) -> &'a mut [u64] {
    let m = order_uninit.len();
    if m == slots.len() {
        for (i, (dst, slot)) in order_uninit.iter_mut().zip(slots.iter()).enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "caller verified slots.len() fits in u32"
            )]
            let idx = u64::from(i as u32);
            dst.write((u64::from(key(*slot.borrow())) << 32) | idx);
        }
    } else {
        let mut out = 0_usize;
        for (i, slot) in slots.iter().enumerate() {
            let value = *slot.borrow();
            if !value.is_nan() {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "caller verified slots.len() fits in u32"
                )]
                let idx = u64::from(i as u32);
                order_uninit[out].write((u64::from(key(value)) << 32) | idx);
                out += 1;
            }
        }
        debug_assert_eq!(out, m);
    }
    // SAFETY: All `m` entries of `order_uninit` were initialized above.
    unsafe { core::slice::from_raw_parts_mut(order_uninit.as_mut_ptr().cast::<u64>(), m) }
}

#[inline]
fn sort_small_f32<'o, 'v, S: Borrow<f32>>(
    slots: &[S],
    order_uninit: &'o mut [MaybeUninit<u64>],
    vals_uninit: &'v mut [MaybeUninit<f64>],
) -> Option<(&'o [u64], &'v mut [f64])> {
    let m = order_uninit.len();
    debug_assert_eq!(vals_uninit.len(), m);
    // Non-negative `f32` bit patterns fit completely in the upper 32 bits, so
    // sorting the packed `u64` entries is exact with no refinement needed.
    let order = pack_stack(slots, order_uninit, |v: f32| v.abs().to_bits());
    order.sort_unstable();

    for (dst, &entry) in vals_uninit.iter_mut().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..slots.len()`.
        let value = *unsafe { slots.get_unchecked(idx) }.borrow();
        dst.write(f64::from(value));
    }
    // SAFETY: All `m` entries of `vals_uninit` were initialized above.
    let vals =
        unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };
    (vals[m - 1] != 0.0).then_some((&*order, vals))
}

#[inline]
fn sort_small_f64<'o, 'v, S: Borrow<f64>>(
    slots: &[S],
    order_uninit: &'o mut [MaybeUninit<u64>],
    vals_uninit: &'v mut [MaybeUninit<f64>],
) -> Option<(&'o [u64], &'v mut [f64])> {
    let m = order_uninit.len();
    debug_assert_eq!(vals_uninit.len(), m);
    let order = pack_stack(slots, order_uninit, |v: f64| {
        (v.abs().to_bits() >> 32) as u32
    });
    order.sort_unstable();

    let mut has_inversion = false;
    let mut prev = 0.0_f64;
    for (dst, &entry) in vals_uninit.iter_mut().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..slots.len()`.
        let value = *unsafe { slots.get_unchecked(idx) }.borrow();
        has_inversion |= prev > value;
        prev = value;
        dst.write(value);
    }
    // SAFETY: All `m` entries of `vals_uninit` were initialized above.
    let vals =
        unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };
    if has_inversion {
        refine_packed_f64(order, vals);
    }
    (vals[m - 1] != 0.0).then_some((&*order, vals))
}

/// Resolves inversions within contiguous runs sharing the same upper 32 bits
/// (`order[k] >> 32`), preserving original index order on ties and signed zeros.
#[cold]
#[inline(never)]
fn refine_packed_f64(order: &mut [u64], values: &mut [f64]) {
    let mut start = 0_usize;
    while start < order.len() {
        let key = order[start] >> 32;
        let mut end = start + 1;
        while end < order.len() && (order[end] >> 32) == key {
            end += 1;
        }
        let run_len = end - start;
        if run_len == 2 {
            if values[start] > values[start + 1] {
                order.swap(start, start + 1);
                values.swap(start, start + 1);
            }
        } else if run_len > 2 {
            let mut inverted = false;
            for i in (start + 1)..end {
                inverted |= values[i - 1] > values[i];
            }
            if inverted {
                if run_len <= 32 {
                    // `order[start..end]` is already ordered by original index, so
                    // strict `>` insertion sort keeps ties and signed zeros stable.
                    for i in (start + 1)..end {
                        let entry = order[i];
                        let val = values[i];
                        let key_bits = val.abs().to_bits();
                        let mut j = i;
                        while j > start && values[j - 1].abs().to_bits() > key_bits {
                            values[j] = values[j - 1];
                            order[j] = order[j - 1];
                            j -= 1;
                        }
                        values[j] = val;
                        order[j] = entry;
                    }
                } else {
                    let mut pairs: Vec<(u64, f64)> = order[start..end]
                        .iter()
                        .copied()
                        .zip(values[start..end].iter().copied())
                        .collect();
                    pairs.sort_unstable_by_key(|&(entry, val)| {
                        (val.abs().to_bits(), entry & 0xffff_ffff)
                    });
                    for ((o, v), (entry, val)) in order[start..end]
                        .iter_mut()
                        .zip(&mut values[start..end])
                        .zip(pairs)
                    {
                        *o = entry;
                        *v = val;
                    }
                }
            }
        }
        start = end;
    }
}

fn radix_order_f32<S: Borrow<f32>>(slots: &[S], m: usize) -> RadixOrder {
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

/// Dynamic 32-bit inline radix sorting for `f64` slices/iterators up to `u32::MAX`.
///
/// Packs `(key32, idx)` into 8 bytes so `radsort` runs at most 4 inline byte
/// passes with zero pointer chasing, selecting the 32-bit window starting at
/// the highest differing bit across all finite values. Any equal-key runs are
/// refined by their remaining lower bits (which always fit in `u32` since
/// `shift <= 31`), preserving stability for ties and signed zeros.
fn radix_order_f64<S: Borrow<f64>>(slots: &[S], m: usize) -> RadixOrder {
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
        // Branchless `NaN` compaction (same strategy as `radix_order_f32`).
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
    if run.len() <= STACK_LIMIT {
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
    fn with_sorted_f64_slice_ascending_mutates_in_place() {
        let mut values = [0.0_f64, 0.01, 0.2, 0.5, 1.0];
        with_sorted_f64_slice(&mut values, 5, Order::Ascending, |sorted| {
            assert_eq!(sorted, &[0.0, 0.01, 0.2, 0.5, 1.0]);
            sorted[1] = 0.05;
        });
        assert_eq!(
            values.map(f64::to_bits),
            [0.0_f64, 0.05, 0.2, 0.5, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn with_sorted_f64_slice_descending_preserves_ties_and_signed_zeros() {
        let mut values = [1.0_f64, 0.5, 0.5, 0.2, -0.0, 0.0];
        with_sorted_f64_slice(&mut values, 6, Order::Descending, |sorted| {
            for slot in sorted {
                if *slot != 0.0 {
                    *slot *= 0.5;
                }
            }
        });
        assert_eq!(
            values.map(f64::to_bits),
            [0.5_f64, 0.25, 0.25, 0.1, -0.0, 0.0].map(f64::to_bits)
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn with_sorted_f64_slice_descending_restores_original_order_on_panic() {
        let mut values = [1.0_f64, 0.5, 0.2, -0.0, 0.0];
        let expected = values.map(f64::to_bits);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_sorted_f64_slice(&mut values, 5, Order::Descending, |_| {
                panic!("simulated callback panic");
            });
        }));
        assert!(outcome.is_err());
        assert_eq!(values.map(f64::to_bits), expected);
    }

    #[test]
    fn with_sorted_f32_slice_ascending_preserves_signed_zeros() {
        let mut values = [-0.0_f32, 0.0, 0.5, 1.0];
        with_sorted_f32_slice(&mut values, 4, Order::Ascending, |sorted| {
            sorted[2] = 0.25;
        });
        assert_eq!(
            values.map(f32::to_bits),
            [-0.0_f32, 0.0, 0.25, 1.0].map(f32::to_bits)
        );
    }

    #[test]
    fn with_sorted_f32_slice_descending_preserves_signed_zeros() {
        let mut values = [1.0_f32, 0.5, -0.0, 0.0];
        with_sorted_f32_slice(&mut values, 4, Order::Descending, |sorted| {
            for slot in sorted {
                if *slot != 0.0 {
                    *slot *= 0.5;
                }
            }
        });
        assert_eq!(
            values.map(f32::to_bits),
            [0.5_f32, 0.25, -0.0, 0.0].map(f32::to_bits)
        );
    }

    #[test]
    fn with_ordered_f32_slice_heap_path_writes_back_values() {
        let len = STACK_LIMIT + 1;
        let mut values: Vec<f32> = (0..len).map(|i| (i as f32) / (len as f32)).collect();
        with_ordered_f32_slice(&mut values, |sorted| {
            sorted[0] = 0.125;
            sorted[len - 1] = 1.0;
        });
        assert_eq!(values[0].to_bits(), 0.125_f32.to_bits());
        assert_eq!(values[len - 1].to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn with_reversed_f32_slice_heap_path_writes_back_in_reverse_order() {
        let len = STACK_LIMIT + 1;
        let mut values: Vec<f32> = (0..len).rev().map(|i| (i as f32) / (len as f32)).collect();
        with_reversed_f32_slice(&mut values, |sorted| {
            sorted[0] = 0.125;
            sorted[len - 1] = 1.0;
        });
        assert_eq!(values[len - 1].to_bits(), 0.125_f32.to_bits());
        assert_eq!(values[0].to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn with_ordered_slots_stack_path_writes_back_in_slot_order() {
        let mut values = [0.2_f32, f32::NAN, 0.5];
        let nan_bits = values[1].to_bits();
        let mut slots: Vec<&mut f32> = values.iter_mut().filter(|v| !v.is_nan()).collect();
        with_ordered_slots(&mut slots, |sorted| {
            sorted.copy_from_slice(&[0.25, 0.75]);
        });
        assert_eq!(values[0].to_bits(), 0.25_f32.to_bits());
        assert_eq!(values[1].to_bits(), nan_bits);
        assert_eq!(values[2].to_bits(), 0.75_f32.to_bits());
    }

    #[test]
    fn with_ordered_heap_slots_writes_back_in_slot_order() {
        let mut values = [0.2_f64, f64::NAN, 0.5];
        let nan_bits = values[1].to_bits();
        let mut slots: Vec<&mut f64> = values.iter_mut().filter(|v| !v.is_nan()).collect();
        with_ordered_heap_slots(&mut slots, |sorted| {
            sorted.copy_from_slice(&[0.25, 0.75]);
        });
        assert_eq!(values[0].to_bits(), 0.25_f64.to_bits());
        assert_eq!(values[1].to_bits(), nan_bits);
        assert_eq!(values[2].to_bits(), 0.75_f64.to_bits());
    }

    #[test]
    fn with_ordered_heap_slots_skips_callback_when_all_zeros() {
        let mut values = [-0.0_f64, 0.0];
        let mut slots: Vec<&mut f64> = values.iter_mut().collect();
        let mut called = false;
        with_ordered_heap_slots(&mut slots, |_| called = true);
        assert!(!called);
        assert_eq!(values.map(f64::to_bits), [-0.0_f64, 0.0].map(f64::to_bits));
    }

    #[test]
    fn sort_huge_slice_filters_nans_and_orders_finite_slots() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = [0.5_f64, nan, -0.0, 0.25, 0.0];
        let refs = sort_huge_slice(&mut values, 4, f64_slot_key);
        let ordered: Vec<u64> = refs.iter().map(|slot| slot.to_bits()).collect();
        assert_eq!(ordered, [-0.0_f64, 0.0, 0.25, 0.5].map(f64::to_bits));
    }

    #[test]
    fn with_radix_uniform_sparse_slice_writes_only_non_nan_positions() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = [0.25_f64, nan, 0.25, nan];
        with_radix(
            RawStorage::Slice(&mut values),
            2,
            RadixOrder::Uniform(0.25),
            |sorted| {
                sorted.copy_from_slice(&[0.5, 0.75]);
            },
        );
        assert_eq!(
            values.map(f64::to_bits),
            [0.5_f64, nan, 0.75, nan].map(f64::to_bits)
        );
    }

    #[test]
    fn with_radix_sorted_slots_scatters_by_pair_indices() {
        let mut values = [0.8_f64, 0.2, 0.4];
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        let radix = RadixOrder::Sorted {
            order: vec![(10, 1), (20, 2), (30, 0)],
            values: vec![0.2, 0.4, 0.8],
        };
        with_radix(RawStorage::Slots(slots), 3, radix, |sorted| {
            sorted.copy_from_slice(&[0.3, 0.6, 1.0]);
        });
        assert_eq!(
            values.map(f64::to_bits),
            [1.0_f64, 0.3, 0.6].map(f64::to_bits)
        );
    }

    #[test]
    fn with_sorted_f64_slice_descending_all_zeros_skips_callback_and_keeps_signs() {
        let mut values = [-0.0_f64, 0.0, -0.0];
        let mut called = false;
        with_sorted_f64_slice(&mut values, 3, Order::Descending, |_| called = true);
        assert!(!called);
        assert_eq!(
            values.map(f64::to_bits),
            [-0.0_f64, 0.0, -0.0].map(f64::to_bits)
        );
    }

    #[test]
    fn with_sorted_f32_slice_descending_all_zeros_skips_callback_and_keeps_signs() {
        let mut values = [-0.0_f32, 0.0, -0.0];
        let mut called = false;
        with_sorted_f32_slice(&mut values, 3, Order::Descending, |_| called = true);
        assert!(!called);
        assert_eq!(
            values.map(f32::to_bits),
            [-0.0_f32, 0.0, -0.0].map(f32::to_bits)
        );
    }

    #[test]
    fn with_sorted_f64_slots_preserves_signed_zero_order() {
        let mut values = [0.2_f64, -0.0, 0.0, 0.01, 1.0];
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        let mut observed = Vec::new();
        with_sorted_f64_slots(slots, Order::Unsorted, |sorted| {
            observed = sorted.iter().map(|x| x.to_bits()).collect();
        });
        assert_eq!(observed, [-0.0_f64, 0.0, 0.01, 0.2, 1.0].map(f64::to_bits));
    }

    #[test]
    fn sort_small_f64_distinguishes_adjacent_values() {
        let base = 0.5_f64.to_bits();
        let values: Vec<f64> = (0..STACK_LIMIT as u64)
            .rev()
            .map(|i| f64::from_bits(base + i))
            .collect();
        let mut order_u = [MaybeUninit::<u64>::uninit(); STACK_LIMIT];
        let mut ordered_u = [MaybeUninit::<f64>::uninit(); STACK_LIMIT];
        let (_, ordered) = sort_small_f64(&values, &mut order_u, &mut ordered_u).expect("non-zero");
        assert!(
            ordered
                .iter()
                .map(|v| v.to_bits())
                .eq(base..base + STACK_LIMIT as u64)
        );
    }

    #[test]
    fn sort_small_f64_keeps_ties_and_signed_zeros_in_input_order() {
        let values = [0.5_f64, 0.0, -0.0, 0.5, 0.25];
        let mut order_u = [MaybeUninit::<u64>::uninit(); 5];
        let mut ordered_u = [MaybeUninit::<f64>::uninit(); 5];
        let (order, ordered) =
            sort_small_f64(&values, &mut order_u, &mut ordered_u).expect("non-zero");
        let indices: Vec<u64> = order.iter().map(|&e| e & 0xffff_ffff).collect();
        assert_eq!(indices, [1, 2, 4, 0, 3]);
        assert_eq!(
            ordered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0.0_f64, -0.0, 0.25, 0.5, 0.5].map(f64::to_bits)
        );
    }

    #[test]
    fn sort_small_f32_orders_subnormals_and_skips_nans() {
        let nan = f32::from_bits(0x7fc0_0042);
        let values = [
            f32::from_bits(2),
            nan,
            f32::from_bits(1),
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
        ];
        let mut order_u = [MaybeUninit::<u64>::uninit(); 5];
        let mut ordered_u = [MaybeUninit::<f64>::uninit(); 5];
        let (order, ordered) =
            sort_small_f32(&values, &mut order_u, &mut ordered_u).expect("non-zero");
        let indices: Vec<u64> = order.iter().map(|&e| e & 0xffff_ffff).collect();
        assert_eq!(indices, [3, 4, 2, 0, 5]);
        assert_eq!(
            ordered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [
                f64::from(-0.0_f32),
                f64::from(0.0_f32),
                f64::from(f32::from_bits(1)),
                f64::from(f32::from_bits(2)),
                f64::from(f32::MIN_POSITIVE),
            ]
            .map(f64::to_bits)
        );
    }

    #[test]
    fn refine_packed_f64_swaps_inverted_pair() {
        let base = 0.75_f64.to_bits();
        let values = [f64::from_bits(base + 2), f64::from_bits(base + 1)];
        let mut order_u = [MaybeUninit::<u64>::uninit(); 2];
        let order = pack_stack(&values, &mut order_u, |v: f64| {
            (v.abs().to_bits() >> 32) as u32
        });
        order.sort_unstable();
        let mut gathered = values.to_vec();

        refine_packed_f64(order, &mut gathered);

        assert_eq!(
            order.iter().map(|&e| e & 0xffff_ffff).collect::<Vec<_>>(),
            [1, 0]
        );
        assert_eq!(
            gathered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [base + 1, base + 2]
        );
    }

    #[test]
    fn refine_packed_f64_insertion_sorts_small_colliding_run_stably() {
        let values = [f64::from_bits(2), -0.0, 0.0, f64::from_bits(1)];
        let mut order_u = [MaybeUninit::<u64>::uninit(); 4];
        let order = pack_stack(&values, &mut order_u, |v: f64| {
            (v.abs().to_bits() >> 32) as u32
        });
        order.sort_unstable();
        let mut gathered = values.to_vec();

        refine_packed_f64(order, &mut gathered);

        assert_eq!(
            order.iter().map(|&e| e & 0xffff_ffff).collect::<Vec<_>>(),
            [1, 2, 3, 0]
        );
        assert_eq!(
            gathered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [(-0.0_f64).to_bits(), 0.0_f64.to_bits(), 1, 2]
        );
    }

    #[test]
    fn refine_packed_f64_sorts_large_colliding_run_stably() {
        let base = 0.25_f64.to_bits();
        let values: Vec<f64> = (0..40_u64)
            .rev()
            .map(|k| f64::from_bits(base + (k % 20)))
            .collect();
        let mut order_u = [MaybeUninit::<u64>::uninit(); 40];
        let order = pack_stack(&values, &mut order_u, |v: f64| {
            (v.abs().to_bits() >> 32) as u32
        });
        order.sort_unstable();
        let mut gathered: Vec<f64> = order
            .iter()
            .map(|&e| values[(e & 0xffff_ffff) as usize])
            .collect();

        refine_packed_f64(order, &mut gathered);

        // Each distinct value `base + r` appeared at index `19 - r` and `39 - r`.
        for r in 0..20_usize {
            assert_eq!(gathered[2 * r].to_bits(), base + r as u64);
            assert_eq!(gathered[2 * r + 1].to_bits(), base + r as u64);
            assert_eq!(order[2 * r] & 0xffff_ffff, (19 - r) as u64);
            assert_eq!(order[2 * r + 1] & 0xffff_ffff, (39 - r) as u64);
        }
    }

    #[test]
    fn radix_order_f32_preserves_signed_zero_bits_and_tie_order() {
        let input = [0.5_f32, -0.0, 0.0, 0.25];
        let RadixOrder::Sorted { order, values } = radix_order_f32(&input, 4) else {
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
    fn radix_order_f32_orders_subnormals_around_nans() {
        let nan = f32::from_bits(0x7fc0_0042);
        let input = [
            f32::from_bits(2),
            nan,
            f32::from_bits(1),
            0.0,
            f32::MIN_POSITIVE,
        ];
        let RadixOrder::Sorted { order, values } = radix_order_f32(&input, 4) else {
            panic!("expected sorted f32 radix order");
        };
        let indices: Vec<u32> = order.iter().map(|&(_, idx)| idx).collect();
        assert_eq!(indices, [3, 2, 0, 4]);
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [
                f64::from(0.0_f32),
                f64::from(f32::from_bits(1)),
                f64::from(f32::from_bits(2)),
                f64::from(f32::MIN_POSITIVE),
            ]
            .map(f64::to_bits)
        );
    }

    #[test]
    fn radix_order_f64_returns_all_zero_for_signed_zeros_and_nans() {
        assert!(matches!(
            radix_order_f64(&[-0.0_f64, 0.0, f64::NAN], 2),
            RadixOrder::AllZero
        ));
    }

    #[test]
    fn radix_order_f64_returns_uniform_when_all_finite_values_match() {
        match radix_order_f64(&[0.25_f64, f64::NAN, 0.25], 2) {
            RadixOrder::Uniform(v) => assert_eq!(v.to_bits(), 0.25_f64.to_bits()),
            other => panic!("expected Uniform(0.25), got {other:?}"),
        }
    }

    #[test]
    fn radix_order_f64_sorts_shared_upper_bits_stably() {
        let base = 0.5_f64.to_bits();
        let input = [
            f64::from_bits(base + 3),
            f64::from_bits(base + 1),
            f64::from_bits(base + 3),
            f64::from_bits(base + 2),
        ];
        let RadixOrder::Sorted { order, values } = radix_order_f64(&input, 4) else {
            panic!("expected sorted f64 radix order");
        };
        let indices: Vec<u32> = order.iter().map(|&(_, idx)| idx).collect();
        assert_eq!(indices, [1, 3, 0, 2]);
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [base + 1, base + 2, base + 3, base + 3]
        );
    }

    #[test]
    fn radix_order_f64_orders_subnormals_around_nans_and_signed_zeros() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let input = [
            -0.0_f64,
            0.0,
            nan,
            f64::from_bits(3),
            f64::from_bits(1),
            0.5,
        ];
        let RadixOrder::Sorted { order, values } = radix_order_f64(&input, 5) else {
            panic!("expected sorted f64 radix order");
        };
        let indices: Vec<u32> = order.iter().map(|&(_, idx)| idx).collect();
        assert_eq!(indices, [0, 1, 4, 3, 5]);
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [
                (-0.0_f64).to_bits(),
                0.0_f64.to_bits(),
                1,
                3,
                0.5_f64.to_bits()
            ]
        );
    }

    #[test]
    fn refine_tied_f64_run_swaps_inverted_pair() {
        let base = 0.75_f64.to_bits();
        let slots = [f64::from_bits(base + 2), f64::from_bits(base + 1)];
        let mut run = [(0_u32, 0_u32), (0, 1)];
        refine_tied_f64_run(&slots, &mut run);
        assert_eq!(run.map(|(_, idx)| idx), [1, 0]);
    }

    #[test]
    fn refine_tied_f64_run_sorts_small_run_stably() {
        let base = 0.01_f64.to_bits();
        let slots = [
            f64::from_bits(base + 2),
            f64::from_bits(base + 1),
            f64::from_bits(base + 2),
            f64::from_bits(base),
        ];
        let mut run = [(0_u32, 0_u32), (0, 1), (0, 2), (0, 3)];
        refine_tied_f64_run(&slots, &mut run);
        assert_eq!(run.map(|(_, idx)| idx), [3, 1, 0, 2]);
    }

    #[test]
    fn refine_tied_f64_run_radix_sorts_large_run_stably() {
        let base = 1e-10_f64.to_bits();
        let slots: Vec<f64> = (0..600_u64)
            .rev()
            .map(|i| f64::from_bits(base + (i % 200)))
            .collect();
        let mut run: Vec<(u32, u32)> = (0..600_u32).map(|i| (0, i)).collect();

        refine_tied_f64_run(&slots, &mut run);

        // `base + 199` appeared at original indices 0, 200, 400 (last 3 slots).
        assert_eq!(run[597].1, 0);
        assert_eq!(run[598].1, 200);
        assert_eq!(run[599].1, 400);
        // `base + 0` appeared at original indices 199, 399, 599 (first 3 slots).
        assert_eq!(run[0].1, 199);
        assert_eq!(run[1].1, 399);
        assert_eq!(run[2].1, 599);
    }

    #[test]
    fn with_sorted_f64_slice_small_unsorted_scatters_back_in_rank_order() {
        let mut values = [0.5_f64, 0.0, -0.0, 0.5, 0.25];
        with_sorted_f64_slice(&mut values, 5, Order::Unsorted, |sorted| {
            sorted.copy_from_slice(&[0.0, 0.1, 0.2, 0.3, 0.4]);
        });
        assert_eq!(
            values.map(f64::to_bits),
            [0.3_f64, 0.0, 0.1, 0.4, 0.2].map(f64::to_bits)
        );
    }

    #[test]
    fn with_sorted_f64_slice_radix_unsorted_scatters_back_in_rank_order() {
        let len = STACK_LIMIT + 1;
        let mut values = vec![1.0_f64; len];
        values[..5].copy_from_slice(&[0.5, 0.0, -0.0, 0.5, 0.25]);
        with_sorted_f64_slice(&mut values, len, Order::Unsorted, |sorted| {
            sorted[..5].copy_from_slice(&[0.0, 0.1, 0.2, 0.3, 0.4]);
        });
        assert_eq!(
            values[..5].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0.3_f64, 0.0, 0.1, 0.4, 0.2].map(f64::to_bits)
        );
        assert!(values[5..].iter().all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }

    #[test]
    fn with_sorted_f64_slots_small_unsorted_scatters_back_in_rank_order() {
        let mut values = [0.5_f64, 0.0, -0.0, 0.5, 0.25];
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        with_sorted_f64_slots(slots, Order::Unsorted, |sorted| {
            sorted.copy_from_slice(&[0.0, 0.1, 0.2, 0.3, 0.4]);
        });
        assert_eq!(
            values.map(f64::to_bits),
            [0.3_f64, 0.0, 0.1, 0.4, 0.2].map(f64::to_bits)
        );
    }

    #[test]
    fn with_sorted_f64_slots_radix_unsorted_scatters_back_in_rank_order() {
        let len = STACK_LIMIT + 1;
        let mut values = vec![1.0_f64; len];
        values[..5].copy_from_slice(&[0.5, 0.0, -0.0, 0.5, 0.25]);
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        with_sorted_f64_slots(slots, Order::Unsorted, |sorted| {
            sorted[..5].copy_from_slice(&[0.0, 0.1, 0.2, 0.3, 0.4]);
        });
        assert_eq!(
            values[..5].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0.3_f64, 0.0, 0.1, 0.4, 0.2].map(f64::to_bits)
        );
        assert!(values[5..].iter().all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }
}
