use alloc::vec::Vec;
use core::borrow::BorrowMut;

use crate::{Error, Float};

/// Small inputs avoid the allocation and histogram setup of radix sorting.
const STACK_LIMIT: usize = 512;

/// Element count per block in the `all_valid` slice validation fast path
/// (`16 KiB` for `f64`, `8 KiB` for `f32`): stays inside L1d across CPUs while
/// avoiding LLVM full-unroll register spills.
const SCAN_BLOCK_LEN: usize = 2048;

#[inline]
pub(crate) fn apply_unsorted_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [T], usize, usize),
) -> Result<(), Error> {
    let n_non_nan = validate_slice(p)?;
    let n = resolve_n(explicit_n, n_non_nan)?;
    if n_non_nan > 0 {
        f(p, n, n_non_nan);
    }
    Ok(())
}

#[inline]
pub(crate) fn apply_unsorted_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [&mut T], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots = collect_iter(iter)?;
    let n = resolve_n(explicit_n, slots.len())?;
    if !slots.is_empty() {
        f(&mut slots, n);
    }
    Ok(())
}

enum SliceOrder {
    Ascending,
    Descending,
    Unsorted,
}

/// Validate before changing any input. Already ordered f64 slices need no scratch space.
pub(crate) fn apply_sorted_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [f64], usize),
) -> Result<(), Error> {
    let (m, order) = check_slice_with_order(p)?;
    let n = resolve_n(explicit_n, m)?;
    if m == 0 {
        return Ok(());
    }
    match order {
        SliceOrder::Ascending => {
            if let Some(values) = T::as_f64_slice_mut(p) {
                // These p-values are sorted and nonnegative, so a final zero means
                // all are zero. Skipping adjustment preserves each zero's sign.
                if values.last().is_some_and(|&last| last != 0.0) {
                    f(values, n);
                }
            } else {
                apply_with_ranked(p, n, f);
            }
        }
        SliceOrder::Descending => {
            // Reversing in place turns a descending slice into ascending order
            // without sorting or heap allocation for `f64`, and reversing back
            // restores each element's original position (including `±0.0`).
            p.reverse();
            if let Some(values) = T::as_f64_slice_mut(p) {
                if values.last().is_some_and(|&last| last != 0.0) {
                    f(values, n);
                }
            } else {
                apply_with_ranked(p, n, f);
            }
            p.reverse();
        }
        SliceOrder::Unsorted if m <= STACK_LIMIT => {
            apply_ranking_by_sort(p, m, n, f);
        }
        SliceOrder::Unsorted if u32::try_from(p.len()).is_ok() => {
            if core::mem::size_of::<T>() == core::mem::size_of::<u32>() {
                apply_ranking_by_radix_f32_u32(p, m, n, f);
            } else {
                apply_ranking_by_radix_f64_u32(p, m, n, f);
            }
        }
        SliceOrder::Unsorted => {
            let mut refs: Vec<&mut T> = if m == p.len() {
                p.iter_mut().collect()
            } else {
                let mut buf = Vec::with_capacity(m);
                buf.extend(p.iter_mut().filter(|value| !value.is_nan()));
                buf
            };

            // Validated p-values are nonnegative. Using the magnitude as the key
            // makes -0 and +0 tie without changing their original bits.
            radsort::sort_by_key(&mut refs, |slot| slot.abs().to_bits());
            apply_with_ranked::<T, _>(&mut refs, n, f);
        }
    }
    Ok(())
}

pub(crate) fn apply_sorted_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [f64], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_unsorted_iter(iter, explicit_n, |slots, n| match slots_order(slots) {
        SliceOrder::Ascending => {
            apply_with_ranked::<T, _>(slots, n, f);
        }
        SliceOrder::Descending => {
            slots.reverse();
            apply_with_ranked::<T, _>(slots, n, f);
        }
        SliceOrder::Unsorted if slots.len() <= STACK_LIMIT => {
            apply_ranking_by_sort::<T, _>(slots, slots.len(), n, f);
        }
        SliceOrder::Unsorted if u32::try_from(slots.len()).is_ok() => {
            if core::mem::size_of::<T>() == core::mem::size_of::<u32>() {
                apply_ranking_by_radix_f32_u32::<T, _>(slots, slots.len(), n, f);
            } else {
                apply_ranking_by_radix_f64_u32::<T, _>(slots, slots.len(), n, f);
            }
        }
        SliceOrder::Unsorted => {
            // Sort the collected `&mut T` references directly (8 bytes/element on
            // 64-bit targets) instead of allocating 16-byte `(f64, u32)` pairs.
            radsort::sort_by_key(slots, |slot| slot.abs().to_bits());
            apply_with_ranked::<T, _>(slots, n, f);
        }
    })
}

fn apply_with_ranked<T: Float, S: BorrowMut<T>>(
    slots: &mut [S],
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    if slots.last().is_none_or(|last| *last.borrow() == T::ZERO) {
        return;
    }
    let m = slots.len();
    if m <= STACK_LIMIT {
        let mut values = [0.0; STACK_LIMIT];
        let values = &mut values[..m];
        for (dst, slot) in values.iter_mut().zip(slots.iter()) {
            *dst = (*slot.borrow()).into();
        }
        f(values, n);
        for (slot, &value) in slots.iter_mut().zip(values.iter()) {
            *slot.borrow_mut() = T::from_f64(value);
        }
    } else {
        let mut values: Vec<f64> = slots.iter().map(|slot| (*slot.borrow()).into()).collect();
        f(&mut values, n);
        for (slot, value) in slots.iter_mut().zip(values) {
            *slot.borrow_mut() = T::from_f64(value);
        }
    }
}

/// A slot is either a slice element or a mutable reference collected from an iterator.
/// Keep the original position so ties, including signed zeros, retain input order.
#[inline(never)]
fn apply_ranking_by_sort<T: Float, S: BorrowMut<T>>(
    slots: &mut [S],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    let mut order = [0_usize; STACK_LIMIT];
    let order = &mut order[..m];
    let valid = slots
        .iter()
        .enumerate()
        .filter(|(_, slot)| !S::borrow(slot).is_nan());
    for (dst, (i, _)) in order.iter_mut().zip(valid) {
        *dst = i;
    }
    order.sort_unstable_by_key(|&i| (slots[i].borrow().abs().to_bits(), i));

    let mut values = [0.0; STACK_LIMIT];
    let values = &mut values[..m];
    for (dst, &i) in values.iter_mut().zip(order.iter()) {
        *dst = (*slots[i].borrow()).into();
    }
    if values.last().is_some_and(|&v| v != 0.0) {
        f(values, n);
        for (&i, &value) in order.iter().zip(values.iter()) {
            *slots[i].borrow_mut() = T::from_f64(value);
        }
    }
}

fn apply_ranking_by_radix_f32_u32<T: Float, S: BorrowMut<T>>(
    slots: &mut [S],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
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
    if order.last().is_none_or(|&(value, _)| value == T::ZERO) {
        return;
    }
    let mut values: Vec<f64> = order.iter().map(|&(value, _)| value.into()).collect();
    f(&mut values, n);
    for ((_, i), value) in order.into_iter().zip(values) {
        *slots[i as usize].borrow_mut() = T::from_f64(value);
    }
}

/// Dynamic 32-bit inline radix ranking for `f64` slices/iterators up to `u32::MAX`.
///
/// Packs `(key32, idx)` into 8 bytes so `radsort` runs at most 4 inline byte
/// passes with zero pointer chasing, selecting the 32-bit window starting at
/// the highest differing bit across all finite values. Any equal-key runs are
/// refined by their remaining lower bits (which always fit in `u32` since
/// `shift <= 31`), preserving stability for ties and signed zeros.
fn apply_ranking_by_radix_f64_u32<T: Float, S: BorrowMut<T>>(
    slots: &mut [S],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    let (first, diff) = if m == slots.len() {
        let Some((head, tail)) = slots.split_first() else {
            return;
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
            return;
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
        if first != 0 {
            let mut values = alloc::vec![f64::from_bits(first); m];
            f(&mut values, n);
            let mut out = values.into_iter();
            for slot in slots.iter_mut() {
                if !slot.borrow().is_nan() {
                    if let Some(value) = out.next() {
                        *slot.borrow_mut() = T::from_f64(value);
                    }
                }
            }
        }
        return;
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
        // Branchless `NaN` compaction (same strategy as `apply_ranking_by_radix_u32`).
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

    let mut values: Vec<f64> = order
        .iter()
        .map(|&(_, i)| (*slots[i as usize].borrow()).into())
        .collect();
    if values.last().is_some_and(|&v| v != 0.0) {
        f(&mut values, n);
        for ((_, i), value) in order.into_iter().zip(values) {
            *slots[i as usize].borrow_mut() = T::from_f64(value);
        }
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
    if run.len() <= STACK_LIMIT {
        // Original index `idx` preserves stability without allocating a merge buffer.
        run.sort_unstable_by_key(|&(low, idx)| (low, idx));
    } else {
        // Inline 8-byte `(low32, idx)` radix sort: zero pointer chasing and stable.
        radsort::sort_by_key(run, |&(low, _)| low);
    }
}

#[inline]
pub(crate) fn resolve_n(explicit_n: Option<usize>, n_non_nan: usize) -> Result<usize, Error> {
    match explicit_n {
        Some(n) if n < n_non_nan => Err(Error::InvalidCount {
            n,
            min_n: n_non_nan,
        }),
        Some(n) => Ok(n),
        None => Ok(n_non_nan),
    }
}

pub(crate) fn validate_slice<T: Float>(p: &[T]) -> Result<usize, Error> {
    validate_slice_from(p, 0)
}

fn validate_slice_from<T: Float>(p: &[T], base_index: usize) -> Result<usize, Error> {
    // Scan in L1-sized blocks with the 2-compare `all_valid` fast path so 0%-NaN
    // slices incur no counting overhead, and switch immediately to the single-pass
    // branchless counter on the first block containing a `NaN` or invalid value.
    let mut offset = 0_usize;
    while offset < p.len() {
        let end = (offset + SCAN_BLOCK_LEN).min(p.len());
        let mut all_valid = true;
        for &value in &p[offset..end] {
            all_valid &= value >= T::ZERO;
            all_valid &= value <= T::ONE;
        }
        if !all_valid {
            return validate_slice_slow(&p[offset..], base_index + offset)
                .map(|tail| offset + tail);
        }
        offset = end;
    }
    Ok(p.len())
}

#[cold]
#[inline(never)]
fn validate_slice_slow<T: Float>(p: &[T], base_index: usize) -> Result<usize, Error> {
    #[cold]
    #[inline(never)]
    fn first_invalid_p_value<T: Float>(p: &[T], base_index: usize) -> Error {
        for (offset, &value) in p.iter().enumerate() {
            if value < T::ZERO || value > T::ONE {
                return Error::InvalidPValue {
                    index: base_index + offset,
                    value: value.into(),
                };
            }
        }
        unreachable!("called only when slice contains an out-of-range p-value")
    }

    let mut n_non_nan = 0_usize;
    let mut has_invalid = false;
    // Match the SIMD accumulator width to the float lane width (`u32` for `f32`,
    // `usize` for `f64`) to avoid per-element widening or packing across ISAs.
    // Ordered comparisons return `false` for `NaN`, so for `ge = v >= 0.0` and
    // `le = v <= 1.0`: `[0, 1]` -> `(true, true)`, `NaN` -> `(false, false)`,
    // and out-of-range (including `±inf`) -> `ge ^ le == true`.
    if core::mem::size_of::<T>() == core::mem::size_of::<u32>() {
        for chunk in p.chunks(1 << 20) {
            let mut chunk_non_nan = 0_u32;
            for &value in chunk {
                let ge = value >= T::ZERO;
                let le = value <= T::ONE;
                has_invalid |= ge ^ le;
                chunk_non_nan += u32::from(ge && le);
            }
            n_non_nan += chunk_non_nan as usize;
        }
    } else {
        for &value in p {
            let ge = value >= T::ZERO;
            let le = value <= T::ONE;
            has_invalid |= ge ^ le;
            n_non_nan += usize::from(ge && le);
        }
    }
    if has_invalid {
        return Err(first_invalid_p_value(p, base_index));
    }
    Ok(n_non_nan)
}

/// Validates every element in `p`, returning `(n_non_nan, order_without_nans)`.
fn check_slice_with_order<T: Float>(p: &[T]) -> Result<(usize, SliceOrder), Error> {
    let Some((&first, rest)) = p.split_first() else {
        return Ok((0, SliceOrder::Ascending));
    };
    if !(first >= T::ZERO && first <= T::ONE) {
        return validate_slice_slow(p, 0).map(|n| (n, SliceOrder::Unsorted));
    }
    let mut is_ascending = true;
    let mut is_descending = true;
    let mut offset = 0_usize;
    while offset < rest.len() {
        let end = (offset + SCAN_BLOCK_LEN).min(rest.len());
        let mut all_valid = true;
        for (&prev, &curr) in p[offset..end].iter().zip(&rest[offset..end]) {
            all_valid &= curr >= T::ZERO;
            all_valid &= curr <= T::ONE;
            is_ascending &= prev <= curr;
            is_descending &= prev >= curr;
        }
        if !all_valid {
            let valid_prefix = offset + 1;
            return validate_slice_slow(&p[valid_prefix..], valid_prefix)
                .map(|tail| (valid_prefix + tail, SliceOrder::Unsorted));
        }
        if !is_ascending && !is_descending {
            let checked = end + 1;
            return validate_slice_from(&p[checked..], checked)
                .map(|tail| (checked + tail, SliceOrder::Unsorted));
        }
        offset = end;
    }
    let order = if is_ascending {
        SliceOrder::Ascending
    } else if is_descending {
        SliceOrder::Descending
    } else {
        SliceOrder::Unsorted
    };
    Ok((p.len(), order))
}

fn slots_order<T: Float>(slots: &[&mut T]) -> SliceOrder {
    let Some((first, rest)) = slots.split_first() else {
        return SliceOrder::Ascending;
    };
    let mut prev = **first;
    let mut ascending = true;
    let mut descending = true;
    for slot in rest {
        let curr = **slot;
        ascending &= prev <= curr;
        descending &= prev >= curr;
        if !ascending && !descending {
            return SliceOrder::Unsorted;
        }
        prev = curr;
    }
    if ascending {
        SliceOrder::Ascending
    } else {
        SliceOrder::Descending
    }
}

pub(crate) fn validate_iter<T: Float, I: Iterator<Item = T>>(iter: I) -> Result<usize, Error> {
    let mut n_non_nan = 0_usize;
    for (index, value) in iter.enumerate() {
        let ge = value >= T::ZERO;
        let le = value <= T::ONE;
        // Ordered comparisons return `false` for `NaN`, so `ge ^ le` flags only
        // out-of-range values while `ge && le` counts valid non-`NaN`s branchlessly.
        if ge ^ le {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        n_non_nan += usize::from(ge && le);
    }
    Ok(n_non_nan)
}

fn collect_iter<'a, T, I>(mut iter: I) -> Result<Vec<&'a mut T>, Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots: Vec<&'a mut T> = Vec::new();
    // A size hint can exceed Vec's limit even when validation stops at the first item.
    let _ = slots.try_reserve_exact(iter.size_hint().0);
    let cap = slots.capacity();
    let mut index = 0_usize;

    // Fast path: write directly into pre-allocated capacity without per-element
    // growth checks (handles slices, Vecs, arrays, and ExactSizeIterators).
    let mut len = 0_usize;
    let ptr = slots.as_mut_ptr();
    while len < cap {
        let Some(slot) = iter.next() else {
            // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
            unsafe { slots.set_len(len) };
            // Return immediately instead of breaking into the fallback loop so
            // non-fused iterators are never polled again after yielding `None`.
            return Ok(slots);
        };
        let value = *slot;
        let ge = value >= T::ZERO;
        let le = value <= T::ONE;
        if ge ^ le {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        // Write unconditionally and advance `len` only for non-`NaN` values so
        // random `NaN`s cause zero branch mispredictions; any `NaN` slot written
        // at `len` is overwritten by the next non-`NaN` or left beyond `set_len`.
        // SAFETY: `len < cap <= slots.capacity()`, so `ptr.add(len)` is
        // in-bounds and properly aligned for `&mut T`. `&mut T` has no drop
        // glue, so overwriting or leaving an uncounted slot beyond `len`
        // cannot leak resources.
        unsafe { ptr.add(len).write(slot) };
        len += usize::from(ge && le);
        index += 1;
    }
    // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
    unsafe { slots.set_len(len) };

    // Grow on demand if the hint was too small or the reservation failed.
    for slot in iter {
        let value = *slot;
        let ge = value >= T::ZERO;
        let le = value <= T::ONE;
        if ge ^ le {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        if ge && le {
            slots.push(slot);
        }
        index += 1;
    }
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn validate_slice_counts_non_nan_across_chunk_boundaries() {
        let mut buf = vec![0.25_f64; 140];
        buf[0] = f64::NAN;
        buf[63] = f64::NAN;
        buf[64] = -0.0;
        buf[139] = f64::NAN;

        assert_eq!(validate_slice(&buf), Ok(137));
    }

    #[test]
    fn validate_slice_reports_first_invalid_index_across_chunk_boundaries() {
        for bad_idx in [0_usize, 63, 64, 65, 130] {
            let mut buf = vec![0.01_f64; 140];
            buf[10] = f64::NAN;
            buf[bad_idx] = 1.5;

            assert_eq!(
                validate_slice(&buf),
                Err(Error::InvalidPValue {
                    index: bad_idx,
                    value: 1.5,
                })
            );
        }
    }

    #[test]
    fn resolve_n_defaults_to_non_nan_count_and_rejects_smaller_n() {
        assert_eq!(resolve_n(None, 4), Ok(4));
        assert_eq!(resolve_n(Some(4), 4), Ok(4));
        assert_eq!(resolve_n(Some(10), 4), Ok(10));
        assert_eq!(resolve_n(Some(0), 0), Ok(0));
        assert_eq!(
            resolve_n(Some(2), 3),
            Err(Error::InvalidCount { n: 2, min_n: 3 })
        );
    }

    #[test]
    fn collect_iter_handles_oversized_size_hint_without_panicking() {
        let mut bad = 2.0_f64;
        let tail = (1..usize::MAX).map(|_| unreachable!("stop at the invalid value"));
        let iter = core::iter::once(&mut bad).chain(tail);
        assert_eq!(iter.size_hint().0, usize::MAX);

        assert_eq!(
            collect_iter(iter),
            Err(Error::InvalidPValue {
                index: 0,
                value: 2.0,
            })
        );
    }

    #[test]
    fn collect_iter_stops_at_first_none_for_non_fused_iterators() {
        struct NonFused<'a> {
            step: usize,
            rest: &'a mut [f64],
        }

        impl<'a> Iterator for NonFused<'a> {
            type Item = &'a mut f64;

            fn next(&mut self) -> Option<Self::Item> {
                let step = self.step;
                self.step += 1;
                if step == 2 {
                    return None;
                }
                let slice = core::mem::take(&mut self.rest);
                let (head, tail) = slice.split_first_mut()?;
                self.rest = tail;
                Some(head)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                (self.rest.len(), None)
            }
        }

        let mut data = [f64::NAN, 0.01, 0.1];
        let slots = collect_iter(NonFused {
            step: 0,
            rest: &mut data,
        })
        .expect("valid prefix before None");

        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].to_bits(), 0.01_f64.to_bits());
        assert_eq!(data[2].to_bits(), 0.1_f64.to_bits());
    }

    #[test]
    fn collect_iter_grows_when_size_hint_is_zero() {
        let mut items = [
            (true, 0.01_f64),
            (false, 2.5),
            (true, f64::NAN),
            (true, 0.04),
        ];
        let filtered = items.iter_mut().filter(|(keep, _)| *keep).map(|(_, p)| p);
        assert_eq!(filtered.size_hint().0, 0);

        let slots = collect_iter(filtered).expect("valid filtered items");
        let collected: Vec<f64> = slots.iter().map(|s| **s).collect();
        assert_eq!(collected, [0.01, 0.04]);
    }

    #[test]
    fn apply_sorted_iter_preserves_signed_zero_order() {
        let mut values = [0.2_f64, -0.0, 0.0, 0.01, 1.0];
        let mut ordered = Vec::new();
        apply_sorted_iter(values.iter_mut(), None, |sorted, _| {
            ordered = sorted.to_vec();
        })
        .expect("valid p-values");

        assert_eq!(ordered[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(ordered[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            ordered[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.01_f64, 0.2, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn apply_sorted_slice_distinguishes_adjacent_f64_values() {
        let base = 0.5_f64.to_bits();
        for len in [128_u64, 512, 513, 700] {
            let mut values: Vec<_> = (0..len).rev().map(|i| f64::from_bits(base + i)).collect();
            apply_sorted_slice(&mut values, None, |sorted, _| {
                assert!(sorted.iter().map(|v| v.to_bits()).eq(base..base + len));
            })
            .expect("valid slice");
        }
    }

    #[test]
    fn apply_sorted_slice_preserves_interleaved_and_trailing_nans() {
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
        apply_sorted_slice(&mut slice_vals, None, transform).expect("valid slice");
        apply_sorted_iter(iter_vals.iter_mut(), None, transform).expect("valid iter");
        assert_eq!(
            slice_vals.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            iter_vals.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn apply_sorted_slice_already_sorted_runs_in_place() {
        let mut sorted_in = [0.0_f64, 0.01, 0.2, 0.5, 1.0];
        let mut seen = Vec::new();
        apply_sorted_slice(&mut sorted_in, None, |sorted, _| {
            seen = sorted.to_vec();
        })
        .expect("valid sorted slice");
        assert_eq!(seen, [0.0, 0.01, 0.2, 0.5, 1.0]);
    }

    #[test]
    fn apply_sorted_descending_preserves_order_ties_and_signed_zeros() {
        let transform = |sorted: &mut [f64], _| {
            for slot in sorted.iter_mut() {
                if *slot != 0.0 {
                    *slot = (*slot * 0.5).min(1.0);
                }
            }
        };

        let mut slice64 = vec![1.0_f64, 0.8, 0.5, 0.5, 0.2, -0.0, 0.0];
        let mut iter64 = slice64.clone();
        apply_sorted_slice(&mut slice64, None, transform).expect("valid f64 slice");
        apply_sorted_iter(iter64.iter_mut(), None, transform).expect("valid f64 iter");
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
        apply_sorted_slice(&mut slice32, None, transform).expect("valid f32 slice");
        apply_sorted_iter(iter32.iter_mut(), None, transform).expect("valid f32 iter");
        assert_eq!(slice32[2998].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(slice32[2999].to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            slice32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            iter32.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn check_slice_with_order_reports_exact_index_and_nan_count_in_unsorted_tail() {
        let mut vals = vec![0.5_f64; SCAN_BLOCK_LEN + 500];
        vals[1] = 0.2;
        vals[2] = 0.8; // unsorted inside block 0 -> triggers tail `validate_slice_from`
        let bad_idx = SCAN_BLOCK_LEN + 123;
        vals[bad_idx] = 1.25;
        assert_eq!(
            check_slice_with_order(&vals).map(|(m, _)| m),
            Err(Error::InvalidPValue {
                index: bad_idx,
                value: 1.25,
            })
        );

        vals[bad_idx] = f64::NAN;
        vals[SCAN_BLOCK_LEN + 400] = f64::NAN;
        let (m, order) = check_slice_with_order(&vals).expect("valid with NaNs in tail");
        assert_eq!(m, vals.len() - 2);
        assert!(matches!(order, SliceOrder::Unsorted));
    }

    #[test]
    fn apply_sorted_slice_matches_iter_with_repeated_values_and_signed_zeros() {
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
                apply_sorted_slice(&mut slice_out, None, transform).expect("valid slice");
                apply_sorted_iter(iter_out.iter_mut(), None, transform).expect("valid iter");
                assert_eq!(
                    slice_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    iter_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "slice vs iter mismatch (len={len})"
                );
            }
        }
    }

    #[test]
    fn apply_sorted_slice_restores_stable_ranks_for_ties_and_signed_zeros() {
        for len in [512, 513] {
            let mut values = vec![1.0_f64; len];
            values[..5].copy_from_slice(&[0.5, 0.0, -0.0, 0.5, 0.25]);
            apply_sorted_slice(&mut values, None, |sorted, _| {
                for (rank, slot) in sorted.iter_mut().enumerate() {
                    *slot = rank as f64;
                }
            })
            .expect("valid slice");
            assert_eq!(&values[..5], &[3.0, 0.0, 1.0, 4.0, 2.0]);
            assert!(values[5..].iter().copied().eq((5..len).map(|i| i as f64)));
        }
    }

    #[test]
    fn apply_sorted_slice_restores_f32_subnormal_ranks_around_nans() {
        let nan = f32::from_bits(0x7fc0_0042);
        let mut values = vec![1.0_f32; 520];
        values[..5].copy_from_slice(&[
            f32::from_bits(2),
            nan,
            f32::from_bits(1),
            0.0,
            f32::MIN_POSITIVE,
        ]);
        apply_sorted_slice(&mut values, None, |sorted, n| {
            assert_eq!(n, 519);
            sorted[..4].copy_from_slice(&[0.125, 0.25, 0.5, 0.75]);
        })
        .expect("valid slice");
        assert_eq!(values[1].to_bits(), nan.to_bits());
        assert_eq!(
            [values[0], values[2], values[3], values[4]].map(f32::to_bits),
            [0.5, 0.25, 0.125, 0.75].map(f32::to_bits)
        );
    }

    #[test]
    fn apply_ranking_by_radix_f64_u32_sorts_shared_upper_bits_stably() {
        let base = 0.5_f64.to_bits();
        let mut values: Vec<f64> = (0..700_u64)
            .map(|i| f64::from_bits(base | (((i / 2) ^ 0x155) * 17)))
            .collect();
        let mut expected_sorted = values.clone();
        expected_sorted.sort_by_key(|v| v.to_bits());

        let mut seen = Vec::new();
        apply_sorted_slice(&mut values, None, |sorted, _| {
            seen = sorted.to_vec();
            for (rank, slot) in sorted.iter_mut().enumerate() {
                *slot = rank as f64;
            }
        })
        .expect("valid same-top32 slice");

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
    fn apply_ranking_by_radix_f64_u32_refines_two_medium_and_large_tied_runs() {
        let base_a = 1e-10_f64.to_bits();
        let base_b = 0.01_f64.to_bits();
        let base_c = 0.75_f64.to_bits();
        let mut values = Vec::with_capacity(652);
        // Large tied run (> STACK_LIMIT) with ties inside the run.
        for i in (0..600_u64).rev() {
            values.push(f64::from_bits(base_a + (i % 200)));
        }
        // Medium tied run (3..=STACK_LIMIT).
        for i in (0..50_u64).rev() {
            values.push(f64::from_bits(base_b + i));
        }
        // Two-element tied run.
        values.push(f64::from_bits(base_c + 2));
        values.push(f64::from_bits(base_c + 1));

        let mut iter_values = values.clone();
        let assign_rank = |sorted: &mut [f64], _| {
            assert!(sorted.windows(2).all(|w| w[0].to_bits() <= w[1].to_bits()));
            for (rank, slot) in sorted.iter_mut().enumerate() {
                *slot = rank as f64;
            }
        };
        apply_sorted_slice(&mut values, None, assign_rank).expect("valid narrow slice");
        apply_sorted_iter(iter_values.iter_mut(), None, assign_rank).expect("valid narrow iter");

        // Verify explicit ranks across all three runs:
        // - base_a + 199 appears at indices 0, 200, 400 -> ranks 597, 598, 599
        // - base_b + 49 at index 600 -> rank 649; base_b + 0 at index 649 -> rank 600
        // - base_c + 2 at index 650 -> rank 651; base_c + 1 at index 651 -> rank 650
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
    fn apply_ranking_by_radix_f64_u32_orders_subnormals_around_nans_and_signed_zeros() {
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
        apply_sorted_slice(&mut values, None, scale).expect("valid subnormal slice");
        apply_sorted_iter(iter_values.iter_mut(), None, scale).expect("valid subnormal iter");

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
    fn apply_ranking_by_radix_f64_u32_skips_sorting_when_all_finite_values_are_equal() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = vec![0.25_f64; 600];
        values[10] = nan;
        values[300] = nan;

        apply_sorted_slice(&mut values, None, |sorted, n| {
            assert_eq!(n, 598);
            assert_eq!(sorted.len(), 598);
            sorted.fill(0.5);
        })
        .expect("valid equal-with-nan slice");

        assert_eq!(values[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(values[10].to_bits(), nan.to_bits());
        assert_eq!(values[300].to_bits(), nan.to_bits());
        assert_eq!(values[599].to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn apply_ranking_by_radix_f64_u32_preserves_signed_zeros_when_all_finite_values_are_zero() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut values = vec![0.0_f64; 600];
        values[0] = -0.0;
        values[5] = nan;

        apply_sorted_slice(&mut values, None, |_, _| {
            unreachable!("all-zero input skips f");
        })
        .expect("valid zeros-with-nan slice");

        assert_eq!(values[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(values[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(values[5].to_bits(), nan.to_bits());
    }
}
