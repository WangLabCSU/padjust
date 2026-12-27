use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::{Error, Float};

/// Maximum number of distinct bit patterns handled by the counting-sort fast
/// path for heavily tied large slices.
const FEW_UNIQUE_MAX: usize = 32;

/// Open-addressed hash table capacity for `FEW_UNIQUE_MAX` (load factor <= 0.25).
const FEW_UNIQUE_TABLE: usize = 128;

/// Stack-backed threshold for small slices (2 KB stack frame, fits in one page).
const SMALL_SORT_THRESHOLD: usize = 128;

/// Whether a `Vec<u64>` allocation has compatible size and alignment to be
/// reused in place as a `[MaybeUninit<f64>]` / `[f64]` scratch buffer.
/// False on targets (such as `m68k`) where `align_of::<f64>() > align_of::<u64>()`.
const CAN_ALIAS_U64_F64: bool = core::mem::size_of::<u64>() == core::mem::size_of::<f64>()
    && core::mem::align_of::<u64>() >= core::mem::align_of::<f64>();

/// Below this element count, stack-backed `sort_unstable()` avoids radix
/// histogram initialization overhead (zero heap allocation except on a
/// `> 32`-element inverted `f64` top-30-bit collision run).
const RADIX_THRESHOLD: usize = 512;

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

/// Validates a contiguous slice, orders its non-`NaN` elements into a contiguous
/// `f64` buffer, runs `f`, and scatters the adjusted results back into `p`.
///
/// Allocation behavior:
/// - Already-sorted `f64` slices run in place with zero heap allocation.
/// - Already-sorted `f32` slices convert sequentially with no sort, using a
///   stack buffer for `<= 128` elements and a `Vec<f64>` above `128`.
/// - Unsorted slices with `p.len() <= u32::MAX` and `<= 512` non-`NaN` elements
///   (`<= 128` inline, `129..=512` out-of-line) use stack-backed
///   `sort_unstable()`; they do not heap-allocate unless an inverted `f64`
///   top-30-bit collision run exceeds 32 elements (`sort_top30_run`).
/// - Above `512` non-`NaN` elements (or when `p.len() > u32::MAX`), scratch
///   buffers are heap-allocated (counting sort for `<= 32` distinct values,
///   3-pass 10-bit LSD radix sort otherwise, or a `usize`-indexed fallback
///   beyond `u32::MAX`).
pub(crate) fn apply_sorted_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [f64], usize),
) -> Result<(), Error> {
    let (n_non_nan, is_sorted) = validate_slice_with_order(p)?;
    let n = resolve_n(explicit_n, n_non_nan)?;
    if n_non_nan == 0 {
        return Ok(());
    }

    if is_sorted {
        if let Some(slice) = T::as_f64_slice_mut(p) {
            if slice[n_non_nan - 1] != 0.0 {
                f(slice, n);
            }
            return Ok(());
        }
        // Already-sorted `f32` slice (no `NaN`s): convert sequentially with no sort.
        if n_non_nan <= SMALL_SORT_THRESHOLD {
            let mut vals = [0.0_f64; SMALL_SORT_THRESHOLD];
            let vals = &mut vals[..n_non_nan];
            for (dst, &v) in vals.iter_mut().zip(p.iter()) {
                *dst = v.into();
            }
            if vals[n_non_nan - 1] != 0.0 {
                f(vals, n);
                for (dst, &val) in p.iter_mut().zip(vals.iter()) {
                    *dst = T::from_f64(val);
                }
            }
            return Ok(());
        }
        let mut vals: Vec<f64> = p.iter().map(|&v| v.into()).collect();
        if vals[n_non_nan - 1] != 0.0 {
            f(&mut vals, n);
            for (dst, &val) in p.iter_mut().zip(&vals) {
                *dst = T::from_f64(val);
            }
        }
        return Ok(());
    }

    if n_non_nan <= SMALL_SORT_THRESHOLD && u32::try_from(p.len()).is_ok() {
        apply_sorted_slice_stack::<T, SMALL_SORT_THRESHOLD>(p, n_non_nan, n, f);
    } else if n_non_nan <= RADIX_THRESHOLD && u32::try_from(p.len()).is_ok() {
        apply_sorted_slice_medium(p, n_non_nan, n, f);
    } else if u32::try_from(p.len()).is_ok() {
        apply_sorted_slice_large(p, n_non_nan, n, f);
    } else {
        apply_sorted_slice_huge(p, n_non_nan, n, f);
    }
    Ok(())
}

fn apply_sorted_slice_large<T: Float>(
    p: &mut [T],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    if m == p.len() {
        if let Some(fallback_f) = try_apply_sorted_slice_few_unique(p, n, f) {
            apply_sorted_slice_radix(p, m, n, fallback_f);
        }
    } else {
        apply_sorted_slice_radix(p, m, n, f);
    }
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
    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        let m = slots.len();
        if m <= SMALL_SORT_THRESHOLD && u32::try_from(m).is_ok() {
            apply_sorted_iter_stack::<T, SMALL_SORT_THRESHOLD>(slots, n, f);
        } else if m <= RADIX_THRESHOLD && u32::try_from(m).is_ok() {
            apply_sorted_iter_medium(slots, n, f);
        } else if u32::try_from(m).is_ok() {
            apply_sorted_iter_radix(slots, n, f);
        } else {
            apply_sorted_iter_huge(slots, n, f);
        }
    })
}

/// Fixed-capacity open-addressed hash table mapping up to `FEW_UNIQUE_MAX`
/// distinct `f64` bit patterns to compact `0..FEW_UNIQUE_MAX` slot IDs.
struct FewUniqueTable {
    keys: [u64; FEW_UNIQUE_TABLE],
    ids: [u8; FEW_UNIQUE_TABLE],
    vals: [f64; FEW_UNIQUE_MAX],
    len: usize,
}

impl FewUniqueTable {
    const EMPTY: u64 = u64::MAX;
    const HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;
    const MASK: usize = FEW_UNIQUE_TABLE - 1;

    fn new() -> Self {
        Self {
            keys: [Self::EMPTY; FEW_UNIQUE_TABLE],
            ids: [0; FEW_UNIQUE_TABLE],
            vals: [0.0; FEW_UNIQUE_MAX],
            len: 0,
        }
    }

    #[inline]
    fn find_or_insert(&mut self, val: f64) -> Option<u8> {
        let bits = val.to_bits();
        let mut slot = (bits.wrapping_mul(Self::HASH_MULT) >> 57) as usize;
        loop {
            let key = self.keys[slot];
            if key == bits {
                return Some(self.ids[slot]);
            }
            if key == Self::EMPTY {
                if self.len == FEW_UNIQUE_MAX {
                    return None;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "self.len < FEW_UNIQUE_MAX <= u8::MAX"
                )]
                let id = self.len as u8;
                self.keys[slot] = bits;
                self.ids[slot] = id;
                self.vals[self.len] = val;
                self.len += 1;
                return Some(id);
            }
            slot = (slot + 1) & Self::MASK;
        }
    }
}

/// Counting-sort fast path for large slices with at most `FEW_UNIQUE_MAX`
/// distinct bit patterns (e.g., heavily tied or discrete p-values).
/// Returns `None` if it handled the slice, or `Some(f)` to fall back.
fn try_apply_sorted_slice_few_unique<T: Float, F: FnOnce(&mut [f64], usize)>(
    p: &mut [T],
    n: usize,
    f: F,
) -> Option<F> {
    let len = p.len();
    let mut table = FewUniqueTable::new();

    // Probe 64 evenly-spaced elements before allocating `slot_ids` so
    // continuous distributions bail out in ~80 ns with zero allocation.
    let step = (len >> 6).max(1);
    let mut probe = 0_usize;
    while probe < len {
        if table.find_or_insert(p[probe].into()).is_none() {
            return Some(f);
        }
        probe += step;
    }

    let mut counts = [0_usize; FEW_UNIQUE_MAX];
    let mut slot_ids = Vec::<u8>::with_capacity(len);
    {
        let dst_slots = &mut slot_ids.spare_capacity_mut()[..len];
        for (dst, &raw) in dst_slots.iter_mut().zip(p.iter()) {
            let Some(id) = table.find_or_insert(raw.into()) else {
                return Some(f);
            };
            counts[id as usize] += 1;
            dst.write(id);
        }
    }
    // SAFETY: All `len` entries of `slot_ids` were written above.
    unsafe { slot_ids.set_len(len) };

    let unique_count = table.len;
    let mut order = [0_u8; FEW_UNIQUE_MAX];
    for (idx, dst) in order[..unique_count].iter_mut().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "unique_count <= FEW_UNIQUE_MAX <= u8::MAX"
        )]
        {
            *dst = idx as u8;
        }
    }
    order[..unique_count].sort_unstable_by(|&a, &b| {
        table.vals[a as usize]
            .partial_cmp(&table.vals[b as usize])
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    if table.vals[order[unique_count - 1] as usize] == 0.0 {
        return None;
    }
    if unique_count >= 2 && table.vals[order[1] as usize] == 0.0 {
        // Both `+0.0` and `-0.0` are present alongside positive values; fall
        // back to the stable radix path so slice and iterator results preserve
        // identical zero sign bits.
        return Some(f);
    }

    let mut vals = Vec::<f64>::with_capacity(len);
    let mut cursor = [0_usize; FEW_UNIQUE_MAX];
    let mut offset = 0_usize;
    {
        let vals_uninit = &mut vals.spare_capacity_mut()[..len];
        for &orig_id in &order[..unique_count] {
            let id = orig_id as usize;
            let count = counts[id];
            cursor[id] = offset;
            vals_uninit[offset..offset + count].fill(MaybeUninit::new(table.vals[id]));
            offset += count;
        }
    }
    debug_assert_eq!(offset, len);
    // SAFETY: All `len` elements of `vals` were filled above.
    unsafe { vals.set_len(len) };

    f(&mut vals, n);

    let vals_ptr = vals.as_ptr();
    for (dst, &id) in p.iter_mut().zip(&slot_ids) {
        let pos = cursor[id as usize];
        cursor[id as usize] = pos + 1;
        // SAFETY: `cursor[id]` starts at `offset_id` and increments `counts[id]`
        // times, staying strictly within `0..len == vals.len()`.
        *dst = T::from_f64(unsafe { *vals_ptr.add(pos) });
    }
    None
}

/// Out-of-line medium stack path so `apply_sorted_slice` keeps a small stack
/// frame on the common `<= SMALL_SORT_THRESHOLD` and already-sorted paths.
#[inline(never)]
fn apply_sorted_slice_medium<T: Float>(
    p: &mut [T],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    apply_sorted_slice_stack::<T, RADIX_THRESHOLD>(p, m, n, f);
}

/// Stack-backed sorted path for slices with at most `CAP` non-`NaN` entries.
/// Packs 8-byte `(top30 << 32) | idx` entries so `sort_unstable()` sorts bare
/// `u64`s with no indirect loads, then resolves any rare top-30-bit collisions
/// on the contiguous `vals` buffer (heap-allocating only for inverted `f64`
/// collision runs longer than 32).
fn apply_sorted_slice_stack<T: Float, const CAP: usize>(
    p: &mut [T],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    debug_assert!(m <= CAP);
    let mut order_uninit = [MaybeUninit::<u64>::uninit(); CAP];
    let mut vals_uninit = [MaybeUninit::<f64>::uninit(); CAP];

    if m == p.len() {
        for (i, (dst, &raw)) in order_uninit[..m].iter_mut().zip(p.iter()).enumerate() {
            dst.write((u64::from(raw.top30_key()) << 32) | (i as u64));
        }
    } else {
        let mut out_idx = 0_usize;
        for (i, &raw) in p.iter().enumerate() {
            if !raw.is_nan() {
                order_uninit[out_idx].write((u64::from(raw.top30_key()) << 32) | (i as u64));
                out_idx += 1;
            }
        }
        debug_assert_eq!(out_idx, m);
    }

    // SAFETY: `order_uninit[..m]` was fully initialized above.
    let order =
        unsafe { core::slice::from_raw_parts_mut(order_uninit.as_mut_ptr().cast::<u64>(), m) };
    order.sort_unstable();

    let mut has_inversion = false;
    let mut prev = 0.0_f64;
    let p_ptr = p.as_ptr();
    for (dst, &entry) in vals_uninit[..m].iter_mut().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..p.len()`.
        let val: f64 = unsafe { *p_ptr.add(idx) }.into();
        has_inversion |= prev > val;
        prev = val;
        dst.write(val);
    }
    // SAFETY: `vals_uninit[..m]` was fully initialized above.
    let vals =
        unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };
    T::refine_top30_order(order, vals, has_inversion);
    if vals[m - 1] == 0.0 {
        return;
    }
    f(vals, n);
    let p_mut_ptr = p.as_mut_ptr();
    for (&val, &entry) in vals.iter().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from a distinct position
        // in `0..p.len()`.
        unsafe { *p_mut_ptr.add(idx) = T::from_f64(val) };
    }
}

/// 3-pass 10-bit LSD radix sort on 8-byte `(top30 << 32) | idx` entries,
/// reusing the second ping-pong buffer as the contiguous `f64` work slice.
fn apply_sorted_slice_radix<T: Float>(
    p: &mut [T],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    // At moderate NaN ratios (`~6.25%..=75%`), branch mispredictions on
    // `if !v.is_nan()` dominate, so accumulate histograms and compact entries
    // branchlessly into `m + 1` slots (the extra slot absorbs trailing `NaN`s).
    // At extreme ratios (`< 6.25%` or `> 75%` NaN), the branch is highly
    // predictable and avoids redundant `NaN`-bucket store-forwarding chains.
    let nan_count = p.len() - m;
    let use_branchless = nan_count > 0 && nan_count >= (p.len() >> 4) && m >= (p.len() >> 2);
    let mut buf_a = Vec::<u64>::with_capacity(if use_branchless { m + 1 } else { m });
    let mut h0 = [0_u32; 1024];
    let mut h1 = [0_u32; 1024];
    let mut h2 = [0_u32; 1024];

    if m == p.len() {
        let a_uninit = &mut buf_a.spare_capacity_mut()[..m];
        for (i, (dst, &v)) in a_uninit.iter_mut().zip(p.iter()).enumerate() {
            let top = v.top30_key();
            h0[(top & 1023) as usize] += 1;
            h1[((top >> 10) & 1023) as usize] += 1;
            h2[((top >> 20) & 1023) as usize] += 1;
            dst.write((u64::from(top) << 32) | (i as u64));
        }
    } else if use_branchless {
        let a_uninit = &mut buf_a.spare_capacity_mut()[..=m];
        let mut out_idx = 0_usize;
        for (i, &v) in p.iter().enumerate() {
            let inc = u32::from(!v.is_nan());
            let top = v.top30_key();
            h0[(top & 1023) as usize] += inc;
            h1[((top >> 10) & 1023) as usize] += inc;
            h2[((top >> 20) & 1023) as usize] += inc;
            a_uninit[out_idx].write((u64::from(top) << 32) | (i as u64));
            out_idx += inc as usize;
        }
        debug_assert_eq!(out_idx, m);
    } else {
        let a_uninit = &mut buf_a.spare_capacity_mut()[..m];
        let mut out_idx = 0_usize;
        for (i, &v) in p.iter().enumerate() {
            if !v.is_nan() {
                let top = v.top30_key();
                h0[(top & 1023) as usize] += 1;
                h1[((top >> 10) & 1023) as usize] += 1;
                h2[((top >> 20) & 1023) as usize] += 1;
                a_uninit[out_idx].write((u64::from(top) << 32) | (i as u64));
                out_idx += 1;
            }
        }
        debug_assert_eq!(out_idx, m);
    }
    // SAFETY: All `m` entries of `buf_a` were initialized above, and `m <= buf_a.capacity()`.
    unsafe { buf_a.set_len(m) };

    let mut buf_b = Vec::<u64>::with_capacity(m);
    let in_a = radix_sort_top30(
        &mut buf_a,
        &mut buf_b.spare_capacity_mut()[..m],
        [&h0, &h1, &h2],
    );
    let (order, scratch_u64_ptr) = if in_a {
        (&mut buf_a[..], buf_b.as_mut_ptr())
    } else {
        // SAFETY: `radix_sort_top30` returning `false` guarantees the final
        // pass wrote all `m` elements of `buf_b`.
        unsafe { buf_b.set_len(m) };
        (&mut buf_b[..], buf_a.as_mut_ptr())
    };

    let mut fallback_vals = Vec::<f64>::new();
    let vals_uninit: &mut [MaybeUninit<f64>] = if CAN_ALIAS_U64_F64 {
        // SAFETY: `CAN_ALIAS_U64_F64` guarantees `f64` has identical size and
        // no stricter alignment than `u64`; `scratch_u64_ptr` points to a
        // uniquely owned allocation of at least `m` `u64`s disjoint from `order`.
        unsafe { core::slice::from_raw_parts_mut(scratch_u64_ptr.cast::<MaybeUninit<f64>>(), m) }
    } else {
        fallback_vals.reserve(m);
        &mut fallback_vals.spare_capacity_mut()[..m]
    };
    let mut has_inversion = false;
    let mut prev = 0.0_f64;
    let p_ptr = p.as_ptr();
    for (dst, &entry) in vals_uninit.iter_mut().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..p.len()`.
        let val: f64 = unsafe { *p_ptr.add(idx) }.into();
        has_inversion |= prev > val;
        prev = val;
        dst.write(val);
    }
    // SAFETY: Every element of `vals_uninit[..m]` was written above.
    let vals =
        unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };

    T::refine_top30_order(order, vals, has_inversion);

    if vals[m - 1] == 0.0 {
        return;
    }
    f(vals, n);
    let p_mut_ptr = p.as_mut_ptr();
    for (&val, &entry) in vals.iter().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from a distinct position
        // in `0..p.len()`.
        unsafe { *p_mut_ptr.add(idx) = T::from_f64(val) };
    }
}

#[cold]
#[inline(never)]
fn apply_sorted_slice_huge<T: Float>(
    p: &mut [T],
    m: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    let mut order: Vec<usize> = Vec::with_capacity(m);
    for (i, &v) in p.iter().enumerate() {
        if !v.is_nan() {
            order.push(i);
        }
    }
    order.sort_unstable_by_key(|&idx| p[idx].abs().to_bits());
    let mut vals: Vec<f64> = order.iter().map(|&idx| p[idx].into()).collect();
    if vals[m - 1] == 0.0 {
        return;
    }
    f(&mut vals, n);
    for (&val, &idx) in vals.iter().zip(&order) {
        p[idx] = T::from_f64(val);
    }
}

/// Runs up to 3 passes of 10-bit LSD radix sort on bits `32..62` of `buf_a`,
/// skipping any pass whose keys all fall into one bucket. Returns `true` if
/// the sorted result resides in `buf_a` and `false` if it resides in `buf_b`
/// (in which case all elements of `buf_b` have been initialized).
fn radix_sort_top30(
    buf_a: &mut [u64],
    buf_b: &mut [MaybeUninit<u64>],
    hists: [&[u32; 1024]; 3],
) -> bool {
    let m = buf_a.len();
    debug_assert_eq!(buf_b.len(), m);
    let mut in_a = true;
    for (pass, hist) in hists.into_iter().enumerate() {
        if hist.iter().any(|&c| c as usize == m) {
            continue;
        }
        let mut off = [0_usize; 1024];
        let mut sum = 0_usize;
        for (slot, &count) in off.iter_mut().zip(hist.iter()) {
            *slot = sum;
            sum += count as usize;
        }
        debug_assert_eq!(sum, m);
        let shift = 32 + pass * 10;
        if in_a {
            let dst_ptr = buf_b.as_mut_ptr();
            for &entry in buf_a.iter() {
                let bucket = ((entry >> shift) & 1023) as usize;
                let pos = off[bucket];
                off[bucket] = pos + 1;
                // SAFETY: `hist` holds exact bucket counts for `buf_a`, so
                // `off[bucket]` visits every index in `0..m` exactly once.
                unsafe { (*dst_ptr.add(pos)).write(entry) };
            }
        } else {
            // SAFETY: `!in_a` implies a previous pass wrote all `m` elements of `buf_b`.
            let src = unsafe { core::slice::from_raw_parts(buf_b.as_ptr().cast::<u64>(), m) };
            let dst_ptr = buf_a.as_mut_ptr();
            for &entry in src {
                let bucket = ((entry >> shift) & 1023) as usize;
                let pos = off[bucket];
                off[bucket] = pos + 1;
                // SAFETY: `hist` holds exact bucket counts for `src` (a
                // permutation of `buf_a`), so `off[bucket]` visits every index
                // in `0..m` exactly once.
                unsafe { *dst_ptr.add(pos) = entry };
            }
        }
        in_a = !in_a;
    }
    in_a
}

/// Resolves inversions inside runs of equal top-30-bit keys using the already
/// gathered contiguous `vals` slice, avoiding random reads back into `p`.
pub(crate) fn tie_break_top30_vals(order: &mut [u64], vals: &mut [f64]) {
    let m = vals.len();
    let mut i = 1_usize;
    while i < m {
        if vals[i - 1] > vals[i] {
            let key = order[i] >> 32;
            let mut start = i - 1;
            while start > 0 && (order[start - 1] >> 32) == key {
                start -= 1;
            }
            let mut end = i + 1;
            while end < m && (order[end] >> 32) == key {
                end += 1;
            }
            if end - start == 2 {
                order.swap(start, start + 1);
                vals.swap(start, start + 1);
            } else {
                sort_top30_run(&mut order[start..end], &mut vals[start..end]);
            }
            // `order[end - 1] >> 32 < order[end] >> 32` guarantees no inversion
            // between `end - 1` and `end`, so resume at `end + 1`.
            i = end + 1;
        } else {
            i += 1;
        }
    }
}

#[cold]
#[inline(never)]
fn sort_top30_run(order_run: &mut [u64], vals_run: &mut [f64]) {
    if vals_run.len() <= 32 {
        for j in 1..vals_run.len() {
            let v = vals_run[j];
            let e = order_run[j];
            let mut k = j;
            while k > 0 && vals_run[k - 1] > v {
                vals_run[k] = vals_run[k - 1];
                order_run[k] = order_run[k - 1];
                k -= 1;
            }
            vals_run[k] = v;
            order_run[k] = e;
        }
    } else {
        let mut pairs: Vec<(f64, u64)> = vals_run
            .iter()
            .copied()
            .zip(order_run.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(v, e)| (v.abs().to_bits(), e & 0xffff_ffff));
        for ((v_dst, e_dst), (v, e)) in vals_run.iter_mut().zip(order_run.iter_mut()).zip(pairs) {
            *v_dst = v;
            *e_dst = e;
        }
    }
}

#[inline(never)]
fn apply_sorted_iter_medium<T: Float>(
    slots: &mut [&mut T],
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    apply_sorted_iter_stack::<T, RADIX_THRESHOLD>(slots, n, f);
}

fn apply_sorted_iter_stack<T: Float, const CAP: usize>(
    slots: &mut [&mut T],
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    let m = slots.len();
    debug_assert!(m <= CAP);
    let mut order_uninit = [MaybeUninit::<u64>::uninit(); CAP];
    let mut vals_uninit = [MaybeUninit::<f64>::uninit(); CAP];

    for (i, (dst, slot)) in order_uninit[..m].iter_mut().zip(slots.iter()).enumerate() {
        dst.write((u64::from((**slot).top30_key()) << 32) | (i as u64));
    }
    // SAFETY: `order_uninit[..m]` was fully initialized above.
    let order =
        unsafe { core::slice::from_raw_parts_mut(order_uninit.as_mut_ptr().cast::<u64>(), m) };
    order.sort_unstable();

    let mut has_inversion = false;
    let mut prev = 0.0_f64;
    for (dst, &entry) in vals_uninit[..m].iter_mut().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: `idx < m == slots.len()`.
        let val: f64 = unsafe { **slots.get_unchecked(idx) }.into();
        has_inversion |= prev > val;
        prev = val;
        dst.write(val);
    }
    // SAFETY: `vals_uninit[..m]` was fully initialized above.
    let vals =
        unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };
    T::refine_top30_order(order, vals, has_inversion);
    if vals[m - 1] == 0.0 {
        return;
    }
    f(vals, n);
    for (&val, &entry) in vals.iter().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: `idx < m == slots.len()`.
        unsafe { **slots.get_unchecked_mut(idx) = T::from_f64(val) };
    }
}

fn apply_sorted_iter_radix<T: Float>(
    slots: &mut [&mut T],
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    let m = slots.len();
    let mut buf_a = Vec::<u64>::with_capacity(m);
    let mut h0 = [0_u32; 1024];
    let mut h1 = [0_u32; 1024];
    let mut h2 = [0_u32; 1024];
    let mut is_sorted = true;
    let mut prev = T::ZERO;

    for (i, (dst, slot)) in buf_a.spare_capacity_mut()[..m]
        .iter_mut()
        .zip(slots.iter())
        .enumerate()
    {
        let v = **slot;
        is_sorted &= prev <= v;
        prev = v;
        let top = v.top30_key();
        h0[(top & 1023) as usize] += 1;
        h1[((top >> 10) & 1023) as usize] += 1;
        h2[((top >> 20) & 1023) as usize] += 1;
        dst.write((u64::from(top) << 32) | (i as u64));
    }
    // SAFETY: All `m` entries of `buf_a` were written above.
    unsafe { buf_a.set_len(m) };

    if is_sorted {
        let mut fallback_vals = Vec::<f64>::new();
        let vals_uninit: &mut [MaybeUninit<f64>] = if CAN_ALIAS_U64_F64 {
            // SAFETY: `CAN_ALIAS_U64_F64` guarantees `f64` has identical size
            // and no stricter alignment than `u64`; `buf_a` is a uniquely owned
            // allocation of at least `m` `u64`s.
            unsafe {
                core::slice::from_raw_parts_mut(buf_a.as_mut_ptr().cast::<MaybeUninit<f64>>(), m)
            }
        } else {
            fallback_vals.reserve(m);
            &mut fallback_vals.spare_capacity_mut()[..m]
        };
        for (dst, slot) in vals_uninit.iter_mut().zip(slots.iter()) {
            dst.write((**slot).into());
        }
        // SAFETY: Every element of `vals_uninit[..m]` was initialized above.
        let vals =
            unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };
        if vals[m - 1] == 0.0 {
            return;
        }
        f(vals, n);
        for (&val, slot) in vals.iter().zip(slots.iter_mut()) {
            **slot = T::from_f64(val);
        }
        return;
    }

    let mut buf_b = Vec::<u64>::with_capacity(m);
    let in_a = radix_sort_top30(
        &mut buf_a,
        &mut buf_b.spare_capacity_mut()[..m],
        [&h0, &h1, &h2],
    );
    let (order, scratch_u64_ptr) = if in_a {
        (&mut buf_a[..], buf_b.as_mut_ptr())
    } else {
        // SAFETY: `radix_sort_top30` returning `false` guarantees the final
        // pass wrote all `m` elements of `buf_b`.
        unsafe { buf_b.set_len(m) };
        (&mut buf_b[..], buf_a.as_mut_ptr())
    };

    let mut fallback_vals = Vec::<f64>::new();
    let vals_uninit: &mut [MaybeUninit<f64>] = if CAN_ALIAS_U64_F64 {
        // SAFETY: `CAN_ALIAS_U64_F64` guarantees `f64` has identical size and
        // no stricter alignment than `u64`; `scratch_u64_ptr` points to a
        // uniquely owned allocation of at least `m` `u64`s disjoint from `order`.
        unsafe { core::slice::from_raw_parts_mut(scratch_u64_ptr.cast::<MaybeUninit<f64>>(), m) }
    } else {
        fallback_vals.reserve(m);
        &mut fallback_vals.spare_capacity_mut()[..m]
    };
    let mut has_inversion = false;
    let mut prev_f64 = 0.0_f64;
    for (dst, &entry) in vals_uninit.iter_mut().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..slots.len()`.
        let v: f64 = unsafe { **slots.get_unchecked(idx) }.into();
        has_inversion |= prev_f64 > v;
        prev_f64 = v;
        dst.write(v);
    }
    // SAFETY: Every element of `vals_uninit[..m]` was written above.
    let vals =
        unsafe { core::slice::from_raw_parts_mut(vals_uninit.as_mut_ptr().cast::<f64>(), m) };

    T::refine_top30_order(order, vals, has_inversion);

    if vals[m - 1] == 0.0 {
        return;
    }
    f(vals, n);
    for (&val, &entry) in vals.iter().zip(order.iter()) {
        let idx = (entry & 0xffff_ffff) as usize;
        // SAFETY: Every index packed into `order` came from `0..slots.len()`.
        unsafe { **slots.get_unchecked_mut(idx) = T::from_f64(val) };
    }
}

#[cold]
#[inline(never)]
fn apply_sorted_iter_huge<T: Float>(
    slots: &mut [&mut T],
    n: usize,
    f: impl FnOnce(&mut [f64], usize),
) {
    slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
    let mut vals: Vec<f64> = slots.iter().map(|s| (**s).into()).collect();
    if vals[vals.len() - 1] == 0.0 {
        return;
    }
    f(&mut vals, n);
    for (&val, slot) in vals.iter().zip(slots.iter_mut()) {
        **slot = T::from_f64(val);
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
            return validate_slice_slow(&p[offset..], offset).map(|tail| offset + tail);
        }
        offset = end;
    }
    Ok(p.len())
}

#[cold]
#[inline(never)]
fn validate_slice_slow<T: Float>(p: &[T], base_index: usize) -> Result<usize, Error> {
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

/// Validates every element in `p`, returning `(n_non_nan, is_sorted_without_nans)`.
fn validate_slice_with_order<T: Float>(p: &[T]) -> Result<(usize, bool), Error> {
    let Some((&first, rest)) = p.split_first() else {
        return Ok((0, true));
    };
    if !(first >= T::ZERO && first <= T::ONE) {
        return validate_slice_slow(p, 0).map(|n| (n, false));
    }
    let mut is_sorted = true;
    let mut offset = 0_usize;
    while offset < rest.len() {
        let end = (offset + SCAN_BLOCK_LEN).min(rest.len());
        let mut all_valid = true;
        for (&prev, &curr) in p[offset..end].iter().zip(&rest[offset..end]) {
            all_valid &= curr >= T::ZERO;
            all_valid &= curr <= T::ONE;
            is_sorted &= prev <= curr;
        }
        if !all_valid {
            let valid_prefix = offset + 1;
            return validate_slice_slow(&p[valid_prefix..], valid_prefix)
                .map(|tail| (valid_prefix + tail, false));
        }
        offset = end;
    }
    Ok((p.len(), is_sorted))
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
    fn apply_sorted_iter_orders_ascending_and_normalizes_negative_zero() {
        let mut values = [0.2_f64, -0.0, 0.0, 0.01, 1.0];
        let mut ordered = Vec::new();
        apply_sorted_iter(values.iter_mut(), None, |sorted, _| {
            ordered = sorted.to_vec();
        })
        .expect("valid p-values");

        assert_eq!(ordered[0].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(ordered[1].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            ordered[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.01_f64, 0.2, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn apply_sorted_slice_radix_sorts_top30_collisions_and_skips_nans() {
        // 700 elements (> RADIX_THRESHOLD) with colliding top-30-bit keys and NaNs.
        let base = 0.5_f64.to_bits();
        let mut values: Vec<f64> = (0..700_u64)
            .rev()
            .map(|k| {
                if k % 50 == 7 {
                    f64::NAN
                } else if k < 200 {
                    f64::from_bits(base + k)
                } else {
                    (k as f64) / 1000.0
                }
            })
            .collect();
        let mut captured = Vec::new();
        apply_sorted_slice(&mut values, None, |sorted, _| {
            captured = sorted.to_vec();
        })
        .expect("valid slice");
        assert_eq!(captured.len(), 686);
        for pair in captured.windows(2) {
            assert!(pair[0].abs().to_bits() <= pair[1].abs().to_bits());
        }
    }

    #[test]
    fn apply_sorted_slice_radix_branchless_handles_half_nans_and_trailing_nans() {
        // Ten valid values, 590 alternating pairs, then ten NaNs that write
        // to the extra slot after all 600 valid values have been collected.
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
    fn apply_sorted_slice_few_unique_matches_iter_with_mixed_zero_signs() {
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
                    "few-unique slice vs iter mismatch (len={len})"
                );
            }
        }
    }

    #[test]
    fn apply_sorted_slice_few_unique_falls_back_to_radix_on_late_overflow() {
        // Pre-probe sees only 2 unique values, but indices 1..50 introduce >32
        // distinct values, forcing mid-scan fallback to radix sort.
        let mut late_overflow = vec![0.5_f64; 1024];
        late_overflow[0] = 0.9;
        for (i, slot) in late_overflow[1..50].iter_mut().enumerate() {
            if i % 16 != 0 {
                *slot = 0.01 * ((i + 1) as f64);
            }
        }
        let mut captured = Vec::new();
        apply_sorted_slice(&mut late_overflow, None, |sorted, _| {
            captured = sorted.to_vec();
        })
        .expect("valid fallback slice");
        assert_eq!(captured.len(), 1024);
        for pair in captured.windows(2) {
            assert!(pair[0].abs().to_bits() <= pair[1].abs().to_bits());
        }
    }

    #[test]
    fn apply_sorted_slice_stack_resolves_top30_collisions() {
        let base = 0.25_f64.to_bits();
        for len in [100_usize, 300_usize] {
            let mut values: Vec<f64> = (0..len as u64)
                .rev()
                .map(|k| {
                    if k < 40 {
                        // 40-way top30 collision (> 32 branch in sort_top30_run).
                        f64::from_bits(base + k)
                    } else if k < 46 {
                        // 6-way top30 collision (<= 32 insertion sort branch).
                        f64::from_bits((0.5_f64.to_bits()) + (k - 40))
                    } else if k < 48 {
                        // 2-way top30 collision (direct swap branch).
                        f64::from_bits((0.75_f64.to_bits()) + (k - 46))
                    } else {
                        (k as f64) / (len as f64)
                    }
                })
                .collect();
            let mut captured = Vec::new();
            apply_sorted_slice(&mut values, None, |sorted, _| {
                captured = sorted.to_vec();
            })
            .expect("valid stack slice");
            assert_eq!(captured.len(), len);
            for pair in captured.windows(2) {
                assert!(pair[0].abs().to_bits() <= pair[1].abs().to_bits());
            }
        }
    }
}
