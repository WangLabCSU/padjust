use alloc::vec::Vec;

use crate::Error;

use super::Float;

/// Element count per block in the `all_valid` slice validation fast path
/// (`16 KiB` for `f64`, `8 KiB` for `f32`): stays inside L1d across CPUs while
/// avoiding LLVM full-unroll register spills.
const SCAN_BLOCK_LEN: usize = 2048;

#[allow(unreachable_pub)] // Required to be `pub` by `Sealed::sort_*`; Rust 1.85–1.86 warns `unreachable_pub`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Ascending,
    Descending,
    Unsorted,
}

#[inline]
pub(super) fn resolve_n(explicit_n: Option<usize>, n_non_nan: usize) -> Result<usize, Error> {
    match explicit_n {
        Some(n) if n < n_non_nan => Err(Error::InvalidCount {
            n,
            min_n: n_non_nan,
        }),
        Some(n) => Ok(n),
        None => Ok(n_non_nan),
    }
}

pub(super) fn validate_slice<T: Float>(p: &[T]) -> Result<usize, Error> {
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
fn invalid_pvalue(index: usize, value: f64) -> Error {
    Error::InvalidPValue { index, value }
}

#[cold]
#[inline(never)]
fn validate_slice_slow<T: Float>(p: &[T], base_index: usize) -> Result<usize, Error> {
    #[cold]
    #[inline(never)]
    fn locate_invalid_pvalue<T: Float>(p: &[T], base_index: usize) -> Error {
        for (offset, &value) in p.iter().enumerate() {
            if value < T::ZERO || value > T::ONE {
                return invalid_pvalue(base_index + offset, value.into());
            }
        }
        unreachable!("called only when slice contains an out-of-range p-value")
    }

    let mut has_invalid = false;
    // Ordered comparisons return `false` for `NaN`, so for `ge = v >= 0.0` and
    // `le = v <= 1.0`: `[0, 1]` -> `(true, true)`, `NaN` -> `(false, false)`,
    // and out-of-range (including `±inf`) -> `ge ^ le == true`.
    let n_non_nan = T::count_slice(p, |value| {
        let ge = value >= T::ZERO;
        let le = value <= T::ONE;
        has_invalid |= ge ^ le;
        ge && le
    });
    if has_invalid {
        return Err(locate_invalid_pvalue(p, base_index));
    }
    Ok(n_non_nan)
}

/// Validates every element in `p`, returning `(n_non_nan, order_without_nans)`.
pub(super) fn check_slice_with_order<T: Float>(p: &[T]) -> Result<(usize, Order), Error> {
    let Some((&first, rest)) = p.split_first() else {
        return Ok((0, Order::Ascending));
    };
    if !(first >= T::ZERO && first <= T::ONE) {
        return validate_slice_slow(p, 0).map(|n| (n, Order::Unsorted));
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
                .map(|tail| (valid_prefix + tail, Order::Unsorted));
        }
        if !is_ascending && !is_descending {
            let checked = end + 1;
            return validate_slice_from(&p[checked..], checked)
                .map(|tail| (checked + tail, Order::Unsorted));
        }
        offset = end;
    }
    let order = if is_ascending {
        Order::Ascending
    } else if is_descending {
        Order::Descending
    } else {
        Order::Unsorted
    };
    Ok((p.len(), order))
}

pub(super) fn slots_order<T: Float>(slots: &[&mut T]) -> Order {
    let Some((first, rest)) = slots.split_first() else {
        return Order::Ascending;
    };
    let mut prev = **first;
    let mut ascending = true;
    let mut descending = true;
    for slot in rest {
        let curr = **slot;
        ascending &= prev <= curr;
        descending &= prev >= curr;
        if !ascending && !descending {
            return Order::Unsorted;
        }
        prev = curr;
    }
    if ascending {
        Order::Ascending
    } else {
        Order::Descending
    }
}

pub(super) fn validate_iter<T: Float, I: Iterator<Item = T>>(iter: I) -> Result<usize, Error> {
    let mut n_non_nan = 0_usize;
    for (index, value) in iter.enumerate() {
        let ge = value >= T::ZERO;
        let le = value <= T::ONE;
        // Ordered comparisons return `false` for `NaN`, so `ge ^ le` flags only
        // out-of-range values while `ge && le` counts valid non-`NaN`s branchlessly.
        if ge ^ le {
            return Err(invalid_pvalue(index, value.into()));
        }
        n_non_nan += usize::from(ge && le);
    }
    Ok(n_non_nan)
}

pub(super) fn collect_iter<'a, T, I>(mut iter: I) -> Result<Vec<&'a mut T>, Error>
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
            return Err(invalid_pvalue(index, value.into()));
        }
        // Write unconditionally and advance `len` only for non-`NaN` values so
        // random `NaN`s cause zero branch mispredictions; any `NaN` slot written
        // at `len` is overwritten by the next non-`NaN` or left beyond `set_len`.
        // SAFETY: `len < cap <= slots.capacity()`, so `ptr.add(len)` is
        // in-bounds and properly aligned for `&mut T`. `&mut T` has no drop
        // glue, so overwriting or leaving an uncounted slot beyond `len`
        // cannot leak resources.
        unsafe { ptr.add(len).write(slot) };
        // Keep `ge && le` instead of `ge`: LLVM lowers it to XMM `andpd + sub`
        // rather than an extra `ucomisd + sbb` flag dependency.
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
            return Err(invalid_pvalue(index, value.into()));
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
    fn resolve_n_defaults_to_finite_count() {
        assert_eq!(resolve_n(None, 4), Ok(4));
    }

    #[test]
    fn resolve_n_accepts_explicit_count_at_least_finite_count() {
        assert_eq!(resolve_n(Some(4), 4), Ok(4));
        assert_eq!(resolve_n(Some(10), 4), Ok(10));
        assert_eq!(resolve_n(Some(0), 0), Ok(0));
    }

    #[test]
    fn resolve_n_rejects_count_smaller_than_finite_count() {
        assert_eq!(
            resolve_n(Some(2), 3),
            Err(Error::InvalidCount { n: 2, min_n: 3 })
        );
    }

    #[test]
    fn check_slice_with_order_reports_exact_invalid_index_in_unsorted_tail() {
        let mut vals = vec![0.5_f64; SCAN_BLOCK_LEN + 500];
        vals[1] = 0.2;
        vals[2] = 0.8;
        let bad_idx = SCAN_BLOCK_LEN + 123;
        vals[bad_idx] = 1.25;
        assert_eq!(
            check_slice_with_order(&vals),
            Err(Error::InvalidPValue {
                index: bad_idx,
                value: 1.25,
            })
        );
    }

    #[test]
    fn check_slice_with_order_counts_nans_in_unsorted_tail() {
        let mut vals = vec![0.5_f64; SCAN_BLOCK_LEN + 500];
        vals[1] = 0.2;
        vals[2] = 0.8;
        vals[SCAN_BLOCK_LEN + 123] = f64::NAN;
        vals[SCAN_BLOCK_LEN + 400] = f64::NAN;
        assert_eq!(
            check_slice_with_order(&vals),
            Ok((vals.len() - 2, Order::Unsorted))
        );
    }

    #[test]
    fn slots_order_identifies_ascending_slots() {
        let mut values = [-0.0_f64, 0.0, 0.25, 0.25, 1.0];
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        assert_eq!(slots_order(&slots), Order::Ascending);
    }

    #[test]
    fn slots_order_identifies_descending_slots() {
        let mut values = [1.0_f64, 0.5, 0.5, 0.0];
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        assert_eq!(slots_order(&slots), Order::Descending);
    }

    #[test]
    fn slots_order_identifies_unsorted_slots() {
        let mut values = [0.2_f64, 0.5, 0.1];
        let slots: Vec<&mut f64> = values.iter_mut().collect();
        assert_eq!(slots_order(&slots), Order::Unsorted);
    }

    #[test]
    fn validate_iter_counts_finite_values_and_skips_nans() {
        let values = [-0.0_f64, f64::NAN, 0.25, 1.0, f64::NAN];
        assert_eq!(validate_iter(values.into_iter()), Ok(3));
    }

    #[test]
    fn validate_iter_rejects_out_of_range_value_with_index() {
        let values = [0.1_f64, f64::NAN, -0.25, 0.5];
        assert_eq!(
            validate_iter(values.into_iter()),
            Err(Error::InvalidPValue {
                index: 2,
                value: -0.25,
            })
        );
    }

    #[test]
    fn collect_iter_rejects_out_of_range_value_in_preallocated_fast_path() {
        let mut values = [0.1_f64, f64::NAN, f64::INFINITY, 0.5];
        assert_eq!(
            collect_iter(values.iter_mut()),
            Err(Error::InvalidPValue {
                index: 2,
                value: f64::INFINITY,
            })
        );
    }

    #[test]
    fn collect_iter_rejects_out_of_range_value_in_grow_on_demand_path() {
        let mut items = [(true, 0.1_f64), (true, f64::NAN), (true, -0.5)];
        let filtered = items.iter_mut().filter(|(keep, _)| *keep).map(|(_, p)| p);
        assert_eq!(filtered.size_hint().0, 0);
        assert_eq!(
            collect_iter(filtered),
            Err(Error::InvalidPValue {
                index: 2,
                value: -0.5,
            })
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
}
