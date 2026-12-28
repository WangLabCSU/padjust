mod float;
mod sealed;
mod sorted;
mod validate;

use alloc::vec::Vec;

use crate::Error;

use self::validate::{
    Order, check_slice_with_order, collect_iter, resolve_n, slots_order, validate_iter,
    validate_slice,
};

pub use self::float::Float;
pub(crate) use self::sorted::Sorted;

/// Read-only view of validated p-value storage.
#[derive(Clone, Copy)]
pub(crate) enum StorageRef<'a, 'b, T> {
    /// Contiguous slice guaranteed free of `NaN`.
    DenseSlice(&'b [T]),
    /// Contiguous slice containing at least one `NaN`.
    SparseSlice(&'b [T]),
    /// Non-`NaN` mutable references collected from an iterator.
    Slots(&'b [&'a mut T]),
}

/// Owned view of validated p-value storage for element-wise adjustment or
/// algorithm-level partitioning.
pub(crate) enum Storage<'a, T> {
    /// Contiguous slice guaranteed free of `NaN`.
    DenseSlice(&'a mut [T]),
    /// Contiguous slice containing at least one `NaN`.
    SparseSlice(&'a mut [T]),
    /// Non-`NaN` mutable references collected from an iterator.
    Slots(Vec<&'a mut T>),
}

/// Validated p-values for element-wise algorithms that do not inspect order.
pub(crate) struct PValues<'a, T> {
    storage: RawStorage<'a, T>,
    m: usize,
    n: usize,
}

#[derive(Debug)]
enum RawStorage<'a, T> {
    Slice(&'a mut [T]),
    Slots(Vec<&'a mut T>),
}

impl<'a, T: Float> PValues<'a, T> {
    /// Validates a read-only slice and `explicit_n` without allocating, returning `(m, n)`.
    #[inline]
    pub(crate) fn check_slice(p: &[T], explicit_n: Option<usize>) -> Result<(usize, usize), Error> {
        let m = validate_slice(p)?;
        let n = resolve_n(explicit_n, m)?;
        Ok((m, n))
    }

    /// Validates an iterator and `explicit_n` without collecting elements, returning `(m, n)`.
    #[inline]
    pub(crate) fn check_iter<I>(iter: I, explicit_n: Option<usize>) -> Result<(usize, usize), Error>
    where
        I: Iterator<Item = &'a mut T>,
    {
        let m = validate_iter(iter.map(|slot| *slot))?;
        let n = resolve_n(explicit_n, m)?;
        Ok((m, n))
    }

    /// Validates a mutable slice using the 2-compare fast path without order detection.
    #[inline]
    pub(crate) fn try_from_slice(p: &'a mut [T], explicit_n: Option<usize>) -> Result<Self, Error> {
        let (m, n) = Self::check_slice(p, explicit_n)?;
        Ok(Self {
            storage: RawStorage::Slice(p),
            m,
            n,
        })
    }

    /// Validates and collects non-`NaN` iterator slots without order detection.
    #[inline]
    pub(crate) fn try_from_iter<I>(iter: I, explicit_n: Option<usize>) -> Result<Self, Error>
    where
        I: Iterator<Item = &'a mut T>,
    {
        let slots = collect_iter(iter)?;
        let m = slots.len();
        let n = resolve_n(explicit_n, m)?;
        Ok(Self {
            storage: RawStorage::Slots(slots),
            m,
            n,
        })
    }

    /// Number of finite (non-`NaN`) p-values.
    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.m
    }

    /// Returns `true` when there are no finite p-values left to adjust.
    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.m == 0
    }

    /// Total comparison count (`>= len()`).
    #[inline]
    pub(crate) const fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub(crate) fn storage(&self) -> StorageRef<'a, '_, T> {
        match &self.storage {
            RawStorage::Slice(slice) if self.m == slice.len() => StorageRef::DenseSlice(slice),
            RawStorage::Slice(slice) => StorageRef::SparseSlice(slice),
            RawStorage::Slots(slots) => StorageRef::Slots(slots),
        }
    }

    /// Consumes this input and exposes the underlying storage directly.
    #[inline]
    pub(crate) fn into_storage(self) -> Storage<'a, T> {
        match self.storage {
            RawStorage::Slice(slice) if self.m == slice.len() => Storage::DenseSlice(slice),
            RawStorage::Slice(slice) => Storage::SparseSlice(slice),
            RawStorage::Slots(slots) => Storage::Slots(slots),
        }
    }
}

/// Validated p-values with known monotonic order, ready for ranking-based adjustment.
pub(crate) struct Sortable<'a, T> {
    pvalues: PValues<'a, T>,
    order: Order,
}

impl<'a, T: Float> Sortable<'a, T> {
    /// Validates a mutable slice while detecting monotonic order in the same pass.
    #[inline]
    pub(crate) fn try_from_slice(p: &'a mut [T], explicit_n: Option<usize>) -> Result<Self, Error> {
        let (m, order) = check_slice_with_order(p)?;
        let n = resolve_n(explicit_n, m)?;
        Ok(Self {
            pvalues: PValues {
                storage: RawStorage::Slice(p),
                m,
                n,
            },
            order,
        })
    }

    /// Validates and collects non-`NaN` iterator slots while detecting monotonic order.
    #[inline]
    pub(crate) fn try_from_iter<I>(iter: I, explicit_n: Option<usize>) -> Result<Self, Error>
    where
        I: Iterator<Item = &'a mut T>,
    {
        let slots = collect_iter(iter)?;
        let n = resolve_n(explicit_n, slots.len())?;
        Ok(Self::from_slots(slots, n))
    }

    /// Wraps pre-validated non-`NaN` slots (e.g. after algorithm-level filtering)
    /// while preserving the original total comparison count `n`.
    #[inline]
    pub(crate) fn from_slots(slots: Vec<&'a mut T>, n: usize) -> Self {
        let m = slots.len();
        debug_assert!(n >= m, "comparison count {n} must be at least {m}");
        let order = slots_order(&slots);
        Self {
            pvalues: PValues {
                storage: RawStorage::Slots(slots),
                m,
                n,
            },
            order,
        }
    }

    /// Number of finite (non-`NaN`) p-values currently pending sorting.
    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.pvalues.len()
    }

    /// Total comparison count (`>= len()`).
    #[inline]
    pub(crate) const fn n(&self) -> usize {
        self.pvalues.n()
    }

    /// Returns `true` when the finite p-values are neither ascending nor descending.
    #[inline]
    pub(crate) const fn is_unsorted(&self) -> bool {
        matches!(self.order, Order::Unsorted)
    }

    /// Borrows a read-only view of the underlying storage.
    #[inline]
    pub(crate) fn storage(&self) -> StorageRef<'a, '_, T> {
        self.pvalues.storage()
    }

    /// Consumes this input and exposes the underlying storage directly.
    #[inline]
    pub(crate) fn into_storage(self) -> Storage<'a, T> {
        self.pvalues.into_storage()
    }

    /// Sorts the finite p-values in ascending order, returning a RAII guard
    /// whose [`Sorted::as_mut_slice`] exposes the sorted `f64` values and writes
    /// them back into the original storage on drop.
    ///
    /// Returns `None` when there are no finite values or all finite values are
    /// zero (preserving signed zero bits without modifying input).
    #[inline]
    pub(crate) fn sort(self) -> Option<Sorted<'a, T>> {
        Sorted::from_storage(self.pvalues.storage, self.pvalues.m, self.order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_slice_counts_only_non_nan_values_toward_the_minimum_count() {
        assert_eq!(
            PValues::check_slice(&[0.25_f64, f64::NAN, 0.5], Some(2)),
            Ok((2, 2))
        );
        assert_eq!(
            PValues::check_slice(&[0.25_f64, f64::NAN, 0.5], Some(5)),
            Ok((2, 5))
        );
    }

    #[test]
    fn check_iter_preserves_signed_zero_and_nan_payloads() {
        let mut p = [
            0.0_f64,
            -0.0,
            f64::from_bits(0x7ff8_0000_0000_1234),
            0.25,
            1.0,
        ];
        let orig = p.map(f64::to_bits);

        assert_eq!(PValues::check_iter(p.iter_mut(), None), Ok((4, 4)));
        assert_eq!(p.map(f64::to_bits), orig);
    }

    #[test]
    fn pvalues_distinguishes_dense_sparse_and_slot_storage() {
        let mut dense = [0.1_f64, 0.2];
        let input = PValues::try_from_slice(&mut dense, None).expect("valid");
        assert!(matches!(input.into_storage(), Storage::DenseSlice(_)));

        let mut sparse = [0.1_f64, f64::NAN, 0.2];
        let input = PValues::try_from_slice(&mut sparse, None).expect("valid");
        assert!(matches!(input.into_storage(), Storage::SparseSlice(_)));

        let mut from_iter = [0.2_f64, 0.1];
        let input = PValues::try_from_iter(from_iter.iter_mut(), None).expect("valid");
        assert!(matches!(input.into_storage(), Storage::Slots(_)));
    }

    #[test]
    fn sortable_tracks_monotonic_order() {
        let mut asc = [0.1_f64, 0.2, 0.5];
        assert!(
            !Sortable::try_from_slice(&mut asc, None)
                .expect("valid")
                .is_unsorted()
        );

        let mut sparse = [0.1_f64, f64::NAN, 0.2];
        assert!(
            Sortable::try_from_slice(&mut sparse, None)
                .expect("valid")
                .is_unsorted()
        );

        let mut desc = [0.5_f64, 0.2, 0.1];
        assert!(
            !Sortable::try_from_iter(desc.iter_mut(), None)
                .expect("valid")
                .is_unsorted()
        );
    }
}
