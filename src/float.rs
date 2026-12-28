mod private {
    use crate::numeric::{RoundF32, RoundF64, RoundTarget};

    pub trait Sealed: Copy + PartialOrd + Into<f64> {
        type Bits: Ord + radsort::Key;
        type Round: RoundTarget;

        const ZERO: Self;
        const ONE: Self;

        fn from_f64(x: f64) -> Self;
        /// Smallest representable value of `Self` greater than or equal to `x`.
        fn ceil_from_f64(x: f64) -> Self;
        fn is_nan(self) -> bool;
        fn abs(self) -> Self;
        fn to_bits(self) -> Self::Bits;
        /// Returns `Some(slice)` when `Self` is `f64`, enabling zero-allocation
        /// in-place adjustment on already-sorted `f64` slices.
        fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]>;
    }

    impl Sealed for f32 {
        type Bits = u32;
        type Round = RoundF32;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;

        #[inline]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "round the final adjusted p-value to f32 for storage"
        )]
        fn from_f64(x: f64) -> Self {
            x as Self
        }

        #[inline]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "round threshold upward to the smallest f32 >= x"
        )]
        fn ceil_from_f64(x: f64) -> Self {
            debug_assert!(x > 0.0 && x <= 1.0, "threshold {x} must be in (0, 1]");
            let rounded = x as Self;
            if f64::from(rounded) < x {
                // For nonnegative finite `f32`, the next representable value is `bits + 1`.
                Self::from_bits(rounded.to_bits() + 1)
            } else {
                rounded
            }
        }

        #[inline]
        fn is_nan(self) -> bool {
            self.is_nan()
        }

        #[inline]
        fn abs(self) -> Self {
            self.abs()
        }

        #[inline]
        fn to_bits(self) -> u32 {
            self.to_bits()
        }

        #[inline]
        fn as_f64_slice_mut(_slice: &mut [Self]) -> Option<&mut [f64]> {
            None
        }
    }

    impl Sealed for f64 {
        type Bits = u64;
        type Round = RoundF64;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;

        #[inline]
        fn from_f64(x: f64) -> Self {
            x
        }

        #[inline]
        fn ceil_from_f64(x: f64) -> Self {
            x
        }

        #[inline]
        fn is_nan(self) -> bool {
            self.is_nan()
        }

        #[inline]
        fn abs(self) -> Self {
            self.abs()
        }

        #[inline]
        fn to_bits(self) -> u64 {
            self.to_bits()
        }

        #[inline]
        fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]> {
            Some(slice)
        }
    }
}

/// Floating-point scalar type supported by `padjust` (`f32` and `f64`).
///
/// Adjustments are correctly rounded to `Self` (using round-to-odd `f64`
/// intermediates for `f32` to avoid double rounding).
/// This trait is sealed and cannot be implemented outside this crate.
pub trait Float: private::Sealed {}

impl Float for f32 {}
impl Float for f64 {}
