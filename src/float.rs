mod private {
    pub trait Sealed: Copy + PartialOrd + Into<f64> {
        type Bits: Ord;

        const ZERO: Self;
        const ONE: Self;
        /// True for `f32`, whose entire non-negative `[0.0, 1.0]` bit pattern
        /// fits in `top30_key` without any tie-breaking pass.
        const IS_F32: bool;

        fn from_f64(x: f64) -> Self;
        fn is_nan(self) -> bool;
        fn abs(self) -> Self;
        fn to_bits(self) -> Self::Bits;
        /// Order-preserving 30-bit key (`0..=0x3ff0_0000`) for validated values
        /// in `[0.0, 1.0]`.
        fn top30_key(self) -> u32;
        /// Returns `Some(slice)` when `Self` is `f64`, enabling zero-allocation
        /// in-place adjustment on already-sorted `f64` slices.
        fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]>;
    }

    impl Sealed for f32 {
        type Bits = u32;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        const IS_F32: bool = true;

        #[inline]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "round the final adjusted p-value to f32 for storage"
        )]
        fn from_f64(x: f64) -> Self {
            x as Self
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
        fn top30_key(self) -> u32 {
            self.abs().to_bits()
        }

        #[inline]
        fn as_f64_slice_mut(_slice: &mut [Self]) -> Option<&mut [f64]> {
            None
        }
    }

    impl Sealed for f64 {
        type Bits = u64;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        const IS_F32: bool = false;

        #[inline]
        fn from_f64(x: f64) -> Self {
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
        fn top30_key(self) -> u32 {
            (self.abs().to_bits() >> 32) as u32
        }

        #[inline]
        fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]> {
            Some(slice)
        }
    }
}

/// Floating-point scalar type supported by `padjust` (`f32` and `f64`).
///
/// Adjustments use `f64` arithmetic and store the result in `Self`.
/// This trait is sealed and cannot be implemented outside this crate.
pub trait Float: private::Sealed {}

impl Float for f32 {}
impl Float for f64 {}
