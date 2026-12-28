use super::sealed::Sealed;

/// Floating-point scalar type supported by `padjust` (`f32` and `f64`).
///
/// Adjustments are correctly rounded to `Self` (using round-to-odd `f64`
/// intermediates for `f32` to avoid double rounding).
/// This trait is sealed and cannot be implemented outside this crate.
pub trait Float: Sealed {}

impl Float for f32 {}
impl Float for f64 {}
