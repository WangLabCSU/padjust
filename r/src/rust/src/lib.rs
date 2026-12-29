//! R bindings for the `padjust` crate via `extendr`.

use extendr_api::extendr_module;

mod error;
#[allow(clippy::used_underscore_binding)] // #[extendr] generates wrap__* fns with _-prefixed args
mod r;

// Macro to generate exports.
// This ensures exported functions are registered with R.
// See corresponding C code in `entrypoint.c`.
extendr_module! {
    mod padjust;
    use r;
}
