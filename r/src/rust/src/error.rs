use extendr_api::Robj;
use thiserror::Error;

/// Errors returned by the R binding layer.
#[derive(Debug, Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Core(#[from] padjust_core::Error),

    #[error("`{arg}` must be NULL or a single non-negative whole number")]
    InvalidUsize { arg: &'static str },

    #[error("specify at most one of `pi0` and `lambda`")]
    ConflictingPi0AndLambda,

    #[error("`lambda` must be a single numeric value in [0, 1)")]
    InvalidLambdaType,

    #[error("`pi0` must be \"bootstrap\", \"smoother\", or a single numeric value in (0, 1]")]
    InvalidPi0Type,

    #[error(
        "unknown `pi0` method: \"{mode}\" (expected \"bootstrap\", \"smoother\", or a number in (0, 1])"
    )]
    UnknownPi0Method { mode: String },

    #[error("`pi0` and `lambda` are only valid when `method` is \"qvalue\"")]
    UnexpectedPi0Option,
}

impl From<Error> for Robj {
    fn from(err: Error) -> Self {
        err.to_string().into()
    }
}
