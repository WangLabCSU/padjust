use thiserror::Error;

/// Errors returned by the R C ABI bridge.
#[derive(Debug, Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Core(#[from] padjust::Error),

    #[error("`method` pointer must not be null")]
    NullMethodPointer,

    #[error("`method` must be valid UTF-8")]
    InvalidUtf8Method,

    #[error("`p` pointer must not be null when length is non-zero")]
    NullValuesPointer,

    #[error("invalid `pi0` kind tag: {kind}")]
    InvalidPi0Kind { kind: u8 },

    #[error("`pi0` and `lambda` are only valid when `method` is \"qvalue\"")]
    UnexpectedPi0Option,
}
