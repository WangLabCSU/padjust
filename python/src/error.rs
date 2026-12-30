use numpy::BorrowError;
use pyo3::PyErr;
use pyo3::exceptions::{PyTypeError, PyValueError};
use thiserror::Error;

/// Errors returned by the Python binding layer.
#[derive(Debug, Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Core(#[from] padjust::Error),

    #[error("array is read-only; cannot adjust in place")]
    ReadOnlyArray,

    #[error(
        "inplace=True requires an aligned, non-overlapping array with standard strided layout (up to 32 dimensions)"
    )]
    UnsupportedInplaceLayout,

    #[error("{0}")]
    Borrow(#[source] BorrowError),

    #[error("{name} must be a real number, not bool")]
    BoolNotFloat { name: &'static str },

    #[error("{name} must be a real number")]
    ExpectedFloat { name: &'static str },

    #[error("method must be a Method or str")]
    InvalidMethodType,

    #[error("n must be a non-negative integer")]
    InvalidNType,

    #[error("n must be non-negative")]
    NegativeN,

    #[error("n exceeds platform usize::MAX")]
    NOverflow,

    #[error(
        "inplace=True requires a writable native-endian numpy.ndarray with dtype float64 or float32"
    )]
    InplaceUnsupportedInput,

    #[error("pvalues must be convertible to a float64 numpy.ndarray")]
    ExpectedFloatArray,

    #[error(
        "numpy.ma.MaskedArray is not supported; convert to float and fill masked entries with NaN (e.g. arr.astype(float).filled(np.nan))"
    )]
    MaskedArrayUnsupported,

    #[error(transparent)]
    Py(#[from] PyErr),
}

impl From<BorrowError> for Error {
    fn from(err: BorrowError) -> Self {
        match err {
            BorrowError::NotWriteable => Self::ReadOnlyArray,
            other => Self::Borrow(other),
        }
    }
}

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        match err {
            Error::Py(py_err) => py_err,
            Error::BoolNotFloat { .. }
            | Error::ExpectedFloat { .. }
            | Error::InvalidMethodType
            | Error::InvalidNType
            | Error::InplaceUnsupportedInput
            | Error::ExpectedFloatArray
            | Error::MaskedArrayUnsupported => PyTypeError::new_err(err.to_string()),
            Error::Core(_)
            | Error::ReadOnlyArray
            | Error::UnsupportedInplaceLayout
            | Error::Borrow(_)
            | Error::NegativeN
            | Error::NOverflow => PyValueError::new_err(err.to_string()),
        }
    }
}
