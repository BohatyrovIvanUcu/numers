//! Unified error and result types for `numers`.

use std::fmt;

use crate::dtype::DType;
use crate::err_state::FpFlags;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// More than [`crate::MAX_NDIM`] dimensions.
    TooManyDims(usize),
    /// The shapes cannot be broadcast together or do not match.
    ShapeMismatch,
    /// The array has no such axis.
    AxisOutOfRange { axis: usize, ndim: usize },
    /// The axis has no such position.
    IndexOutOfRange { index: isize, len: usize },
    /// Not every axis is named exactly once.
    NotAPermutation,
    /// The step of a range is 0.
    ZeroStep,
    /// Extremes of an empty array, or a list without arrays.
    Empty,
    /// The data does not have as many elements as the shape needs.
    LengthMismatch { data: usize, shape: usize },
    /// The matrix has no inverse.
    Singular,
    /// The matrix is not symmetric and positive definite.
    NotPositiveDefinite,
    /// The iterations of an eigenvalue or singular value decomposition did not converge.
    NoConvergence,
    /// Attempted to write to a read-only array.
    ReadOnly,
    /// Expected another dtype.
    IncompatibleDType { expected: DType, got: DType },
    /// Disallowed dtype cast under the requested casting rule or bounds check.
    CastError { from: DType, to: DType },
    /// Integer or size overflow.
    Overflow,
    /// Floating-point error raised because the active `ErrState` is set to `Raise`.
    FloatingPointError(FpFlags),
    /// Operation not supported for the given inputs or dtype yet.
    NotImplemented(&'static str),
    /// Input/output or file format error.
    Io(String),
    /// An argument value is outside the valid domain.
    InvalidValue,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooManyDims(n) => {
                write!(
                    f,
                    "{n} dimensions, at most {} are supported",
                    crate::MAX_NDIM
                )
            }
            Error::ShapeMismatch => write!(f, "shapes cannot be broadcast together"),
            Error::AxisOutOfRange { axis, ndim } => {
                write!(f, "axis {axis} of an array with {ndim} dimensions")
            }
            Error::IndexOutOfRange { index, len } => {
                write!(f, "index {index} of an axis of length {len}")
            }
            Error::NotAPermutation => write!(f, "every axis must be named exactly once"),
            Error::ZeroStep => write!(f, "the step must not be 0"),
            Error::Empty => write!(f, "nothing is given"),
            Error::LengthMismatch { data, shape } => {
                write!(f, "{data} elements given, the shape needs {shape}")
            }
            Error::Singular => write!(f, "singular matrix"),
            Error::NotPositiveDefinite => write!(f, "the matrix is not positive definite"),
            Error::NoConvergence => write!(f, "the decomposition did not converge"),
            Error::ReadOnly => write!(f, "assignment destination is read-only"),
            Error::IncompatibleDType { expected, got } => {
                write!(f, "expected dtype {}, got {}", expected.name(), got.name())
            }
            Error::CastError { from, to } => {
                write!(f, "cannot cast {} to {}", from.name(), to.name())
            }
            Error::Overflow => write!(f, "integer or size overflow"),
            Error::FloatingPointError(flags) => {
                write!(f, "floating-point error encountered: {flags}")
            }
            Error::NotImplemented(op) => write!(f, "not implemented: {op}"),
            Error::Io(msg) => write!(f, "I/O error: {msg}"),
            Error::InvalidValue => write!(f, "invalid value"),
        }
    }
}

impl std::error::Error for Error {}
