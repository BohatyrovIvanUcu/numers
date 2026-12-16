//! Pure-Rust n-dimensional array core (`numers` v2).
//!
//! ```
//! use numers::{Array, Scalar};
//!
//! let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
//! assert_eq!(a.shape(), &[2, 3]);
//! assert_eq!(a.get_scalar(&[1, 2])?, Scalar::F64(6.0));
//! # Ok::<(), numers::Error>(())
//! ```

pub mod array;
pub mod dtype;
pub mod err_state;
pub mod error;
pub mod io;
pub mod layout;
pub mod print;
pub mod scalar;
pub mod storage;

mod kernels;

pub mod complex;
pub mod fft;
pub mod linalg;
pub mod random;
// Domain modules (to be consolidated directly onto `Array` in Phase B).
pub mod complex_dyn;
pub mod create_dyn;
pub mod decompose_dyn;
pub mod extra_dyn;
pub mod index_dyn;
pub mod linalg_dyn;
pub mod manip_dyn;
pub mod math_dyn;
pub mod nan_dyn;
pub mod ops_dyn;
pub mod random_dyn;
pub mod reductions;
pub mod shape_dyn;
pub mod sort_dyn;
pub mod ufunc;

#[allow(dead_code)]
pub(crate) type DynArray = Array;

pub use array::Array;
pub use dtype::{
    Casting, DType, INTP, Item, Operand, UINTP, can_cast, common_type, min_scalar_type,
    promote_types, result_type,
};
pub use err_state::{
    ErrAction, ErrState, FpEvent, FpFlags, capture_events, get_err, report as report_fp, set_err,
    with_errstate,
};
pub use error::{Error, Result};
pub use io::{NpyError, read_npy, write_npy};
pub use kernels::complex::Complex;
pub use kernels::element::{Bits, Cast, Element, Float, Integer, Number, RawBool, Reduce};
pub use kernels::manip::{BitOrder, IndexError, IndexMode, PadMode};
pub use kernels::random::{Generator, Pcg64, SeedSequence};
pub use kernels::random_dist::MvNormMethod;
pub use layout::{
    CopyOrder, Dims, INLINE_NDIM, Layout, MAX_NDIM, Order, Strides, axis_order, broadcast_many,
    broadcast_shapes, broadcast_strides, checked_count, contiguous_strides, is_contiguous,
    normalize_axes, resolve_axis,
};
pub use print::{
    FloatMode, PrintOptions, Sign, array_repr, array_str, array2string, get_printoptions,
    set_printoptions, with_printoptions,
};
pub use scalar::Scalar;
pub use storage::{ALIGN, Export, Storage};
