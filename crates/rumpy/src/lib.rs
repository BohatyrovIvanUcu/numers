//! NumPy-style n-dimensional arrays in pure Rust.
//!
//! ```
//! use rumpy::Array;
//!
//! let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
//! let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3])?;
//! let c = &a * 2.0 + &b; // shapes broadcast like in NumPy
//! assert_eq!(c.shape(), &[2, 3]);
//! assert_eq!(c.as_slice(), &[12.0, 24.0, 36.0, 18.0, 30.0, 42.0]);
//! # Ok::<(), rumpy::Error>(())
//! ```
//!
//! Functions have their NumPy names and NumPy's behaviour. Where Rust has other rules, the
//! difference is documented: integers wrap around, `%` has the sign of the divisor.
//!
//! - Functions of one array are methods: `a.sqrt()`, `a.sin()`, `a.isnan()`.
//! - Functions of two arrays are free functions that return an [`Error`] if the shapes do not fit:
//!   `maximum(&a, &b)?`, `less(&a, &b)?`, `floor_divide(&a, &b)?`.
//! - `a.sum()`, `a.max()`, `a.mean()` etc. reduce the whole array, `a.sum_axis(0)?` one axis.
//! - `Array::zeros(&[2, 3])?`, `ones`, `full`, `eye`, `arange` and `linspace` make arrays.
//! - `a.slice(s![1..3, 0])?`, `t`, `permute` and `broadcast_to` give a [`View`] without copying;
//!   `reshape`, `assign`, [`concatenate`] and [`stack`] work on arrays.
//! - `matmul(&a, &b)?`, `vdot`, `outer`, `cross` and `a.norm()` are the products of matrices and vectors.
//! - `a.sort()`, `argsort`, `searchsorted`, `unique`, `median`, `quantile`, `cumsum` and their
//!   `_axis` versions sort and search; `take`, `select` (a mask), `nonzero`, `histogram` and
//!   [`bincount`] pick and count.
//! - The operators `+ - * / % & | ^ - !` and `+=` etc. take arrays and scalars. They panic if the
//!   shapes do not fit. `/` is only for floats; convert integers with `a.cast::<f64>()`.
//!   A number on the left needs its type: `1.0_f64 - &a`.

mod array;
mod create;
mod element;
mod index;
mod linalg;
mod ops;
mod reduce;
mod shape;
mod sort;
mod walk;

pub use array::{Array, AsView, Error, MAX_NDIM, Result, View};
pub use element::{Bits, Cast, Element, Float, Integer, Number, Reduce};
pub use index::bincount;
pub use linalg::{cross, matmul, outer, vdot};
pub use ops::*;
pub use shape::{Slice, concatenate, stack};
pub use sort::{Side, Unique};

/// Support for the Python bindings. Not covered by semantic versioning.
#[doc(hidden)]
pub mod raw {
    pub use crate::element::RawBool;
    pub use crate::index::{compress, histogram, nonzero, take};
    pub use crate::linalg::{cross_raw, matmul_raw};
    pub use crate::reduce::{Extreme, any, arg, extreme, fold};
    pub use crate::sort::{
        accumulate, argpartition_rows, argsort_rows, distinct, distinct_all, distinct_counts, lerp,
        partition_rows, quantile_at, quantile_rows, rows, search, sort_rows,
    };
    pub use crate::walk::{axis_order, binary, broadcast_shape, broadcast_strides, ternary, unary};
}
