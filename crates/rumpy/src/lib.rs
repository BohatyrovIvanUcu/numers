//! NumPy-style n-dimensional arrays in pure Rust.
//!
//! ```
//! use rumpy::Array;
//!
//! let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
//! let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3])?;
//! let c = &a + &b; // shapes broadcast like in NumPy
//! assert_eq!(c.shape(), &[2, 3]);
//! assert_eq!(c.as_slice(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
//! # Ok::<(), rumpy::Error>(())
//! ```

mod array;
mod ops;

pub use array::{Array, Error, MAX_NDIM, Result, View, ViewMut};
pub use ops::{Element, add, add_into};

/// Support for the Python bindings. Not covered by semantic versioning.
#[doc(hidden)]
pub mod raw {
    pub use crate::ops::{RawBool, axis_order, broadcast_shape};
}
