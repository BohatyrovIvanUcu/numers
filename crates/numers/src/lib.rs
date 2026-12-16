//! NumPy-style n-dimensional arrays in pure Rust.
//!
//! ```
//! use numers::Array;
//!
//! let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
//! let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3])?;
//! let c = &a * 2.0 + &b; // shapes broadcast like in NumPy
//! assert_eq!(c.shape(), &[2, 3]);
//! assert_eq!(c.as_slice(), &[12.0, 24.0, 36.0, 18.0, 30.0, 42.0]);
//! # Ok::<(), numers::Error>(())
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
//! - [`solve`], [`inv`], [`det`], [`cholesky`], [`qr`], [`svd`], [`eigh`], [`lstsq`], [`pinv`] and
//!   the like solve and decompose matrices of `f64`, with [faer](https://docs.rs/faer).
//! - The operators `+ - * / % & | ^ - !` and `+=` etc. take arrays and scalars. They panic if the
//!   shapes do not fit. `/` is only for floats; convert integers with `a.cast::<f64>()`.
//!   A number on the left needs its type: `1.0_f64 - &a`.

mod array;
mod buffer;
mod complex;
pub mod complex_dyn;
mod create;
pub mod create_dyn;
mod decompose;
pub mod decompose_dyn;
mod dtype_rules;
mod dyn_array;
mod element;
mod extra;
pub mod extra_dyn;
mod fft;
mod index;
pub mod index_dyn;
mod linalg;
pub mod linalg_dyn;
mod linalg_extra;
mod manip;
pub mod manip_dyn;
mod math;
pub mod math_dyn;
pub mod nan_dyn;
mod npy;
mod ops;
pub mod ops_dyn;
mod par;
mod print;
mod random;
mod random_dist;
pub mod random_dyn;
mod reduce;
pub mod reductions;
mod shape;
pub mod shape_dyn;
mod sort;
pub mod sort_dyn;
pub mod ufunc;
mod walk;

pub use array::{Array, AsView, Error, MAX_NDIM, Result, View};
pub use buffer::{ALIGN, Export, Storage};
pub use complex::{
    Complex, ComplexFloat, angle, conj, imag, iscomplex, isreal, real, real_if_close, sort_complex,
};
pub use create::{
    Indexing, bartlett, blackman, diag, diag_indices, diag_indices_from, diagflat, hamming,
    hanning, indices, indices_sparse, kaiser, meshgrid, tril, tril_indices, tril_indices_from,
    triu, triu_indices, triu_indices_from, vander,
};
pub use decompose::{
    Lstsq, cholesky, det, eigh, eigvalsh, inv, lstsq, matrix_rank, pinv, qr, slogdet, solve, svd,
    svdvals,
};
pub use dtype_rules::{
    Casting, Operand, can_cast, common_type, min_scalar_type, promote_types, result_type,
};
pub use dyn_array::{DType, DynArray, Item, Order, contiguous_strides};
pub use element::{Bits, Cast, Element, Float, Integer, Number, Reduce};
pub use extra::{
    ConvolveMode, GradientSpacing, HistBins, convolve, corrcoef, correlate, cov, diff, digitize,
    ediff1d, gradient, gradient_axis, histogram_bin_edges, histogram2d, histogramdd, interp,
    intersect1d, isin, lexsort, setdiff1d, setxor1d, trapezoid, union1d, unique_all, unique_counts,
    unique_inverse, unique_values,
};
pub use fft::{
    Norm, fft, fft2, fftfreq, fftn, fftshift, hfft, ifft, ifft2, ifftn, ifftshift, ihfft, irfft,
    irfft2, irfftn, rfft, rfft2, rfftfreq, rfftn,
};
pub use index::bincount;
pub use linalg::{cross, matmul, outer, vdot};
pub use linalg_extra::{
    Eig, EigVals, EinsumOptimize, EinsumPath, EinsumSpec, MatrixNormOrd, cond, eig, eigvals,
    einsum, einsum_path, inv_batched, kron, matrix_norm, matrix_power, matrix_power_neg, matvec,
    multi_dot, parse_subscripts, tensordot, tensordot_axes, tensorinv, tensorsolve, vecdot, vecmat,
    vector_norm,
};
pub use manip::{BitOrder, IndexError, IndexMode, PadMode};
pub use npy::{NpyError, read_npy, write_npy};
pub use ops::*;
pub use print::{FloatMode, PrintOptions, Sign, array_repr, array_str, array2string};
pub use random::{Generator, Pcg64, SeedSequence};
pub use random_dist::MvNormMethod;
pub use reduce::average;
pub use shape::{Slice, broadcast_shapes, concatenate, dstack, hstack, stack, vstack};
pub use sort::{Side, Unique};

/// Support for the Python bindings. Not covered by semantic versioning.
#[doc(hidden)]
pub mod raw {
    pub use crate::complex::{
        all_imag_close_raw, angle_complex_raw, angle_real_raw, conj_raw, iscomplex_raw, isreal_raw,
        sort_complex_rows,
    };
    pub use crate::create::{
        diag_1d_raw, diag_flat_raw, eye_raw, geomspace_f64, indices_raw, linspace_f64,
        logspace_f64, tri_indices_count, tri_indices_fill, tri_raw, tril_raw, vander_raw,
        window_bartlett, window_blackman, window_hamming, window_hanning, window_kaiser,
    };
    pub use crate::decompose::slogdet_checked;
    pub use crate::element::RawBool;
    pub use crate::extra::{
        bins_monotonicity, convolve_raw, correlate_len, correlate_raw, cov_matrix, diff_rows,
        digitize_raw, ediff1d_raw, gradient_rows, histogram_bin_edges_checked, interp_raw,
        intersect1d_raw, isin_raw, lexsort_rows, prepare_periodic_interp, setdiff1d_raw,
        setxor1d_raw, trapezoid_rows, union1d_raw,
    };
    pub use crate::fft::{
        fft_1d_c2c_raw, fft_1d_r2c_raw, fftfreq_raw, fftn_c2c_raw, fftn_r2c_raw, fftshift_raw,
        irfft_1d_c2r_raw, irfft_1d_r2r_raw, irfftn_c2r_raw, irfftn_r2r_raw, rfft_1d_raw,
        rfftfreq_raw, rfftn_raw,
    };
    pub use crate::index::{compress, histogram, nonzero, take};
    pub use crate::linalg::{cross_raw, matmul_raw};
    pub use crate::manip::{
        diagonal_layout, fill_diagonal_raw, fill_repeat, packbits_raw, pad_coord, pad_raw,
        put_along_axis_raw, ravel_multi_index_raw, resize_raw, resolve_index, take_along_axis_raw,
        trim_bounds, unpackbits_raw, unravel_index_raw,
    };
    pub use crate::ops::unwrap_rows;
    pub use crate::reduce::{Extreme, NUMPY_BUFFER, any, arg, extreme, fold, nan_arg, nan_extreme};
    pub use crate::shape::{
        copy_strided_c, copy_strided_f, copy_strided_to, repeat_raw, roll_raw, tile_raw,
    };
    pub use crate::sort::{
        accumulate, accumulate_initial, argpartition_rows, argsort_rows, distinct, distinct_all,
        distinct_counts, lerp, nan_accumulate, nan_quantile_rows, partition_rows, quantile_at,
        quantile_rows, rows, search, sort_rows,
    };
    pub use crate::walk::{
        axis_order, binary, binary2, broadcast_shape, broadcast_strides, lines, ternary, unary,
        unary2,
    };
}
