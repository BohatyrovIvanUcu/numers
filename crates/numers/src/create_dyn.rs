//! NumPy's array creation on [`DynArray`]s of any real type: `full` and its kin, `*_like`,
//! `arange`, `linspace`, `eye`, `tri`, `diag`, `vander`, `meshgrid`, `indices` and the windows.
//!
//! ```
//! use numers::create_dyn::{arange_int, full};
//! use numers::ufunc::Arg;
//! use numers::{DType, Order};
//!
//! let a = full(&[2], Arg::Float(1.5), None, Order::C)?;
//! assert_eq!(a.to_vec::<f64>(), Some(vec![1.5, 1.5]));
//! let r = arange_int(0, 5, 2, DType::I32)?;
//! assert_eq!(r.to_vec::<i32>(), Some(vec![0, 2, 4]));
//! # Ok::<(), numers::Error>(())
//! ```

use crate::DynArray;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::index_dyn::POSITION;
use crate::kernels::create::{
    diag_1d_raw, diag_flat_raw, eye_raw, geomspace_f64, indices_raw, linspace_f64, logspace_f64,
    tri_indices_count, tri_indices_fill, tri_raw, tril_raw, vander_raw, window_bartlett,
    window_blackman, window_hamming, window_hanning, window_kaiser,
};
use crate::kernels::element::{Cast, RawBool};
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::shape_dyn::ravel;
use crate::ufunc::{Arg, alloc_k_order, assign, write_scalar};

macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => return Err(Error::InvalidValue),
        }
    };
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

fn is_real(d: DType) -> bool {
    !matches!(d, DType::C64 | DType::C128 | DType::Opaque { .. })
}

/// `value` as a 0-d array of `dtype`, where NumPy gives a Python number that type without loss or
/// warning: an `int` that fits, a `float` for a float type that holds it. A 0-d array is cast as
/// `astype` does. An error for anything else, which NumPy decides.
pub fn scalar(value: Arg, dtype: DType) -> Result<DynArray> {
    if !is_real(dtype) {
        return Err(Error::InvalidValue);
    }
    let out = DynArray::zeros(dtype, &[], Order::C)?;
    let mut slot = 0u64;
    match value {
        Arg::Array(a) if a.ndim() == 0 => {
            assign(&out, a)?;
            return Ok(out);
        }
        Arg::Array(_) => return Err(Error::ShapeMismatch),
        Arg::Float(v) => {
            let fits = match dtype {
                DType::F64 => true,
                DType::F32 => {
                    let x = v as f32;
                    x.is_normal() || x as f64 == v || v.is_nan()
                }
                _ => false,
            };
            if !fits {
                return Err(Error::InvalidValue);
            }
        }
        Arg::Int(v) => {
            if dtype == DType::Bool || (is_float(dtype) && v.unsigned_abs() > 1 << 53) {
                return Err(Error::InvalidValue);
            }
        }
    }
    write_scalar(value, dtype, &mut slot)?;
    // SAFETY: `out` is a new 0-d array of `dtype`, and `slot` holds one element of it.
    unsafe {
        std::ptr::copy_nonoverlapping((&raw const slot).cast::<u8>(), out.as_ptr(), dtype.size())
    };
    Ok(out)
}

/// Sets every element of `a` to the one of `value`, a 0-d array.
fn fill(a: &DynArray, value: &DynArray) -> Result<()> {
    let strides = [0isize; MAX_NDIM];
    let all = value.view(0, a.shape(), &strides[..a.ndim()])?;
    assign(a, &all)
}

/// A 0-d one of `dtype`.
fn one(dtype: DType) -> Result<DynArray> {
    DynArray::from_vec(vec![RawBool(1)], &[])?.astype(dtype)
}

/// `numpy.full(shape, value, dtype, order)`. Without `dtype`, the type of `value`: int64 for an `int`,
/// float64 for a `float`.
pub fn full(shape: &[usize], value: Arg, dtype: Option<DType>, order: Order) -> Result<DynArray> {
    let dtype = dtype.unwrap_or(match value {
        Arg::Array(a) => a.dtype(),
        Arg::Int(_) => DType::I64,
        Arg::Float(_) => DType::F64,
    });
    let v = scalar(value, dtype)?;
    let out = DynArray::zeros(dtype, shape, order)?;
    fill(&out, &v)?;
    Ok(out)
}

/// `numpy.ones(shape, dtype, order)`.
pub fn ones(shape: &[usize], dtype: DType, order: Order) -> Result<DynArray> {
    let out = DynArray::zeros(dtype, shape, order)?;
    fill(&out, &one(dtype)?)?;
    Ok(out)
}

/// A new array of zeros like `a`, of `dtype` and `shape`, as NumPy's `zeros_like`. `order` `None` is
/// "K": the order of `a`'s axes in memory if the number of axes stays, else C.
pub fn zeros_like(
    a: &DynArray,
    dtype: DType,
    order: Option<Order>,
    shape: &[usize],
) -> Result<DynArray> {
    match order {
        Some(order) => DynArray::zeros(dtype, shape, order),
        None if shape.len() != a.ndim() => DynArray::zeros(dtype, shape, Order::C),
        None => {
            let s = a.element_strides();
            alloc_k_order(dtype, shape, &[&s[..a.ndim()]])
        }
    }
}

/// `numpy.full_like`: [`zeros_like`] filled with `value`, which [`scalar`] gives `dtype`.
pub fn full_like(
    a: &DynArray,
    value: Arg,
    dtype: DType,
    order: Option<Order>,
    shape: &[usize],
) -> Result<DynArray> {
    let v = scalar(value, dtype)?;
    let out = zeros_like(a, dtype, order, shape)?;
    fill(&out, &v)?;
    Ok(out)
}

/// `numpy.ones_like`.
pub fn ones_like(
    a: &DynArray,
    dtype: DType,
    order: Option<Order>,
    shape: &[usize],
) -> Result<DynArray> {
    let out = zeros_like(a, dtype, order, shape)?;
    fill(&out, &one(dtype)?)?;
    Ok(out)
}

/// The longest `arange` made here; NumPy makes longer ones.
const LONGEST: f64 = (1usize << 30) as f64;

/// `numpy.arange(start, stop, step, dtype)` of Python `int`s: each element is computed in int64 and
/// cast to `dtype` as `astype` does. Errors for a zero step and for bool.
pub fn arange_int(start: i64, stop: i64, step: i64, dtype: DType) -> Result<DynArray> {
    if step == 0 || dtype == DType::Bool || !is_real(dtype) {
        return Err(Error::InvalidValue);
    }
    let len = if (step > 0 && start >= stop) || (step < 0 && start <= stop) {
        0
    } else {
        stop.abs_diff(start).div_ceil(step.unsigned_abs()) as usize
    };
    let values: Vec<i64> = (0..len)
        .map(|i| start.wrapping_add((i as i64).wrapping_mul(step)))
        .collect();
    DynArray::from_vec(values, &[len])?.astype(dtype)
}

/// `numpy.arange` with a Python `float` among its bounds, into a float `dtype`: `start + i * step`.
/// Errors for non-finite bounds, a zero step, an integer `dtype` (NumPy's rounding there is its own)
/// and more than 2^30 elements.
pub fn arange_float(start: f64, stop: f64, step: f64, dtype: DType) -> Result<DynArray> {
    if !start.is_finite() || !stop.is_finite() || !step.is_finite() || step == 0.0 {
        return Err(Error::InvalidValue);
    }
    if !is_float(dtype) {
        return Err(Error::InvalidValue);
    }
    let raw = (stop - start) / step;
    let len = if raw <= 0.0 || !raw.is_finite() {
        0
    } else if raw.ceil() > LONGEST {
        return Err(Error::InvalidValue);
    } else {
        raw.ceil() as usize
    };
    let values: Vec<f64> = (0..len).map(|i| start + i as f64 * step).collect();
    DynArray::from_vec(values, &[len])?.astype(dtype)
}

/// `values` as a 1-d array of `dtype`: integers through int64, rounded down first if `floor`.
fn from_f64(values: Vec<f64>, dtype: DType, floor: bool) -> Result<DynArray> {
    let n = values.len();
    match dtype {
        DType::Bool => {
            let b: Vec<RawBool> = values.iter().map(|&v| RawBool::from(v != 0.0)).collect();
            DynArray::from_vec(b, &[n])
        }
        DType::F32 | DType::F64 => DynArray::from_vec(values, &[n])?.astype(dtype),
        _ if is_real(dtype) => {
            let ints: Vec<i64> = values
                .iter()
                .map(|&v| if floor { v.floor() } else { v } as i64)
                .collect();
            DynArray::from_vec(ints, &[n])?.astype(dtype)
        }
        _ => Err(Error::InvalidValue),
    }
}

/// `numpy.linspace(start, stop, num, endpoint, retstep=True, dtype)`: the values and the step. Integer
/// types get the values rounded down. Errors for non-finite bounds.
pub fn linspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    dtype: DType,
) -> Result<(DynArray, f64)> {
    if !start.is_finite() || !stop.is_finite() {
        return Err(Error::InvalidValue);
    }
    let mut buf = vec![0.0; num];
    let step = linspace_f64(start, stop, num, endpoint, &mut buf);
    Ok((from_f64(buf, dtype, true)?, step))
}

/// `numpy.logspace(start, stop, num, endpoint, base, dtype)`. Errors for non-finite arguments.
pub fn logspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    base: f64,
    dtype: DType,
) -> Result<DynArray> {
    if !start.is_finite() || !stop.is_finite() || !base.is_finite() {
        return Err(Error::InvalidValue);
    }
    let mut buf = vec![0.0; num];
    logspace_f64(start, stop, num, endpoint, base, &mut buf);
    from_f64(buf, dtype, false)
}

/// `numpy.geomspace(start, stop, num, endpoint, dtype)`.
pub fn geomspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    dtype: DType,
) -> Result<DynArray> {
    let mut buf = vec![0.0; num];
    geomspace_f64(start, stop, num, endpoint, &mut buf)?;
    from_f64(buf, dtype, false)
}

/// `numpy.eye(n, m, k, dtype, order)`.
pub fn eye(n: usize, m: usize, k: isize, dtype: DType, order: Order) -> Result<DynArray> {
    let out = DynArray::zeros(dtype, &[n, m], order)?;
    if out.is_empty() {
        return Ok(out);
    }
    let so = out.element_strides();
    with_real!(dtype, T => {
        let one: T = Cast::<T>::cast(RawBool(1));
        // SAFETY: `out` is a new n x m array of `T` with these strides.
        unsafe { eye_raw(n, m, k, (out.as_ptr().cast::<T>(), &so[..2]), one) };
    });
    Ok(out)
}

/// `numpy.tri(n, m, k, dtype)`.
pub fn tri(n: usize, m: usize, k: isize, dtype: DType) -> Result<DynArray> {
    let out = DynArray::zeros(dtype, &[n, m], Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let so = out.element_strides();
    with_real!(dtype, T => {
        let one: T = Cast::<T>::cast(RawBool(1));
        // SAFETY: as in `eye`.
        unsafe { tri_raw(n, m, k, (out.as_ptr().cast::<T>(), &so[..2]), T::default(), one) };
    });
    Ok(out)
}

/// `numpy.tril(a, k)`, or `numpy.triu` if `upper`: a 1-d array is a row repeated into a square.
pub fn tril(a: &DynArray, k: isize, upper: bool) -> Result<DynArray> {
    let shape = a.shape();
    let out_shape = match *shape {
        [] => return Err(Error::ShapeMismatch),
        [n] => vec![n, n],
        _ => shape.to_vec(),
    };
    let out = DynArray::zeros(a.dtype(), &out_shape, Order::C)?;
    let (sa, so) = (a.element_strides(), out.element_strides());
    with_real!(a.dtype(), T => {
        // SAFETY: `a` was checked when made; `out` is new, of the shape `tril_raw` writes.
        unsafe {
            tril_raw(
                shape,
                (a.as_ptr().cast_const().cast::<T>(), &sa[..shape.len()]),
                (out.as_ptr().cast::<T>(), &so[..out_shape.len()]),
                k,
                upper,
                T::default(),
            )
        };
    });
    Ok(out)
}

/// `numpy.diag(v, k)`: a square array with `v` on its `k`-th diagonal for a 1-d `v`, the read-only view
/// of that diagonal for a 2-d one.
pub fn diag(v: &DynArray, k: isize) -> Result<DynArray> {
    match *v.shape() {
        [len] => {
            let n = len
                .checked_add(k.unsigned_abs())
                .ok_or(Error::InvalidValue)?;
            let out = DynArray::zeros(v.dtype(), &[n, n], Order::C)?;
            if n == 0 {
                return Ok(out);
            }
            let (sv, so) = (v.element_strides(), out.element_strides());
            with_real!(v.dtype(), T => {
                // SAFETY: `v` has `len` elements; `out` is a new n x n array.
                unsafe {
                    diag_1d_raw(len, (v.as_ptr().cast_const().cast::<T>(), sv[0]), k, (out.as_ptr().cast::<T>(), &so[..2]))
                };
            });
            Ok(out)
        }
        [_, _] => crate::linalg_dyn::diagonal(v, k, 0, 1),
        _ => Err(Error::ShapeMismatch),
    }
}

/// `numpy.diagflat(v, k)`: the elements of `v` in row-major order on the `k`-th diagonal.
pub fn diagflat(v: &DynArray, k: isize) -> Result<DynArray> {
    let n = v
        .len()
        .checked_add(k.unsigned_abs())
        .ok_or(Error::InvalidValue)?;
    let out = DynArray::zeros(v.dtype(), &[n, n], Order::C)?;
    if n == 0 {
        return Ok(out);
    }
    let (sv, so) = (v.element_strides(), out.element_strides());
    with_real!(v.dtype(), T => {
        // SAFETY: `v` was checked when made; `out` is a new n x n array.
        unsafe {
            diag_flat_raw(v.shape(), (v.as_ptr().cast_const().cast::<T>(), &sv[..v.ndim()]), k, (out.as_ptr().cast::<T>(), &so[..2]))
        };
    });
    Ok(out)
}

/// `numpy.vander(x, n, increasing)` of a 1-d `x`: float64 for floats, `intp` for the rest.
pub fn vander(x: &DynArray, n: Option<usize>, increasing: bool) -> Result<DynArray> {
    let &[len] = x.shape() else {
        return Err(Error::ShapeMismatch);
    };
    let cols = n.unwrap_or(len);
    let dtype = if is_float(x.dtype()) {
        DType::F64
    } else {
        POSITION
    };
    let x = x.astype(dtype)?;
    let out = DynArray::zeros(dtype, &[len, cols], Order::C)?;
    let (sx, so) = (x.element_strides(), out.element_strides());
    macro_rules! run {
        ($t:ty, $one:expr) => {
            // SAFETY: `x` has `len` elements of `$t`; `out` is a new len x cols array of them.
            unsafe {
                vander_raw(
                    len,
                    cols,
                    (x.as_ptr().cast_const().cast::<$t>(), sx[0]),
                    (out.as_ptr().cast::<$t>(), &so[..2]),
                    $one,
                    increasing,
                )
            }
        };
    }
    match dtype {
        DType::F64 => run!(f64, 1.0),
        DType::I32 => run!(i32, 1),
        _ => run!(i64, 1),
    }
    Ok(out)
}

/// `numpy.meshgrid(*xs, indexing, sparse=False, copy=True)`: each input flattened and repeated along
/// the other axes, into new arrays. `xy` swaps the first two axes, as `indexing="xy"`. The inputs
/// must have one type.
pub fn meshgrid(xs: &[&DynArray], xy: bool) -> Result<Vec<DynArray>> {
    let ndim = xs.len();
    if ndim > MAX_NDIM || xs.iter().any(|x| x.dtype() != xs[0].dtype()) {
        return Err(Error::InvalidValue);
    }
    let flat: Vec<DynArray> = xs
        .iter()
        .map(|x| ravel(x, Order::C))
        .collect::<Result<_>>()?;
    let mut shape: Vec<usize> = flat.iter().map(|x| x.len()).collect();
    if xy && ndim > 1 {
        shape.swap(0, 1);
    }
    flat.iter()
        .enumerate()
        .map(|(i, x)| {
            let axis = if xy && ndim > 1 && i < 2 { 1 - i } else { i };
            let mut strides = [0isize; MAX_NDIM];
            strides[axis] = x.strides()[0];
            Ok(x.view(0, &shape, &strides[..ndim])?.copy(Order::C))
        })
        .collect()
}

/// `numpy.indices(dims, dtype)`: for each axis, the index along it of every element.
pub fn indices(dims: &[usize], dtype: DType) -> Result<DynArray> {
    let ndim = dims.len();
    if ndim + 1 > MAX_NDIM {
        return Err(Error::TooManyDims(ndim + 1));
    }
    let mut shape = vec![ndim];
    shape.extend_from_slice(dims);
    let out = DynArray::zeros(DType::I64, &shape, Order::C)?;
    if ndim > 0 && !dims.contains(&0) {
        let plane: usize = dims.iter().product();
        let so = out.element_strides();
        let base = out.as_ptr().cast::<i64>();
        for axis in 0..ndim {
            // SAFETY: plane `axis` of the new C-ordered `out` has `dims` and these strides.
            unsafe {
                indices_raw(dims, axis, (base.add(axis * plane), &so[1..=ndim]), |i| {
                    i as i64
                })
            };
        }
    }
    out.astype(dtype)
}

/// `numpy.indices(dims, dtype, sparse=True)`: one array per axis, of length 1 along the others.
pub fn indices_sparse(dims: &[usize], dtype: DType) -> Result<Vec<DynArray>> {
    let ndim = dims.len();
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    (0..ndim)
        .map(|axis| {
            let mut shape = vec![1; ndim];
            shape[axis] = dims[axis];
            DynArray::from_vec((0..dims[axis] as i64).collect::<Vec<_>>(), &shape)?.astype(dtype)
        })
        .collect()
}

/// `numpy.tril_indices(n, k, m)`, or `numpy.triu_indices` if `upper`: rows and columns, as `intp`.
pub fn tri_indices(n: usize, m: usize, k: isize, upper: bool) -> Result<(DynArray, DynArray)> {
    let count = tri_indices_count(n, m, k, upper);
    let (mut rows, mut cols) = (vec![0i64; count], vec![0i64; count]);
    if count > 0 {
        // SAFETY: both hold the `count` indices that `tri_indices_fill` writes.
        unsafe {
            tri_indices_fill(n, m, k, upper, rows.as_mut_ptr(), cols.as_mut_ptr(), |i| {
                i as i64
            })
        };
    }
    Ok((
        DynArray::from_vec(rows, &[count])?.astype(POSITION)?,
        DynArray::from_vec(cols, &[count])?.astype(POSITION)?,
    ))
}

/// `numpy.diag_indices(n, ndim)`: `ndim` arrays `0..n` of `intp`.
pub fn diag_indices(n: usize, ndim: usize) -> Result<Vec<DynArray>> {
    if ndim == 0 {
        return Err(Error::InvalidValue);
    }
    (0..ndim)
        .map(|_| DynArray::from_vec((0..n as i64).collect::<Vec<_>>(), &[n])?.astype(POSITION))
        .collect()
}

/// The window functions of NumPy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Window {
    Bartlett,
    Blackman,
    Hamming,
    Hanning,
    /// With its `beta`.
    Kaiser(f64),
}

/// `numpy.bartlett(m)` and the others: `m` float64s.
pub fn window(w: Window, m: usize) -> Result<DynArray> {
    let mut out = vec![0.0; m];
    match w {
        Window::Bartlett => window_bartlett(m, &mut out),
        Window::Blackman => window_blackman(m, &mut out),
        Window::Hamming => window_hamming(m, &mut out),
        Window::Hanning => window_hanning(m, &mut out),
        Window::Kaiser(beta) => window_kaiser(m, beta, &mut out),
    }
    DynArray::from_vec(out, &[m])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalars_settle_as_numpy() {
        assert!(scalar(Arg::Int(300), DType::I8).is_err());
        assert!(scalar(Arg::Int(-1), DType::U8).is_err());
        assert!(scalar(Arg::Int(1), DType::Bool).is_err());
        assert!(scalar(Arg::Float(1.5), DType::I64).is_err());
        assert!(scalar(Arg::Float(1e300), DType::F32).is_err());
        let s = scalar(Arg::Int(7), DType::U16).unwrap();
        assert_eq!(s.to_vec::<u16>(), Some(vec![7]));
        let f = full(&[2, 2], Arg::Int(3), Some(DType::F32), Order::F).unwrap();
        assert!(f.is_f_contiguous());
        assert_eq!(f.to_vec::<f32>(), Some(vec![3.0; 4]));
        let b = DynArray::from_vec(vec![RawBool(1)], &[]).unwrap();
        let o = full(&[3], Arg::Array(&b), None, Order::C).unwrap();
        assert_eq!(o.dtype(), DType::Bool);
    }

    #[test]
    fn likes_keep_layout() {
        let a = DynArray::zeros(DType::I32, &[2, 3], Order::F).unwrap();
        let z = ones_like(&a, DType::F64, None, &[2, 3]).unwrap();
        assert!(z.is_f_contiguous() && !z.is_c_contiguous());
        assert_eq!(z.to_vec::<f64>(), Some(vec![1.0; 6]));
        let c = zeros_like(&a, DType::U8, None, &[6]).unwrap();
        assert_eq!(c.shape(), &[6]);
        let t = full_like(&a.t(), Arg::Float(2.5), DType::F64, Some(Order::C), &[3, 2]).unwrap();
        assert!(t.is_c_contiguous());
    }

    #[test]
    fn ranges() {
        assert_eq!(
            arange_int(5, 0, -2, DType::I64).unwrap().to_vec::<i64>(),
            Some(vec![5, 3, 1])
        );
        assert!(arange_int(0, 3, 1, DType::Bool).is_err());
        assert_eq!(
            arange_float(0.0, 1.0, 0.25, DType::F64)
                .unwrap()
                .to_vec::<f64>(),
            Some(vec![0.0, 0.25, 0.5, 0.75])
        );
        assert!(arange_float(0.0, 1.0, 0.5, DType::I32).is_err());
        let (l, step) = linspace(0.0, 1.0, 5, true, DType::F64).unwrap();
        assert_eq!(step, 0.25);
        assert_eq!(l.to_vec::<f64>(), Some(vec![0.0, 0.25, 0.5, 0.75, 1.0]));
        let (i, _) = linspace(-1.0, 1.0, 5, true, DType::I32).unwrap();
        assert_eq!(i.to_vec::<i32>(), Some(vec![-1, -1, 0, 0, 1])); // rounded down
        let g = logspace(0.0, 2.0, 3, true, 10.0, DType::F64).unwrap();
        assert_eq!(g.to_vec::<f64>(), Some(vec![1.0, 10.0, 100.0]));
        assert!(geomspace(0.0, 1.0, 3, true, DType::F64).is_err());
    }

    #[test]
    fn matrices() {
        let e = eye(2, 3, 1, DType::I32, Order::C).unwrap();
        assert_eq!(e.to_vec::<i32>(), Some(vec![0, 1, 0, 0, 0, 1]));
        let t = tri(2, 2, 0, DType::Bool).unwrap();
        assert_eq!(
            t.to_vec::<RawBool>()
                .unwrap()
                .iter()
                .filter(|b| b.0 != 0)
                .count(),
            3
        );
        let a = DynArray::from_vec((1..=4).collect::<Vec<i64>>(), &[2, 2]).unwrap();
        assert_eq!(
            tril(&a, 0, true).unwrap().to_vec::<i64>(),
            Some(vec![1, 2, 0, 4])
        );
        let v = DynArray::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
        assert_eq!(
            tril(&v, 0, false).unwrap().to_vec::<f64>(),
            Some(vec![1.0, 0.0, 1.0, 2.0])
        );
        assert_eq!(diag(&v, 1).unwrap().shape(), &[3, 3]);
        let d = diag(&a, 0).unwrap();
        assert!(!d.is_writeable());
        assert_eq!(d.to_vec::<i64>(), Some(vec![1, 4]));
        assert_eq!(diagflat(&a, 0).unwrap().shape(), &[4, 4]);
        let x = DynArray::from_vec(vec![2i32, 3], &[2]).unwrap();
        let w = vander(&x, None, false).unwrap();
        assert_eq!(w.dtype(), POSITION);
        assert_eq!(w.to_vec::<i64>(), Some(vec![2, 1, 3, 1]));
    }

    #[test]
    fn grids_and_indices() {
        let x = DynArray::from_vec(vec![1i64, 2, 3], &[3]).unwrap();
        let y = DynArray::from_vec(vec![4i64, 5], &[2]).unwrap();
        let g = meshgrid(&[&x, &y], true).unwrap();
        assert_eq!(g[0].shape(), &[2, 3]);
        assert_eq!(g[0].to_vec::<i64>(), Some(vec![1, 2, 3, 1, 2, 3]));
        assert_eq!(g[1].to_vec::<i64>(), Some(vec![4, 4, 4, 5, 5, 5]));
        let ij = meshgrid(&[&x, &y], false).unwrap();
        assert_eq!(ij[0].shape(), &[3, 2]);
        let i = indices(&[2, 2], DType::I32).unwrap();
        assert_eq!(i.to_vec::<i32>(), Some(vec![0, 0, 1, 1, 0, 1, 0, 1]));
        let s = indices_sparse(&[2, 3], DType::I64).unwrap();
        assert_eq!(s[1].shape(), &[1, 3]);
        let (r, c) = tri_indices(2, 2, 0, false).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(c.dtype(), POSITION);
        assert_eq!(diag_indices(3, 2).unwrap().len(), 2);
        assert_eq!(
            window(Window::Hanning, 3).unwrap().to_vec::<f64>(),
            Some(vec![0.0, 1.0, 0.0])
        );
    }
}
