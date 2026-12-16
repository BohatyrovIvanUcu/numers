//! NumPy's NaN-skipping reductions and their kin on [`DynArray`]s: `nansum` ... `nanstd`, `ptp`,
//! `nanargmin`/`nanargmax`, `average`, `nancumsum`/`nancumprod`, `cumulative_sum`/`cumulative_prod`,
//! `nanmedian` and `nanquantile`.
//!
//! Each returns, next to its result, whether NumPy would have warned or failed where numers does
//! not say so itself (a slice of NaNs only, nothing left after `ddof`); then the caller asks NumPy.
//!
//! ```
//! use numers::DynArray;
//! use numers::nan_dyn::{NanOp, nan_reduce};
//!
//! let a = DynArray::from_vec(vec![1.0f64, f64::NAN, 3.0], &[3])?;
//! let (s, ok) = nan_reduce(&a, NanOp::Sum, &[true], false, 0)?;
//! assert!(ok && s.to_vec::<f64>() == Some(vec![4.0]));
//! # Ok::<(), numers::Error>(())
//! ```

use std::cell::Cell;

use crate::DynArray;
use crate::dtype::DType;
use crate::dtype::promote_types;
use crate::error::{Error, Result};
use crate::index_dyn::POSITION;
use crate::kernels::element::{Cast, Element, Float, Number, RawBool, Reduce};
use crate::kernels::reduce::{
    Extreme, NUMPY_BUFFER, extreme, fold, nan_arg as nan_arg_raw, nan_extreme,
};
use crate::kernels::sort::{
    accumulate, accumulate_initial, lerp, nan_accumulate, nan_quantile_rows, quantile_at,
};
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::shape_dyn::{memory_order, ravel};
use crate::sort_dyn::sum_dtype;
use crate::ufunc::alloc_k_order;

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

macro_rules! with_number {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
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

/// What [`nan_reduce`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanOp {
    Sum,
    Prod,
    Min,
    Max,
    Mean,
    Var,
    Std,
    /// `numpy.ptp`, which does not skip NaN.
    Ptp,
}

/// Strides in elements, zero along axes of length 1.
fn strides_of(a: &DynArray) -> [isize; MAX_NDIM] {
    let mut s = a.element_strides_buf();
    for (i, &n) in a.shape().iter().enumerate() {
        if n == 1 {
            s[i] = 0;
        }
    }
    s
}

/// The result of a reduction over the `lost` axes of `a`: a new array of `dtype`, laid out as
/// `a`'s kept axes, and its strides in elements along each axis of `a` (zero for lost ones).
fn reduced(
    a: &DynArray,
    lost: &[bool],
    keepdims: bool,
    dtype: DType,
) -> Result<(DynArray, [isize; MAX_NDIM], usize)> {
    let (shape, strides) = (a.shape(), strides_of(a));
    let (mut left, mut left_strides) = (Vec::new(), Vec::new());
    let mut count = 1;
    for i in 0..a.ndim() {
        if lost[i] {
            count *= shape[i];
            if keepdims {
                left.push(1);
                left_strides.push(0);
            }
        } else {
            left.push(shape[i]);
            left_strides.push(strides[i]);
        }
    }
    let out = if left.is_empty() {
        DynArray::zeros(dtype, &[], Order::C)?
    } else {
        alloc_k_order(dtype, &left, &[&left_strides])?
    };
    let (so, mut steps, mut from) = (out.element_strides(), [0isize; MAX_NDIM], 0);
    for i in 0..a.ndim() {
        if !lost[i] {
            steps[i] = so[from];
        }
        from += (!lost[i] || keepdims) as usize;
    }
    Ok((out, steps, count))
}

/// `numpy.nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar` and `nanstd` of floats over the `lost`
/// axes, and `numpy.ptp` of numbers. Errors for other types, 0-d arrays and empty extremes or means.
/// The flag is false where NumPy warns: an all-NaN slice, too few elements for `ddof`, a `ptp` that
/// overflows.
pub fn nan_reduce(
    a: &DynArray,
    what: NanOp,
    lost: &[bool],
    keepdims: bool,
    ddof: i64,
) -> Result<(DynArray, bool)> {
    let dtype = a.dtype();
    let ptp = what == NanOp::Ptp;
    if a.ndim() == 0 || lost.len() != a.ndim() || dtype == DType::Bool && ptp {
        return Err(Error::InvalidValue);
    }
    if !is_float(dtype) && !ptp {
        return Err(Error::InvalidValue);
    }
    let (out, steps, count) = reduced(a, lost, keepdims, dtype)?;
    if count == 0 && !matches!(what, NanOp::Sum | NanOp::Prod) {
        return Err(Error::InvalidValue);
    }
    let (shape, strides, n) = (a.shape(), strides_of(a), a.ndim());
    let results = out.len();
    macro_rules! io {
        ($t:ty) => {
            (
                (a.as_ptr().cast_const().cast::<$t>(), &strides[..n]),
                (out.as_ptr().cast::<$t>(), &steps[..n]),
            )
        };
    }
    // SAFETY: `a` holds the type; `out` is new, holds `results` of it, at `steps` from `a`'s
    // indices.
    let ok = unsafe {
        match (ptp, dtype) {
            (false, DType::F32) => {
                let (i, o) = io!(f32);
                run_nan_float::<f32>(what, shape, i, o, results, ddof)
            }
            (false, DType::F64) => {
                let (i, o) = io!(f64);
                run_nan_float::<f64>(what, shape, i, o, results, ddof)
            }
            (true, d) => with_number!(d, T => {
                let (i, o) = io!(T);
                run_ptp::<T>(shape, i, o, results)
            }),
            _ => return Err(Error::InvalidValue),
        }
    };
    Ok((out, ok))
}

unsafe fn run_ptp<T: Number + Reduce>(
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    results: usize,
) -> bool {
    unsafe {
        let start_max = Extreme::Largest.start::<T>();
        let start_min = Extreme::Smallest.start::<T>();
        for i in 0..results {
            out.0.add(i).write(start_max);
        }
        let mut mins = vec![start_min; results];
        extreme(shape, a, out, Extreme::Largest);
        extreme(shape, a, (mins.as_mut_ptr(), out.1), Extreme::Smallest);
        // Max and min raise "invalid" for every NaN, where NumPy says nothing, so the flags are of
        // no use. NumPy warns only when the subtraction overflows or is inf - inf: leave those to it.
        let infinite = |x: T| !x.is_nan() && x.subtract(x).is_nan();
        let mut clean = true;
        for (i, &lo) in mins.iter().enumerate() {
            let hi = *out.0.add(i);
            let range = hi.subtract(lo);
            if !hi.is_nan()
                && !lo.is_nan()
                && (range.is_nan() || infinite(range) && !infinite(hi) && !infinite(lo))
            {
                clean = false;
            }
            out.0.add(i).write(range);
        }
        clean
    }
}

/// The float loops of [`nan_reduce`]; integers never get here.
unsafe fn run_nan_float<T: Float + Reduce>(
    what: NanOp,
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    results: usize,
    ddof: i64,
) -> bool {
    const ALL: usize = usize::MAX;
    let zeros = [0isize; MAX_NDIM];
    let dummy = (std::ptr::from_ref(&()), &zeros[..shape.len()]);
    let from_f64 = |x: f64| -> T { T::from_f64(x) };
    let to_f64 = |x: T| -> f64 { Cast::<f64>::cast(x) };
    unsafe {
        match what {
            NanOp::Sum => {
                let zero = T::default();
                for i in 0..results {
                    out.0.add(i).write(zero);
                }
                fold::<8, T, (), T>(
                    shape,
                    a,
                    dummy,
                    out,
                    |x, _| if x.is_nan() { zero } else { x },
                    T::add,
                    ALL,
                    NUMPY_BUFFER,
                );
                true
            }
            NanOp::Prod => {
                let one = from_f64(1.0);
                for i in 0..results {
                    out.0.add(i).write(one);
                }
                fold::<1, T, (), T>(
                    shape,
                    a,
                    dummy,
                    out,
                    |x, _| if x.is_nan() { one } else { x },
                    T::multiply,
                    ALL,
                    NUMPY_BUFFER,
                );
                true
            }
            NanOp::Min | NanOp::Max => {
                let ex = if what == NanOp::Max {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                let start = ex.nan_start::<T>();
                for i in 0..results {
                    out.0.add(i).write(start);
                }
                nan_extreme(shape, a, out, ex);
                !(0..results).any(|i| (*out.0.add(i)).is_nan())
            }
            NanOp::Mean | NanOp::Var | NanOp::Std => {
                let mut parts = vec![(T::default(), 0usize); results];
                fold::<8, T, (), (T, usize)>(
                    shape,
                    a,
                    dummy,
                    (parts.as_mut_ptr(), out.1),
                    |x, _| {
                        if x.is_nan() {
                            (T::default(), 0)
                        } else {
                            (x, 1)
                        }
                    },
                    |(s1, c1), (s2, c2)| (s1.add(s2), c1 + c2),
                    ALL,
                    NUMPY_BUFFER,
                );
                if what == NanOp::Mean {
                    if parts.iter().any(|&(_, c)| c == 0) {
                        return false;
                    }
                    for (i, &(sum, count)) in parts.iter().enumerate() {
                        out.0.add(i).write(from_f64(to_f64(sum) / count as f64));
                    }
                    return true;
                }
                if parts.iter().any(|&(_, c)| c == 0 || c as i64 <= ddof) {
                    return false;
                }
                let means: Vec<T> = parts
                    .iter()
                    .map(|&(sum, count)| from_f64(to_f64(sum) / count as f64))
                    .collect();
                let zero = T::default();
                for i in 0..results {
                    out.0.add(i).write(zero);
                }
                fold::<8, T, T, T>(
                    shape,
                    a,
                    (means.as_ptr(), out.1),
                    out,
                    |x, mean| {
                        if x.is_nan() {
                            zero
                        } else {
                            let d = x.subtract(mean);
                            d.multiply(d)
                        }
                    },
                    T::add,
                    ALL,
                    ALL,
                );
                for (i, &(_, count)) in parts.iter().enumerate() {
                    let var = to_f64(*out.0.add(i)) / (count as i64 - ddof) as f64;
                    let var = from_f64(var);
                    let val = if what == NanOp::Std { var.sqrt() } else { var };
                    out.0.add(i).write(val);
                }
                true
            }
            NanOp::Ptp => unreachable!(),
        }
    }
}

/// `numpy.nanargmin` (or `nanargmax`) along `axis`, of the flattened array for `None`. The flag is
/// false for a slice of NaNs only, where NumPy raises.
pub fn nan_arg(
    a: &DynArray,
    axis: Option<usize>,
    keepdims: bool,
    what: Extreme,
) -> Result<(DynArray, bool)> {
    let orig_ndim = a.ndim();
    let (a, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) if ax < a.ndim() => (a.clone(), ax),
        Some(_) => return Err(Error::InvalidValue),
    };
    let shape = a.shape();
    if shape[ax] == 0 {
        return Err(Error::InvalidValue);
    }
    let left: Vec<usize> = if axis.is_none() {
        if keepdims { vec![1; orig_ndim] } else { vec![] }
    } else {
        (0..shape.len())
            .filter_map(|i| {
                if i == ax {
                    keepdims.then_some(1)
                } else {
                    Some(shape[i])
                }
            })
            .collect()
    };
    let out = DynArray::zeros(POSITION, &left, Order::C)?;
    let mut so = out.element_strides();
    let out_strides: Vec<isize> = if axis.is_none() {
        vec![0]
    } else if keepdims {
        so[ax] = 0;
        so[..shape.len()].to_vec()
    } else {
        let mut s = so[..left.len()].to_vec();
        s.insert(ax, 0);
        s
    };
    let sa = a.element_strides();
    let ok = with_real!(a.dtype(), T => {
        // SAFETY: `a` holds `T`s; `out` is new and holds a position for each index `out_strides` reach.
        unsafe {
            nan_arg_raw::<T>(
                shape,
                ax,
                (a.as_ptr().cast_const().cast(), &sa[..shape.len()]),
                (out.as_ptr().cast::<usize>(), &out_strides),
                what,
            )
        }
    });
    Ok((out, ok))
}

/// The float type of `average` for `a` alone: its own float type, or float64.
pub fn average_dtype(a: DType) -> DType {
    if is_float(a) { a } else { DType::F64 }
}

/// The `sum_of_weights` of an unweighted `numpy.average(a, axis, returned=True)`: the number of
/// elements averaged, in the shape of the average.
pub fn average_count(a: &DynArray, lost: &[bool], keepdims: bool) -> Result<DynArray> {
    let (out, _, count) = reduced(a, lost, keepdims, average_dtype(a.dtype()))?;
    let out = out.copy(Order::C);
    let value = DynArray::from_vec(vec![count as f64], &[])?.astype(out.dtype())?;
    let zeros = [0isize; MAX_NDIM];
    crate::ufunc::assign(&out, &value.view(0, out.shape(), &zeros[..out.ndim()])?)?;
    Ok(out)
}

/// `numpy.average(a, axis, weights, returned=True)` over the `lost` axes: the average and the sum of
/// the weights. `weights` has `a`'s shape, or is 1-d along the one lost axis. Errors for a zero sum of
/// weights, where NumPy raises.
pub fn average_weighted(
    a: &DynArray,
    w: &DynArray,
    lost: &[bool],
    keepdims: bool,
) -> Result<(DynArray, DynArray)> {
    let (shape, ndim) = (a.shape(), a.ndim());
    if lost.len() != ndim {
        return Err(Error::InvalidValue);
    }
    let dtype = match promote_types(a.dtype(), w.dtype())? {
        DType::F32 => DType::F32,
        d if d.size() > 8 || matches!(d, DType::Opaque { .. }) => return Err(Error::InvalidValue),
        _ => DType::F64,
    };
    let (x, w) = (a.astype(dtype)?, w.astype(dtype)?);
    let mut sw = [0isize; MAX_NDIM];
    if w.shape() == shape {
        sw = strides_of(&w);
    } else {
        let axes: Vec<usize> = (0..ndim).filter(|&i| lost[i]).collect();
        let (&[ax], &[len]) = (axes.as_slice(), w.shape()) else {
            return Err(Error::ShapeMismatch);
        };
        if len != shape[ax] {
            return Err(Error::ShapeMismatch);
        }
        sw[ax] = if len == 1 { 0 } else { w.element_strides()[0] };
    }
    let (avg, steps, count) = reduced(a, lost, keepdims, dtype)?;
    if count == 0 {
        return Err(Error::InvalidValue);
    }
    let den = avg.copy(Order::C).view(0, avg.shape(), avg.strides())?; // same layout as avg
    let den = if avg.is_c_contiguous() {
        den
    } else {
        reduced(a, lost, keepdims, dtype)?.0
    };
    let sx = strides_of(&x);
    let results = avg.len();
    let mut zero_den = false;
    macro_rules! run {
        ($r:ty) => {{
            let num = avg.as_ptr().cast::<$r>();
            let d = den.as_ptr().cast::<$r>();
            let zeros = [0isize; MAX_NDIM];
            // SAFETY: `x` and `w` hold `$r`s; `avg` and `den` are new, of one layout, at `steps`.
            unsafe {
                for i in 0..results {
                    num.add(i).write(0.0);
                    d.add(i).write(0.0);
                }
                fold::<8, $r, $r, $r>(
                    shape,
                    (x.as_ptr().cast_const().cast(), &sx[..ndim]),
                    (w.as_ptr().cast_const().cast(), &sw[..ndim]),
                    (num, &steps[..ndim]),
                    |p, q| p * q,
                    |p, q| p + q,
                    usize::MAX,
                    NUMPY_BUFFER,
                );
                fold::<8, $r, (), $r>(
                    shape,
                    (w.as_ptr().cast_const().cast(), &sw[..ndim]),
                    (std::ptr::from_ref(&()), &zeros[..ndim]),
                    (d, &steps[..ndim]),
                    |q, _| q,
                    |p, q| p + q,
                    usize::MAX,
                    NUMPY_BUFFER,
                );
                for i in 0..results {
                    let v = *d.add(i);
                    if v == 0.0 {
                        zero_den = true;
                        break;
                    }
                    *num.add(i) /= v;
                }
            }
        }};
    }
    if dtype == DType::F32 {
        run!(f32);
    } else {
        run!(f64);
    }
    if zero_den {
        return Err(Error::InvalidValue);
    }
    Ok((avg, den.copy(Order::C)))
}

/// `numpy.nancumsum` (or `nancumprod`) of floats along `axis`, of the flattened array for `None`.
pub fn nan_cumulate(a: &DynArray, axis: Option<usize>, multiply: bool) -> Result<DynArray> {
    let (a, axis) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) if ax < a.ndim() => (a.clone(), ax),
        Some(_) => return Err(Error::InvalidValue),
    };
    let (sa, n) = (a.element_strides(), a.ndim());
    let out = alloc_k_order(a.dtype(), a.shape(), &[&sa[..n]])?;
    let so = out.element_strides();
    macro_rules! run {
        ($t:ty) => {{
            let input = (a.as_ptr().cast_const().cast::<$t>(), &sa[..n]);
            let output = (out.as_ptr().cast::<$t>(), &so[..n]);
            // SAFETY: `a` holds `$t`s; `out` is new and of its shape.
            unsafe {
                if multiply {
                    nan_accumulate::<$t>(a.shape(), axis, input, output, 1.0, |x, y| x * y)
                } else {
                    nan_accumulate::<$t>(a.shape(), axis, input, output, 0.0, |x, y| x + y)
                }
            }
        }};
    }
    match a.dtype() {
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        _ => return Err(Error::InvalidValue),
    }
    Ok(out)
}

/// `numpy.cumulative_sum` (or `cumulative_prod`) along `axis`, in the type of `sum`, with the
/// initial value first if `include_initial`.
pub fn cumulative(
    a: &DynArray,
    axis: usize,
    multiply: bool,
    include_initial: bool,
) -> Result<DynArray> {
    if axis >= a.ndim() {
        return Err(Error::InvalidValue);
    }
    let shape = a.shape();
    let (sa, n) = (a.element_strides(), a.ndim());
    let mut out_shape = shape.to_vec();
    if include_initial {
        out_shape[axis] += 1;
    }
    let out = alloc_k_order(sum_dtype(a.dtype())?, &out_shape, &[&sa[..n]])?;
    let so = out.element_strides();
    with_real!(a.dtype(), T => {
        type Sum = <T as Reduce>::Sum;
        let input = (a.as_ptr().cast_const().cast::<T>(), &sa[..n]);
        let output = (out.as_ptr().cast::<Sum>(), &so[..n]);
        // SAFETY: `a` holds `T`s; `out` is new, of `T`'s sum type and the shape these write.
        unsafe {
            match (include_initial, multiply) {
                (false, false) => accumulate::<T, Sum>(shape, axis, input, output, Sum::add),
                (false, true) => accumulate::<T, Sum>(shape, axis, input, output, Sum::multiply),
                (true, false) => {
                    accumulate_initial::<T, Sum>(shape, axis, input, output, Sum::default(), Sum::add)
                }
                (true, true) => {
                    accumulate_initial::<T, Sum>(shape, axis, input, output, T::ONE, Sum::multiply)
                }
            }
        }
    });
    Ok(out)
}

/// Runs `f` on the sorted non-NaN elements of each row along `axis` (the flattened array for
/// `None`), into a new array of `dtype` with `front` axes first. False if NumPy would warn.
#[allow(clippy::too_many_arguments)]
fn nan_rows<T: Reduce, O: Element>(
    a: &DynArray,
    axis: Option<usize>,
    keepdims: bool,
    dtype: DType,
    front: &[usize],
    mut positions: impl FnMut(usize, &mut Vec<usize>),
    mut f: impl FnMut(&dyn Fn(usize) -> T, usize, *mut O, isize),
) -> Result<(DynArray, bool)> {
    let orig_ndim = a.ndim();
    let (a, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) if ax < a.ndim() => (a.clone(), ax),
        Some(_) => return Err(Error::InvalidValue),
    };
    let shape = a.shape();
    if shape[ax] == 0 || memory_order(&a) != Some(Order::C) {
        return Err(Error::InvalidValue);
    }
    let mut left = front.to_vec();
    if axis.is_none() {
        if keepdims {
            left.extend(std::iter::repeat_n(1, orig_ndim));
        }
    } else {
        for (i, &dim) in shape.iter().enumerate() {
            if i != ax {
                left.push(dim);
            } else if keepdims {
                left.push(1);
            }
        }
    }
    if left.len() > MAX_NDIM {
        return Err(Error::TooManyDims(left.len()));
    }
    let out = DynArray::zeros(dtype, &left, Order::C)?;
    let so = out.element_strides();
    let rows: Vec<isize> = if axis.is_none() {
        vec![0]
    } else {
        let mut r = so[front.len()..left.len()].to_vec();
        if keepdims {
            r[ax] = 0;
        } else {
            r.insert(ax, 0);
        }
        r
    };
    let sa = a.element_strides();
    let step = so.first().copied().unwrap_or(0);
    // SAFETY: `a` holds `T`s; `out` is new and holds an `O` at each index `rows` reach, and
    // `front` more along its first axis.
    let clean = unsafe {
        nan_quantile_rows(
            shape,
            ax,
            (a.as_ptr().cast_const().cast::<T>(), &sa[..shape.len()]),
            (out.as_ptr().cast::<O>(), &rows),
            &mut positions,
            |sorted, count, at| f(sorted, count, at, step),
        )
    };
    Ok((out, clean))
}

/// `numpy.nanmedian(a, axis, keepdims)`, for C-ordered arrays.
pub fn nan_median(a: &DynArray, axis: Option<usize>, keepdims: bool) -> Result<(DynArray, bool)> {
    let dtype = average_dtype(a.dtype());
    with_real!(a.dtype(), T => {
        type Mean = <T as Reduce>::Mean;
        nan_rows::<T, Mean>(
            a,
            axis,
            keepdims,
            dtype,
            &[],
            |m, at| {
                at.push((m - 1) / 2);
                at.push(m / 2);
            },
            |sorted, m, out, _| {
                let (lo_i, hi_i) = ((m - 1) / 2, m / 2);
                let low = Mean::default().add(Cast::cast(sorted(lo_i)));
                // SAFETY: `nan_rows` gives the place of this row's result.
                unsafe {
                    out.write(if lo_i == hi_i {
                        low
                    } else {
                        let high: Mean = Cast::cast(sorted(hi_i));
                        T::average(low.add(high), 2.0)
                    })
                };
            },
        )
    })
}

/// `numpy.nanquantile(a, qs, axis, keepdims, method="linear")`, for C-ordered arrays of numbers.
/// `many`: `qs` was a sequence, which gives the results an axis of their own in front.
pub fn nan_quantile(
    a: &DynArray,
    qs: &[f64],
    many: bool,
    axis: Option<usize>,
    keepdims: bool,
) -> Result<(DynArray, bool)> {
    if qs.is_empty() || qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
        return Err(Error::InvalidValue);
    }
    let front = if many { &[qs.len()][..] } else { &[] };
    let overflow = Cell::new(false);
    macro_rules! run {
        ($t:ty, $o:ty, $dtype:expr) => {
            nan_rows::<$t, $o>(
                a,
                axis,
                keepdims,
                $dtype,
                front,
                |m, at| {
                    for &q in qs {
                        let (low, high, _) = quantile_at(m, q);
                        at.push(low);
                        at.push(high);
                    }
                },
                |sorted, m, out, step| {
                    for (i, &q) in qs.iter().enumerate() {
                        let (low, high, t) = quantile_at(m, q);
                        let (a, b) = (sorted(low), sorted(high));
                        let difference = b.subtract(a) as $o;
                        if !<$t as Reduce>::FLOAT && (b as f64 - a as f64) != difference as f64 {
                            overflow.set(true);
                        }
                        let value = lerp::<$o>(
                            a as $o,
                            b as $o,
                            difference,
                            Float::from_f64(t),
                            Float::from_f64(1.0 - t),
                            t >= 0.5,
                        );
                        // SAFETY: `nan_rows` gives the place of this row's first result, `front` long.
                        unsafe { out.offset(i as isize * step).write(value) };
                    }
                },
            )
        };
    }
    let result = match (a.dtype(), many) {
        (DType::I8, _) => run!(i8, f64, DType::F64),
        (DType::I16, _) => run!(i16, f64, DType::F64),
        (DType::I32, _) => run!(i32, f64, DType::F64),
        (DType::I64, _) => run!(i64, f64, DType::F64),
        (DType::U8, _) => run!(u8, f64, DType::F64),
        (DType::U16, _) => run!(u16, f64, DType::F64),
        (DType::U32, _) => run!(u32, f64, DType::F64),
        (DType::U64, _) => run!(u64, f64, DType::F64),
        (DType::F32, false) => run!(f32, f32, DType::F32),
        (DType::F32, true) => run!(f32, f64, DType::F64),
        (DType::F64, _) => run!(f64, f64, DType::F64),
        _ => return Err(Error::InvalidValue),
    }?;
    if overflow.get() {
        return Err(Error::InvalidValue);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f64s(v: &[f64], shape: &[usize]) -> DynArray {
        DynArray::from_vec(v.to_vec(), shape).unwrap()
    }

    const NAN: f64 = f64::NAN;

    #[test]
    fn reductions_skip_nan() {
        let a = f64s(&[1.0, NAN, 3.0, 4.0], &[2, 2]);
        let (s, ok) = nan_reduce(&a, NanOp::Sum, &[true, false], false, 0).unwrap();
        assert!(ok);
        assert_eq!(s.to_vec::<f64>(), Some(vec![4.0, 4.0]));
        let (m, _) = nan_reduce(&a, NanOp::Mean, &[true, true], true, 0).unwrap();
        assert_eq!(m.shape(), &[1, 1]);
        assert_eq!(m.to_vec::<f64>(), Some(vec![8.0 / 3.0]));
        let (mx, ok) = nan_reduce(&f64s(&[NAN, NAN], &[2]), NanOp::Max, &[true], false, 0).unwrap();
        assert!(!ok && mx.ndim() == 0);
        let i = DynArray::from_vec(vec![3i32, 9, 1], &[3]).unwrap();
        let (p, ok) = nan_reduce(&i, NanOp::Ptp, &[true], false, 0).unwrap();
        assert!(ok && p.to_vec::<i32>() == Some(vec![8]));
        assert!(nan_reduce(&i, NanOp::Sum, &[true], false, 0).is_err());
    }

    #[test]
    fn positions_and_averages() {
        let a = f64s(&[NAN, 2.0, 5.0, 1.0], &[2, 2]);
        let (p, ok) = nan_arg(&a, Some(1), false, Extreme::Largest).unwrap();
        assert!(ok);
        assert_eq!(
            p.astype(DType::I64).unwrap().to_vec::<i64>(),
            Some(vec![1, 0])
        );
        let (_, ok) = nan_arg(&f64s(&[NAN], &[1]), None, false, Extreme::Smallest).unwrap();
        assert!(!ok);
        let x = f64s(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let w = f64s(&[1.0, 3.0], &[2]);
        let (avg, sow) = average_weighted(&x, &w, &[false, true], false).unwrap();
        assert_eq!(avg.to_vec::<f64>(), Some(vec![1.75, 3.75]));
        assert_eq!(sow.to_vec::<f64>(), Some(vec![4.0, 4.0]));
        let c = average_count(&x, &[true, false], true).unwrap();
        assert_eq!(c.shape(), &[1, 2]);
        assert_eq!(c.to_vec::<f64>(), Some(vec![2.0, 2.0]));
    }

    #[test]
    fn running_totals_and_quantiles() {
        let a = f64s(&[1.0, NAN, 2.0], &[3]);
        let s = nan_cumulate(&a, None, false).unwrap();
        assert_eq!(s.to_vec::<f64>(), Some(vec![1.0, 1.0, 3.0]));
        let i = DynArray::from_vec(vec![1u8, 2, 3], &[3]).unwrap();
        let c = cumulative(&i, 0, false, true).unwrap();
        assert_eq!(c.dtype(), DType::U64);
        assert_eq!(c.to_vec::<u64>(), Some(vec![0, 1, 3, 6]));
        let (m, ok) = nan_median(&f64s(&[3.0, NAN, 1.0, 2.0], &[4]), None, false).unwrap();
        assert!(ok && m.to_vec::<f64>() == Some(vec![2.0]));
        let (q, _) = nan_quantile(&i, &[0.0, 0.5], true, None, false).unwrap();
        assert_eq!(q.to_vec::<f64>(), Some(vec![1.0, 2.0]));
    }
}
