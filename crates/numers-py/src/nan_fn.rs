//! NaN-skipping reductions, quantiles, `ptp`, `average`, `cumulative_sum`, and `cumulative_prod`.

use std::cell::Cell;
use std::ffi::c_int;
use std::ptr::null_mut;

use numers::raw::{self, Extreme, RawBool};
use numers::{Cast, Element, Float, MAX_NDIM, Number, Reduce};
use numpy::npyffi::PY_UFUNC_API;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use numers::nan_dyn::{self, NanOp};
use numers::{DType, DynArray};

use crate::array::{Types, fields};
use crate::bridge::type_num;
use crate::create_fn::{
    core_array, core_array_num, core_result, core_result_like, core_run, core_usual,
};
use crate::function::{Named, arguments};
use crate::linalg::watched;
use crate::operand::{Kind, Operand, with_type};
use crate::reduce::{self, Params, Reduction, flag, integer, is_dtype, lost_axes};
use crate::sort::{
    array, cumprod, cumsum, is_text, items, none_is_null, pick_axis, position, target, tuple,
};
use crate::ufunc::{DETACH_FROM, memory_order, new_array, new_scalar};

type Output = Option<*mut PyObject>;

fn is_float(a: &DynArray) -> bool {
    matches!(a.dtype(), DType::F32 | DType::F64)
}

fn reduction(what: NanOp) -> Option<Reduction> {
    Some(match what {
        NanOp::Sum => Reduction::Sum,
        NanOp::Prod => Reduction::Prod,
        NanOp::Min => Reduction::Min,
        NanOp::Max => Reduction::Max,
        NanOp::Mean => Reduction::Mean,
        NanOp::Var => Reduction::Var,
        NanOp::Std => Reduction::Std,
        NanOp::Ptp => return None,
    })
}

/// An optional `axis` as a position in `ndim` axes.
unsafe fn core_axis(axis: *mut PyObject, ndim: usize) -> Option<Option<usize>> {
    unsafe {
        if none_is_null(axis).is_null() {
            return Some(None);
        }
        Some(Some(position(integer(axis)?, ndim)?))
    }
}

/// [`nan_reduce`] in the core.
unsafe fn nan_reduce_core(
    py: Python<'_>,
    t: &Types,
    what: NanOp,
    obj: *mut PyObject,
    p: Params,
) -> Output {
    unsafe {
        let (a, num) = core_array_num(py, obj)?;
        if a.ndim() == 0 {
            return None;
        }
        let float = is_float(&a);
        if !float && let Some(r) = reduction(what) {
            return reduce::reduce(py, t, r, obj, p);
        }
        if !p.dtype.is_null() && !is_dtype(py, p.dtype, num) {
            return None;
        }
        let lost = lost_axes(p.axis, a.ndim())?;
        let reports = float && what != NanOp::Ptp && what != NanOp::Min && what != NanOp::Max;
        if reports {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let result = core_run(py, a.len(), || {
            nan_dyn::nan_reduce(&a, what, &lost[..a.ndim()], p.keepdims, p.ddof)
        });
        let errors = if reports {
            PY_UFUNC_API.PyUFunc_getfperr(py)
        } else {
            0
        };
        let (out, ok) = result.ok()?;
        if !ok || (errors != 0 && matches!(what, NanOp::Var | NanOp::Std)) {
            return None; // NumPy warns its own way
        }
        if errors != 0 && (t.report)(c"reduce".as_ptr(), errors) < 0 {
            return Some(null_mut());
        }
        core_result_like(py, Ok(out), Some((a.dtype(), num)), true)
    }
}

/// Checks that `where` (if given) is `True`, and `initial` (if given) is not passed.
unsafe fn check_where_initial(where_: *mut PyObject, initial: *mut PyObject) -> Option<()> {
    if !initial.is_null() {
        return None;
    }
    if !where_.is_null() && where_ != unsafe { ffi::Py_True() } {
        return None;
    }
    Some(())
}

/// Computes `nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar`, `nanstd`, and `ptp`.
unsafe fn nan_reduce(
    py: Python<'_>,
    t: &Types,
    what: NanOp,
    obj: *mut PyObject,
    p: Params,
) -> Output {
    unsafe {
        if t.native {
            return nan_reduce_core(py, t, what, obj, p);
        }
        let a = Operand::from_array(fields(t, obj)?)?;
        let (shape, ndim) = (a.shape(), a.ndim);
        if ndim == 0 {
            return None;
        }
        if what == NanOp::Ptp && a.kind == Kind::Bool {
            return None;
        }
        if !a.kind.is_float() && what != NanOp::Ptp {
            let r = match what {
                NanOp::Sum => Reduction::Sum,
                NanOp::Prod => Reduction::Prod,
                NanOp::Min => Reduction::Min,
                NanOp::Max => Reduction::Max,
                NanOp::Mean => Reduction::Mean,
                NanOp::Var => Reduction::Var,
                NanOp::Std => Reduction::Std,
                NanOp::Ptp => unreachable!(),
            };
            return reduce::reduce(py, t, r, obj, p);
        }
        let lost = lost_axes(p.axis, ndim)?;
        let size = a.kind.size() as isize;
        let mut strides: [isize; MAX_NDIM] = a.strides.map(|s| s / size);
        for i in (0..ndim).filter(|&i| shape[i] == 1) {
            strides[i] = 0;
        }
        let (mut left, mut left_strides, mut kept) = ([1; MAX_NDIM], [0; MAX_NDIM], 0);
        let (mut count, mut total) = (1usize, 1usize);
        for i in 0..ndim {
            total *= shape[i];
            if lost[i] {
                count *= shape[i];
                if !p.keepdims {
                    continue;
                }
            } else {
                (left[kept], left_strides[kept]) = (shape[i], strides[i]);
            }
            kept += 1;
        }
        let (left, left_strides) = (&left[..kept], &left_strides[..kept]);
        if count == 0 && !matches!(what, NanOp::Sum | NanOp::Prod) {
            return None;
        }
        let type_num = a.type_num;
        if !p.dtype.is_null() && !is_dtype(py, p.dtype, type_num) {
            return None;
        }
        let mut element = 0u64;
        let (array, data) = if kept == 0 {
            (null_mut(), (&raw mut element).cast::<u8>())
        } else {
            let order = memory_order(left, &[left_strides])?;
            let array = new_array(py, t, type_num, left, order);
            if array.is_null() {
                return Some(array);
            }
            (array, crate::array::of(array).data.cast())
        };
        let mut out = [0isize; MAX_NDIM];
        if kept > 0 {
            let f = crate::array::of(array);
            let mut from = 0;
            for i in 0..ndim {
                if !lost[i] {
                    out[i] = *f.strides.add(from) / size;
                }
                from += (!lost[i] || p.keepdims) as usize;
            }
        }
        let results: usize = left.iter().product();
        let reports = a.kind.is_float()
            && matches!(
                what,
                NanOp::Sum | NanOp::Prod | NanOp::Mean | NanOp::Var | NanOp::Std
            );
        if reports {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let thread = (total >= DETACH_FROM).then(|| ffi::PyEval_SaveThread());
        let ok = if what == NanOp::Ptp {
            macro_rules! ptp_run {
                ($($k:ident $t:ty),*) => {
                    match a.kind {
                        $(Kind::$k => run_ptp::<$t>(
                            shape,
                            (a.data().cast(), &strides[..ndim]),
                            (data.cast(), &out[..ndim]),
                            results,
                        ),)*
                        Kind::Bool => unreachable!(),
                    }
                };
            }
            ptp_run!(U8 u8, I8 i8, U16 u16, I16 i16, U32 u32, I32 i32, U64 u64, I64 i64, F32 f32, F64 f64)
        } else {
            match a.kind {
                Kind::F32 => run_nan_float::<f32>(
                    what,
                    shape,
                    (a.data().cast(), &strides[..ndim]),
                    (data.cast(), &out[..ndim]),
                    results,
                    p.ddof,
                ),
                Kind::F64 => run_nan_float::<f64>(
                    what,
                    shape,
                    (a.data().cast(), &strides[..ndim]),
                    (data.cast(), &out[..ndim]),
                    results,
                    p.ddof,
                ),
                _ => unreachable!(),
            }
        };
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        let errors = if reports {
            PY_UFUNC_API.PyUFunc_getfperr(py)
        } else {
            0
        };
        let repeat = !ok || (errors != 0 && matches!(what, NanOp::Var | NanOp::Std));
        let failed = !repeat && errors != 0 && (t.report)(c"reduce".as_ptr(), errors) < 0;
        if kept > 0 {
            if repeat || failed {
                ffi::Py_DECREF(array);
                return failed.then(null_mut);
            }
            return Some(array);
        }
        match (repeat, failed) {
            (true, _) => None,
            (_, true) => Some(null_mut()),
            _ => Some(new_scalar(py, type_num, data)),
        }
    }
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
        raw::extreme(shape, a, out, Extreme::Largest);
        raw::extreme(shape, a, (mins.as_mut_ptr(), out.1), Extreme::Smallest);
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
    unsafe {
        match what {
            NanOp::Sum => {
                let zero = T::default();
                for i in 0..results {
                    out.0.add(i).write(zero);
                }
                raw::fold::<8, T, (), T>(
                    shape,
                    a,
                    dummy,
                    out,
                    |x, _| if x.is_nan() { zero } else { x },
                    T::add,
                    ALL,
                    raw::NUMPY_BUFFER,
                );
                true
            }
            NanOp::Prod => {
                let one = T::from_f64(1.0);
                for i in 0..results {
                    out.0.add(i).write(one);
                }
                raw::fold::<1, T, (), T>(
                    shape,
                    a,
                    dummy,
                    out,
                    |x, _| if x.is_nan() { one } else { x },
                    T::multiply,
                    ALL,
                    raw::NUMPY_BUFFER,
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
                raw::nan_extreme(shape, a, out, ex);
                !(0..results).any(|i| (*out.0.add(i)).is_nan())
            }
            NanOp::Mean => {
                let mut parts = vec![(T::default(), 0usize); results];
                raw::fold::<8, T, (), (T, usize)>(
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
                    raw::NUMPY_BUFFER,
                );
                if parts.iter().any(|&(_, c)| c == 0) {
                    return false;
                }
                for (i, &(sum, count)) in parts.iter().enumerate() {
                    let s: f64 = sum.cast();
                    out.0.add(i).write(T::from_f64(s / count as f64));
                }
                true
            }
            NanOp::Var | NanOp::Std => {
                let mut parts = vec![(T::default(), 0usize); results];
                raw::fold::<8, T, (), (T, usize)>(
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
                    raw::NUMPY_BUFFER,
                );
                if parts.iter().any(|&(_, c)| c == 0 || c as i64 <= ddof) {
                    return false;
                }
                let means: Vec<T> = parts
                    .iter()
                    .map(|&(sum, count)| {
                        let s: f64 = sum.cast();
                        T::from_f64(s / count as f64)
                    })
                    .collect();
                let zero = T::default();
                for i in 0..results {
                    out.0.add(i).write(zero);
                }
                raw::fold::<8, T, T, T>(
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
                    let s: f64 = (*out.0.add(i)).cast();
                    let var = T::from_f64(s / (count as i64 - ddof) as f64);
                    let val = if what == NanOp::Std { var.sqrt() } else { var };
                    out.0.add(i).write(val);
                }
                true
            }
            NanOp::Ptp => unreachable!(),
        }
    }
}

/// `numpy.nansum(a, axis=None, dtype=None, out=None, keepdims=..., initial=..., where=...)`
pub unsafe fn nansum(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { nan_sum_or_prod(py, t, args, named, NanOp::Sum) }
}

/// `numpy.nanprod(a, axis=None, dtype=None, out=None, keepdims=..., initial=..., where=...)`
pub unsafe fn nanprod(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { nan_sum_or_prod(py, t, args, named, NanOp::Prod) }
}

unsafe fn nan_sum_or_prod(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    what: NanOp,
) -> Output {
    unsafe {
        let names = [
            c"a",
            c"axis",
            c"dtype",
            c"out",
            c"keepdims",
            c"initial",
            c"where",
        ];
        let [a, axis, dtype, out, keepdims, initial, where_] = arguments(names, 7, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        check_where_initial(where_, initial)?;
        let p = Params {
            axis: none_is_null(axis),
            dtype: none_is_null(dtype),
            keepdims: flag(keepdims)?,
            ddof: 0,
        };
        nan_reduce(py, t, what, a, p)
    }
}

/// `numpy.nanmin(a, axis=None, out=None, keepdims=..., initial=..., where=...)`
pub unsafe fn nanmin(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { nan_minmax(py, t, args, named, NanOp::Min) }
}

/// `numpy.nanmax(a, axis=None, out=None, keepdims=..., initial=..., where=...)`
pub unsafe fn nanmax(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { nan_minmax(py, t, args, named, NanOp::Max) }
}

unsafe fn nan_minmax(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    what: NanOp,
) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"out", c"keepdims", c"initial", c"where"];
        let [a, axis, out, keepdims, initial, where_] = arguments(names, 6, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        check_where_initial(where_, initial)?;
        let p = Params {
            axis: none_is_null(axis),
            dtype: null_mut(),
            keepdims: flag(keepdims)?,
            ddof: 0,
        };
        nan_reduce(py, t, what, a, p)
    }
}

/// `numpy.nanargmin(a, axis=None, out=None, *, keepdims=...)`
pub unsafe fn nanargmin(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { nan_arg_fn(py, t, args, named, Extreme::Smallest) }
}

/// `numpy.nanargmax(a, axis=None, out=None, *, keepdims=...)`
pub unsafe fn nanargmax(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { nan_arg_fn(py, t, args, named, Extreme::Largest) }
}

unsafe fn nan_arg_fn(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    what: Extreme,
) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"out", c"keepdims"];
        let [a_obj, axis, out, keepdims] = arguments(names, 3, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        let keepdims = flag(keepdims)?;
        if t.native {
            let a = core_array(py, a_obj)?;
            let axis = core_axis(axis, a.ndim())?;
            let (out, ok) =
                core_run(py, a.len(), || nan_dyn::nan_arg(&a, axis, keepdims, what)).ok()?;
            if !ok {
                return None; // NumPy raises for a slice of NaNs
            }
            return core_result(py, Ok(out), true);
        }
        let mut a = array(t, a_obj)?;
        let orig_ndim = a.ndim;
        let flat = none_is_null(axis).is_null();
        let ax = pick_axis(&mut a, axis, None)?;
        let shape = a.shape();
        if shape[ax] == 0 {
            return None;
        }
        let left: Vec<usize> = if flat {
            if keepdims { vec![1; orig_ndim] } else { vec![] }
        } else {
            shape
                .iter()
                .enumerate()
                .filter_map(|(i, &n)| {
                    if i == ax {
                        keepdims.then_some(1)
                    } else {
                        Some(n)
                    }
                })
                .collect()
        };
        if left.len() > MAX_NDIM {
            return None;
        }
        let pos_type = Kind::POSITION.type_num();
        let mut element = 0usize;
        let (new, (out_ptr, mut so)) = if left.is_empty() {
            (null_mut(), ((&raw mut element).cast(), [0; MAX_NDIM]))
        } else {
            let new = new_array(py, t, pos_type, &left, 0);
            if new.is_null() {
                return Some(new);
            }
            (new, target::<usize>(new))
        };
        let out_strides: Vec<isize> = if flat {
            vec![0]
        } else if keepdims {
            so[ax] = 0;
            so[..a.ndim].to_vec()
        } else {
            let mut s = so[..left.len()].to_vec();
            s.insert(ax, 0);
            s
        };
        let strides = a.elements(shape);
        let mut ok = true;
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(a.kind, T => {
                ok = raw::nan_arg::<T>(
                    shape,
                    ax,
                    (a.data().cast(), &strides[..shape.len()]),
                    (out_ptr, &out_strides),
                    what,
                );
            });
        });
        if !ok {
            ffi::Py_XDECREF(new);
            return None;
        }
        if new.is_null() {
            return Some(new_scalar(py, pos_type, out_ptr.cast()));
        }
        Some(new)
    }
}

/// `numpy.nanmean(a, axis=None, dtype=None, out=None, keepdims=..., *, where=...)`
pub unsafe fn nanmean(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"dtype", c"out", c"keepdims", c"where"];
        let [a, axis, dtype, out, keepdims, where_] = arguments(names, 5, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        check_where_initial(where_, null_mut())?;
        let p = Params {
            axis: none_is_null(axis),
            dtype: none_is_null(dtype),
            keepdims: flag(keepdims)?,
            ddof: 0,
        };
        nan_reduce(py, t, NanOp::Mean, a, p)
    }
}

/// `numpy.nanvar(a, axis=None, dtype=None, out=None, ddof=0, keepdims=..., *, where=..., mean=..., correction=...)`
pub unsafe fn nanvar(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { nan_var_std(py, t, args, named, NanOp::Var) }
}

/// `numpy.nanstd(a, axis=None, dtype=None, out=None, ddof=0, keepdims=..., *, where=..., mean=..., correction=...)`
pub unsafe fn nanstd(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { nan_var_std(py, t, args, named, NanOp::Std) }
}

unsafe fn nan_var_std(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    what: NanOp,
) -> Output {
    unsafe {
        let names = [
            c"a",
            c"axis",
            c"dtype",
            c"out",
            c"ddof",
            c"keepdims",
            c"where",
            c"mean",
            c"correction",
        ];
        let [
            a,
            axis,
            dtype,
            out,
            ddof,
            keepdims,
            where_,
            mean,
            correction,
        ] = arguments(names, 6, args, named)?;
        if !none_is_null(out).is_null() || !mean.is_null() || !correction.is_null() {
            return None;
        }
        check_where_initial(where_, null_mut())?;
        let ddof = if ddof.is_null() { 0 } else { integer(ddof)? };
        let p = Params {
            axis: none_is_null(axis),
            dtype: none_is_null(dtype),
            keepdims: flag(keepdims)?,
            ddof,
        };
        nan_reduce(py, t, what, a, p)
    }
}

/// `numpy.ptp(a, axis=None, out=None, keepdims=...)`
pub unsafe fn ptp(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"out", c"keepdims"];
        let [a, axis, out, keepdims] = arguments(names, 4, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        let p = Params {
            axis: none_is_null(axis),
            dtype: null_mut(),
            keepdims: flag(keepdims)?,
            ddof: 0,
        };
        nan_reduce(py, t, NanOp::Ptp, a, p)
    }
}

/// Extracts a 1-D Python sequence of ints/floats into a `Vec<f64>` if possible.
unsafe fn flat_weights(obj: *mut PyObject) -> Option<Vec<f64>> {
    unsafe {
        let n = if ffi::PyList_CheckExact(obj) != 0 {
            ffi::PyList_Size(obj)
        } else if ffi::PyTuple_CheckExact(obj) != 0 {
            ffi::PyTuple_Size(obj)
        } else {
            return None;
        };
        let get = |i| {
            if ffi::PyList_CheckExact(obj) != 0 {
                ffi::PyList_GetItem(obj, i)
            } else {
                ffi::PyTuple_GetItem(obj, i)
            }
        };
        let mut vals = Vec::with_capacity(n as usize);
        for i in 0..n {
            let item = get(i);
            if ffi::PyFloat_CheckExact(item) != 0 {
                vals.push(ffi::PyFloat_AsDouble(item));
            } else if ffi::PyLong_CheckExact(item) != 0 {
                vals.push(integer(item)? as f64);
            } else {
                return None;
            }
        }
        Some(vals)
    }
}

/// [`average`] in the core.
unsafe fn average_core(
    py: Python<'_>,
    t: &Types,
    a_obj: *mut PyObject,
    axis: *mut PyObject,
    weights: *mut PyObject,
    returned: bool,
    keepdims: bool,
) -> Output {
    unsafe {
        let a = core_usual(py, a_obj)?;
        let ndim = a.ndim();
        let pair = |avg: *mut PyObject, sow: Output| -> Output {
            match sow {
                Some(sow) if !sow.is_null() => Some(tuple(vec![avg, sow])),
                other => {
                    ffi::Py_DECREF(avg);
                    other
                }
            }
        };
        if weights.is_null() {
            let lost = lost_axes(axis, ndim)?;
            let p = Params {
                axis,
                dtype: null_mut(),
                keepdims,
                ddof: 0,
            };
            let avg = reduce::reduce(py, t, Reduction::Mean, a_obj, p)?;
            if !returned || avg.is_null() {
                return Some(avg);
            }
            let sow = nan_dyn::average_count(&a, &lost[..ndim], keepdims);
            return pair(avg, core_result(py, sow, true));
        }
        let w = match core_usual(py, weights) {
            Some(w) => w,
            None => {
                let values = flat_weights(weights)?;
                let len = values.len();
                DynArray::from_vec(values, &[len]).ok()?
            }
        };
        let lost = if w.shape() == a.shape() {
            lost_axes(axis, ndim)?
        } else if w.ndim() == 1 {
            let ax = match core_axis(axis, ndim)? {
                Some(ax) => ax,
                None if ndim == 1 => 0,
                None => return None,
            };
            let mut l = [false; MAX_NDIM];
            l[ax] = true;
            l
        } else {
            return None;
        };
        PY_UFUNC_API.PyUFunc_clearfperr(py);
        let result = core_run(py, a.len(), || {
            nan_dyn::average_weighted(&a, &w, &lost[..ndim], keepdims)
        });
        if PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
            return None; // NumPy warns
        }
        let (avg, sow) = result.ok()?;
        let avg = core_result(py, Ok(avg), true)?;
        if !returned || avg.is_null() {
            return Some(avg);
        }
        pair(avg, core_result(py, Ok(sow), true))
    }
}

/// `numpy.average(a, axis=None, weights=None, returned=False, *, keepdims=...)`
pub unsafe fn average(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"weights", c"returned", c"keepdims"];
        let [a_obj, axis, weights, returned, keepdims] = arguments(names, 4, args, named)?;
        let returned = flag(returned)?;
        let keepdims = flag(keepdims)?;
        let axis = none_is_null(axis);
        let weights = none_is_null(weights);
        if t.native {
            return average_core(py, t, a_obj, axis, weights, returned, keepdims);
        }
        let mut a = array(t, a_obj)?;
        let (shape, ndim) = (a.shape(), a.ndim);

        if weights.is_null() {
            let p = Params {
                axis,
                dtype: null_mut(),
                keepdims,
                ddof: 0,
            };
            let avg = reduce::reduce(py, t, Reduction::Mean, a_obj, p)?;
            if !returned || avg.is_null() {
                return Some(avg);
            }
            let lost = lost_axes(axis, ndim)?;
            let mut left = [1usize; MAX_NDIM];
            let (mut kept, mut count) = (0usize, 1usize);
            for i in 0..ndim {
                if lost[i] {
                    count *= shape[i];
                    if !keepdims {
                        continue;
                    }
                } else {
                    left[kept] = shape[i];
                }
                kept += 1;
            }
            let type_num = if a.kind.is_float() {
                a.type_num
            } else {
                Kind::F64.type_num()
            };
            let sow = if kept == 0 {
                let mut val = [0u8; 8];
                if type_num == Kind::F32.type_num() {
                    val.as_mut_ptr().cast::<f32>().write(count as f32);
                } else {
                    val.as_mut_ptr().cast::<f64>().write(count as f64);
                }
                new_scalar(py, type_num, val.as_mut_ptr())
            } else {
                let sow = new_array(py, t, type_num, &left[..kept], 0);
                if sow.is_null() {
                    ffi::Py_DECREF(avg);
                    return Some(null_mut());
                }
                let results: usize = left[..kept].iter().product();
                if type_num == Kind::F32.type_num() {
                    let ptr = target::<f32>(sow).0;
                    for i in 0..results {
                        ptr.add(i).write(count as f32);
                    }
                } else {
                    let ptr = target::<f64>(sow).0;
                    for i in 0..results {
                        ptr.add(i).write(count as f64);
                    }
                }
                sow
            };
            return Some(tuple(vec![avg, sow]));
        }

        // Weighted average.
        let mut seq_buf = Vec::new();
        let mut w_op = array(t, weights);
        let (w_kind, w_ndim, w_shape_arr, w_strides_bytes): (
            Kind,
            usize,
            [usize; MAX_NDIM],
            [isize; MAX_NDIM],
        ) = match &w_op {
            Some(w) => (w.kind, w.ndim, w.shape, w.strides),
            None => {
                seq_buf = flat_weights(weights)?;
                let mut ws = [1; MAX_NDIM];
                ws[0] = seq_buf.len();
                let mut st = [0; MAX_NDIM];
                st[0] = size_of::<f64>() as isize;
                (Kind::F64, 1, ws, st)
            }
        };
        let w_shape = &w_shape_arr[..w_ndim];
        let mut w_ax = 0usize;
        let lost = if w_shape == shape {
            lost_axes(axis, ndim)?
        } else if w_ndim == 1 {
            let ax = if axis.is_null() {
                if ndim == 1 { 0 } else { return None }
            } else {
                position(integer(axis)?, ndim)?
            };
            if w_shape[0] != shape[ax] {
                return None;
            }
            w_ax = ax;
            let mut l = [false; MAX_NDIM];
            l[ax] = true;
            l
        } else {
            return None;
        };

        let res_kind = match a.kind.promote(w_kind) {
            Kind::F32 => Kind::F32,
            _ => Kind::F64,
        };
        let type_num = res_kind.type_num();
        let res_size = res_kind.size() as isize;
        let a_orig_size = a.kind.size() as isize;
        let mut orig_strides = a.strides.map(|s| s / a_orig_size);
        for i in (0..ndim).filter(|&i| shape[i] == 1) {
            orig_strides[i] = 0;
        }
        let (mut left, mut left_strides, mut kept) =
            ([1usize; MAX_NDIM], [0isize; MAX_NDIM], 0usize);
        let (mut count, mut total) = (1usize, 1usize);
        for i in 0..ndim {
            total *= shape[i];
            if lost[i] {
                count *= shape[i];
                if !keepdims {
                    continue;
                }
            } else {
                (left[kept], left_strides[kept]) = (shape[i], orig_strides[i]);
            }
            kept += 1;
        }
        if count == 0 {
            return None;
        }
        let shape_vec = shape.to_vec();
        let shape = shape_vec.as_slice();
        let (left, left_strides) = (&left[..kept], &left_strides[..kept]);
        let results: usize = left.iter().product();
        let mut element = 0u64;
        let (avg_arr, avg_data, order) = if kept == 0 {
            (null_mut(), (&raw mut element).cast::<u8>(), 0)
        } else {
            let order = memory_order(left, &[left_strides])?;
            let arr = new_array(py, t, type_num, left, order);
            if arr.is_null() {
                return Some(arr);
            }
            (arr, crate::array::of(arr).data.cast(), order)
        };
        let mut out_strides = [0isize; MAX_NDIM];
        if kept > 0 {
            let f = crate::array::of(avg_arr);
            let mut from = 0;
            for i in 0..ndim {
                if !lost[i] {
                    out_strides[i] = *f.strides.add(from) / res_size;
                }
                from += (!lost[i] || keepdims) as usize;
            }
        }
        // Convert both inputs to `res_kind` before folding (avoids O(K^2) monomorphizations).
        a.convert(res_kind);
        if let Some(ref mut w) = w_op {
            w.convert(res_kind);
        }
        let mut a_strides = a.strides.map(|s| s / res_size);
        for i in (0..ndim).filter(|&i| shape[i] == 1) {
            a_strides[i] = 0;
        }
        let (w_ptr, w_strides_final) = match &w_op {
            Some(w) => (w.data(), w.strides),
            None => (seq_buf.as_ptr().cast(), w_strides_bytes),
        };
        let mut w_elem_strides = [0isize; MAX_NDIM];
        if w_shape == shape {
            for i in 0..ndim {
                w_elem_strides[i] = if shape[i] == 1 {
                    0
                } else {
                    w_strides_final[i] / res_size
                };
            }
        } else {
            w_elem_strides[w_ax] = if w_shape[0] == 1 {
                0
            } else {
                w_strides_final[0] / res_size
            };
        }
        PY_UFUNC_API.PyUFunc_clearfperr(py);
        let thread = (total >= DETACH_FROM).then(|| ffi::PyEval_SaveThread());
        let mut zero_den = false;
        let mut den_buf = vec![0u64; results];
        macro_rules! run_avg {
            ($r:ty) => {{
                let num = avg_data.cast::<$r>();
                let den = den_buf.as_mut_ptr().cast::<$r>();
                for i in 0..results {
                    num.add(i).write(0.0);
                    den.add(i).write(0.0);
                }
                let zeros = [0isize; MAX_NDIM];
                raw::fold::<8, $r, $r, $r>(
                    shape,
                    (a.data().cast(), &a_strides[..ndim]),
                    (w_ptr.cast(), &w_elem_strides[..ndim]),
                    (num, &out_strides[..ndim]),
                    |x, y| x * y,
                    |x, y| x + y,
                    usize::MAX,
                    raw::NUMPY_BUFFER,
                );
                raw::fold::<8, $r, (), $r>(
                    shape,
                    (w_ptr.cast(), &w_elem_strides[..ndim]),
                    (std::ptr::from_ref(&()), &zeros[..ndim]),
                    (den, &out_strides[..ndim]),
                    |y, _| y,
                    |x, y| x + y,
                    usize::MAX,
                    raw::NUMPY_BUFFER,
                );
                for i in 0..results {
                    let d = *den.add(i);
                    if d == 0.0 {
                        zero_den = true;
                        break;
                    }
                    *num.add(i) /= d;
                }
            }};
        }
        if res_kind == Kind::F32 {
            run_avg!(f32);
        } else {
            run_avg!(f64);
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
        if zero_den || errors != 0 {
            ffi::Py_XDECREF(avg_arr);
            return None;
        }
        let avg_obj = if kept == 0 {
            new_scalar(py, type_num, avg_data)
        } else {
            avg_arr
        };
        if !returned {
            return Some(avg_obj);
        }
        let sow_obj = if kept == 0 {
            new_scalar(py, type_num, den_buf.as_mut_ptr().cast())
        } else {
            let sow = new_array(py, t, type_num, left, 0);
            if sow.is_null() {
                ffi::Py_XDECREF(avg_obj);
                return Some(null_mut());
            }
            if order == 0 || left.len() <= 1 {
                let dst = crate::array::of(sow).data.cast::<u8>();
                dst.copy_from_nonoverlapping(den_buf.as_ptr().cast(), results * res_size as usize);
            } else {
                let mut src_strides = [0isize; MAX_NDIM];
                let f_avg = crate::array::of(avg_arr);
                for (i, s) in src_strides[..kept].iter_mut().enumerate() {
                    *s = *f_avg.strides.add(i) / res_size;
                }
                if res_kind == Kind::F32 {
                    let (dst, dst_strides) = target::<f32>(sow);
                    raw::unary::<f32, f32>(
                        left,
                        (den_buf.as_ptr().cast(), &src_strides[..kept]),
                        (dst, &dst_strides[..kept]),
                        |x| x,
                    );
                } else {
                    let (dst, dst_strides) = target::<f64>(sow);
                    raw::unary::<f64, f64>(
                        left,
                        (den_buf.as_ptr().cast(), &src_strides[..kept]),
                        (dst, &dst_strides[..kept]),
                        |x| x,
                    );
                }
            }
            sow
        };
        Some(tuple(vec![avg_obj, sow_obj]))
    }
}

/// `numpy.nancumsum(a, axis=None, dtype=None, out=None)`
pub unsafe fn nancumsum(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { nan_accumulate_fn(py, t, args, named, false) }
}

/// `numpy.nancumprod(a, axis=None, dtype=None, out=None)`
pub unsafe fn nancumprod(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { nan_accumulate_fn(py, t, args, named, true) }
}

unsafe fn nan_accumulate_fn(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    multiply: bool,
) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"dtype", c"out"];
        let [a_obj, axis, dtype, out] = arguments(names, 4, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        if t.native {
            let a = core_array(py, a_obj)?;
            if !is_float(&a) {
                return if multiply {
                    cumprod(py, t, args, named)
                } else {
                    cumsum(py, t, args, named)
                };
            }
            let axis = core_axis(axis, a.ndim())?;
            let dtype = none_is_null(dtype);
            if !dtype.is_null() && !is_dtype(py, dtype, type_num(a.dtype())?) {
                return None;
            }
            PY_UFUNC_API.PyUFunc_clearfperr(py);
            let result = core_run(py, a.len(), || nan_dyn::nan_cumulate(&a, axis, multiply));
            let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
            if errors != 0 && (t.report)(c"accumulate".as_ptr(), errors) < 0 {
                return Some(null_mut());
            }
            return core_result(py, result, false);
        }
        let mut a = array(t, a_obj)?;
        if !a.kind.is_float() {
            return if multiply {
                cumprod(py, t, args, named)
            } else {
                cumsum(py, t, args, named)
            };
        }
        let axis = pick_axis(&mut a, axis, None)?;
        let type_num = a.type_num;
        let dtype = none_is_null(dtype);
        if !dtype.is_null() && !is_dtype(py, dtype, type_num) {
            return None;
        }
        let shape = a.shape();
        let strides = a.elements(shape);
        let order = memory_order(shape, &[&strides[..shape.len()]])?;
        let new = new_array(py, t, type_num, shape, order);
        if new.is_null() {
            return Some(new);
        }
        let errors = watched(py, a.kind, shape.iter().product(), || {
            macro_rules! run_nan_cum {
                ($t:ty) => {{
                    let (out_ptr, so) = target::<$t>(new);
                    let a_in = (a.data().cast::<$t>(), &strides[..shape.len()]);
                    let out = (out_ptr, &so[..shape.len()]);
                    if multiply {
                        raw::nan_accumulate::<$t>(shape, axis, a_in, out, 1.0, |x, y| x * y)
                    } else {
                        raw::nan_accumulate::<$t>(shape, axis, a_in, out, 0.0, |x, y| x + y)
                    }
                }};
            }
            match a.kind {
                Kind::F32 => run_nan_cum!(f32),
                Kind::F64 => run_nan_cum!(f64),
                _ => unreachable!(),
            }
        });
        if errors != 0 && (t.report)(c"accumulate".as_ptr(), errors) < 0 {
            ffi::Py_DECREF(new);
            return Some(null_mut());
        }
        Some(new)
    }
}

/// `numpy.cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False)`
pub unsafe fn cumulative_sum(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { array_api_cumulative(py, t, args, named, false) }
}

/// `numpy.cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False)`
pub unsafe fn cumulative_prod(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { array_api_cumulative(py, t, args, named, true) }
}

unsafe fn array_api_cumulative(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    multiply: bool,
) -> Output {
    unsafe {
        if args.len() != 1 {
            return None; // `x` is positional-only
        }
        let names = [c"x", c"axis", c"dtype", c"out", c"include_initial"];
        let [x, axis, dtype, out, include_initial] = arguments(names, 1, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        let include_initial = flag(include_initial)?;
        if t.native {
            let (a, num) = core_array_num(py, x)?;
            let ax = match core_axis(axis, a.ndim())? {
                Some(ax) => ax,
                None if a.ndim() > 1 => return None,
                None => 0,
            };
            let sum = numers::sort_dyn::sum_dtype(a.dtype()).ok()?;
            let sum_num = if sum == a.dtype() {
                num
            } else {
                type_num(sum)?
            };
            let dtype = none_is_null(dtype);
            if !dtype.is_null() && !is_dtype(py, dtype, sum_num) {
                return None;
            }
            let float = is_float(&a);
            if float {
                PY_UFUNC_API.PyUFunc_clearfperr(py);
            }
            let result = core_run(py, a.len(), || {
                nan_dyn::cumulative(&a, ax, multiply, include_initial)
            });
            let errors = if float {
                PY_UFUNC_API.PyUFunc_getfperr(py)
            } else {
                0
            };
            if errors != 0 && (t.report)(c"accumulate".as_ptr(), errors) < 0 {
                return Some(null_mut());
            }
            return core_result_like(py, result, Some((sum, sum_num)), false);
        }
        let a = array(t, x)?;
        let axis = none_is_null(axis);
        let ax = if axis.is_null() {
            if a.ndim > 1 {
                return None;
            }
            0
        } else {
            position(integer(axis)?, a.ndim)?
        };
        let type_num = match a.kind.sum() {
            sum if sum == a.kind => a.type_num,
            sum => sum.type_num(),
        };
        let dtype = none_is_null(dtype);
        if !dtype.is_null() && !is_dtype(py, dtype, type_num) {
            return None;
        }
        let shape = a.shape();
        let strides = a.elements(shape);
        let order = memory_order(shape, &[&strides[..shape.len()]])?;
        let mut out_shape = shape.to_vec();
        if include_initial {
            out_shape[ax] += 1;
        }
        let new = new_array(py, t, type_num, &out_shape, order);
        if new.is_null() {
            return Some(new);
        }
        let errors = watched(py, a.kind, shape.iter().product(), || {
            with_type!(a.kind, T => {
                type Sum = <T as Reduce>::Sum;
                let (out_ptr, so) = target::<Sum>(new);
                let a = (a.data().cast::<T>(), &strides[..shape.len()]);
                let out = (out_ptr, &so[..shape.len()]);
                match (include_initial, multiply) {
                    (false, false) => raw::accumulate::<T, Sum>(shape, ax, a, out, Sum::add),
                    (false, true) => raw::accumulate::<T, Sum>(shape, ax, a, out, Sum::multiply),
                    (true, false) => {
                        raw::accumulate_initial::<T, Sum>(shape, ax, a, out, Sum::default(), Sum::add)
                    }
                    (true, true) => {
                        raw::accumulate_initial::<T, Sum>(shape, ax, a, out, T::ONE, Sum::multiply)
                    }
                }
            })
        });
        if errors != 0 && (t.report)(c"accumulate".as_ptr(), errors) < 0 {
            ffi::Py_DECREF(new);
            return Some(null_mut());
        }
        Some(new)
    }
}

/// Shared quantile/median helper supporting `keepdims` and NaN-skipping.
unsafe fn nan_from_rows<T: Reduce, O: Element>(
    py: Python<'_>,
    t: &Types,
    a: &Operand,
    (orig_ndim, flat, axis, keepdims): (usize, bool, usize, bool),
    (type_num, front): (c_int, &[usize]),
    mut positions: impl FnMut(usize, &mut Vec<usize>),
    mut f: impl FnMut(&dyn Fn(usize) -> T, usize, *mut O, isize),
) -> Output {
    unsafe {
        let shape = a.shape();
        let strides = a.elements(shape);
        if memory_order(shape, &[&strides[..a.ndim]]) != Some(0) {
            return None;
        }
        let mut left = front.to_vec();
        if flat {
            if keepdims {
                left.extend(std::iter::repeat_n(1, orig_ndim));
            }
        } else {
            for (i, &dim) in shape.iter().enumerate() {
                if i == axis {
                    if keepdims {
                        left.push(1);
                    }
                } else {
                    left.push(dim);
                }
            }
        }
        if left.len() > MAX_NDIM {
            return None;
        }
        let mut element = 0u64;
        let (new, (out, so)) = if left.is_empty() {
            (null_mut(), ((&raw mut element).cast(), [0; MAX_NDIM]))
        } else {
            let new = new_array(py, t, type_num, &left, 0);
            if new.is_null() {
                return Some(new);
            }
            (new, target::<O>(new))
        };
        let rows_strides: Vec<isize> = if flat {
            vec![0]
        } else if keepdims {
            let mut r = so[front.len()..left.len()].to_vec();
            r[axis] = 0;
            r
        } else {
            let mut r = so[front.len()..left.len()].to_vec();
            r.insert(axis, 0);
            r
        };
        let mut clean = true;
        let errors = watched(py, Kind::F64, shape.iter().product(), || {
            let a = (a.data().cast::<T>(), &strides[..shape.len()]);
            clean = raw::nan_quantile_rows(
                shape,
                axis,
                a,
                (out, &rows_strides),
                &mut positions,
                |sorted, count, out| f(sorted, count, out, so[0]),
            );
        });
        if errors != 0 || !clean {
            ffi::Py_XDECREF(new);
            return None;
        }
        if new.is_null() {
            return Some(new_scalar(py, type_num, out.cast()));
        }
        Some(new)
    }
}

/// `numpy.nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=...)`
pub unsafe fn nanmedian(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"out", c"overwrite_input", c"keepdims"];
        let [a, axis, out, overwrite, keepdims] = arguments(names, 5, args, named)?;
        if !none_is_null(out).is_null() || flag(overwrite)? {
            return None;
        }
        let keepdims = flag(keepdims)?;
        if t.native {
            let a = core_array(py, a)?;
            let axis = core_axis(axis, a.ndim())?;
            PY_UFUNC_API.PyUFunc_clearfperr(py);
            let result = core_run(py, a.len(), || nan_dyn::nan_median(&a, axis, keepdims));
            if PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
                return None;
            }
            let (out, clean) = result.ok()?;
            return clean.then(|| core_result(py, Ok(out), true))?;
        }
        let mut a = array(t, a)?;
        let orig_ndim = a.ndim;
        let flat = none_is_null(axis).is_null();
        let axis = pick_axis(&mut a, axis, None)?;
        if a.shape[axis] == 0 {
            return None;
        }
        let type_num = if a.kind.is_float() {
            a.type_num
        } else {
            Kind::F64.type_num()
        };
        with_type!(a.kind, T => {
            type Mean = <T as Reduce>::Mean;
            nan_from_rows::<T, Mean>(
                py,
                t,
                &a,
                (orig_ndim, flat, axis, keepdims),
                (type_num, &[]),
                |m, at| {
                    at.push((m - 1) / 2);
                    at.push(m / 2);
                },
                |sorted, m, out, _| {
                    let (lo_i, hi_i) = ((m - 1) / 2, m / 2);
                    let low = Mean::default().add(Cast::cast(sorted(lo_i)));
                    out.write(if lo_i == hi_i {
                        low
                    } else {
                        let high: Mean = Cast::cast(sorted(hi_i));
                        T::average(low.add(high), 2.0)
                    });
                },
            )
        })
    }
}

/// `numpy.nanpercentile(a, q, axis=None, out=None, overwrite_input=False, method='linear', keepdims=..., *, weights=None, interpolation=None)`
pub unsafe fn nanpercentile(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { nan_quantiles(py, t, args, named, true) }
}

/// `numpy.nanquantile(a, q, axis=None, out=None, overwrite_input=False, method='linear', keepdims=..., *, weights=None, interpolation=None)`
pub unsafe fn nanquantile(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { nan_quantiles(py, t, args, named, false) }
}

unsafe fn nan_quantiles(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    percent: bool,
) -> Output {
    unsafe {
        let names = [
            c"a",
            c"q",
            c"axis",
            c"out",
            c"overwrite_input",
            c"method",
            c"keepdims",
            c"weights",
            c"interpolation",
        ];
        let [
            a,
            q,
            axis,
            out,
            overwrite,
            method,
            keepdims,
            weights,
            interpolation,
        ] = arguments(names, 7, args, named)?;
        if !none_is_null(out).is_null()
            || !none_is_null(weights).is_null()
            || !none_is_null(interpolation).is_null()
            || flag(overwrite)?
            || !method.is_null() && !is_text(method, &[c"linear"])
        {
            return None;
        }
        let keepdims = flag(keepdims)?;
        let a_obj = a;
        let many = ffi::PyList_CheckExact(q) != 0 || ffi::PyTuple_CheckExact(q) != 0;
        let mut floats = percent;
        let mut qs = Vec::new();
        for x in items(q)? {
            let x = match ffi::PyFloat_CheckExact(x) != 0 {
                true => {
                    floats = true;
                    ffi::PyFloat_AsDouble(x)
                }
                false => integer(x)? as f64,
            };
            let x = if percent { x / 100.0 } else { x };
            if !(0.0..=1.0).contains(&x) {
                return None;
            }
            qs.push(x);
        }
        if !floats || qs.is_empty() {
            return None;
        }
        if t.native {
            let a = core_array(py, a_obj)?;
            let axis = core_axis(axis, a.ndim())?;
            PY_UFUNC_API.PyUFunc_clearfperr(py);
            let result = core_run(py, a.len(), || {
                nan_dyn::nan_quantile(&a, &qs, many, axis, keepdims)
            });
            if PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
                return None;
            }
            let (out, clean) = result.ok()?;
            return clean.then(|| core_result(py, Ok(out), true))?;
        }
        let mut a = array(t, a_obj)?;
        if a.kind == Kind::Bool {
            return None;
        }
        let orig_ndim = a.ndim;
        let flat = none_is_null(axis).is_null();
        let axis = pick_axis(&mut a, axis, None)?;
        if a.shape[axis] == 0 {
            return None;
        }
        let front = if many { &[qs.len()][..] } else { &[] };
        let overflow = Cell::new(false);
        macro_rules! run {
            ($($kind:ident $t:ty,)*) => {
                match (a.kind, many) {
                    $((Kind::$kind, _) => run!(@ $t, f64, Kind::F64.type_num()),)*
                    (Kind::F32, false) => run!(@ f32, f32, a.type_num),
                    (Kind::F32, true) => run!(@ f32, f64, Kind::F64.type_num()),
                    (Kind::F64, _) => run!(@ f64, f64, a.type_num),
                    (Kind::Bool, _) => None,
                }
            };
            (@ $t:ty, $o:ty, $type_num:expr) => {
                nan_from_rows::<$t, $o>(
                    py,
                    t,
                    &a,
                    (orig_ndim, flat, axis, keepdims),
                    ($type_num, front),
                    |m, at| {
                        for &q in &qs {
                            let (low, high, _) = raw::quantile_at(m, q);
                            at.push(low);
                            at.push(high);
                        }
                    },
                    |sorted, m, out, step| {
                        for (i, &q) in qs.iter().enumerate() {
                            let (low, high, t) = raw::quantile_at(m, q);
                            let (a, b) = (sorted(low), sorted(high));
                            let difference = b.subtract(a) as $o;
                            if !<$t as Reduce>::FLOAT && (b as f64 - a as f64) != difference as f64 {
                                overflow.set(true);
                            }
                            let value = raw::lerp::<$o>(
                                a as $o,
                                b as $o,
                                difference,
                                Float::from_f64(t),
                                Float::from_f64(1.0 - t),
                                t >= 0.5,
                            );
                            out.offset(i as isize * step).write(value);
                        }
                    },
                )
            };
        }
        let result = run!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64,);
        if overflow.get() {
            ffi::Py_XDECREF(result?);
            return None;
        }
        result
    }
}
