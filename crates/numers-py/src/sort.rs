//! Sorting, searching, running totals, medians and distinct elements.

use std::ffi::{CStr, c_int};
use std::ptr::null_mut;

use numers::raw::{self, RawBool};
use numers::sort_dyn::{self, SearchValue};
use numers::{Cast, DType, DynArray, Element, Float, MAX_NDIM, Number, Reduce, Side};
use numpy::npyffi::{NPY_ARRAY_WRITEABLE, PY_UFUNC_API};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};
use crate::bridge::{operand, to_python, type_num};
use crate::function::{Named, arguments};
use crate::linalg::watched;
use crate::operand::{Kind, Operand, Weight, with_type};
use crate::reduce::{flag, integer, is_dtype};
use crate::ufunc::{DETACH_FROM, WARN_ON_WRITE, memory_order, new_array, new_scalar};

type Output = Option<*mut PyObject>;

unsafe fn dyn_operand(py: Python<'_>, obj: *mut PyObject) -> Option<(DynArray, c_int)> {
    if obj.is_null() {
        return None;
    }
    let (a, num) = unsafe { operand(Borrowed::from_ptr(py, obj).as_any())? };
    type_num(a.dtype())?;
    Some((a, num))
}

unsafe fn to_py(py: Python<'_>, a: DynArray, num: Option<c_int>, scalar: bool) -> *mut PyObject {
    to_python(py, a, num, scalar).map_or_else(
        |e| {
            e.restore(py);
            null_mut()
        },
        Bound::into_ptr,
    )
}

unsafe fn parse_dyn_axis(axis: *mut PyObject, default: Option<isize>) -> Option<Option<isize>> {
    unsafe {
        match default {
            Some(d) if axis.is_null() => Some(Some(d)),
            _ if none_is_null(axis).is_null() => Some(None),
            _ => Some(Some(integer(axis)? as isize)),
        }
    }
}

pub fn none_is_null(x: *mut PyObject) -> *mut PyObject {
    if x == unsafe { ffi::Py_None() } {
        null_mut()
    } else {
        x
    }
}

/// Where the elements of a new array are. Strides count elements.
pub unsafe fn target<O>(new: *mut PyObject) -> (*mut O, [isize; MAX_NDIM]) {
    unsafe {
        let f = crate::array::of(new);
        let mut strides = [0; MAX_NDIM];
        for (i, s) in strides[..f.nd as usize].iter_mut().enumerate() {
            *s = *f.strides.add(i) / size_of::<O>() as isize;
        }
        (f.data.cast(), strides)
    }
}

/// An array, not a single number.
pub unsafe fn array(t: &Types, obj: *mut PyObject) -> Option<Operand> {
    if obj.is_null() {
        return None;
    }
    let a = unsafe { Operand::from_array(fields(t, obj)?)? };
    (a.ndim > 0).then_some(a)
}

/// The axis to work on. Without one, all axes become one row.
pub unsafe fn pick_axis(
    a: &mut Operand,
    axis: *mut PyObject,
    default: Option<i64>,
) -> Option<usize> {
    unsafe {
        let axis = match default {
            Some(i) if axis.is_null() => i,
            _ if none_is_null(axis).is_null() => {
                a.flatten();
                0
            }
            _ => integer(axis)?,
        };
        position(axis, a.ndim)
    }
}

/// An index, where negative ones count from the end.
pub fn position(i: i64, len: usize) -> Option<usize> {
    let i = if i < 0 { i + len as i64 } else { i };
    usize::try_from(i).ok().filter(|&i| i < len)
}

pub unsafe fn is_text(x: *mut PyObject, options: &[&CStr]) -> bool {
    unsafe {
        ffi::PyUnicode_CheckExact(x) != 0
            && options
                .iter()
                .any(|o| ffi::PyUnicode_CompareWithASCIIString(x, o.as_ptr()) == 0)
    }
}

/// A list or tuple of exactly `int`s, or one of them.
pub unsafe fn integers(x: *mut PyObject) -> Option<Vec<i64>> {
    unsafe { items(x)?.into_iter().map(|x| integer(x)).collect() }
}

/// What a list or tuple holds. Anything else stands for itself.
pub unsafe fn items(x: *mut PyObject) -> Option<Vec<*mut PyObject>> {
    unsafe {
        if x.is_null() {
            None
        } else if ffi::PyList_CheckExact(x) != 0 {
            let n = ffi::PyList_Size(x);
            Some((0..n).map(|i| ffi::PyList_GetItem(x, i)).collect())
        } else if ffi::PyTuple_CheckExact(x) != 0 {
            let n = ffi::PyTuple_Size(x);
            Some((0..n).map(|i| ffi::PyTuple_GetItem(x, i)).collect())
        } else {
            Some(vec![x])
        }
    }
}

/// The axis that `sort` and `argsort` get, and whether equal elements have to keep their order.
unsafe fn sort_options(
    args: &[*mut PyObject],
    named: &Named,
) -> Option<([*mut PyObject; 2], bool)> {
    unsafe {
        let names = [c"a", c"axis", c"kind", c"order", c"stable", c"descending"];
        let [a, axis, kind, order, stable, descending] = arguments(names, 4, args, named)?;
        let (kind, stable) = (none_is_null(kind), none_is_null(stable));
        if !none_is_null(order).is_null()
            || flag(none_is_null(descending))?
            || !kind.is_null() && !stable.is_null()
        {
            return None;
        }
        let kind_is = |options| !kind.is_null() && is_text(kind, options);
        let stable = flag(stable)? || kind_is(&[c"stable", c"mergesort"]);
        let known = stable || kind.is_null() || kind_is(&[c"quicksort", c"heapsort"]);
        known.then_some(([a, axis], stable))
    }
}

/// Which elements of a row end up where they belong.
enum Sorted {
    All,
    /// Only those at these positions, which ascend.
    At(Vec<usize>),
}

impl Sorted {
    unsafe fn options(
        args: &[*mut PyObject],
        named: &Named,
    ) -> Option<([*mut PyObject; 2], Vec<i64>)> {
        unsafe {
            let names = [c"a", c"kth", c"axis", c"kind", c"order"];
            let [a, kth, axis, kind, order] = arguments(names, 5, args, named)?;
            if !none_is_null(order).is_null()
                || !kind.is_null() && !is_text(kind, &[c"introselect"])
            {
                return None;
            }
            Some(([a, axis], integers(kth)?))
        }
    }

    fn at(kth: &[i64], len: usize) -> Option<Sorted> {
        let at: Option<Vec<_>> = kth.iter().map(|&i| position(i, len)).collect();
        let mut at = at?;
        at.sort_unstable();
        Some(Sorted::At(at))
    }
}

/// `a.sort()`
pub unsafe fn sort(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let ([a_o, axis_o], stable) = sort_options(args, named)?;
        if t.native {
            if axis_o == ffi::Py_None() {
                return None;
            }
            let (a, _) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, Some(-1))?.unwrap_or(-1);
            let run = || sort_dyn::sort_inplace(&a, axis, stable);
            if a.len() >= DETACH_FROM {
                py.detach(run)
            } else {
                run()
            }
            .ok()?;
            return Some(ffi::Py_NewRef(ffi::Py_None()));
        }
        in_place(py, t, a_o, axis_o, stable, |_| Some(Sorted::All))
    }
}

/// `numpy.sort(a)`
pub unsafe fn sorted(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let ([a_o, axis_o], stable) = sort_options(args, named)?;
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, Some(-1))?;
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::sort(&a, axis, stable))
            } else {
                sort_dyn::sort(&a, axis, stable)
            }
            .ok()?;
            return Some(to_py(py, res, Some(num), false));
        }
        sorted_copy(py, t, a_o, axis_o, stable, |_| Some(Sorted::All))
    }
}

/// `a.partition(kth)`
pub unsafe fn partition(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let ([a_o, axis_o], kth) = Sorted::options(args, named)?;
        if t.native {
            if axis_o == ffi::Py_None() {
                return None;
            }
            let (a, _) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, Some(-1))?.unwrap_or(-1);
            let kth_isize: Vec<isize> = kth.into_iter().map(|k| k as isize).collect();
            let run = || sort_dyn::partition_inplace(&a, &kth_isize, axis);
            if a.len() >= DETACH_FROM {
                py.detach(run)
            } else {
                run()
            }
            .ok()?;
            return Some(ffi::Py_NewRef(ffi::Py_None()));
        }
        in_place(py, t, a_o, axis_o, false, |n| Sorted::at(&kth, n))
    }
}

/// `numpy.partition(a, kth)`
pub unsafe fn partitioned(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let ([a_o, axis_o], kth) = Sorted::options(args, named)?;
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, Some(-1))?;
            let kth_isize: Vec<isize> = kth.into_iter().map(|k| k as isize).collect();
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::partition(&a, &kth_isize, axis))
            } else {
                sort_dyn::partition(&a, &kth_isize, axis)
            }
            .ok()?;
            return Some(to_py(py, res, Some(num), false));
        }
        sorted_copy(py, t, a_o, axis_o, false, |n| Sorted::at(&kth, n))
    }
}

unsafe fn in_place(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    axis: *mut PyObject,
    stable: bool,
    what: impl FnOnce(usize) -> Option<Sorted>,
) -> Output {
    unsafe {
        let mut a = array(t, obj)?;
        let repeats = (0..a.ndim).any(|i| a.shape[i] > 1 && a.strides[i] == 0);
        let flags = fields(t, obj)?.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE);
        if flags != NPY_ARRAY_WRITEABLE || repeats || axis == ffi::Py_None() {
            return None;
        }
        let axis = pick_axis(&mut a, axis, Some(-1))?;
        let what = what(a.shape[axis])?;
        let strides = a.elements(a.shape());
        sort_to(py, &a, axis, stable, &what, (a.data().cast_mut(), strides))?;
        Some(ffi::Py_NewRef(ffi::Py_None()))
    }
}

unsafe fn sorted_copy(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    axis: *mut PyObject,
    stable: bool,
    what: impl FnOnce(usize) -> Option<Sorted>,
) -> Output {
    unsafe {
        let mut a = array(t, obj)?;
        let axis = pick_axis(&mut a, axis, Some(-1))?;
        let what = what(a.shape[axis])?;
        if stable && a.kind.is_float() {
            return None; // see `sort_to`
        }
        let strides = a.elements(a.shape());
        let order = memory_order(a.shape(), &[&strides[..a.ndim]])?;
        let new = new_array(py, t, a.type_num, a.shape(), order);
        if !new.is_null() {
            let out = with_type!(a.kind, T => {
                let (data, strides) = target::<T>(new);
                (data.cast(), strides)
            });
            sort_to(py, &a, axis, stable, &what, out)?;
        }
        Some(new)
    }
}

/// `None`, before anything is written, if the order of equal elements matters: -0.0 and 0.0 are
/// equal, but not the same.
unsafe fn sort_to(
    py: Python<'_>,
    a: &Operand,
    axis: usize,
    stable: bool,
    what: &Sorted,
    out: (*mut u8, [isize; MAX_NDIM]),
) -> Option<()> {
    if stable && a.kind.is_float() {
        return None;
    }
    unsafe {
        let shape = a.shape();
        let strides = a.elements(shape);
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(a.kind, T => {
                let a = (a.data().cast::<T>(), &strides[..shape.len()]);
                let out = (out.0.cast::<T>(), &out.1[..shape.len()]);
                match what {
                    Sorted::All => raw::sort_rows(shape, axis, a, out),
                    Sorted::At(at) => raw::partition_rows(shape, axis, at, a, out),
                }
            })
        });
        Some(())
    }
}

/// `numpy.argsort(a)`, where equal elements always keep their order.
pub unsafe fn argsort(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let ([a_o, axis_o], _) = sort_options(args, named)?;
        if t.native {
            let (a, _) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, Some(-1))?;
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::argsort(&a, axis))
            } else {
                sort_dyn::argsort(&a, axis)
            }
            .ok()?;
            return Some(to_py(py, res, None, false));
        }
        positions(py, t, a_o, axis_o, |_| Some(Sorted::All))
    }
}

/// `numpy.argpartition(a, kth)`
pub unsafe fn argpartition(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let ([a_o, axis_o], kth) = Sorted::options(args, named)?;
        if t.native {
            let (a, _) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, Some(-1))?;
            let kth_isize: Vec<isize> = kth.into_iter().map(|k| k as isize).collect();
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::argpartition(&a, &kth_isize, axis))
            } else {
                sort_dyn::argpartition(&a, &kth_isize, axis)
            }
            .ok()?;
            return Some(to_py(py, res, None, false));
        }
        positions(py, t, a_o, axis_o, |n| Sorted::at(&kth, n))
    }
}

unsafe fn positions(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    axis: *mut PyObject,
    what: impl FnOnce(usize) -> Option<Sorted>,
) -> Output {
    unsafe {
        let mut a = array(t, obj)?;
        let axis = pick_axis(&mut a, axis, Some(-1))?;
        let what = what(a.shape[axis])?;
        let shape = a.shape();
        let new = new_array(py, t, Kind::POSITION.type_num(), shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let (out, so) = target::<usize>(new);
        let (strides, out) = (a.elements(shape), (out, &so[..shape.len()]));
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(a.kind, T => {
                let a = (a.data().cast::<T>(), &strides[..shape.len()]);
                match &what {
                    Sorted::All => raw::argsort_rows(shape, axis, a, out),
                    Sorted::At(at) => raw::argpartition_rows(shape, axis, at, a, out),
                }
            })
        });
        Some(new)
    }
}

/// `numpy.cumsum(a)`
pub unsafe fn cumsum(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { accumulate(py, t, args, named, false) }
}

/// `numpy.cumprod(a)`
pub unsafe fn cumprod(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { accumulate(py, t, args, named, true) }
}

unsafe fn accumulate(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    multiply: bool,
) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"dtype", c"out"];
        let [a_o, axis_o, dtype, out] = arguments(names, 4, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, None)?;
            let sum_d = sort_dyn::sum_dtype(a.dtype()).ok()?;
            let out_num = if sum_d == a.dtype() {
                num
            } else {
                type_num(sum_d)?
            };
            let dtype = none_is_null(dtype);
            if !dtype.is_null() {
                let matches_py = is_dtype(py, dtype, out_num)
                    || Borrowed::from_ptr(py, dtype)
                        .cast::<crate::native::PyDType>()
                        .is_ok_and(|d| d.get().0 == sum_d);
                if !matches_py {
                    return None;
                }
            }
            let is_float = matches!(a.dtype(), DType::F32 | DType::F64);
            if is_float {
                PY_UFUNC_API.PyUFunc_clearfperr(py);
            }
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::accumulate(&a, axis, multiply))
            } else {
                sort_dyn::accumulate(&a, axis, multiply)
            }
            .ok()?;
            if is_float {
                let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
                if errors != 0 && (t.report)(c"accumulate".as_ptr(), errors) < 0 {
                    return Some(null_mut());
                }
            }
            return Some(to_py(py, res, Some(out_num), false));
        }
        let mut a = array(t, a_o)?;
        let axis = pick_axis(&mut a, axis_o, None)?;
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
        let new = new_array(py, t, type_num, shape, order);
        if new.is_null() {
            return Some(new);
        }
        let errors = watched(py, a.kind, shape.iter().product(), || {
            with_type!(a.kind, T => {
                type Sum = <T as Reduce>::Sum;
                let (out, so) = target::<Sum>(new);
                let a = (a.data().cast::<T>(), &strides[..shape.len()]);
                let out = (out, &so[..shape.len()]);
                if multiply {
                    raw::accumulate::<T, Sum>(shape, axis, a, out, Sum::multiply)
                } else {
                    raw::accumulate::<T, Sum>(shape, axis, a, out, Sum::add)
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

/// `numpy.searchsorted(a, v, side='left')`
pub unsafe fn searchsorted(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"a", c"v", c"side", c"sorter"];
        let [a_o, v_o, side, sorter] = arguments(names, 4, args, named)?;
        if v_o.is_null() || !none_is_null(sorter).is_null() {
            return None;
        }
        let side = match side {
            _ if side.is_null() || is_text(side, &[c"left"]) => Side::Left,
            _ if is_text(side, &[c"right"]) => Side::Right,
            _ => return None,
        };
        if t.native {
            let (a, _) = dyn_operand(py, a_o)?;
            if a.ndim() != 1 {
                return None;
            }
            let owned_v;
            let (sv, work) = if ffi::PyFloat_CheckExact(v_o) != 0 {
                (SearchValue::Float(ffi::PyFloat_AsDouble(v_o)), a.len())
            } else if ffi::PyLong_CheckExact(v_o) != 0 {
                let mut overflow = 0;
                let x = ffi::PyLong_AsLongLongAndOverflow(v_o, &mut overflow);
                if overflow != 0 {
                    return None;
                }
                (SearchValue::Int(x), a.len())
            } else {
                let (v, _) = dyn_operand(py, v_o)?;
                let w = a.len().max(v.len());
                owned_v = v;
                (SearchValue::Array(&owned_v), w)
            };
            let res = if work >= DETACH_FROM {
                py.detach(|| sort_dyn::searchsorted(&a, sv, side))
            } else {
                sort_dyn::searchsorted(&a, sv, side)
            }
            .ok()?;
            return Some(to_py(py, res, None, true));
        }
        let mut a = array(t, a_o)?;
        let mut v = Operand::new(py, t, v_o)?;
        if a.ndim != 1 {
            return None;
        }
        // Python's numbers count as int64 and float64 here, whatever the array is.
        let kind = a.kind.promote(v.kind);
        if v.weight != Weight::Typed {
            v.settle(kind)?;
        }
        a.convert(kind);
        v.convert(kind);

        let shape = v.shape();
        let mut element = 0u64;
        let (new, (out, so)) = if v.ndim == 0 {
            (null_mut(), ((&raw mut element).cast(), [0; MAX_NDIM]))
        } else {
            let new = new_array(py, t, Kind::POSITION.type_num(), shape, 0);
            if new.is_null() {
                return Some(new);
            }
            (new, target::<usize>(new))
        };
        let (n, step) = (a.shape[0], a.strides[0] / kind.size() as isize);
        let strides = v.elements(shape);
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(kind, T => {
                let get = |i| *a.data().cast::<T>().offset(i as isize * step);
                let v = (v.data().cast::<T>(), &strides[..shape.len()]);
                raw::search(n, get, side, shape, v, (out, &so[..shape.len()]))
            })
        });
        if new.is_null() {
            return Some(new_scalar(py, Kind::POSITION.type_num(), out.cast()));
        }
        Some(new)
    }
}

/// `numpy.median(a)`
pub unsafe fn median(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"axis", c"out", c"overwrite_input", c"keepdims"];
        let [a_o, axis_o, out, overwrite, keepdims] = arguments(names, 5, args, named)?;
        if !none_is_null(out).is_null() || flag(overwrite)? || flag(keepdims)? {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let axis = parse_dyn_axis(axis_o, None)?;
            let out_num = if matches!(a.dtype(), DType::F32 | DType::F64) {
                Some(num)
            } else {
                None
            };
            PY_UFUNC_API.PyUFunc_clearfperr(py);
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::median(&a, axis))
            } else {
                sort_dyn::median(&a, axis)
            };
            let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
            if errors != 0 {
                return None;
            }
            return Some(to_py(py, res.ok()?, out_num, true));
        }
        let mut a = array(t, a_o)?;
        let axis = pick_axis(&mut a, axis_o, None)?;
        let n = a.shape[axis];
        let at = [n.checked_sub(1)? / 2, n / 2];
        let type_num = if a.kind.is_float() {
            a.type_num
        } else {
            Kind::F64.type_num()
        };
        with_type!(a.kind, T => {
            type Mean = <T as Reduce>::Mean;
            from_rows::<T, Mean>(py, t, &a, axis, &at, (type_num, &[]), |sorted, out, _| {
                let [low, high]: [Mean; 2] = at.map(|i| Cast::cast(sorted(i)));
                // A sum starts at 0.0, which turns -0.0 into 0.0.
                let low = Mean::default().add(low);
                out.write(match at[0] == at[1] {
                    true => low,
                    false => T::average(low.add(high), 2.0),
                })
            })
        })
    }
}

/// Calls `f(sorted, out, step)` for every row along `axis`, where `sorted(i)` is what the sorted row
/// has at `i`, one of `at`. In the result the axis is replaced by those in front, whose elements are
/// `step` apart. `None` if there are NaN or floating point errors.
unsafe fn from_rows<T: Reduce, O: Element>(
    py: Python<'_>,
    t: &Types,
    a: &Operand,
    axis: usize,
    at: &[usize],
    (type_num, front): (c_int, &[usize]),
    f: impl Fn(&dyn Fn(usize) -> T, *mut O, isize),
) -> Output {
    unsafe {
        let shape = a.shape();
        let strides = a.elements(shape);
        if memory_order(shape, &[&strides[..a.ndim]]) != Some(0) {
            return None; // the result may be in another order
        }
        let mut left = front.to_vec();
        left.extend((0..a.ndim).filter(|&i| i != axis).map(|i| shape[i]));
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
        let mut rows = so[front.len()..left.len()].to_vec();
        rows.insert(axis, 0);
        let mut clean = true;
        let errors = watched(py, Kind::F64, shape.iter().product(), || {
            let a = (a.data().cast::<T>(), &strides[..shape.len()]);
            clean = raw::quantile_rows(shape, axis, at, a, (out, &rows), |sorted, out| {
                f(sorted, out, so[0])
            });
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

/// `numpy.percentile(a, q)`
pub unsafe fn percentile(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { quantiles(py, t, args, named, true) }
}

/// `numpy.quantile(a, q)`
pub unsafe fn quantile(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { quantiles(py, t, args, named, false) }
}

unsafe fn quantiles(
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
        ];
        let [a, q, axis, out, overwrite, method, keepdims] = arguments(names, 7, args, named)?;
        if !none_is_null(out).is_null()
            || flag(overwrite)?
            || flag(keepdims)?
            || !method.is_null() && !is_text(method, &[c"linear"])
        {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a)?;
            if a.ndim() == 0 {
                return None;
            }
            let many = ffi::PyList_CheckExact(q) != 0 || ffi::PyTuple_CheckExact(q) != 0;
            let mut floats = percent;
            let mut qs = Vec::new();
            for x in items(q)? {
                let v = match ffi::PyFloat_CheckExact(x) != 0 {
                    true => {
                        floats = true;
                        ffi::PyFloat_AsDouble(x)
                    }
                    false => integer(x)? as f64,
                };
                qs.push(v);
            }
            if !floats || qs.is_empty() || a.dtype() == DType::Bool {
                return None;
            }
            let axis = parse_dyn_axis(axis, None)?;
            let out_num = if a.dtype() == DType::F32 && !many || a.dtype() == DType::F64 {
                Some(num)
            } else {
                None
            };
            PY_UFUNC_API.PyUFunc_clearfperr(py);
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::quantiles(&a, &qs, many, percent, axis))
            } else {
                sort_dyn::quantiles(&a, &qs, many, percent, axis)
            };
            let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
            if errors != 0 {
                return None;
            }
            return Some(to_py(py, res.ok()?, out_num, !many));
        }
        let mut a = array(t, a)?;
        // A single number has no type and does not turn float32 into float64, a list does.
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
        // With integers only, NumPy picks elements and does not compute.
        if !floats || qs.is_empty() || a.kind == Kind::Bool {
            return None;
        }
        let axis = pick_axis(&mut a, axis, None)?;
        let n = a.shape[axis];
        if n == 0 {
            return None;
        }
        let places: Vec<_> = qs.iter().map(|&q| raw::quantile_at(n, q)).collect();
        let mut at: Vec<_> = places.iter().flat_map(|p| [p.0, p.1]).collect();
        at.sort_unstable();
        let front = if many { &[qs.len()][..] } else { &[] };
        let overflow = std::cell::Cell::new(false);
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
                from_rows::<$t, $o>(py, t, &a, axis, &at, ($type_num, front), |sorted, out, step| {
                    for (i, &(low, high, t)) in places.iter().enumerate() {
                        let (a, b) = (sorted(low), sorted(high));
                        // In the type of the array, where it can overflow. NumPy warns then.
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
                })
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

/// `numpy.unique(a)`
pub unsafe fn unique(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [
            c"ar",
            c"return_index",
            c"return_inverse",
            c"return_counts",
            c"axis",
            c"equal_nan",
            c"sorted",
        ];
        let [a_o, index, inverse, counts, axis, equal_nan, sorted] =
            arguments(names, 5, args, named)?;
        let wanted = [flag(index)?, flag(inverse)?, flag(counts)?];
        for default in [equal_nan, sorted] {
            if !default.is_null() && !flag(default)? {
                return None;
            }
        }
        if !none_is_null(axis).is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| sort_dyn::unique(&a, wanted[0], wanted[1], wanted[2]))
            } else {
                sort_dyn::unique(&a, wanted[0], wanted[1], wanted[2])
            }
            .ok()?;
            let values = to_py(py, res.values, Some(num), false);
            if wanted == [false; 3] || values.is_null() {
                return Some(values);
            }
            let mut results = vec![values];
            for opt in [res.indices, res.inverse, res.counts].into_iter().flatten() {
                results.push(to_py(py, opt, None, false));
            }
            return Some(tuple(results));
        }
        let mut a = array(t, a_o)?;
        let (ndim, shape) = (a.ndim, a.shape);
        a.flatten();
        let n = a.shape[0];
        with_type!(a.kind, T => {
            let data: &[T] = match n {
                0 => &[],
                _ => std::slice::from_raw_parts(a.data().cast(), n),
            };
            let mut found = (vec![], vec![], vec![], vec![]);
            watched(py, Kind::Bool, n, || {
                let ranks = || data.iter().map(|x| x.rank()).collect();
                found = if wanted == [false; 3] {
                    (raw::distinct::<T>(ranks()), vec![], vec![], vec![])
                } else if wanted == [false, false, true] {
                    let (values, counts) = raw::distinct_counts::<T>(ranks());
                    (values, vec![], vec![], counts)
                } else {
                    raw::distinct_all(data)
                };
            });
            let (values, index, inverse, counts) = found;
            let values = row(py, t, a.type_num, &[values.len()], &values);
            if wanted == [false; 3] || values.is_null() {
                return Some(values);
            }
            let mut results = vec![values];
            let all = [
                (&index, &[index.len()][..]),
                (&inverse, &shape[..ndim]),
                (&counts, &[counts.len()]),
            ];
            for (_, (data, shape)) in wanted.iter().zip(all).filter(|x| *x.0) {
                results.push(row(py, t, Kind::POSITION.type_num(), shape, data));
            }
            Some(tuple(results))
        })
    }
}

/// A new array with these elements in row-major order.
pub unsafe fn row<T: Copy>(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    shape: &[usize],
    data: &[T],
) -> *mut PyObject {
    unsafe {
        let new = new_array(py, t, type_num, shape, 0);
        if !new.is_null() {
            let out = target::<T>(new).0;
            out.copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
        new
    }
}

/// Takes the references. Null if one of them is.
pub unsafe fn tuple(items: Vec<*mut PyObject>) -> *mut PyObject {
    unsafe {
        let result = match items.iter().any(|x| x.is_null()) {
            true => null_mut(),
            false => ffi::PyTuple_New(items.len() as isize),
        };
        for (i, item) in items.into_iter().enumerate() {
            if result.is_null() {
                ffi::Py_XDECREF(item);
            } else {
                ffi::PyTuple_SetItem(result, i as isize, item);
            }
        }
        result
    }
}
