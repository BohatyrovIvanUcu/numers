//! Picking elements by position or condition, and counting them.

use std::ffi::c_int;
use std::ptr::null_mut;

use numers::raw::{self, RawBool};
use numers::{Cast, Element, MAX_NDIM, Reduce};
use numpy::npyffi::{NPY_ARRAY_WRITEABLE, NPY_TYPES};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, adopt, fields, plain};
use crate::function::{Named, arguments};
use crate::linalg::watched;
use crate::operand::{Kind, Operand, with_type};
use crate::reduce::{flag, integer};
use crate::sort::{array, integers, items, none_is_null, pick_axis, position, row, target, tuple};
use crate::ufunc::{WARN_ON_WRITE, new_array, new_scalar};

type Output = Option<*mut PyObject>;

/// Positions on an axis of length `len`, and the shape they come in. `None` if one is too large,
/// NumPy explains that best.
pub(crate) unsafe fn places(
    t: &Types,
    x: *mut PyObject,
    len: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    unsafe {
        if fields(t, x).is_none() {
            let many = ffi::PyList_CheckExact(x) != 0 || ffi::PyTuple_CheckExact(x) != 0;
            let at = integers(x)?;
            let shape = if many { vec![at.len()] } else { vec![] };
            if many && at.is_empty() {
                return None; // an empty list is an array of floats
            }
            let at: Option<Vec<_>> = at.into_iter().map(|i| position(i, len)).collect();
            return Some((at?, shape));
        }
        let mut x = array(t, x)?;
        let strides = x.elements(x.shape());
        // The result has the order of the positions in memory.
        let order = crate::ufunc::memory_order(x.shape(), &[&strides[..x.ndim]]);
        if matches!(x.kind, Kind::Bool | Kind::U64) || x.kind.is_float() || order != Some(0) {
            return None;
        }
        let shape = x.shape().to_vec();
        x.flatten();
        let n = x.shape[0];
        let mut at = Vec::with_capacity(n);
        let mut inside = true;
        macro_rules! run {
            ($($kind:ident $t:ty,)*) => {
                match x.kind {
                    $(Kind::$kind => {
                        let data = x.data().cast::<$t>();
                        at.extend((0..n).map(|i| {
                            let i = *data.add(i) as i64;
                            let i = if i < 0 { i + len as i64 } else { i } as usize;
                            inside &= i < len;
                            i
                        }));
                    })*
                    _ => return None,
                }
            };
        }
        run!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32,);
        inside.then_some((at, shape))
    }
}

/// `numpy.take(a, indices, axis=None)`
pub unsafe fn take(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"indices", c"axis", c"out", c"mode"];
        let [a, indices, axis, out, mode] = arguments(names, 5, args, named)?;
        if indices.is_null() || !none_is_null(out).is_null() || !mode.is_null() {
            return None;
        }
        let mut a = array(t, a)?;
        let axis = pick_axis(&mut a, axis, None)?;
        let (at, shape) = places(t, indices, a.shape[axis])?;
        take_from(py, t, &a, axis, &at, &shape)
    }
}

unsafe fn take_from(
    py: Python<'_>,
    t: &Types,
    a: &Operand,
    axis: usize,
    at: &[usize],
    at_shape: &[usize],
) -> Output {
    unsafe {
        let shape = a.shape();
        let left = [&shape[..axis], at_shape, &shape[axis + 1..]].concat();
        if left.len() > MAX_NDIM {
            return None;
        }
        let strides = a.elements(shape);
        let run = |out: *mut u8| {
            with_type!(a.kind, T => raw::take::<T>(
                shape, axis, (a.data().cast(), &strides[..shape.len()]), at, out.cast()))
        };
        if left.is_empty() {
            let mut element = 0u64;
            let out = (&raw mut element).cast();
            run(out);
            return Some(new_scalar(py, a.type_num, out));
        }
        let new = new_array(py, t, a.type_num, &left, 0);
        if !new.is_null() {
            let out = target::<u8>(new).0;
            watched(py, Kind::Bool, left.iter().product(), || run(out));
        }
        Some(new)
    }
}

/// `a[key]` where the key is an array of positions or conditions. `None` for other keys.
pub unsafe fn get(py: Python<'_>, t: &Types, obj: *mut PyObject, key: *mut PyObject) -> Output {
    unsafe {
        let is_array = fields(t, key).is_some();
        let fancy = |x| {
            ffi::PyList_Check(x) != 0
                || numpy::npyffi::PyArray_Check(py, x) != 0
                || ffi::Py_TYPE(x) == t.native_type
        };
        let parts = || items(key).into_iter().flatten();
        if !fancy(key) && !(ffi::PyTuple_CheckExact(key) != 0 && parts().any(fancy)) {
            return None;
        }
        if (is_array || ffi::PyList_CheckExact(key) != 0)
            && let Some(result) = picked(py, t, obj, key, is_array)
        {
            return Some(result);
        }
        // A copy: NumPy makes it from a plain array, so that it owns its data. Fields of structured
        // arrays are views.
        const VOID: c_int = 20;
        if fields(t, obj).is_none_or(|f| (*f.descr).fields.type_num == VOID) {
            return None;
        }
        let plain = plain(py, t, obj);
        if plain.is_null() {
            return Some(plain);
        }
        // NumPy's views for numers arrays in the key, which NumPy would not see as arrays.
        let key = match crate::native::to_numpy(
            py,
            &Bound::from_borrowed_ptr(py, key),
            &mut Vec::new(),
        ) {
            Ok(key) => key,
            Err(e) => {
                ffi::Py_DECREF(plain);
                e.restore(py);
                return Some(null_mut());
            }
        };
        let result = ffi::PyObject_GetItem(plain, key.as_ptr());
        ffi::Py_DECREF(plain);
        Some(adopt(t, result))
    }
}

unsafe fn picked(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    key: *mut PyObject,
    is_array: bool,
) -> Output {
    unsafe {
        let a = array(t, obj)?;
        if is_array && array(t, key)?.kind == Kind::Bool {
            return select(py, t, &a, &array(t, key)?);
        }
        // With more axes NumPy does not always give the result in row-major order.
        let strides = a.elements(a.shape());
        if a.ndim > 1 && crate::ufunc::memory_order(a.shape(), &[&strides[..a.ndim]]) != Some(0) {
            return None;
        }
        let (at, shape) = places(t, key, a.shape[0])?;
        take_from(py, t, &a, 0, &at, &shape)
    }
}

pub(crate) unsafe fn count(py: Python<'_>, a: &Operand) -> usize {
    let mut found = 0;
    unsafe {
        let shape = a.shape();
        let (strides, zeros) = (a.elements(shape), [0; MAX_NDIM]);
        let zeros = &zeros[..shape.len()];
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(a.kind, T => raw::fold::<1, T, (), usize>(
                shape,
                (a.data().cast(), &strides[..shape.len()]),
                (&(), zeros),
                (&raw mut found, zeros),
                |x, _| x.truthy() as usize,
                |x, y| x + y,
                usize::MAX,
                usize::MAX,
            ))
        });
    }
    found
}

pub(crate) unsafe fn select(py: Python<'_>, t: &Types, a: &Operand, mask: &Operand) -> Output {
    unsafe {
        let shape = a.shape();
        let strides = a.elements(shape);
        // The blocks that remain keep the order of the array in memory.
        let order = crate::ufunc::memory_order(shape, &[&strides[..a.ndim]]);
        if shape.get(..mask.ndim) != Some(mask.shape()) || mask.ndim < a.ndim && order != Some(0) {
            return None;
        }
        let count = count(py, mask);
        let left = [&[count], &shape[mask.ndim..]].concat();
        let new = new_array(py, t, a.type_num, &left, 0);
        if !new.is_null() {
            let (sa, sm) = (a.elements(shape), mask.elements(mask.shape()));
            let mask = (mask.data().cast::<RawBool>(), &sm[..mask.ndim]);
            watched(py, Kind::Bool, shape.iter().product(), || {
                with_type!(a.kind, T => raw::compress::<T>(
                    shape,
                    (a.data().cast(), &sa[..shape.len()]),
                    mask,
                    count,
                    target(new).0,
                ))
            });
        }
        Some(new)
    }
}

/// `a[mask] = number`. `None` means that NumPy has to do it, nothing has changed then.
pub unsafe fn fill(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    key: *mut PyObject,
    value: *mut PyObject,
) -> Option<()> {
    unsafe {
        fields(t, key)?;
        let (a, mask) = (array(t, obj)?, array(t, key)?);
        let mut value = Operand::new(py, t, value)?;
        let flags = fields(t, obj)?.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE);
        let shape = a.shape();
        let repeats = (0..a.ndim).any(|i| a.shape[i] > 1 && a.strides[i] == 0);
        let ((lo, hi), (from, to)) = (a.extent(), mask.extent());
        if mask.kind != Kind::Bool
            || value.ndim != 0
            || flags != NPY_ARRAY_WRITEABLE
            || shape.get(..mask.ndim) != Some(mask.shape())
            || repeats
            || from < hi && lo < to
        {
            return None;
        }
        value.settle(a.kind)?;
        if value.kind != a.kind {
            return None;
        }
        let sa = a.elements(shape);
        let mut sm = [0; MAX_NDIM];
        sm[..mask.ndim].copy_from_slice(&mask.strides[..mask.ndim]);
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(a.kind, T => {
                let value = *value.data().cast::<T>();
                let a = a.data().cast_mut().cast::<T>();
                raw::binary::<T, RawBool, T>(
                    shape,
                    (a, &sa[..shape.len()]),
                    (mask.data().cast(), &sm[..shape.len()]),
                    (a, &sa[..shape.len()]),
                    |x, hit| if hit.into() { value } else { x },
                )
            })
        });
        Some(())
    }
}

/// `numpy.nonzero(a)`
pub unsafe fn nonzero(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        Some(tuple(columns(py, t, &array(t, a)?)))
    }
}

/// `numpy.flatnonzero(a)`
pub unsafe fn flatnonzero(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        let mut a = array(t, a)?;
        a.flatten();
        columns(py, t, &a).pop()
    }
}

/// One array for each axis. One of them is null if there is not enough memory.
pub(crate) unsafe fn columns(py: Python<'_>, t: &Types, a: &Operand) -> Vec<*mut PyObject> {
    unsafe {
        let (count, shape) = (count(py, a), a.shape());
        let new = || new_array(py, t, Kind::POSITION.type_num(), &[count], 0);
        let columns: Vec<_> = shape.iter().map(|_| new()).collect();
        if !columns.iter().any(|c| c.is_null()) {
            let out: Vec<_> = columns.iter().map(|&c| target::<usize>(c).0).collect();
            let strides = a.elements(shape);
            watched(py, Kind::Bool, shape.iter().product(), || {
                with_type!(a.kind, T => raw::nonzero::<T>(
                    shape, (a.data().cast(), &strides[..shape.len()]), count, &out))
            });
        }
        columns
    }
}

/// `numpy.count_nonzero(a)`
pub unsafe fn count_nonzero(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a, axis, keepdims] = arguments([c"a", c"axis", c"keepdims"], 2, args, named)?;
        if !none_is_null(axis).is_null() || flag(keepdims)? {
            return None;
        }
        let mut count = count(py, &array(t, a)?);
        let data = (&raw mut count).cast();
        Some(new_scalar(py, Kind::POSITION.type_num(), data))
    }
}

/// `numpy.bincount(x, weights=None, minlength=0)`
pub unsafe fn bincount(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"x", c"weights", c"minlength"];
        let [x, weights, min_length] = arguments(names, 3, args, named)?;
        let mut x = array(t, x)?;
        let min_length = match min_length.is_null() {
            true => 0,
            false => usize::try_from(integer(min_length)?).ok()?,
        };
        // NumPy does not convert uint64.
        if x.ndim != 1 || x.shape[0] == 0 || x.kind.is_float() || x.kind == Kind::U64 {
            return None;
        }
        let n = x.shape[0];
        x.convert(Kind::I64);
        let step = x.strides[0] / 8;
        let values = || (0..n as isize).map(|i| *x.data().cast::<i64>().offset(i * step));
        let (low, high) = values().fold((0, 0), |(l, h), x| (x.min(l), x.max(h)));
        if low < 0 {
            return None;
        }
        let length = (high as usize + 1).max(min_length);
        let weights = none_is_null(weights);
        if weights.is_null() {
            let new = new_array(py, t, Kind::POSITION.type_num(), &[length], 0);
            if !new.is_null() {
                let out = target::<usize>(new).0;
                out.write_bytes(0, length);
                values().for_each(|x| *out.add(x as usize) += 1);
            }
            return Some(new);
        }
        let mut w = array(t, weights)?;
        if w.shape() != x.shape() {
            return None;
        }
        w.convert(Kind::F64);
        let new = new_array(py, t, Kind::F64.type_num(), &[length], 0);
        if !new.is_null() {
            let (out, step) = (target::<f64>(new).0, w.strides[0] / 8);
            out.write_bytes(0, length);
            for (i, x) in values().enumerate() {
                *out.add(x as usize) += *w.data().cast::<f64>().offset(i as isize * step);
            }
        }
        Some(new)
    }
}

/// NumPy finds the range of a 32-bit `long` (Windows) by subtracting without unsigned types.
const LONG_IS_32: bool = size_of::<std::ffi::c_long>() == 4;

/// `numpy.histogram(a, bins=10, range=None)` with a number of bins.
pub unsafe fn histogram(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"a", c"bins", c"range", c"density", c"weights"];
        let [obj, bins, range, density, weights] = arguments(names, 5, args, named)?;
        let a = array(t, obj)?;
        if flag(none_is_null(density))?
            || !none_is_null(weights).is_null()
            || a.kind == Kind::Bool
            || a.shape().contains(&0)
            || LONG_IS_32 && a.type_num == NPY_TYPES::NPY_LONG as c_int
        {
            return None;
        }
        if !bins.is_null() {
            integer(bins)?;
        }
        // NumPy computes the edges, and knows all the mistakes.
        let edges = || {
            let optional =
                |x| (!none_is_null(x).is_null()).then(|| Bound::from_borrowed_ptr(py, x));
            let bins = match bins.is_null() {
                true => 10i64.into_pyobject(py)?.into_any(),
                false => Bound::from_borrowed_ptr(py, bins),
            };
            // NumPy's view, which NumPy does not hand back to numers.
            let a = crate::native::numpy_of(py, obj);
            if a.is_null() {
                return Err(PyErr::fetch(py));
            }
            let a = Bound::from_borrowed_ptr(py, a);
            py.import("numpy")?
                .getattr("histogram_bin_edges")?
                .call1((a, bins, optional(range)))
        };
        let edges = match edges() {
            Ok(edges) => adopt(t, edges.into_ptr()),
            Err(e) => {
                e.restore(py);
                return Some(null_mut());
            }
        };
        let counts = counts(py, t, &a, edges);
        match counts {
            Some(counts) => Some(tuple(vec![counts, edges])),
            None => {
                ffi::Py_DECREF(edges);
                None
            }
        }
    }
}

unsafe fn counts(py: Python<'_>, t: &Types, a: &Operand, edges: *mut PyObject) -> Output {
    unsafe {
        let edges = array(t, edges)?;
        let mut counts = vec![0usize; edges.shape[0] - 1];
        let shape = a.shape();
        let strides = a.elements(shape);
        let kind = if a.kind == Kind::F32 {
            Kind::F32
        } else {
            Kind::F64
        };
        if edges.kind != kind || edges.strides[0] != kind.size() as isize {
            return None;
        }
        let mut exact = true;
        let errors = watched(py, Kind::F64, shape.iter().product(), || {
            with_type!(a.kind, T => {
                let data = edges.data().cast::<<T as Reduce>::Mean>();
                let edges = std::slice::from_raw_parts(data, edges.shape[0]);
                // Larger integers are not exact as floats.
                let large = |x: &<T as Reduce>::Mean| Cast::<f64>::cast(*x).abs() >= (1u64 << 53) as f64;
                exact = T::FLOAT || !edges.iter().any(large);
                let a = (a.data().cast::<T>(), &strides[..shape.len()]);
                raw::histogram::<T>(shape, a, edges, &mut counts)
            })
        });
        if errors != 0 || !exact {
            return None;
        }
        let type_num: c_int = Kind::POSITION.type_num();
        Some(row(py, t, type_num, &[counts.len()], &counts))
    }
}
