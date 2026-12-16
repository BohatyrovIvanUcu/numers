//! Products of vectors and matrices: `a @ b`, `numpy.dot`, `numpy.cross` and the like.

use std::ffi::c_int;
use std::ptr::null_mut;

use numers::MAX_NDIM;
use numers::raw::{RawBool, binary, broadcast_shape, broadcast_strides, cross_raw, matmul_raw};
use numpy::npyffi::{NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE, PY_UFUNC_API};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, adopt, fields, plain, types};
use crate::operand::{Kind, Operand, with_type};
use crate::ufunc::{DETACH_FROM, Op, WARN_ON_WRITE, common, memory_order, new_array, new_scalar};

#[derive(Clone, Copy, PartialEq)]
pub enum Product {
    Matmul,
    Dot,
    Inner,
    Vdot,
}

/// `UFUNC_FPE_UNDERFLOW`
const UNDERFLOW: c_int = 4;

/// Runs `f` and returns the floating point errors that it caused. Other Python threads may run
/// meanwhile if there is a lot of `work`.
pub unsafe fn watched(py: Python<'_>, kind: Kind, work: usize, f: impl FnOnce()) -> c_int {
    unsafe {
        if kind.is_float() {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let thread = (work >= DETACH_FROM).then(|| ffi::PyEval_SaveThread());
        f();
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        if kind.is_float() {
            PY_UFUNC_API.PyUFunc_getfperr(py)
        } else {
            0
        }
    }
}

/// Two arrays, neither of them a single number, and their common type.
unsafe fn operands(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
) -> Option<([Operand; 2], Kind, c_int)> {
    unsafe {
        let [a, b] = *args else { return None };
        let x = [Operand::new(py, t, a)?, Operand::new(py, t, b)?];
        if x.iter().any(|x| x.ndim == 0) {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &x)?;
        Some((x, kind, type_num))
    }
}

/// Like [`product`], but the result goes to the existing array `out`.
pub unsafe fn product_into(
    py: Python<'_>,
    t: &Types,
    what: Product,
    args: &[*mut PyObject],
    out: *mut PyObject,
) -> Option<*mut PyObject> {
    const READY: c_int = NPY_ARRAY_WRITEABLE | NPY_ARRAY_C_CONTIGUOUS;
    unsafe {
        let f = fields(t, out)?;
        let target = Operand::from_array(f)?;
        if f.flags & (READY | WARN_ON_WRITE) != READY || target.ndim == 0 {
            return None;
        }
        // A new array first: `out` may overlap with the inputs.
        let new = product(py, t, what, args)?;
        if new.is_null() {
            return Some(new);
        }
        let made = match fields(t, new) {
            Some(made) => Operand::from_array(made)?,
            None => {
                ffi::Py_DECREF(new);
                return None; // a scalar
            }
        };
        let fits = made.type_num == target.type_num && made.shape() == target.shape();
        let copied = fits && crate::native::copy_into(py, out, new) == 0;
        ffi::Py_DECREF(new);
        match (fits, copied) {
            (false, _) => None, // NumPy converts the result or explains the mistake
            (_, true) => Some(ffi::Py_NewRef(out)),
            (_, false) => Some(null_mut()),
        }
    }
}

/// `None` means that NumPy has to do it, for example to explain why the shapes do not fit.
pub unsafe fn product(
    py: Python<'_>,
    t: &Types,
    what: Product,
    args: &[*mut PyObject],
) -> Option<*mut PyObject> {
    unsafe {
        let (mut x, kind, type_num) = operands(py, t, args)?;
        let [a, b] = &x;
        let most = match what {
            Product::Matmul => MAX_NDIM,
            Product::Dot | Product::Inner => 2,
            Product::Vdot => 1,
        };
        if a.ndim.max(b.ndim) > most {
            return None;
        }
        let (outer_a, outer_b) = (a.ndim.saturating_sub(2), b.ndim.saturating_sub(2));
        let (mut shape, stack) = broadcast_shape(&a.shape[..outer_a], &b.shape[..outer_b]).ok()?;
        let outer = |x: &Operand, n: usize| {
            broadcast_strides(&x.shape[..n], &x.strides[..n], &shape[..stack]).ok()
        };
        let (sa, sb) = (outer(a, outer_a)?, outer(b, outer_b)?);
        if memory_order(&shape[..stack], &[&sa[..stack], &sb[..stack]]) != Some(0) {
            return None; // a result in another order
        }
        x.iter_mut().for_each(|x| x.convert(kind));
        let [a, b] = &x;

        // The last two lengths and strides; a vector is a row on the left, a column on the right.
        let size = kind.size() as isize;
        let core = |x: &Operand| match x.ndim {
            1 => ([1, x.shape[0]], [0, x.strides[0] / size]),
            n => (
                [x.shape[n - 2], x.shape[n - 1]],
                [x.strides[n - 2] / size, x.strides[n - 1] / size],
            ),
        };
        let (([m, k], sa), ([l, n], sb)) = (core(a), core(b));
        let ([l, n], sb) = if b.ndim == 1 || what == Product::Inner {
            ([n, l], [sb[1], sb[0]])
        } else {
            ([l, n], sb)
        };
        if k != l {
            return None;
        }

        let strides = |x: &Operand, n: usize, core: [isize; 2]| {
            let mut s = outer(x, n)?.map(|s| s / size).to_vec();
            s.truncate(stack);
            s.extend(core);
            Some(s)
        };
        let (sa, sb) = (strides(a, outer_a, sa)?, strides(b, outer_b, sb)?);
        let mut ndim = stack;
        for (n, _) in [(m, a.ndim), (n, b.ndim)].iter().filter(|x| x.1 > 1) {
            *shape.get_mut(ndim)? = *n;
            ndim += 1;
        }

        let mut element = 0u64;
        let (array, out) = if ndim == 0 {
            (null_mut(), (&raw mut element).cast())
        } else {
            let array = new_array(py, t, type_num, &shape[..ndim], 0);
            if array.is_null() {
                return Some(array); // out of memory
            }
            let data = crate::array::of(array).data;
            (array, data.cast::<u8>())
        };
        // The result is in C order.
        let mut so = vec![n as isize, 1];
        let mut step = (m * n) as isize;
        for &n in shape[..stack].iter().rev() {
            so.insert(0, step);
            step *= n as isize;
        }
        let stack = &shape[..stack];
        let work = stack.iter().product::<usize>() * m * k * n;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => matmul_raw::<T>(
                stack,
                [m, k, n],
                (a.data().cast(), &sa),
                (b.data().cast(), &sb),
                (out.cast(), &so),
            ))
        });

        let name = match what {
            Product::Matmul => c"matmul",
            _ => c"dot",
        };
        match errors {
            _ if what == Product::Vdot => {}
            0 => {}
            UNDERFLOW if (t.report)(name.as_ptr(), errors) == 0 => {}
            UNDERFLOW => {
                ffi::Py_XDECREF(array);
                return Some(null_mut());
            }
            // Rare, and filling up blocks with zeros can cause errors that NumPy does not see.
            _ => {
                ffi::Py_XDECREF(array);
                return None;
            }
        }
        if ndim == 0 {
            return Some(new_scalar(py, type_num, out));
        }
        Some(array)
    }
}

/// `numpy.outer` for two vectors.
pub unsafe fn outer(py: Python<'_>, t: &Types, args: &[*mut PyObject]) -> Option<*mut PyObject> {
    unsafe {
        let (mut x, kind, type_num) = operands(py, t, args)?;
        x.iter_mut().for_each(|x| x.convert(kind));
        let [a, b] = &x;
        if a.ndim.max(b.ndim) > 1 {
            return None;
        }
        let shape = [a.shape[0], b.shape[0]];
        let new = new_array(py, t, type_num, &shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let out = crate::array::of(new).data;
        let size = kind.size() as isize;
        let errors = watched(py, kind, shape[0] * shape[1], || {
            with_type!(kind, T => binary::<T, T, T>(
                &shape,
                (a.data().cast(), &[a.strides[0] / size, 0]),
                (b.data().cast(), &[0, b.strides[0] / size]),
                (out.cast(), &[shape[1] as isize, 1]),
                numers::Element::multiply,
            ))
        });
        or_numpy(new, errors)
    }
}

/// `numpy.cross` along the last axis.
pub unsafe fn cross(py: Python<'_>, t: &Types, args: &[*mut PyObject]) -> Option<*mut PyObject> {
    unsafe {
        let (mut x, kind, type_num) = operands(py, t, args)?;
        x.iter_mut().for_each(|x| x.convert(kind));
        let [a, b] = &x;
        if a.shape().last() != Some(&3) || b.shape().last() != Some(&3) || kind == Kind::Bool {
            return None;
        }
        let (shape, ndim) = broadcast_shape(a.shape(), b.shape()).ok()?;
        let shape = &shape[..ndim];
        let new = new_array(py, t, type_num, shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let out = crate::array::of(new).data;
        let (sa, sb) = (a.elements(shape), b.elements(shape));
        let mut so = [1; MAX_NDIM];
        for i in (1..ndim).rev() {
            so[i - 1] = so[i] * shape[i] as isize;
        }
        macro_rules! run {
            ($($kind:ident $t:ty,)*) => {
                match kind {
                    $(Kind::$kind => cross_raw::<$t>(
                        &shape[..ndim - 1],
                        (a.data().cast(), &sa[..ndim]),
                        (b.data().cast(), &sb[..ndim]),
                        (out.cast(), &so[..ndim]),
                    ),)*
                    Kind::Bool => {}
                }
            };
        }
        let errors = watched(
            py,
            kind,
            shape.iter().product(),
            || run!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64, F32 f32, F64 f64,),
        );
        or_numpy(new, errors)
    }
}

/// The result, unless NumPy has to repeat the work, because it names every step in its warnings.
unsafe fn or_numpy(new: *mut PyObject, errors: c_int) -> Option<*mut PyObject> {
    if errors == 0 {
        return Some(new);
    }
    unsafe { ffi::Py_DECREF(new) };
    None
}

/// `Array.dot(b, /, out=None)`
pub unsafe extern "C" fn dot_method(
    this: *mut PyObject,
    args: *const *mut PyObject,
    nargs: ffi::Py_ssize_t,
    names: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: Python calls methods while attached, with `nargs` positional arguments in `args`.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        let out = if names.is_null() {
            nargs == 2
        } else {
            nargs == 1
                && ffi::PyTuple_Size(names) == 1
                && ffi::PyUnicode_CompareWithASCIIString(
                    ffi::PyTuple_GetItem(names, 0),
                    c"out".as_ptr(),
                ) == 0
        };
        let result = if out {
            product_into(py, t, Product::Dot, &[this, *args], *args.add(1))
        } else if nargs == 1 && names.is_null() {
            product(py, t, Product::Dot, &[this, *args])
        } else {
            None
        };
        if let Some(result) = result {
            return result;
        }
        via_method(py, t, t.dot, this, args, nargs, names)
    }
}

/// Calls an unbound method of `numpy.ndarray` with a plain array, so that NumPy does not come back
/// for every step.
pub unsafe fn via_method(
    py: Python<'_>,
    t: &Types,
    method: *mut PyObject,
    this: *mut PyObject,
    args: *const *mut PyObject,
    nargs: ffi::Py_ssize_t,
    names: *mut PyObject,
) -> *mut PyObject {
    unsafe {
        let keywords = if names.is_null() {
            0
        } else {
            ffi::PyTuple_Size(names)
        };
        let args = std::slice::from_raw_parts(args, (nargs + keywords) as usize);
        if ffi::Py_TYPE(this) == t.native_type {
            // NumPy's views for all numers arrays, also out=, which comes back as itself.
            let mut seen = Vec::new();
            let all = std::iter::once(&this)
                .chain(args)
                .map(|&x| crate::native::to_numpy(py, &Bound::from_borrowed_ptr(py, x), &mut seen))
                .collect::<PyResult<Vec<_>>>();
            let all = match all {
                Ok(all) => all,
                Err(e) => {
                    e.restore(py);
                    return null_mut();
                }
            };
            let all: Vec<_> = all.iter().map(|x| x.as_ptr()).collect();
            let result = ffi::PyObject_Vectorcall(method, all.as_ptr(), nargs as usize + 1, names);
            let Some(result) = Bound::from_owned_ptr_or_opt(py, result) else {
                return null_mut();
            };
            return crate::native::from_numpy(py, &result, &seen).map_or_else(
                |e| {
                    e.restore(py);
                    null_mut()
                },
                Bound::into_ptr,
            );
        }
        let this = plain(py, t, this);
        if this.is_null() {
            return this;
        }
        let mut all = vec![this];
        all.extend(args);
        let result = ffi::PyObject_Vectorcall(method, all.as_ptr(), nargs as usize + 1, names);
        ffi::Py_DECREF(this);
        adopt(t, result)
    }
}
