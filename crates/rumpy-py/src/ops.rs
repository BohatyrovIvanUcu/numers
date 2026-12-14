//! The operators of `Array`.
//!
//! Each one is computed in Rust where it is ported and possible. NumPy does everything else, on
//! plain `ndarray`s, so that it and other array types behave as if `Array` did not exist.

#![allow(non_snake_case)] // the functions are named after their slots

use std::ffi::{c_int, c_long, c_void};
use std::mem::{size_of, zeroed};
use std::ptr::null_mut;

use numpy::npyffi::{
    NPY_ARRAY_ALIGNED, NPY_ARRAY_F_CONTIGUOUS, NPY_TYPES, PY_ARRAY_API, PY_UFUNC_API,
    PyArrayObject, PyArrayObject_fields, npy_intp,
};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use rumpy::raw::{RawBool, axis_order, broadcast_shape};
use rumpy::{Element, MAX_NDIM, View, ViewMut, add_into};

use crate::array::{Types, adopt_all, fields, plain, types};

/// Elements from which other Python threads may run during the computation.
const DETACH_FROM: usize = 1 << 15;

/// Calls the slot of `numpy.ndarray` with plain arrays and turns a new result into an `Array`.
macro_rules! via_numpy {
    ($py:ident, $slot:ident as $kind:ident, $($x:ident),+ $(; $extra:expr)?) => {{
        let t = types($py);
        $(let $x = plain($py, t, $x);)+
        let result = if $($x.is_null())||+ {
            null_mut()
        } else {
            let slot: ffi::$kind = std::mem::transmute(t.slots[ffi::$slot as usize]);
            slot($($x),+ $(, $extra)?)
        };
        $(ffi::Py_XDECREF($x);)+
        if !result.is_null() {
            adopt_all(t, result);
        }
        result
    }};
}

macro_rules! operators {
    (
        binary { $($binary:ident $(=> $fast:ident)?,)* }
        unary { $($unary:ident,)* }
    ) => {
        $(unsafe extern "C" fn $binary(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
            // SAFETY: Python calls slots while attached and with valid objects.
            unsafe {
                let py = Python::assume_attached();
                $(if let Some(result) = $fast(py, types(py), a, b) {
                    return result;
                })?
                via_numpy!(py, $binary as binaryfunc, a, b)
            }
        })*
        $(unsafe extern "C" fn $unary(a: *mut PyObject) -> *mut PyObject {
            // SAFETY: as above.
            unsafe {
                let py = Python::assume_attached();
                via_numpy!(py, $unary as unaryfunc, a)
            }
        })*

        pub const SLOTS: &[(c_int, *mut c_void)] = &[
            $((ffi::$binary, $binary as ffi::binaryfunc as *mut c_void),)*
            $((ffi::$unary, $unary as ffi::unaryfunc as *mut c_void),)*
            (ffi::Py_nb_power, Py_nb_power as ffi::ternaryfunc as *mut c_void),
            (ffi::Py_tp_richcompare, Py_tp_richcompare as ffi::richcmpfunc as *mut c_void),
        ];
    };
}

operators! {
    binary {
        Py_nb_add => fast,
        Py_nb_subtract,
        Py_nb_multiply,
        Py_nb_true_divide,
        Py_nb_floor_divide,
        Py_nb_remainder,
        Py_nb_divmod,
        Py_nb_matrix_multiply,
        Py_nb_and,
        Py_nb_or,
        Py_nb_xor,
        Py_nb_lshift,
        Py_nb_rshift,
    }
    unary {
        Py_nb_negative,
        Py_nb_positive,
        Py_nb_absolute,
        Py_nb_invert,
    }
}

unsafe extern "C" fn Py_nb_power(
    a: *mut PyObject,
    b: *mut PyObject,
    modulo: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        via_numpy!(py, Py_nb_power as ternaryfunc, a, b, modulo)
    }
}

unsafe extern "C" fn Py_tp_richcompare(
    a: *mut PyObject,
    b: *mut PyObject,
    op: c_int,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        via_numpy!(py, Py_tp_richcompare as richcmpfunc, a, b; op)
    }
}

/// For the tests: whether `a + b` is computed here rather than by NumPy.
#[pyfunction]
pub fn _ran_in_rust(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> bool {
    // SAFETY: both are valid objects; a non-null result is a reference we own.
    unsafe {
        match fast(a.py(), types(a.py()), a.as_ptr(), b.as_ptr()) {
            Some(result) => {
                ffi::Py_XDECREF(result);
                true
            }
            None => false,
        }
    }
}

enum Operand<'a> {
    Array(&'a PyArrayObject_fields),
    Float(f64),
    Int(i64),
}

/// `None` means that NumPy has to do it. No Python error is set then.
unsafe fn fast(
    py: Python<'_>,
    t: &Types,
    a: *mut PyObject,
    b: *mut PyObject,
) -> Option<*mut PyObject> {
    unsafe {
        let (a, b) = (operand(t, a)?, operand(t, b)?);
        let kind = match (&a, &b) {
            (Operand::Array(x), Operand::Array(y)) => {
                let kind = (*x.descr).fields.type_num;
                if kind != (*y.descr).fields.type_num {
                    return None;
                }
                kind
            }
            (Operand::Array(x), _) | (_, Operand::Array(x)) => (*x.descr).fields.type_num,
            _ => return None,
        };
        macro_rules! dispatch {
            ($($name:ident => $t:ty,)*) => {
                $(if kind == NPY_TYPES::$name as c_int { return run::<$t>(py, t, kind, &a, &b); })*
            };
        }
        dispatch! {
            NPY_DOUBLE => f64, NPY_FLOAT => f32, NPY_INT => i32, NPY_UINT => u32,
            NPY_LONGLONG => i64, NPY_ULONGLONG => u64, NPY_BOOL => RawBool,
            NPY_BYTE => i8, NPY_UBYTE => u8, NPY_SHORT => i16, NPY_USHORT => u16,
        }
        // C's `long` has 4 bytes on Windows and 8 elsewhere.
        match (kind, size_of::<c_long>()) {
            (k, 8) if k == NPY_TYPES::NPY_LONG as c_int => run::<i64>(py, t, kind, &a, &b),
            (k, 8) if k == NPY_TYPES::NPY_ULONG as c_int => run::<u64>(py, t, kind, &a, &b),
            (k, 4) if k == NPY_TYPES::NPY_LONG as c_int => run::<i32>(py, t, kind, &a, &b),
            (k, 4) if k == NPY_TYPES::NPY_ULONG as c_int => run::<u32>(py, t, kind, &a, &b),
            _ => None,
        }
    }
}

unsafe fn operand<'a>(t: &Types, obj: *mut PyObject) -> Option<Operand<'a>> {
    const SWAPPED: u8 = if cfg!(target_endian = "little") {
        b'>'
    } else {
        b'<'
    };
    unsafe {
        if let Some(f) = fields(t, obj) {
            let usable = f.flags & NPY_ARRAY_ALIGNED != 0
                && (*f.descr).fields.byteorder as u8 != SWAPPED
                && f.nd as usize <= MAX_NDIM;
            return usable.then_some(Operand::Array(f));
        }
        // Exactly `float` and `int`: np.float64 is a subclass of float with stricter promotion.
        if ffi::PyFloat_CheckExact(obj) != 0 {
            return Some(Operand::Float(ffi::PyFloat_AsDouble(obj)));
        }
        if ffi::PyLong_CheckExact(obj) != 0 {
            let mut overflow = 0;
            let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
            return (overflow == 0).then_some(Operand::Int(v));
        }
        None
    }
}

/// What a Python number becomes next to an array of this type. `None` if that needs another type,
/// an error or a warning.
trait Scalar: Element {
    const FLOAT: bool = false;
    fn from_float(_: f64) -> Option<Self> {
        None
    }
    fn from_int(_: i64) -> Option<Self> {
        None
    }
}

macro_rules! int_scalar {
    ($($t:ty)*) => {$(impl Scalar for $t {
        fn from_int(v: i64) -> Option<Self> { v.try_into().ok() }
    })*};
}
int_scalar!(i8 i16 i32 i64 u8 u16 u32 u64);

impl Scalar for RawBool {}

macro_rules! float_scalar {
    ($($t:ty)*) => {$(impl Scalar for $t {
        const FLOAT: bool = true;
        fn from_float(v: f64) -> Option<Self> {
            let x = v as $t;
            (x.is_normal() || x as f64 == v || v.is_nan()).then_some(x)
        }
        fn from_int(v: i64) -> Option<Self> {
            (v.unsigned_abs() <= 1 << 53).then_some(v as $t)
        }
    })*};
}
float_scalar!(f32 f64);

unsafe fn run<T: Scalar>(
    py: Python<'_>,
    t: &Types,
    kind: c_int,
    a: &Operand,
    b: &Operand,
) -> Option<*mut PyObject> {
    unsafe {
        let mut scalars = [T::default(); 2];
        let [sa, sb] = &mut scalars;
        let (a, b) = (view(a, sa)?, view(b, sb)?);
        let (shape, ndim) = broadcast_shape(a.shape(), b.shape()).ok()?;
        if ndim == 0 {
            return None; // NumPy returns a scalar object
        }
        let shape = &shape[..ndim];
        let fortran = match layout(shape, &a, &b)? {
            Layout::C => 0,
            Layout::Fortran => NPY_ARRAY_F_CONTIGUOUS,
        };

        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, kind);
        let result = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            t.array,
            descr, // stolen
            ndim as c_int,
            shape.as_ptr() as *mut npy_intp,
            null_mut(),
            null_mut(),
            fortran,
            null_mut(),
        );
        if result.is_null() {
            return Some(result); // out of memory
        }

        let f = &(*result.cast::<PyArrayObject>()).fields;
        let mut strides: [isize; MAX_NDIM] = zeroed();
        for (i, s) in strides[..ndim].iter_mut().enumerate() {
            *s = *f.strides.add(i) / size_of::<T>() as isize;
        }
        let mut out =
            ViewMut::from_raw_parts_mut(f.data.cast::<T>(), shape, &strides[..ndim]).ok()?;

        if T::FLOAT {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let thread =
            (shape.iter().product::<usize>() >= DETACH_FROM).then(|| ffi::PyEval_SaveThread());
        let done = add_into(&a, &b, &mut out);
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        // After an overflow or an invalid operation NumPy repeats the work, so that it can warn,
        // raise or stay silent, as `errstate` says.
        if done.is_err() || (T::FLOAT && PY_UFUNC_API.PyUFunc_getfperr(py) != 0) {
            ffi::Py_DECREF(result);
            return None;
        }
        Some(result)
    }
}

unsafe fn view<'a, T: Scalar>(x: &Operand<'a>, scalar: &'a mut T) -> Option<View<'a, T>> {
    unsafe {
        match *x {
            Operand::Array(f) => {
                let ndim = f.nd as usize;
                let mut shape = [0usize; MAX_NDIM];
                let mut strides = [0isize; MAX_NDIM];
                for i in 0..ndim {
                    shape[i] = *f.dimensions.add(i) as usize;
                    let bytes = *f.strides.add(i);
                    if bytes % size_of::<T>() as isize != 0 && shape[i] > 1 {
                        return None; // a field of a structured array
                    }
                    strides[i] = bytes / size_of::<T>() as isize;
                }
                View::from_raw_parts(f.data.cast::<T>(), &shape[..ndim], &strides[..ndim]).ok()
            }
            Operand::Float(v) => {
                *scalar = T::from_float(v)?;
                View::from_raw_parts(scalar, &[], &[]).ok()
            }
            Operand::Int(v) => {
                *scalar = T::from_int(v)?;
                View::from_raw_parts(scalar, &[], &[]).ok()
            }
        }
    }
}

enum Layout {
    C,
    Fortran,
}

/// The memory order NumPy would pick for the result. `None` if it is neither C nor Fortran.
fn layout<T>(shape: &[usize], a: &View<T>, b: &View<T>) -> Option<Layout> {
    let ndim = shape.len();
    if ndim == 1 {
        return Some(Layout::C);
    }
    let (sa, sb) = (
        a.broadcast_strides(shape).ok()?,
        b.broadcast_strides(shape).ok()?,
    );
    let order = axis_order(ndim, &[&sa, &sb]);
    let mut long = order[..ndim].iter().filter(|&&i| shape[i] != 1);
    if long.clone().is_sorted() {
        Some(Layout::C)
    } else if long.by_ref().rev().is_sorted() {
        Some(Layout::Fortran)
    } else {
        None
    }
}
