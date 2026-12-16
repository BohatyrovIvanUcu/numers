//! The operators of `Array`.
//!
//! Each one is computed in Rust where it is ported and possible. NumPy does everything else, on
//! plain `ndarray`s, so that it and other array types behave as if `Array` did not exist.

#![allow(non_snake_case)] // the functions are named after their slots

use std::ffi::{c_int, c_void};
use std::mem::transmute;
use std::ptr::null_mut;

use pyo3::exceptions::PyTypeError;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, adopt_all, fields, plain, types};
use crate::bridge::dyn_array;
use crate::index;
use crate::linalg::{Product, product, product_into};
use crate::operand::Kind;
use crate::ufunc::{Op, call, divmod_by_core, matmul_by_core};

/// Calls the slot of `numpy.ndarray` with plain arrays and turns a new result into an `Array`, or
/// into a numers array if one went in.
macro_rules! via_numpy {
    ($py:ident, $slot:ident as $kind:ident, $($x:ident),+ $(; $extra:expr)?) => {{
        let t = types($py);
        let native = $(ffi::Py_TYPE($x) == t.native_type)||+;
        $(let $x = plain($py, t, $x);)+
        let result = if $($x.is_null())||+ {
            null_mut()
        } else {
            let slot: ffi::$kind = transmute(t.slots[ffi::$slot as usize]);
            slot($($x),+ $(, $extra)?)
        };
        $(ffi::Py_XDECREF($x);)+
        if native {
            crate::native::ours($py, result)
        } else {
            if !result.is_null() {
                adopt_all(t, result);
            }
            result
        }
    }};
}

/// An in-place slot of `numpy.ndarray`, for numers arrays too: NumPy writes to its view of the
/// memory and `a` comes back.
unsafe fn inplace_via_numpy(
    t: &Types,
    slot: c_int,
    a: *mut PyObject,
    b: *mut PyObject,
) -> *mut PyObject {
    unsafe {
        let f = transmute::<*mut c_void, ffi::binaryfunc>(t.slots[slot as usize]);
        if ffi::Py_TYPE(a) != t.native_type {
            return f(a, b);
        }
        let view = plain(Python::assume_attached(), t, a);
        if view.is_null() {
            return view;
        }
        let result = f(view, b);
        ffi::Py_DECREF(view);
        if result.is_null() {
            return result;
        }
        ffi::Py_DECREF(result);
        ffi::Py_INCREF(a);
        a
    }
}

macro_rules! operators {
    (
        binary { $($binary:ident $(=> $op:ident, $inplace:ident)?;)* }
        unary { $($unary:ident => $unary_op:ident;)* }
    ) => {
        $(pub(crate) unsafe extern "C" fn $binary(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
            // SAFETY: Python calls slots while attached and with valid objects.
            unsafe {
                let py = Python::assume_attached();
                $(if let Some(result) = call(py, types(py), Op::$op, &[a, b], None) {
                    return result;
                })?
                via_numpy!(py, $binary as binaryfunc, a, b)
            }
        }
        $(pub(crate) unsafe extern "C" fn $inplace(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
            // SAFETY: as above.
            unsafe {
                let py = Python::assume_attached();
                let t = types(py);
                if let Some(result) = call(py, t, Op::$op, &[a, b], Some(a)) {
                    return result;
                }
                // NumPy turns this into a ufunc with `out=a`.
                inplace_via_numpy(t, ffi::$inplace, a, b)
            }
        })?)*
        $(pub(crate) unsafe extern "C" fn $unary(a: *mut PyObject) -> *mut PyObject {
            // SAFETY: as above.
            unsafe {
                let py = Python::assume_attached();
                if let Some(result) = call(py, types(py), Op::$unary_op, &[a], None) {
                    return result;
                }
                via_numpy!(py, $unary as unaryfunc, a)
            }
        })*

        pub const SLOTS: &[(c_int, *mut c_void)] = &[
            $((ffi::$binary, $binary as ffi::binaryfunc as *mut c_void),
              $((ffi::$inplace, $inplace as ffi::binaryfunc as *mut c_void),)?)*
            $((ffi::$unary, $unary as ffi::unaryfunc as *mut c_void),)*
            (ffi::Py_nb_divmod, Py_nb_divmod as ffi::binaryfunc as *mut c_void),
            (ffi::Py_nb_matrix_multiply, Py_nb_matrix_multiply as ffi::binaryfunc as *mut c_void),
            (ffi::Py_nb_inplace_matrix_multiply,
             Py_nb_inplace_matrix_multiply as ffi::binaryfunc as *mut c_void),
            (ffi::Py_nb_power, Py_nb_power as ffi::ternaryfunc as *mut c_void),
            (ffi::Py_tp_richcompare, Py_tp_richcompare as ffi::richcmpfunc as *mut c_void),
            (ffi::Py_mp_subscript, Py_mp_subscript as ffi::binaryfunc as *mut c_void),
            (ffi::Py_mp_ass_subscript,
             Py_mp_ass_subscript as ffi::objobjargproc as *mut c_void),
        ];
    };
}

operators! {
    binary {
        Py_nb_add => Add, Py_nb_inplace_add;
        Py_nb_subtract => Subtract, Py_nb_inplace_subtract;
        Py_nb_multiply => Multiply, Py_nb_inplace_multiply;
        Py_nb_true_divide => Divide, Py_nb_inplace_true_divide;
        Py_nb_floor_divide => FloorDivide, Py_nb_inplace_floor_divide;
        Py_nb_remainder => Remainder, Py_nb_inplace_remainder;
        Py_nb_and => BitwiseAnd, Py_nb_inplace_and;
        Py_nb_or => BitwiseOr, Py_nb_inplace_or;
        Py_nb_xor => BitwiseXor, Py_nb_inplace_xor;
        Py_nb_lshift => LeftShift, Py_nb_inplace_lshift;
        Py_nb_rshift => RightShift, Py_nb_inplace_rshift;
    }
    unary {
        Py_nb_negative => Negative;
        Py_nb_positive => Positive;
        Py_nb_absolute => Absolute;
        Py_nb_invert => Invert;
    }
}

pub(crate) unsafe extern "C" fn Py_nb_divmod(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if t.native
            && let Some(result) = divmod_by_core(py, t, a, b)
        {
            return result;
        }
        via_numpy!(py, Py_nb_divmod as binaryfunc, a, b)
    }
}

pub(crate) unsafe extern "C" fn Py_nb_matrix_multiply(
    a: *mut PyObject,
    b: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if t.native {
            if let Some(result) = matmul_by_core(py, t, a, b, None) {
                return result;
            }
            return via_numpy!(py, Py_nb_matrix_multiply as binaryfunc, a, b);
        }
        if let Some(result) = product(py, t, Product::Matmul, &[a, b]) {
            return result;
        }
        via_numpy!(py, Py_nb_matrix_multiply as binaryfunc, a, b)
    }
}

pub(crate) unsafe extern "C" fn Py_nb_inplace_matrix_multiply(
    a: *mut PyObject,
    b: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if t.native {
            if dyn_array(Borrowed::from_ptr(py, b).as_any()).is_some_and(|b| b.ndim() > 1)
                && let Some(result) = matmul_by_core(py, t, a, b, Some(a))
            {
                return result;
            }
            return inplace_via_numpy(t, ffi::Py_nb_inplace_matrix_multiply, a, b);
        }
        if fields(t, b).is_some_and(|b| b.nd > 1)
            && let Some(result) = product_into(py, t, Product::Matmul, &[a, b], a)
        {
            return result;
        }
        inplace_via_numpy(t, ffi::Py_nb_inplace_matrix_multiply, a, b)
    }
}

pub(crate) unsafe extern "C" fn Py_mp_subscript(
    a: *mut PyObject,
    key: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if let Some(result) = index::get(py, t, a, key) {
            return result;
        }
        if ffi::Py_TYPE(a) == t.native_type {
            return via_numpy!(py, Py_mp_subscript as binaryfunc, a, key);
        }
        let slot = t.slots[ffi::Py_mp_subscript as usize];
        let result = transmute::<*mut c_void, ffi::binaryfunc>(slot)(a, key);
        // A view with no axes, which is a plain `ndarray` with NumPy.
        if !result.is_null()
            && ffi::Py_TYPE(result) == t.array
            && ffi::Py_REFCNT(result) == 1
            && crate::array::of(result).nd == 0
        {
            (*result).ob_type = t.ndarray;
            ffi::Py_DECREF(t.array.cast()); // instances of heap types own a reference to them
        }
        result
    }
}

/// `value` is null for `del a[key]`.
pub(crate) unsafe extern "C" fn Py_mp_ass_subscript(
    a: *mut PyObject,
    key: *mut PyObject,
    value: *mut PyObject,
) -> c_int {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if !value.is_null() && index::fill(py, t, a, key, value).is_some() {
            return 0;
        }
        let slot = t.slots[ffi::Py_mp_ass_subscript as usize];
        let slot = transmute::<*mut c_void, ffi::objobjargproc>(slot);
        if ffi::Py_TYPE(a) != t.native_type {
            return slot(a, key, value);
        }
        let view = plain(py, t, a);
        if view.is_null() {
            return -1;
        }
        // NumPy's views of numers arrays in the key and the value too, such as a mask.
        let mut seen = Vec::new();
        let theirs = |x: *mut PyObject, seen: &mut _| {
            crate::native::to_numpy(py, &Bound::from_borrowed_ptr(py, x), seen)
        };
        let done = match (theirs(key, &mut seen), value) {
            (Ok(key), value) if value.is_null() => slot(view, key.as_ptr(), value),
            (Ok(key), value) => match theirs(value, &mut seen) {
                Ok(value) => slot(view, key.as_ptr(), value.as_ptr()),
                Err(e) => {
                    e.restore(py);
                    -1
                }
            },
            (Err(e), _) => {
                e.restore(py);
                -1
            }
        };
        ffi::Py_DECREF(view);
        done
    }
}

unsafe fn power_op(py: Python<'_>, t: &Types, a: *mut PyObject, b: *mut PyObject) -> Option<Op> {
    unsafe {
        let is_float = if t.native {
            dyn_array(Borrowed::from_ptr(py, a).as_any())
                .is_some_and(|d| matches!(d.dtype(), numers::DType::F32 | numers::DType::F64))
        } else {
            fields(t, a)
                .and_then(|f| Kind::from_type_num((*f.descr).fields.type_num))
                .is_some_and(Kind::is_float)
        };
        match exponent(b) {
            Some(2.0) if ffi::PyLong_CheckExact(b) != 0 => Some(Op::Square),
            Some(0.5) if is_float => Some(Op::Sqrt),
            Some(-1.0 | 0.0 | 1.0) => None,
            _ => Some(Op::Power),
        }
    }
}

pub(crate) unsafe extern "C" fn Py_nb_power(
    a: *mut PyObject,
    b: *mut PyObject,
    modulo: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        // NumPy does not use `pow` for some Python numbers, which shows for infinities, for zeros
        // and in the name that a warning mentions.
        if modulo == ffi::Py_None()
            && let Some(op) = power_op(py, t, a, b)
        {
            let args = [a, b];
            let args = if op == Op::Power {
                &args[..]
            } else {
                &args[..1]
            };
            if let Some(result) = call(py, t, op, args, None) {
                return result;
            }
        }
        via_numpy!(py, Py_nb_power as ternaryfunc, a, b, modulo)
    }
}

/// `a **= b` for numers arrays: in Rust where it can, else NumPy on its view of `a`'s memory.
pub(crate) unsafe fn inplace_power(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if let Some(op) = power_op(py, t, a, b) {
            let args = [a, b];
            let args = if op == Op::Power {
                &args[..]
            } else {
                &args[..1]
            };
            if let Some(result) = call(py, t, op, args, Some(a)) {
                return result;
            }
        }
        let view = plain(py, t, a);
        if view.is_null() {
            return view;
        }
        let result = ffi::PyNumber_InPlacePower(view, b, ffi::Py_None());
        ffi::Py_DECREF(view);
        if result.is_null() {
            return result;
        }
        ffi::Py_DECREF(result);
        ffi::Py_INCREF(a);
        a
    }
}

/// The value of a Python `int` or `float`.
unsafe fn exponent(obj: *mut PyObject) -> Option<f64> {
    unsafe {
        if ffi::PyFloat_CheckExact(obj) != 0 {
            return Some(ffi::PyFloat_AsDouble(obj));
        }
        if ffi::PyLong_CheckExact(obj) != 0 {
            let mut overflow = 0;
            let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
            return (overflow == 0).then_some(v as f64);
        }
        None
    }
}

pub(crate) unsafe extern "C" fn Py_tp_richcompare(
    a: *mut PyObject,
    b: *mut PyObject,
    op: c_int,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let rust = match op {
            ffi::Py_EQ => Op::Equal,
            ffi::Py_NE => Op::NotEqual,
            ffi::Py_LT => Op::Less,
            ffi::Py_LE => Op::LessEqual,
            ffi::Py_GT => Op::Greater,
            _ => Op::GreaterEqual,
        };
        if let Some(result) = call(py, types(py), rust, &[a, b], None) {
            return result;
        }
        via_numpy!(py, Py_tp_richcompare as richcmpfunc, a, b; op)
    }
}

/// For the tests: whether this operator runs in numers' core in native mode.
#[pyfunction]
#[pyo3(signature = (op, a, b = None))]
pub fn _ops_by_core(
    py: Python<'_>,
    op: &str,
    a: &Bound<'_, PyAny>,
    b: Option<Bound<'_, PyAny>>,
) -> PyResult<bool> {
    let t = types(py);
    if !t.native {
        return Ok(false);
    }
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ref().map(|x| x.as_ptr());
    let run = |res: Option<*mut PyObject>| -> PyResult<bool> {
        match res {
            Some(p) if p.is_null() => Err(PyErr::fetch(py)),
            Some(p) => {
                // SAFETY: `p` is a new owned reference returned by the core.
                unsafe { ffi::Py_DECREF(p) };
                Ok(true)
            }
            None => Ok(false),
        }
    };
    // SAFETY: all pointers come from live Python objects.
    unsafe {
        let res = match op {
            "neg" => call(py, t, Op::Negative, &[a_ptr], None),
            "pos" => call(py, t, Op::Positive, &[a_ptr], None),
            "abs" => call(py, t, Op::Absolute, &[a_ptr], None),
            "invert" | "~" => call(py, t, Op::Invert, &[a_ptr], None),
            "@" | "matmul" => matmul_by_core(
                py,
                t,
                a_ptr,
                b_ptr.ok_or_else(|| PyTypeError::new_err("missing b"))?,
                None,
            ),
            "@=" | "imatmul" => {
                let b_p = b_ptr.ok_or_else(|| PyTypeError::new_err("missing b"))?;
                if dyn_array(Borrowed::from_ptr(py, b_p).as_any()).is_some_and(|x| x.ndim() > 1) {
                    matmul_by_core(py, t, a_ptr, b_p, Some(a_ptr))
                } else {
                    None
                }
            }
            "divmod" => divmod_by_core(
                py,
                t,
                a_ptr,
                b_ptr.ok_or_else(|| PyTypeError::new_err("missing b"))?,
            ),
            "**" | "pow" => {
                let b_p = b_ptr.ok_or_else(|| PyTypeError::new_err("missing b"))?;
                if let Some(p_op) = power_op(py, t, a_ptr, b_p) {
                    let args = [a_ptr, b_p];
                    let args = if p_op == Op::Power {
                        &args[..]
                    } else {
                        &args[..1]
                    };
                    call(py, t, p_op, args, None)
                } else {
                    None
                }
            }
            "**=" | "ipow" => {
                let b_p = b_ptr.ok_or_else(|| PyTypeError::new_err("missing b"))?;
                if let Some(p_op) = power_op(py, t, a_ptr, b_p) {
                    let args = [a_ptr, b_p];
                    let args = if p_op == Op::Power {
                        &args[..]
                    } else {
                        &args[..1]
                    };
                    call(py, t, p_op, args, Some(a_ptr))
                } else {
                    None
                }
            }
            _ => {
                let b_p = b_ptr.ok_or_else(|| PyTypeError::new_err("missing b"))?;
                let (ufunc_op, inplace) = match op {
                    "+" | "add" => (Op::Add, false),
                    "+=" | "iadd" => (Op::Add, true),
                    "-" | "sub" => (Op::Subtract, false),
                    "-=" | "isub" => (Op::Subtract, true),
                    "*" | "mul" => (Op::Multiply, false),
                    "*=" | "imul" => (Op::Multiply, true),
                    "/" | "truediv" => (Op::Divide, false),
                    "/=" | "itruediv" => (Op::Divide, true),
                    "//" | "floordiv" => (Op::FloorDivide, false),
                    "//=" | "ifloordiv" => (Op::FloorDivide, true),
                    "%" | "mod" => (Op::Remainder, false),
                    "%=" | "imod" => (Op::Remainder, true),
                    "&" | "and" => (Op::BitwiseAnd, false),
                    "&=" | "iand" => (Op::BitwiseAnd, true),
                    "|" | "or" => (Op::BitwiseOr, false),
                    "|=" | "ior" => (Op::BitwiseOr, true),
                    "^" | "xor" => (Op::BitwiseXor, false),
                    "^=" | "ixor" => (Op::BitwiseXor, true),
                    "<<" | "lshift" => (Op::LeftShift, false),
                    "<<=" | "ilshift" => (Op::LeftShift, true),
                    ">>" | "rshift" => (Op::RightShift, false),
                    ">>=" | "irshift" => (Op::RightShift, true),
                    "==" | "eq" => (Op::Equal, false),
                    "!=" | "ne" => (Op::NotEqual, false),
                    "<" | "lt" => (Op::Less, false),
                    "<=" | "le" => (Op::LessEqual, false),
                    ">" | "gt" => (Op::Greater, false),
                    ">=" | "ge" => (Op::GreaterEqual, false),
                    _ => return Err(PyTypeError::new_err("unknown op")),
                };
                call(py, t, ufunc_op, &[a_ptr, b_p], inplace.then_some(a_ptr))
            }
        };
        run(res)
    }
}
