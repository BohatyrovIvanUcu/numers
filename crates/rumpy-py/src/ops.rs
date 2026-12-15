//! The operators of `Array`.
//!
//! Each one is computed in Rust where it is ported and possible. NumPy does everything else, on
//! plain `ndarray`s, so that it and other array types behave as if `Array` did not exist.

#![allow(non_snake_case)] // the functions are named after their slots

use std::ffi::{c_int, c_void};
use std::mem::transmute;
use std::ptr::null_mut;

use numpy::npyffi::PyArrayObject;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{adopt_all, fields, plain, types};
use crate::index;
use crate::linalg::{Product, product, product_into};
use crate::operand::Kind;
use crate::ufunc::{Op, call};

/// Calls the slot of `numpy.ndarray` with plain arrays and turns a new result into an `Array`.
macro_rules! via_numpy {
    ($py:ident, $slot:ident as $kind:ident, $($x:ident),+ $(; $extra:expr)?) => {{
        let t = types($py);
        $(let $x = plain($py, t, $x);)+
        let result = if $($x.is_null())||+ {
            null_mut()
        } else {
            let slot: ffi::$kind = transmute(t.slots[ffi::$slot as usize]);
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
        binary { $($binary:ident $(=> $op:ident, $inplace:ident)?;)* }
        unary { $($unary:ident => $unary_op:ident;)* }
    ) => {
        $(unsafe extern "C" fn $binary(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
            // SAFETY: Python calls slots while attached and with valid objects.
            unsafe {
                let py = Python::assume_attached();
                $(if let Some(result) = call(py, types(py), Op::$op, &[a, b], None) {
                    return result;
                })?
                via_numpy!(py, $binary as binaryfunc, a, b)
            }
        }
        $(unsafe extern "C" fn $inplace(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
            // SAFETY: as above.
            unsafe {
                let py = Python::assume_attached();
                let t = types(py);
                if let Some(result) = call(py, t, Op::$op, &[a, b], Some(a)) {
                    return result;
                }
                // NumPy turns this into a ufunc with `out=a`.
                transmute::<*mut c_void, ffi::binaryfunc>(t.slots[ffi::$inplace as usize])(a, b)
            }
        })?)*
        $(unsafe extern "C" fn $unary(a: *mut PyObject) -> *mut PyObject {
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
        Py_nb_divmod;
    }
    unary {
        Py_nb_negative => Negative;
        Py_nb_positive => Positive;
        Py_nb_absolute => Absolute;
        Py_nb_invert => Invert;
    }
}

unsafe extern "C" fn Py_nb_matrix_multiply(a: *mut PyObject, b: *mut PyObject) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        if let Some(result) = product(py, types(py), Product::Matmul, &[a, b]) {
            return result;
        }
        via_numpy!(py, Py_nb_matrix_multiply as binaryfunc, a, b)
    }
}

unsafe extern "C" fn Py_nb_inplace_matrix_multiply(
    a: *mut PyObject,
    b: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if fields(t, b).is_some_and(|b| b.nd > 1)
            && let Some(result) = product_into(py, t, Product::Matmul, &[a, b], a)
        {
            return result;
        }
        let slot = t.slots[ffi::Py_nb_inplace_matrix_multiply as usize];
        transmute::<*mut c_void, ffi::binaryfunc>(slot)(a, b)
    }
}

unsafe extern "C" fn Py_mp_subscript(a: *mut PyObject, key: *mut PyObject) -> *mut PyObject {
    // SAFETY: as above.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if let Some(result) = index::get(py, t, a, key) {
            return result;
        }
        let slot = t.slots[ffi::Py_mp_subscript as usize];
        let result = transmute::<*mut c_void, ffi::binaryfunc>(slot)(a, key);
        // A view with no axes, which is a plain `ndarray` with NumPy.
        if !result.is_null()
            && ffi::Py_TYPE(result) == t.array
            && ffi::Py_REFCNT(result) == 1
            && (*result.cast::<PyArrayObject>()).fields.nd == 0
        {
            (*result).ob_type = t.ndarray;
            ffi::Py_DECREF(t.array.cast()); // instances of heap types own a reference to them
        }
        result
    }
}

/// `value` is null for `del a[key]`.
unsafe extern "C" fn Py_mp_ass_subscript(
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
        transmute::<*mut c_void, ffi::objobjargproc>(slot)(a, key, value)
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
        let t = types(py);
        // NumPy does not use `pow` for some Python numbers, which shows for infinities, for zeros
        // and in the name that a warning mentions.
        let is_float = fields(t, a)
            .and_then(|f| Kind::from_type_num((*f.descr).fields.type_num))
            .is_some_and(Kind::is_float);
        let op = match exponent(b) {
            Some(2.0) if ffi::PyLong_CheckExact(b) != 0 => Some(Op::Square),
            Some(0.5) if is_float => Some(Op::Sqrt),
            Some(-1.0 | 0.0 | 1.0) => None,
            _ => Some(Op::Power),
        };
        if modulo == ffi::Py_None()
            && let Some(op) = op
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

unsafe extern "C" fn Py_tp_richcompare(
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
