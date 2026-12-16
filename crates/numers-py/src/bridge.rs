//! Between Python objects and the core's [`DynArray`]s: what a binding needs to hand its work to
//! `numers` and give the result back.
#![allow(dead_code)] // ponytail: until the first modules call the core through it (step 3)

use std::ffi::c_int;

use numers::{DType, DynArray};
use numpy::npyffi::NPY_TYPES;
use pyo3::prelude::*;

use crate::native::{NativeArray, wrap};

/// The array in `obj` as a [`DynArray`] on the same memory: a numers array as it is, a NumPy array
/// of a type numers keeps without a copy. `None` for anything else.
pub fn dyn_array(obj: &Bound<'_, PyAny>) -> Option<DynArray> {
    operand(obj).map(|(a, _)| a)
}

/// [`dyn_array`], with NumPy's type number of the elements, which tells `long` from `long long`.
pub fn operand(obj: &Bound<'_, PyAny>) -> Option<(DynArray, c_int)> {
    let of = |a: &Bound<'_, NativeArray>| {
        let a = a.borrow();
        (a.inner.clone(), a.type_num())
    };
    if let Ok(a) = obj.cast::<NativeArray>() {
        return Some(of(a));
    }
    let ours = wrap(obj.py(), obj, &Default::default()).ok()?;
    Some(of(ours.cast::<NativeArray>().ok()?))
}

/// NumPy's usual type number for a type numers keeps.
pub fn type_num(dtype: DType) -> Option<c_int> {
    use NPY_TYPES::*;
    let long_64 = size_of::<std::ffi::c_long>() == 8;
    let t = match dtype {
        DType::Bool => NPY_BOOL,
        DType::I8 => NPY_BYTE,
        DType::U8 => NPY_UBYTE,
        DType::I16 => NPY_SHORT,
        DType::U16 => NPY_USHORT,
        DType::I32 => NPY_INT,
        DType::U32 => NPY_UINT,
        DType::I64 if long_64 => NPY_LONG,
        DType::U64 if long_64 => NPY_ULONG,
        DType::I64 => NPY_LONGLONG,
        DType::U64 => NPY_ULONGLONG,
        DType::F32 => NPY_FLOAT,
        DType::F64 => NPY_DOUBLE,
        DType::C64 => NPY_CFLOAT,
        DType::C128 => NPY_CDOUBLE,
        DType::Opaque { .. } => return None,
    };
    Some(t as c_int)
}

/// A result of the core for Python: a numers array, or NumPy's scalar for a 0-d one where NumPy
/// gives scalars (`scalar`). `num` is NumPy's type number, when it is not the usual one for the
/// type (`long long` next to `long`).
pub fn to_python(
    py: Python<'_>,
    a: DynArray,
    num: Option<c_int>,
    scalar: bool,
) -> PyResult<Bound<'_, PyAny>> {
    let num = match num.or_else(|| type_num(a.dtype())) {
        Some(n) => n,
        None => return Err(pyo3::exceptions::PyTypeError::new_err("opaque result")),
    };
    if scalar && a.ndim() == 0 {
        // SAFETY: attached; the element is `a`'s, alive and of type `num`.
        return unsafe {
            Bound::from_owned_ptr_or_err(py, crate::ufunc::new_scalar(py, num, a.as_ptr()))
        };
    }
    NativeArray::from_dyn(py, a, num)
}
