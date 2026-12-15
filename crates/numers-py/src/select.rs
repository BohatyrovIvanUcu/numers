//! Operations on three arrays: `numpy.where` and `numpy.clip`.

use numers::raw::{RawBool, broadcast_shape, ternary};
use numers::{Element, MAX_NDIM};
use numpy::npyffi::PyArrayObject;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::Types;
use crate::operand::{Kind, Operand, Weight, with_type};
use crate::ufunc::{DETACH_FROM, Op, common, memory_order, new_array};

/// `numpy.where(condition, x, y)`. `None` means that NumPy has to do it.
pub unsafe fn where_(py: Python<'_>, t: &Types, args: &[*mut PyObject]) -> Option<*mut PyObject> {
    unsafe {
        let [condition, x, y] = *args else {
            return None;
        };
        let condition = Operand::new(py, t, condition)?;
        if condition.weight != Weight::Typed {
            return None;
        }
        let values = [Operand::new(py, t, x)?, Operand::new(py, t, y)?];
        let (kind, type_num) = if values.iter().all(|x| x.weight != Weight::Typed) {
            let int = values.iter().all(|x| matches!(x.weight, Weight::Int(_)));
            let kind = if int { Kind::I64 } else { Kind::F64 };
            (kind, kind.type_num())
        } else {
            common(Op::Add, &values)?
        };
        let [x, y] = values;
        with_type!(kind, T => run(py, t, [condition, x, y], [Kind::Bool, kind, kind], type_num,
            |c: RawBool, x: T, y: T| if c.into() { x } else { y }))
    }
}

/// `clip(a, low, high)`, the ufunc. `None` means that NumPy has to do it.
pub unsafe fn clip(py: Python<'_>, t: &Types, args: &[*mut PyObject]) -> Option<*mut PyObject> {
    unsafe {
        let [a, low, high] = *args else { return None };
        let args = [
            Operand::new(py, t, a)?,
            Operand::new(py, t, low)?,
            Operand::new(py, t, high)?,
        ];
        let (kind, type_num) = common(Op::Maximum, &args)?;
        if kind == Kind::Bool {
            return None;
        }
        with_type!(kind, T => run(py, t, args, [kind; 3], type_num,
            |x: T, low: T, high: T| x.clip(low, high)))
    }
}

/// Converts the operands to `kinds` and writes `f` of all three to a new array.
unsafe fn run<A: Element, T: Element>(
    py: Python<'_>,
    t: &Types,
    mut x: [Operand; 3],
    kinds: [Kind; 3],
    type_num: i32,
    f: impl Fn(A, T, T) -> T + Sync,
) -> Option<*mut PyObject> {
    unsafe {
        let (shape, ndim) = broadcast_shape(x[0].shape(), x[1].shape()).ok()?;
        let (shape, ndim) = broadcast_shape(&shape[..ndim], x[2].shape()).ok()?;
        let shape = &shape[..ndim];
        if ndim == 0 {
            return None;
        }
        let strides = x.each_ref().map(|x| x.elements(shape));
        let order = memory_order(shape, &strides.each_ref().map(|s| &s[..ndim]))?;
        for (x, kind) in x.iter_mut().zip(kinds) {
            x.settle(kind)?;
            x.convert(kind);
        }
        let new = new_array(py, t, type_num, shape, order);
        if new.is_null() {
            return Some(new);
        }
        let fields = &(*new.cast::<PyArrayObject>()).fields;
        let mut out = [0; MAX_NDIM];
        for (i, s) in out[..ndim].iter_mut().enumerate() {
            *s = *fields.strides.add(i) / size_of::<T>() as isize;
        }
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let strides = x.each_ref().map(|x| x.elements(shape));
        let thread = large.then(|| ffi::PyEval_SaveThread());
        ternary::<A, T, T, T>(
            shape,
            (x[0].data().cast(), &strides[0][..ndim]),
            (x[1].data().cast(), &strides[1][..ndim]),
            (x[2].data().cast(), &strides[2][..ndim]),
            (fields.data.cast(), &out[..ndim]),
            f,
        );
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}
