//! Operations on three arrays: `numpy.where` and `numpy.clip`.

use std::ptr::null_mut;

use numers::raw::{RawBool, broadcast_shape, ternary};
use numers::{Element, MAX_NDIM};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};
use crate::operand::{Kind, Operand, Weight, with_type};
use crate::ufunc::{DETACH_FROM, Op, common, memory_order, new_array};

unsafe fn usual_array(py: Python<'_>, x: *mut PyObject) -> Option<numers::DynArray> {
    use crate::bridge::{operand, type_num};
    let (a, num) = operand(unsafe { Borrowed::from_ptr(py, x) }.as_any())?;
    (type_num(a.dtype()) == Some(num)).then_some(a)
}

struct ThreeArgs {
    owned: [Option<numers::DynArray>; 3],
    scalars: [Option<numers::ufunc::Arg<'static>>; 3],
}

unsafe fn parse_three_args(py: Python<'_>, args: &[*mut PyObject]) -> Option<ThreeArgs> {
    use numers::ufunc::Arg;
    if args.len() != 3 {
        return None;
    }
    let mut owned: [Option<numers::DynArray>; 3] = [None, None, None];
    let mut scalars: [Option<Arg<'static>>; 3] = [None, None, None];
    for (i, &obj) in args.iter().enumerate() {
        unsafe {
            if ffi::PyLong_CheckExact(obj) != 0 {
                let mut overflow = 0;
                let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
                if overflow != 0 {
                    return None;
                }
                scalars[i] = Some(Arg::Int(v));
            } else if ffi::PyFloat_CheckExact(obj) != 0 {
                scalars[i] = Some(Arg::Float(ffi::PyFloat_AsDouble(obj)));
            } else {
                owned[i] = Some(usual_array(py, obj)?);
            }
        }
    }
    Some(ThreeArgs { owned, scalars })
}

/// Python float out of `float32` range: NumPy warns `"overflow encountered in cast"` or treats
/// subnormals differently in logical ops, so let NumPy handle those when `float32` is chosen.
fn float_lost_for_f32(args: &[numers::ufunc::Arg<'_>]) -> bool {
    let lost =
        |v: f64| (v.is_finite() && (v as f32).is_infinite()) || (v != 0.0 && v as f32 == 0.0);
    args.iter()
        .any(|a| matches!(*a, numers::ufunc::Arg::Float(v) if lost(v)))
}

/// `numpy.where(condition, x, y)` in numers' core.
pub(crate) unsafe fn where_by_core(
    py: Python<'_>,
    args: &[*mut PyObject],
) -> Option<*mut PyObject> {
    use crate::bridge::to_python;
    use numers::DType;
    use numers::ufunc::Arg;

    unsafe {
        let parsed = parse_three_args(py, args)?;
        let cond = parsed.owned[0].as_ref()?;
        if parsed.owned.iter().flatten().all(|a| a.ndim() == 0) {
            return None;
        }
        let ax = parsed.scalars[1].unwrap_or_else(|| Arg::Array(parsed.owned[1].as_ref().unwrap()));
        let ay = parsed.scalars[2].unwrap_or_else(|| Arg::Array(parsed.owned[2].as_ref().unwrap()));
        if numers::ufunc::Ufunc::Add
            .types(&[ax, ay])
            .is_some_and(|(dt, _)| dt == DType::F32)
            && float_lost_for_f32(&[ax, ay])
        {
            return None;
        }
        let large = parsed
            .owned
            .iter()
            .flatten()
            .any(|a| a.len() >= DETACH_FROM);
        let run = || numers::ops_dyn::where_dyn(cond, ax, ay);
        let res = if large { py.detach(run) } else { run() }.ok()?;
        Some(to_python(py, res, None, false).map_or_else(
            |e| {
                e.restore(py);
                null_mut()
            },
            Bound::into_ptr,
        ))
    }
}

/// `clip(a, low, high)` in numers' core.
pub(crate) unsafe fn clip_by_core(
    py: Python<'_>,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    use crate::bridge::to_python;
    use numers::ufunc::Arg;

    unsafe {
        let parsed = parse_three_args(py, args)?;
        if parsed.owned.iter().flatten().all(|x| x.ndim() == 0) {
            return None;
        }
        let out_arr = match out {
            Some(o) => Some(usual_array(py, o)?),
            None => None,
        };
        let a_arg =
            parsed.scalars[0].unwrap_or_else(|| Arg::Array(parsed.owned[0].as_ref().unwrap()));
        let l_arg =
            parsed.scalars[1].unwrap_or_else(|| Arg::Array(parsed.owned[1].as_ref().unwrap()));
        let h_arg =
            parsed.scalars[2].unwrap_or_else(|| Arg::Array(parsed.owned[2].as_ref().unwrap()));
        if numers::ufunc::Ufunc::Maximum
            .types(&[a_arg, l_arg, h_arg])
            .is_some_and(|(dt, _)| dt == numers::DType::F32)
            && float_lost_for_f32(&[a_arg, l_arg, h_arg])
        {
            return None;
        }
        let large = parsed
            .owned
            .iter()
            .flatten()
            .any(|x| x.len() >= DETACH_FROM);
        let run = || numers::ops_dyn::clip_dyn(a_arg, l_arg, h_arg, out_arr.as_ref());
        let res = if large { py.detach(run) } else { run() }.ok()?;
        if let Some(o) = out {
            return Some(ffi::Py_NewRef(o));
        }
        Some(to_python(py, res, None, false).map_or_else(
            |e| {
                e.restore(py);
                null_mut()
            },
            Bound::into_ptr,
        ))
    }
}

/// `numpy.where(condition, x, y)`. `None` means that NumPy has to do it.
pub unsafe fn where_(py: Python<'_>, t: &Types, args: &[*mut PyObject]) -> Option<*mut PyObject> {
    unsafe {
        if t.native
            && let Some(done) = where_by_core(py, args)
        {
            return Some(done);
        }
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
    unsafe { clip_into(py, t, args, None) }
}

/// `clip(a, low, high, out=...)`, the ufunc.
pub unsafe fn clip_into(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    unsafe {
        if t.native
            && let Some(done) = clip_by_core(py, args, out)
        {
            return Some(done);
        }
        if out.is_some() {
            return None;
        }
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

/// `numpy.clip(a, min, max, out=...)` and `ndarray.clip(min, max, out=...)`: mirrors NumPy's
/// `_methods._clip` handling of `None` bounds and out-of-range Python integers on integer arrays.
pub unsafe fn clip_fn(
    py: Python<'_>,
    t: &Types,
    a: *mut PyObject,
    mut min: *mut PyObject,
    mut max: *mut PyObject,
    out: *mut PyObject,
) -> Option<*mut PyObject> {
    unsafe {
        let int_bounds = |k: Kind| -> Option<(i128, i128)> {
            Some(match k {
                Kind::I8 => (i8::MIN as i128, i8::MAX as i128),
                Kind::U8 => (0, u8::MAX as i128),
                Kind::I16 => (i16::MIN as i128, i16::MAX as i128),
                Kind::U16 => (0, u16::MAX as i128),
                Kind::I32 => (i32::MIN as i128, i32::MAX as i128),
                Kind::U32 => (0, u32::MAX as i128),
                Kind::I64 => (i64::MIN as i128, i64::MAX as i128),
                Kind::U64 => (0, u64::MAX as i128),
                Kind::Bool | Kind::F32 | Kind::F64 => return None,
            })
        };
        let bounds = if t.native {
            crate::bridge::dyn_array(Borrowed::from_ptr(py, a).as_any()).and_then(|d| {
                Some(match d.dtype() {
                    numers::DType::I8 => (i8::MIN as i128, i8::MAX as i128),
                    numers::DType::U8 => (0, u8::MAX as i128),
                    numers::DType::I16 => (i16::MIN as i128, i16::MAX as i128),
                    numers::DType::U16 => (0, u16::MAX as i128),
                    numers::DType::I32 => (i32::MIN as i128, i32::MAX as i128),
                    numers::DType::U32 => (0, u32::MAX as i128),
                    numers::DType::I64 => (i64::MIN as i128, i64::MAX as i128),
                    numers::DType::U64 => (0, u64::MAX as i128),
                    _ => return None,
                })
            })
        } else {
            fields(t, a)
                .and_then(|f| Kind::from_type_num((*f.descr).fields.type_num))
                .and_then(int_bounds)
        };
        let mut clamp_min = false;
        let mut clamp_max = false;
        if let Some((lo_b, hi_b)) = bounds {
            let py_int_val = |obj: *mut PyObject| -> Option<Result<i128, bool>> {
                if ffi::PyLong_CheckExact(obj) == 0 {
                    return None;
                }
                let b = Borrowed::from_ptr(py, obj);
                if let Ok(v) = b.extract::<i128>() {
                    Some(Ok(v))
                } else {
                    Some(Err(b.lt(0).ok()?))
                }
            };
            if !min.is_null()
                && min != ffi::Py_None()
                && let Some(r) = py_int_val(min)
            {
                clamp_min = match r {
                    Ok(v) => v <= lo_b,
                    Err(neg) => neg,
                };
            }
            if !max.is_null()
                && max != ffi::Py_None()
                && let Some(r) = py_int_val(max)
            {
                clamp_max = match r {
                    Ok(v) => v >= hi_b,
                    Err(neg) => !neg,
                };
            }
        }
        if clamp_min || min == ffi::Py_None() {
            min = null_mut();
        }
        if clamp_max || max == ffi::Py_None() {
            max = null_mut();
        }
        let out_opt = (!out.is_null() && out != ffi::Py_None()).then_some(out);
        match (min.is_null(), max.is_null()) {
            (false, false) => clip_into(py, t, &[a, min, max], out_opt),
            (true, false) => crate::ufunc::call(py, t, Op::Minimum, &[a, max], out_opt),
            (false, true) => crate::ufunc::call(py, t, Op::Maximum, &[a, min], out_opt),
            (true, true) => crate::ufunc::call(py, t, Op::Positive, &[a], out_opt),
        }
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
        let fields = crate::array::of(new);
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
