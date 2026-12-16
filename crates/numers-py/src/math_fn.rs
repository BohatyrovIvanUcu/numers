//! Elementwise math and comparison functions: `round`, `isposinf`, `isneginf`, `nan_to_num`,
//! `isclose`, `allclose`, `array_equal`, `array_equiv`, `sinc`, `i0`, `unwrap`.

use std::ffi::{c_int, c_long};

use numers::raw::{self, RawBool, broadcast_shape, broadcast_strides, unwrap_rows};
use numers::{Float, MAX_NDIM, Number};
use numpy::npyffi::{NPY_ARRAY_WRITEABLE, PY_UFUNC_API};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use numers::math_dyn;
use numers::{DType, DynArray};

use crate::array::{Types, fields};
use crate::create_fn::{
    CoreValue, core_array, core_array_num, core_result, core_result_like, core_run, core_value,
};
use crate::function::{Named, arguments};
use crate::operand::{Kind, Operand, Weight, with_type};
use crate::reduce::{flag, integer};
use crate::sort::{array, none_is_null, position, target};
use crate::ufunc::{DETACH_FROM, Op, WARN_ON_WRITE, common, memory_order, new_array};

type Output = Option<*mut PyObject>;

unsafe fn float_arg(x: *mut PyObject) -> Option<f64> {
    unsafe {
        if ffi::PyFloat_CheckExact(x) != 0 {
            return Some(ffi::PyFloat_AsDouble(x));
        }
        if ffi::PyLong_CheckExact(x) != 0 {
            let mut overflow = 0;
            let v = ffi::PyLong_AsLongLongAndOverflow(x, &mut overflow);
            return (overflow == 0).then_some(v as f64);
        }
        None
    }
}

/// Allocates a new `Array` with `type_num` matching `shape` and `a`'s memory order.
unsafe fn alloc_for(
    py: Python<'_>,
    t: &Types,
    a: &Operand,
    type_num: c_int,
    shape: &[usize],
) -> Option<*mut PyObject> {
    let ndim = shape.len();
    let order = memory_order(shape, &[&a.strides[..ndim]])?;
    Some(unsafe { new_array(py, t, type_num, shape, order) })
}

fn is_float(a: &DynArray) -> bool {
    matches!(a.dtype(), DType::F32 | DType::F64)
}

/// `numpy.round(a, decimals=0, out=None)` / `around` / `ndarray.round`.
pub unsafe fn round(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, decimals, out] = arguments([c"a", c"decimals", c"out"], 3, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        if t.native {
            let (a, num) = core_array_num(py, a)?;
            let decimals = if decimals.is_null() {
                0
            } else {
                i32::try_from(integer(decimals)?).ok()?
            };
            let watch = is_float(&a) && decimals != 0;
            if watch {
                PY_UFUNC_API.PyUFunc_clearfperr(py);
            }
            let result = core_run(py, a.len(), || math_dyn::round(&a, decimals));
            if watch && PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
                return None; // NumPy warns
            }
            return core_result_like(py, result, Some((a.dtype(), num)), false);
        }
        let a = array(t, a)?;
        let decimals = if decimals.is_null() {
            0
        } else {
            i32::try_from(integer(decimals)?).ok()?
        };
        if a.kind == Kind::Bool && decimals < 0 {
            return None;
        }
        if a.kind == Kind::F32 && decimals.abs() > 35 {
            return None;
        }
        if a.kind == Kind::F64 && decimals.abs() > 300 {
            return None;
        }
        if !a.kind.is_float() && decimals < -15 {
            return None;
        }
        if matches!(a.kind, Kind::I64 | Kind::U64) && decimals < 0 {
            return None;
        }
        let shape = a.shape();
        let ndim = shape.len();
        let new = alloc_for(py, t, &a, a.type_num, shape)?;
        if new.is_null() {
            return Some(new);
        }
        let sa = a.elements(shape);
        let factor = 10f64.powi(decimals.abs());
        if a.kind.is_float() && decimals != 0 {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        if a.kind == Kind::Bool {
            let (out, so) = target::<RawBool>(new);
            raw::unary::<RawBool, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (out, &so[..ndim]),
                |x| x,
            );
        } else {
            with_type!(a.kind, T => {
                if a.kind != Kind::Bool {
                    let (out, so) = target::<T>(new);
                    if decimals >= 0 && !a.kind.is_float() {
                        raw::unary::<T, T>(shape, (a.data().cast(), &sa[..ndim]), (out, &so[..ndim]), |x| x);
                    } else {
                        // Covered by Number for ints and floats.
                        round_num::<T>(shape, (a.data().cast(), &sa[..ndim]), (out, &so[..ndim]), decimals, factor);
                    }
                }
            });
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        if a.kind.is_float() && decimals != 0 && PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
            ffi::Py_DECREF(new);
            return None;
        }
        Some(new)
    }
}

unsafe fn round_num<T>(
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    decimals: i32,
    factor: f64,
) where
    T: Copy + Sync,
    RoundDispatch<T>: RoundImpl<T>,
{
    unsafe { RoundDispatch::<T>::run(shape, a, out, decimals, factor) }
}

struct RoundDispatch<T>(std::marker::PhantomData<T>);
trait RoundImpl<T> {
    unsafe fn run(
        shape: &[usize],
        a: (*const T, &[isize]),
        out: (*mut T, &[isize]),
        decimals: i32,
        factor: f64,
    );
}
impl RoundImpl<RawBool> for RoundDispatch<RawBool> {
    unsafe fn run(
        _: &[usize],
        _: (*const RawBool, &[isize]),
        _: (*mut RawBool, &[isize]),
        _: i32,
        _: f64,
    ) {
    }
}
macro_rules! round_impls {
    ($($t:ty)*) => {$(
        impl RoundImpl<$t> for RoundDispatch<$t> {
            unsafe fn run(
                shape: &[usize],
                a: (*const $t, &[isize]),
                out: (*mut $t, &[isize]),
                decimals: i32,
                factor: f64,
            ) {
                unsafe {
                    raw::unary::<$t, $t>(shape, a, out, |x| x.round_decimals(decimals, factor))
                }
            }
        }
    )*};
}
round_impls!(i8 u8 i16 u16 i32 u32 i64 u64 f32 f64);

/// `numpy.isposinf(x, out=None)` and `numpy.isneginf(x, out=None)`.
unsafe fn is_pinf_ninf(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    pos: bool,
) -> Output {
    unsafe {
        let [x, out] = arguments([c"x", c"out"], 2, args, named)?;
        if !none_is_null(out).is_null() {
            return None;
        }
        if t.native {
            let a = core_array(py, x)?;
            let result = core_run(py, a.len(), || math_dyn::isinf_signed(&a, pos));
            return core_result(py, result, false);
        }
        let a = array(t, x)?;
        let shape = a.shape();
        let ndim = shape.len();
        let new = alloc_for(py, t, &a, Kind::Bool.type_num(), shape)?;
        if new.is_null() {
            return Some(new);
        }
        let sa = a.elements(shape);
        let (out_ptr, so) = target::<RawBool>(new);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match (a.kind, pos) {
            (Kind::F32, true) => raw::unary::<f32, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (out_ptr, &so[..ndim]),
                |v| RawBool::from(v.isposinf()),
            ),
            (Kind::F32, false) => raw::unary::<f32, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (out_ptr, &so[..ndim]),
                |v| RawBool::from(v.isneginf()),
            ),
            (Kind::F64, true) => raw::unary::<f64, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (out_ptr, &so[..ndim]),
                |v| RawBool::from(v.isposinf()),
            ),
            (Kind::F64, false) => raw::unary::<f64, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (out_ptr, &so[..ndim]),
                |v| RawBool::from(v.isneginf()),
            ),
            _ => {
                // Integers and bools have no infinities.
                raw::unary::<RawBool, RawBool>(
                    shape,
                    (out_ptr.cast_const(), &so[..ndim]),
                    (out_ptr, &so[..ndim]),
                    |_| RawBool(0),
                );
            }
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

pub unsafe fn isposinf(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { is_pinf_ninf(py, t, args, named, true) }
}

pub unsafe fn isneginf(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { is_pinf_ninf(py, t, args, named, false) }
}

/// `numpy.nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None)`.
pub unsafe fn nan_to_num(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"x", c"copy", c"nan", c"posinf", c"neginf"];
        let [x, copy, nan, posinf, neginf] = arguments(names, 5, args, named)?;
        let do_copy = if copy.is_null() { true } else { flag(copy)? };
        let nan_val = if nan.is_null() { 0.0 } else { float_arg(nan)? };
        let posinf_val = if none_is_null(posinf).is_null() {
            None
        } else {
            Some(float_arg(posinf)?)
        };
        let neginf_val = if none_is_null(neginf).is_null() {
            None
        } else {
            Some(float_arg(neginf)?)
        };
        if t.native {
            let (a, num) = core_array_num(py, x)?;
            if do_copy {
                let result = core_run(py, a.len(), || {
                    math_dyn::nan_to_num(&a, nan_val, posinf_val, neginf_val)
                });
                return core_result_like(py, result, Some((a.dtype(), num)), false);
            }
            if ffi::Py_TYPE(x) != t.native_type {
                return None;
            }
            core_run(py, a.len(), || {
                math_dyn::nan_to_num_in_place(&a, nan_val, posinf_val, neginf_val)
            })
            .ok()?;
            return Some(ffi::Py_NewRef(x));
        }
        let a = array(t, x)?;
        if !do_copy {
            let f = fields(t, x)?;
            if (ffi::Py_TYPE(x) != t.array && ffi::Py_TYPE(x) != t.native_type)
                || f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE
            {
                return None;
            }
        }
        let shape = a.shape();
        let ndim = shape.len();
        if !a.kind.is_float() {
            if !do_copy {
                return Some(ffi::Py_NewRef(x));
            }
            let new = alloc_for(py, t, &a, a.type_num, shape)?;
            if new.is_null() {
                return Some(new);
            }
            let sa = a.elements(shape);
            with_type!(a.kind, T => {
                let (out, so) = target::<T>(new);
                raw::unary::<T, T>(shape, (a.data().cast(), &sa[..ndim]), (out, &so[..ndim]), |v| v);
            });
            return Some(new);
        }
        let target_obj = if do_copy {
            let new = alloc_for(py, t, &a, a.type_num, shape)?;
            if new.is_null() {
                return Some(new);
            }
            new
        } else {
            ffi::Py_NewRef(x)
        };
        let sa = a.elements(shape);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        macro_rules! run_n2n {
            ($flt:ty) => {{
                let (out, so) = target::<$flt>(target_obj);
                let nan_v = <$flt>::from_f64(nan_val);
                let pinf_v = posinf_val.map_or(<$flt>::MAX_FINITE, <$flt>::from_f64);
                let ninf_v = neginf_val.map_or(<$flt>::MIN_FINITE, <$flt>::from_f64);
                raw::unary::<$flt, $flt>(
                    shape,
                    (a.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    |v| {
                        if v.isnan() {
                            nan_v
                        } else if v.isposinf() {
                            pinf_v
                        } else if v.isneginf() {
                            ninf_v
                        } else {
                            v
                        }
                    },
                );
            }};
        }
        match a.kind {
            Kind::F32 => run_n2n!(f32),
            Kind::F64 => run_n2n!(f64),
            _ => unreachable!(),
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(target_obj)
    }
}

#[inline]
fn close_elem<T: Float>(x: T, y: T, rtol: T, atol: T, equal_nan: bool) -> bool {
    if x.isnan() || y.isnan() {
        equal_nan && x.isnan() && y.isnan()
    } else if x == y {
        true
    } else if y.isfinite() {
        (x.subtract(y)).absolute() <= atol.add(rtol.multiply(y.absolute()))
    } else {
        false
    }
}

unsafe fn close_impl(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    reduce_all: bool,
) -> Output {
    unsafe {
        let names = [c"a", c"b", c"rtol", c"atol", c"equal_nan"];
        let [a_obj, b_obj, rtol_obj, atol_obj, eq_nan_obj] = arguments(names, 5, args, named)?;
        let rtol = if rtol_obj.is_null() {
            1e-5
        } else {
            float_arg(rtol_obj)?
        };
        let atol = if atol_obj.is_null() {
            1e-8
        } else {
            float_arg(atol_obj)?
        };
        if !rtol.is_finite() || !atol.is_finite() {
            return None;
        }
        let equal_nan = if eq_nan_obj.is_null() {
            false
        } else {
            flag(eq_nan_obj)?
        };
        if t.native {
            let (a, b) = (core_value(py, a_obj)?, core_value(py, b_obj)?);
            let zero_d = |v: &CoreValue| match v {
                CoreValue::Array(a) => a.ndim() == 0,
                _ => true,
            };
            if !reduce_all && zero_d(&a) && zero_d(&b) {
                return None;
            }
            let len = [&a, &b]
                .iter()
                .map(|v| match v {
                    CoreValue::Array(a) => a.len(),
                    _ => 1,
                })
                .max()
                .unwrap_or(0);
            if reduce_all {
                let ok = core_run(py, len, || {
                    math_dyn::allclose(a.arg(), b.arg(), rtol, atol, equal_nan)
                })
                .ok()?;
                return Some(ffi::PyBool_FromLong(ok as c_long));
            }
            let result = core_run(py, len, || {
                math_dyn::isclose(a.arg(), b.arg(), rtol, atol, equal_nan)
            });
            return core_result(py, result, false);
        }
        let mut a = Operand::new(py, t, a_obj)?;
        let mut b = Operand::new(py, t, b_obj)?;
        if !reduce_all && a.ndim == 0 && b.ndim == 0 {
            return None;
        }
        // Match NumPy: `result_type(b, 1.)` keeps `f32` as `f32`, promotes all ints/bool to `f64`.
        let y_eval = if b.weight == Weight::Typed && b.kind.is_float() {
            b.kind
        } else {
            Kind::F64
        };
        let x_eval = if a.weight == Weight::Typed {
            match a.kind {
                Kind::Bool | Kind::I8 | Kind::U8 | Kind::I16 | Kind::U16 | Kind::F32 => Kind::F32,
                _ => Kind::F64,
            }
        } else {
            Kind::F32
        };
        let eval_kind = x_eval.max(y_eval);
        let (shape, ndim) = broadcast_shape(a.shape(), b.shape()).ok()?;
        let shape = &shape[..ndim];
        let order = if !reduce_all {
            let sa = broadcast_strides(a.shape(), &a.strides[..a.ndim], shape).ok()?;
            let sb = broadcast_strides(b.shape(), &b.strides[..b.ndim], shape).ok()?;
            memory_order(shape, &[&sa[..ndim], &sb[..ndim]])?
        } else {
            0
        };
        a.settle(eval_kind)?;
        b.settle(eval_kind)?;
        a.convert(eval_kind);
        b.convert(eval_kind);
        let sa = a.elements(shape);
        let sb = b.elements(shape);
        if reduce_all {
            let large = shape.iter().product::<usize>() >= DETACH_FROM;
            let thread = large.then(|| ffi::PyEval_SaveThread());
            let ok = match eval_kind {
                Kind::F32 => all_close_walk::<f32>(
                    shape,
                    (a.data().cast(), &sa[..ndim]),
                    (b.data().cast(), &sb[..ndim]),
                    rtol as f32,
                    atol as f32,
                    equal_nan,
                ),
                Kind::F64 => all_close_walk::<f64>(
                    shape,
                    (a.data().cast(), &sa[..ndim]),
                    (b.data().cast(), &sb[..ndim]),
                    rtol,
                    atol,
                    equal_nan,
                ),
                _ => unreachable!(),
            };
            if let Some(thread) = thread {
                ffi::PyEval_RestoreThread(thread);
            }
            return Some(ffi::PyBool_FromLong(ok as c_long));
        }
        let new = new_array(py, t, Kind::Bool.type_num(), shape, order);
        if new.is_null() {
            return Some(new);
        }
        let (out, so) = target::<RawBool>(new);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match eval_kind {
            Kind::F32 => raw::binary::<f32, f32, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (b.data().cast(), &sb[..ndim]),
                (out, &so[..ndim]),
                |x, y| RawBool::from(close_elem(x, y, rtol as f32, atol as f32, equal_nan)),
            ),
            Kind::F64 => raw::binary::<f64, f64, RawBool>(
                shape,
                (a.data().cast(), &sa[..ndim]),
                (b.data().cast(), &sb[..ndim]),
                (out, &so[..ndim]),
                |x, y| RawBool::from(close_elem(x, y, rtol, atol, equal_nan)),
            ),
            _ => unreachable!(),
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

unsafe fn walk_all<A: Copy, B: Copy>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    mut pred: impl FnMut(A, B) -> bool,
) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let ndim = shape.len();
    let mut idx = [0usize; MAX_NDIM];
    let mut off_a = 0isize;
    let mut off_b = 0isize;
    'outer: loop {
        unsafe {
            if !pred(*a.0.offset(off_a), *b.0.offset(off_b)) {
                return false;
            }
        }
        let mut ax = ndim;
        while ax > 0 {
            ax -= 1;
            idx[ax] += 1;
            if idx[ax] < shape[ax] {
                off_a += a.1[ax];
                off_b += b.1[ax];
                continue 'outer;
            }
            off_a -= a.1[ax] * (shape[ax] as isize - 1);
            off_b -= b.1[ax] * (shape[ax] as isize - 1);
            idx[ax] = 0;
        }
        break;
    }
    true
}

unsafe fn all_close_walk<T: Float>(
    shape: &[usize],
    a: (*const T, &[isize]),
    b: (*const T, &[isize]),
    rtol: T,
    atol: T,
    equal_nan: bool,
) -> bool {
    unsafe { walk_all(shape, a, b, |x, y| close_elem(x, y, rtol, atol, equal_nan)) }
}

pub unsafe fn isclose(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { close_impl(py, t, args, named, false) }
}

pub unsafe fn allclose(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { close_impl(py, t, args, named, true) }
}

pub unsafe fn array_equal(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a1, a2, eq_nan] = arguments([c"a1", c"a2", c"equal_nan"], 3, args, named)?;
        let equal_nan = if eq_nan.is_null() {
            false
        } else {
            flag(eq_nan)?
        };
        if t.native {
            let (x, y) = (core_value(py, a1)?, core_value(py, a2)?);
            let ok = math_dyn::array_equal(x.arg(), y.arg(), equal_nan).ok()?;
            return Some(ffi::PyBool_FromLong(ok as c_long));
        }
        let x = Operand::new(py, t, a1)?;
        let y = Operand::new(py, t, a2)?;
        if x.shape() != y.shape() {
            return Some(ffi::PyBool_FromLong(0));
        }
        let ops = [x, y];
        let (kind, _) = common(Op::Equal, &ops)?;
        let [mut x, mut y] = ops;
        x.settle(kind)?;
        y.settle(kind)?;
        x.convert(kind);
        y.convert(kind);
        let shape = x.shape().to_vec();
        let ndim = shape.len();
        let sa = x.elements(&shape);
        let sb = y.elements(&shape);
        #[allow(clippy::eq_op)]
        let ok = with_type!(kind, T => walk_all::<T, T>(
            &shape,
            (x.data().cast(), &sa[..ndim]),
            (y.data().cast(), &sb[..ndim]),
            |a, b| (a == b) || (equal_nan && a != a && b != b),
        ));
        Some(ffi::PyBool_FromLong(ok as c_long))
    }
}

pub unsafe fn array_equiv(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a1, a2] = arguments([c"a1", c"a2"], 2, args, named)?;
        if t.native {
            let (x, y) = (core_value(py, a1)?, core_value(py, a2)?);
            let ok = math_dyn::array_equiv(x.arg(), y.arg()).ok()?;
            return Some(ffi::PyBool_FromLong(ok as c_long));
        }
        let x = Operand::new(py, t, a1)?;
        let y = Operand::new(py, t, a2)?;
        let Ok((shape, ndim)) = broadcast_shape(x.shape(), y.shape()) else {
            return Some(ffi::PyBool_FromLong(0));
        };
        let shape = &shape[..ndim];
        let ops = [x, y];
        let (kind, _) = common(Op::Equal, &ops)?;
        let [mut x, mut y] = ops;
        x.settle(kind)?;
        y.settle(kind)?;
        x.convert(kind);
        y.convert(kind);
        let sa = x.elements(shape);
        let sb = y.elements(shape);
        let ok = with_type!(kind, T => walk_all::<T, T>(
            shape,
            (x.data().cast(), &sa[..ndim]),
            (y.data().cast(), &sb[..ndim]),
            |a, b| a == b,
        ));
        Some(ffi::PyBool_FromLong(ok as c_long))
    }
}

unsafe fn unary_float_fn(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    f32_fn: fn(f32) -> f32,
    f64_fn: fn(f64) -> f64,
    bessel: bool,
) -> Output {
    unsafe {
        let [x] = arguments([c"x"], 1, args, named)?;
        if t.native {
            let a = core_array(py, x)?;
            PY_UFUNC_API.PyUFunc_clearfperr(py);
            let result = core_run(py, a.len(), || math_dyn::sinc_i0(&a, bessel));
            if PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
                return None; // NumPy warns
            }
            return core_result(py, result, false);
        }
        let mut a = array(t, x)?;
        let kind = if a.kind.is_float() { a.kind } else { Kind::F64 };
        a.convert(kind);
        let shape = a.shape();
        let ndim = shape.len();
        let new = alloc_for(py, t, &a, kind.type_num(), shape)?;
        if new.is_null() {
            return Some(new);
        }
        let sa = a.elements(shape);
        PY_UFUNC_API.PyUFunc_clearfperr(py);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match kind {
            Kind::F32 => {
                let (out, so) = target::<f32>(new);
                raw::unary::<f32, f32>(
                    shape,
                    (a.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    f32_fn,
                );
            }
            Kind::F64 => {
                let (out, so) = target::<f64>(new);
                raw::unary::<f64, f64>(
                    shape,
                    (a.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    f64_fn,
                );
            }
            _ => unreachable!(),
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        if PY_UFUNC_API.PyUFunc_getfperr(py) != 0 {
            ffi::Py_DECREF(new);
            return None;
        }
        Some(new)
    }
}

pub unsafe fn sinc(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { unary_float_fn(py, t, args, named, f32::sinc, f64::sinc, false) }
}

pub unsafe fn i0(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { unary_float_fn(py, t, args, named, f32::i0, f64::i0, true) }
}

pub unsafe fn unwrap(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"p", c"discont", c"axis", c"period"];
        let [p, discont, axis, period] = arguments(names, 3, args, named)?;
        if t.native {
            let a = core_array(py, p)?;
            if axis == ffi::Py_None() {
                return None;
            }
            let axis = position(if axis.is_null() { -1 } else { integer(axis)? }, a.ndim())?;
            let period_val = if period.is_null() {
                2.0 * std::f64::consts::PI
            } else {
                if !is_float(&a) && ffi::PyLong_CheckExact(period) != 0 {
                    return None; // NumPy keeps the integer type for an integer period
                }
                float_arg(period)?
            };
            let discont_val = if none_is_null(discont).is_null() {
                period_val / 2.0
            } else {
                float_arg(discont)?
            };
            let result = core_run(py, a.len(), || {
                math_dyn::unwrap(&a, discont_val, axis, period_val)
            });
            return core_result(py, result, false);
        }
        let mut a = array(t, p)?;
        if axis == ffi::Py_None() {
            return None;
        }
        let axis_val = if axis.is_null() { -1 } else { integer(axis)? };
        let axis = position(axis_val, a.ndim)?;
        let period_val = if period.is_null() {
            2.0 * std::f64::consts::PI
        } else {
            if !a.kind.is_float() && ffi::PyLong_CheckExact(period) != 0 {
                return None; // NumPy preserves integer dtype when period is int
            }
            float_arg(period)?
        };
        if !period_val.is_finite() || period_val == 0.0 {
            return None;
        }
        let discont_val = if none_is_null(discont).is_null() {
            period_val / 2.0
        } else {
            float_arg(discont)?
        };
        if discont_val.is_nan() {
            return None;
        }
        let kind = if a.kind.is_float() { a.kind } else { Kind::F64 };
        a.convert(kind);
        let shape = a.shape();
        let ndim = shape.len();
        let new = alloc_for(py, t, &a, kind.type_num(), shape)?;
        if new.is_null() {
            return Some(new);
        }
        let sa = a.elements(shape);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match kind {
            Kind::F32 => {
                let (out, so) = target::<f32>(new);
                unwrap_rows::<f32>(
                    shape,
                    axis,
                    (a.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    discont_val,
                    period_val,
                );
            }
            Kind::F64 => {
                let (out, so) = target::<f64>(new);
                unwrap_rows::<f64>(
                    shape,
                    axis,
                    (a.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    discont_val,
                    period_val,
                );
            }
            _ => unreachable!(),
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}
