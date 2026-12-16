//! Array creation and window functions: `zeros`, `ones`, `empty`, `full`, `*_like`, `arange`,
//! `linspace`, `logspace`, `geomspace`, `eye`, `identity`, `tri`, `tril`, `triu`, `diag`,
//! `diagflat`, `vander`, `meshgrid`, `indices`, `*_indices*`, `bartlett`, `blackman`, `hamming`,
//! `hanning`, `kaiser`.

use std::ffi::{CStr, c_int};
use std::ptr::{null_mut, write_bytes};

use numers::create_dyn::{self, Window};
use numers::raw::{
    self, RawBool, diag_1d_raw, diag_flat_raw, eye_raw, geomspace_f64, indices_raw, linspace_f64,
    logspace_f64, tri_indices_count, tri_indices_fill, tri_raw, tril_raw, vander_raw,
    window_bartlett, window_blackman, window_hamming, window_hanning, window_kaiser,
};
use numers::ufunc::Arg;
use numers::{Cast, DType, DynArray, MAX_NDIM, Order};
use numpy::npyffi::{NPY_ARRAY_F_CONTIGUOUS, PY_ARRAY_API, PyArray_Descr};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::Types;
use crate::bridge::{operand, to_python, type_num};
use crate::function::{Named, arguments};
use crate::index::nonzero;
use crate::operand::{Kind, Operand, Weight, with_type};
use crate::reduce::{flag, integer};
use crate::sort::{array, none_is_null, target, tuple};
use crate::ufunc::{Op, common, memory_order, new_array, new_scalar};

type Output = Option<*mut PyObject>;

/// An array for the core: a numers array, or a NumPy array that numers keeps without a copy, of a
/// type the core knows and with NumPy's usual type number for it. `None` for anything else, which
/// NumPy then gets.
pub(crate) unsafe fn core_usual(py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
    let (a, num) = unsafe { core_array_num(py, obj) }?;
    (type_num(a.dtype())? == num).then_some(a)
}

/// [`core_usual`], with any type number NumPy has for the type (`long long` too), and that number.
/// For results that do not mix types: those of the type of the input keep its number.
pub(crate) unsafe fn core_array_num(
    py: Python<'_>,
    obj: *mut PyObject,
) -> Option<(DynArray, c_int)> {
    if obj.is_null() {
        return None;
    }
    let (a, num) = operand(unsafe { Borrowed::from_ptr(py, obj) }.as_any())?;
    type_num(a.dtype())?;
    Some((a, num))
}

/// [`core_array_num`] without the number.
pub(crate) unsafe fn core_array(py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
    unsafe { core_array_num(py, obj) }.map(|(a, _)| a)
}

/// A value for the core: a Python `int` or `float`, which takes the type of what it meets
/// (NEP 50), or an array; a Python `bool` is a 0-d bool array.
pub(crate) enum CoreValue {
    Int(i64),
    Float(f64),
    Array(DynArray),
}

impl CoreValue {
    pub(crate) fn arg(&self) -> Arg<'_> {
        match self {
            CoreValue::Int(v) => Arg::Int(*v),
            CoreValue::Float(v) => Arg::Float(*v),
            CoreValue::Array(a) => Arg::Array(a),
        }
    }
}

/// `obj` as a [`CoreValue`]; `None` for other objects and `int`s beyond int64.
pub(crate) unsafe fn core_value(py: Python<'_>, obj: *mut PyObject) -> Option<CoreValue> {
    unsafe {
        if obj.is_null() {
            return None;
        }
        if ffi::PyFloat_CheckExact(obj) != 0 {
            return Some(CoreValue::Float(ffi::PyFloat_AsDouble(obj)));
        }
        if ffi::PyLong_CheckExact(obj) != 0 {
            let mut overflow = 0;
            let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
            return (overflow == 0).then_some(CoreValue::Int(v));
        }
        if ffi::PyBool_Check(obj) != 0 {
            let b = RawBool::from(obj == ffi::Py_True());
            return Some(CoreValue::Array(DynArray::from_vec(vec![b], &[]).ok()?));
        }
        core_usual(py, obj).map(CoreValue::Array)
    }
}

/// The real types of the core.
const REAL: [DType; 11] = [
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F32,
    DType::F64,
];

/// `dtype=` for the core, `default` if it is not given. `None` for types the core does not have
/// and for those NumPy numbers otherwise (`long long` next to `long`).
pub(crate) unsafe fn core_dtype(
    py: Python<'_>,
    obj: *mut PyObject,
    default: DType,
) -> Option<DType> {
    unsafe {
        if none_is_null(obj).is_null() {
            return Some(default);
        }
        let (_, num) = parse_dtype(py, obj, (Kind::F64, Kind::F64.type_num()))?;
        REAL.into_iter().find(|&d| type_num(d) == Some(num))
    }
}

/// A result of the core for Python, a numers array or, if `scalar`, NumPy's scalar for a 0-d one.
/// `None` if the core could not do it, which leaves the call to NumPy.
pub(crate) unsafe fn core_result(
    py: Python<'_>,
    result: numers::Result<DynArray>,
    scalar: bool,
) -> Output {
    unsafe { core_result_like(py, result, None, scalar) }
}

/// [`core_result`], with NumPy's type number `like.1` if the result is of type `like.0`.
pub(crate) unsafe fn core_result_like(
    py: Python<'_>,
    result: numers::Result<DynArray>,
    like: Option<(DType, c_int)>,
    scalar: bool,
) -> Output {
    let a = result.ok()?;
    let num = like.filter(|&(d, _)| d == a.dtype()).map(|(_, n)| n);
    Some(to_python(py, a, num, scalar).map_or_else(
        |e| {
            e.restore(py);
            null_mut()
        },
        Bound::into_ptr,
    ))
}

/// [`core_result`] of several arrays, as a tuple.
pub(crate) unsafe fn core_tuple(
    py: Python<'_>,
    result: numers::Result<Vec<DynArray>>,
    num: Option<c_int>,
) -> Output {
    let arrays = result.ok()?;
    let mut out = Vec::with_capacity(arrays.len());
    for a in arrays {
        match to_python(py, a, num, false) {
            Ok(obj) => out.push(obj.into_ptr()),
            Err(e) => {
                for p in out {
                    unsafe { ffi::Py_DECREF(p) };
                }
                e.restore(py);
                return Some(null_mut());
            }
        }
    }
    Some(unsafe { tuple(out) })
}

/// Runs `f` detached from Python if it works on `len` elements or more.
pub(crate) fn core_run<R: Send>(py: Python<'_>, len: usize, f: impl FnOnce() -> R + Send) -> R {
    if len >= crate::ufunc::DETACH_FROM {
        py.detach(f)
    } else {
        f()
    }
}

/// `order=` for the core: C or F, and `None` for K where `allow_k`.
unsafe fn core_order(obj: *mut PyObject, allow_k: bool) -> Option<Option<Order>> {
    Some(match unsafe { parse_order(obj, allow_k) }? {
        -1 => None,
        0 => Some(Order::C),
        _ => Some(Order::F),
    })
}

pub(crate) unsafe fn float_arg(x: *mut PyObject) -> Option<f64> {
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

pub(crate) unsafe fn parse_dtype(
    py: Python<'_>,
    dtype: *mut PyObject,
    default: (Kind, c_int),
) -> Option<(Kind, c_int)> {
    unsafe {
        if none_is_null(dtype).is_null() {
            return Some(default);
        }
        let mut descr: *mut PyArray_Descr = null_mut();
        if PY_ARRAY_API.PyArray_DescrConverter(py, dtype, &mut descr) != 1 || descr.is_null() {
            ffi::PyErr_Clear();
            return None;
        }
        let type_num = (*descr).fields.type_num;
        // Only the builtin dtype of its type: byte-swapped, structured or with metadata it is not.
        let builtin = PY_ARRAY_API.PyArray_DescrFromType(py, type_num);
        let plain = builtin == descr;
        ffi::Py_XDECREF(builtin.cast());
        ffi::Py_DECREF(descr.cast());
        if builtin.is_null() {
            ffi::PyErr_Clear();
        }
        let kind = Kind::from_type_num(type_num)?;
        plain.then_some((kind, type_num))
    }
}

unsafe fn parse_shape(obj: *mut PyObject) -> Option<Vec<usize>> {
    unsafe {
        if ffi::PyLong_CheckExact(obj) != 0 {
            let n = usize::try_from(integer(obj)?).ok()?;
            return Some(vec![n]);
        }
        let is_tuple = ffi::PyTuple_CheckExact(obj) != 0;
        let is_list = ffi::PyList_CheckExact(obj) != 0;
        if !is_tuple && !is_list {
            return None;
        }
        let len = if is_tuple {
            ffi::PyTuple_Size(obj)
        } else {
            ffi::PyList_Size(obj)
        } as usize;
        if len == 0 || len > MAX_NDIM {
            return None; // 0-d stays plain numpy.ndarray
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let item = if is_tuple {
                ffi::PyTuple_GetItem(obj, i as isize)
            } else {
                ffi::PyList_GetItem(obj, i as isize)
            };
            out.push(usize::try_from(integer(item)?).ok()?);
        }
        Some(out)
    }
}

unsafe fn parse_order(obj: *mut PyObject, allow_k: bool) -> Option<c_int> {
    unsafe {
        if obj.is_null() {
            return Some(if allow_k { -1 } else { 0 });
        }
        if ffi::PyUnicode_CheckExact(obj) == 0 {
            return None;
        }
        let is = |s: &std::ffi::CStr| ffi::PyUnicode_CompareWithASCIIString(obj, s.as_ptr()) == 0;
        if is(c"C") || is(c"c") {
            Some(0)
        } else if is(c"F") || is(c"f") {
            Some(NPY_ARRAY_F_CONTIGUOUS)
        } else if allow_k && (is(c"K") || is(c"k")) {
            Some(-1)
        } else {
            None
        }
    }
}

unsafe fn check_device_like(device: *mut PyObject, like: *mut PyObject) -> Option<()> {
    unsafe {
        if !none_is_null(device).is_null()
            && (ffi::PyUnicode_CheckExact(device) == 0
                || ffi::PyUnicode_CompareWithASCIIString(device, c"cpu".as_ptr()) != 0)
        {
            return None;
        }
        if !none_is_null(like).is_null() {
            return None;
        }
        Some(())
    }
}

#[derive(Clone, Copy)]
enum FillKind {
    Zero,
    One,
    Empty,
}

unsafe fn alloc_filled(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    fill: FillKind,
) -> Output {
    unsafe {
        let names = [c"shape", c"dtype", c"order", c"device", c"like"];
        let [shape_obj, dtype_obj, order_obj, device, like] = arguments(names, 3, args, named)?;
        if shape_obj.is_null() {
            return None;
        }
        check_device_like(device, like)?;
        let shape = parse_shape(shape_obj)?;
        if t.native {
            let dtype = core_dtype(py, dtype_obj, DType::F64)?;
            let order = core_order(order_obj, false)?.unwrap_or(Order::C);
            let result = match fill {
                FillKind::One => create_dyn::ones(&shape, dtype, order),
                FillKind::Zero | FillKind::Empty => DynArray::zeros(dtype, &shape, order),
            };
            return core_result(py, result, false);
        }
        let (kind, type_num) = parse_dtype(py, dtype_obj, (Kind::F64, Kind::F64.type_num()))?;
        let order = parse_order(order_obj, false)?;
        let new = new_array(py, t, type_num, &shape, order);
        if new.is_null() {
            return Some(new);
        }
        let total: usize = shape.iter().product();
        let data = crate::array::of(new).data;
        match fill {
            FillKind::Zero => {
                if total > 0 {
                    write_bytes(data.cast::<u8>(), 0, total * kind.size());
                }
            }
            FillKind::One => {
                if total > 0 {
                    fill_one(data.cast(), total, kind);
                }
            }
            FillKind::Empty => {}
        }
        Some(new)
    }
}

unsafe fn fill_one(ptr: *mut u8, count: usize, kind: Kind) {
    unsafe {
        match kind {
            Kind::Bool => write_bytes(ptr, 1, count),
            Kind::I8 => std::slice::from_raw_parts_mut(ptr.cast::<i8>(), count).fill(1),
            Kind::U8 => write_bytes(ptr, 1, count),
            Kind::I16 => std::slice::from_raw_parts_mut(ptr.cast::<i16>(), count).fill(1),
            Kind::U16 => std::slice::from_raw_parts_mut(ptr.cast::<u16>(), count).fill(1),
            Kind::I32 => std::slice::from_raw_parts_mut(ptr.cast::<i32>(), count).fill(1),
            Kind::U32 => std::slice::from_raw_parts_mut(ptr.cast::<u32>(), count).fill(1),
            Kind::I64 => std::slice::from_raw_parts_mut(ptr.cast::<i64>(), count).fill(1),
            Kind::U64 => std::slice::from_raw_parts_mut(ptr.cast::<u64>(), count).fill(1),
            Kind::F32 => std::slice::from_raw_parts_mut(ptr.cast::<f32>(), count).fill(1.0),
            Kind::F64 => std::slice::from_raw_parts_mut(ptr.cast::<f64>(), count).fill(1.0),
        }
    }
}

/// The order of a new array like `a` with `shape`. K keeps the order of `a` only if the number of
/// axes stays, else it is C, as in NumPy.
unsafe fn like_order(order_obj: *mut PyObject, a: &Operand, shape: &[usize]) -> Option<c_int> {
    unsafe {
        match parse_order(order_obj, true)? {
            -1 if shape.len() != a.ndim => Some(0),
            -1 => {
                let sa = a.elements(a.shape());
                memory_order(a.shape(), &[&sa[..a.ndim]])
            }
            o => Some(o),
        }
    }
}

unsafe fn like_filled(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    fill: FillKind,
    first_name: &CStr,
) -> Output {
    unsafe {
        let names = [
            first_name, c"dtype", c"order", c"subok", c"shape", c"device",
        ];
        let [a_obj, dtype_obj, order_obj, subok_obj, shape_obj, device] =
            arguments(names, 5, args, named)?;
        if a_obj.is_null() {
            return None;
        }
        check_device_like(device, null_mut())?;
        let subok = if subok_obj.is_null() {
            true
        } else {
            flag(subok_obj)?
        };
        if !subok {
            return None;
        }
        if t.native {
            let (a, num) = core_array_num(py, a_obj)?;
            let shape = if none_is_null(shape_obj).is_null() {
                a.shape().to_vec()
            } else {
                parse_shape(shape_obj)?
            };
            let dtype = core_dtype(py, dtype_obj, a.dtype())?;
            let like = none_is_null(dtype_obj)
                .is_null()
                .then_some((a.dtype(), num));
            let order = core_order(order_obj, true)?;
            let result = match fill {
                FillKind::One => create_dyn::ones_like(&a, dtype, order, &shape),
                FillKind::Zero | FillKind::Empty => {
                    create_dyn::zeros_like(&a, dtype, order, &shape)
                }
            };
            return core_result_like(py, result, like, false);
        }
        let a = array(t, a_obj)?;
        let shape = if none_is_null(shape_obj).is_null() {
            a.shape().to_vec()
        } else {
            parse_shape(shape_obj)?
        };
        let (kind, type_num) = parse_dtype(py, dtype_obj, (a.kind, a.type_num))?;
        let order = like_order(order_obj, &a, &shape)?;
        let new = new_array(py, t, type_num, &shape, order);
        if new.is_null() {
            return Some(new);
        }
        let total: usize = shape.iter().product();
        let data = crate::array::of(new).data;
        match fill {
            FillKind::Zero if total > 0 => write_bytes(data.cast::<u8>(), 0, total * kind.size()),
            FillKind::One if total > 0 => fill_one(data.cast(), total, kind),
            _ => {}
        }
        Some(new)
    }
}

pub unsafe fn zeros(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { alloc_filled(py, t, args, named, FillKind::Zero) }
}
pub unsafe fn ones(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { alloc_filled(py, t, args, named, FillKind::One) }
}
pub unsafe fn empty(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { alloc_filled(py, t, args, named, FillKind::Empty) }
}
pub unsafe fn zeros_like(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { like_filled(py, t, args, named, FillKind::Zero, c"a") }
}
pub unsafe fn ones_like(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { like_filled(py, t, args, named, FillKind::One, c"a") }
}
pub unsafe fn empty_like(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { like_filled(py, t, args, named, FillKind::Empty, c"prototype") }
}

pub unsafe fn full(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [
            c"shape",
            c"fill_value",
            c"dtype",
            c"order",
            c"device",
            c"like",
        ];
        let [shape_obj, fill_obj, dtype_obj, order_obj, device, like] =
            arguments(names, 4, args, named)?;
        if shape_obj.is_null() || fill_obj.is_null() {
            return None;
        }
        check_device_like(device, like)?;
        let shape = parse_shape(shape_obj)?;
        if t.native {
            let value = core_value(py, fill_obj)?;
            let dtype = if none_is_null(dtype_obj).is_null() {
                None
            } else {
                Some(core_dtype(py, dtype_obj, DType::F64)?)
            };
            let order = core_order(order_obj, false)?.unwrap_or(Order::C);
            return core_result(
                py,
                create_dyn::full(&shape, value.arg(), dtype, order),
                false,
            );
        }
        let order = parse_order(order_obj, false)?;
        let mut val = Operand::new(py, t, fill_obj)?;
        if val.ndim != 0 {
            return None;
        }
        let default = match val.weight {
            Weight::Typed => (val.kind, val.type_num),
            Weight::Int(_) => (Kind::I64, Kind::I64.type_num()),
            Weight::Float(_) => (Kind::F64, Kind::F64.type_num()),
        };
        let (kind, type_num) = parse_dtype(py, dtype_obj, default)?;
        val.settle(kind)?;
        val.convert(kind);
        let new = new_array(py, t, type_num, &shape, order);
        if new.is_null() {
            return Some(new);
        }
        let total: usize = shape.iter().product();
        if total > 0 {
            let data = crate::array::of(new).data;
            with_type!(kind, T => {
                let v = *val.data().cast::<T>();
                std::slice::from_raw_parts_mut(data.cast::<T>(), total).fill(v);
            });
        }
        Some(new)
    }
}

pub unsafe fn full_like(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [
            c"a",
            c"fill_value",
            c"dtype",
            c"order",
            c"subok",
            c"shape",
            c"device",
        ];
        let [
            a_obj,
            fill_obj,
            dtype_obj,
            order_obj,
            subok_obj,
            shape_obj,
            device,
        ] = arguments(names, 6, args, named)?;
        if a_obj.is_null() || fill_obj.is_null() {
            return None;
        }
        check_device_like(device, null_mut())?;
        let subok = if subok_obj.is_null() {
            true
        } else {
            flag(subok_obj)?
        };
        if !subok {
            return None;
        }
        if t.native {
            let (a, num) = core_array_num(py, a_obj)?;
            let shape = if none_is_null(shape_obj).is_null() {
                a.shape().to_vec()
            } else {
                parse_shape(shape_obj)?
            };
            let dtype = core_dtype(py, dtype_obj, a.dtype())?;
            let like = none_is_null(dtype_obj)
                .is_null()
                .then_some((a.dtype(), num));
            let order = core_order(order_obj, true)?;
            let value = core_value(py, fill_obj)?;
            let result = create_dyn::full_like(&a, value.arg(), dtype, order, &shape);
            return core_result_like(py, result, like, false);
        }
        let a = array(t, a_obj)?;
        let shape = if none_is_null(shape_obj).is_null() {
            a.shape().to_vec()
        } else {
            parse_shape(shape_obj)?
        };
        let (kind, type_num) = parse_dtype(py, dtype_obj, (a.kind, a.type_num))?;
        let order = like_order(order_obj, &a, &shape)?;
        let mut val = Operand::new(py, t, fill_obj)?;
        if val.ndim != 0 {
            return None;
        }
        val.settle(kind)?;
        val.convert(kind);
        let new = new_array(py, t, type_num, &shape, order);
        if new.is_null() {
            return Some(new);
        }
        let total: usize = shape.iter().product();
        if total > 0 {
            let data = crate::array::of(new).data;
            with_type!(kind, T => {
                let v = *val.data().cast::<T>();
                std::slice::from_raw_parts_mut(data.cast::<T>(), total).fill(v);
            });
        }
        Some(new)
    }
}

pub unsafe fn arange(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if args.is_empty() || args.len() > 3 {
            return None;
        }
        // Parse kwargs: stop, step, dtype, device, like.
        let mut stop_kw = null_mut();
        let mut step_kw = null_mut();
        let mut dtype_obj = null_mut();
        let mut device = null_mut();
        let mut like = null_mut();
        for &(k, v) in named {
            let is = |s: &std::ffi::CStr| ffi::PyUnicode_CompareWithASCIIString(k, s.as_ptr()) == 0;
            if is(c"stop") && args.len() == 1 {
                stop_kw = v;
            } else if is(c"step") && args.len() <= 2 {
                step_kw = v;
            } else if is(c"dtype") {
                dtype_obj = v;
            } else if is(c"device") {
                device = v;
            } else if is(c"like") {
                like = v;
            } else {
                return None;
            }
        }
        check_device_like(device, like)?;
        let (start_obj, stop_obj, step_obj) = match (args.len(), stop_kw.is_null()) {
            (1, true) => (null_mut(), args[0], step_kw),
            (1, false) => (args[0], stop_kw, step_kw),
            (2, true) => (args[0], args[1], step_kw),
            (3, true) => (args[0], args[1], args[2]),
            _ => return None,
        };
        let start_val = if start_obj.is_null() {
            0.0
        } else {
            float_arg(start_obj)?
        };
        let stop_val = float_arg(stop_obj)?;
        let step_val = if step_obj.is_null() {
            1.0
        } else {
            float_arg(step_obj)?
        };
        if !start_val.is_finite()
            || !stop_val.is_finite()
            || !step_val.is_finite()
            || step_val == 0.0
        {
            return None;
        }
        let all_int = (start_obj.is_null() || ffi::PyLong_CheckExact(start_obj) != 0)
            && ffi::PyLong_CheckExact(stop_obj) != 0
            && (step_obj.is_null() || ffi::PyLong_CheckExact(step_obj) != 0);
        if t.native {
            let dtype = core_dtype(py, dtype_obj, if all_int { DType::I64 } else { DType::F64 })?;
            let result = if all_int {
                let s0 = if start_obj.is_null() {
                    0
                } else {
                    integer(start_obj)?
                };
                let st = if step_obj.is_null() {
                    1
                } else {
                    integer(step_obj)?
                };
                create_dyn::arange_int(s0, integer(stop_obj)?, st, dtype)
            } else {
                create_dyn::arange_float(start_val, stop_val, step_val, dtype)
            };
            return core_result(py, result, false);
        }
        let default = if all_int {
            (Kind::I64, Kind::I64.type_num())
        } else {
            (Kind::F64, Kind::F64.type_num())
        };
        let (kind, type_num) = parse_dtype(py, dtype_obj, default)?;
        if kind == Kind::Bool {
            return None;
        }
        let (len, is_int_exact) = if all_int {
            let s0 = if start_obj.is_null() {
                0i64
            } else {
                integer(start_obj)?
            };
            let s1 = integer(stop_obj)?;
            let st = if step_obj.is_null() {
                1i64
            } else {
                integer(step_obj)?
            };
            let len = if (st > 0 && s0 >= s1) || (st < 0 && s0 <= s1) {
                0usize
            } else {
                let diff = s1.abs_diff(s0);
                let step_u = st.unsigned_abs();
                (diff.div_ceil(step_u)) as usize
            };
            (len, true)
        } else {
            let raw = (stop_val - start_val) / step_val;
            if raw <= 0.0 || !raw.is_finite() {
                (0, false)
            } else {
                let len = raw.ceil();
                if len > (1usize << 30) as f64 {
                    return None;
                }
                (len as usize, false)
            }
        };
        if !kind.is_float() && !is_int_exact {
            return None; // NumPy casts float ceil/overflow subtly for integer dtype
        }
        let new = new_array(py, t, type_num, &[len], 0);
        if new.is_null() || len == 0 {
            return Some(new);
        }
        let data = crate::array::of(new).data;
        macro_rules! fill_arange {
            ($t:ty) => {{
                let out = std::slice::from_raw_parts_mut(data.cast::<$t>(), len);
                if all_int {
                    let s0 = if start_obj.is_null() {
                        0i64
                    } else {
                        integer(start_obj)?
                    };
                    let st = if step_obj.is_null() {
                        1i64
                    } else {
                        integer(step_obj)?
                    };
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = (s0.wrapping_add((i as i64).wrapping_mul(st))) as $t;
                    }
                } else {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = (start_val + (i as f64) * step_val) as $t;
                    }
                }
            }};
        }
        match kind {
            Kind::I8 => fill_arange!(i8),
            Kind::U8 => fill_arange!(u8),
            Kind::I16 => fill_arange!(i16),
            Kind::U16 => fill_arange!(u16),
            Kind::I32 => fill_arange!(i32),
            Kind::U32 => fill_arange!(u32),
            Kind::I64 => fill_arange!(i64),
            Kind::U64 => fill_arange!(u64),
            Kind::F32 => fill_arange!(f32),
            Kind::F64 => fill_arange!(f64),
            Kind::Bool => unreachable!(),
        }
        Some(new)
    }
}

unsafe fn write_f64_cast(data: *mut u8, vals: &[f64], kind: Kind, floor_int: bool) {
    unsafe {
        match kind {
            Kind::Bool => {
                let out = std::slice::from_raw_parts_mut(data.cast::<RawBool>(), vals.len());
                for (o, &v) in out.iter_mut().zip(vals) {
                    *o = RawBool::from(v != 0.0);
                }
            }
            Kind::I8 => cast_slice::<i8>(data, vals, floor_int),
            Kind::U8 => cast_slice::<u8>(data, vals, floor_int),
            Kind::I16 => cast_slice::<i16>(data, vals, floor_int),
            Kind::U16 => cast_slice::<u16>(data, vals, floor_int),
            Kind::I32 => cast_slice::<i32>(data, vals, floor_int),
            Kind::U32 => cast_slice::<u32>(data, vals, floor_int),
            Kind::I64 => cast_slice::<i64>(data, vals, floor_int),
            Kind::U64 => cast_slice::<u64>(data, vals, floor_int),
            Kind::F32 => {
                let out = std::slice::from_raw_parts_mut(data.cast::<f32>(), vals.len());
                for (o, &v) in out.iter_mut().zip(vals) {
                    *o = v as f32;
                }
            }
            Kind::F64 => {
                data.cast::<f64>()
                    .copy_from_nonoverlapping(vals.as_ptr(), vals.len());
            }
        }
    }
}

unsafe fn cast_slice<T: Copy>(data: *mut u8, vals: &[f64], floor_int: bool)
where
    i64: Cast<T>,
{
    let out = unsafe { std::slice::from_raw_parts_mut(data.cast::<T>(), vals.len()) };
    for (o, &v) in out.iter_mut().zip(vals) {
        let x = if floor_int { v.floor() } else { v };
        *o = (x as i64).cast();
    }
}

pub unsafe fn linspace(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [
            c"start",
            c"stop",
            c"num",
            c"endpoint",
            c"retstep",
            c"dtype",
            c"axis",
            c"device",
        ];
        let [start_o, stop_o, num_o, ep_o, ret_o, dtype_o, axis_o, dev_o] =
            arguments(names, 7, args, named)?;
        if start_o.is_null() || stop_o.is_null() {
            return None;
        }
        check_device_like(dev_o, null_mut())?;
        if !axis_o.is_null() && integer(axis_o)? != 0 {
            return None;
        }
        let start = float_arg(start_o)?;
        let stop = float_arg(stop_o)?;
        if !start.is_finite() || !stop.is_finite() {
            return None;
        }
        let n = if num_o.is_null() {
            50usize
        } else {
            usize::try_from(integer(num_o)?).ok()?
        };
        let endpoint = if ep_o.is_null() { true } else { flag(ep_o)? };
        let retstep = if ret_o.is_null() { false } else { flag(ret_o)? };
        if t.native {
            let dtype = core_dtype(py, dtype_o, DType::F64)?;
            let (values, step) = create_dyn::linspace(start, stop, n, endpoint, dtype).ok()?;
            let new = core_result(py, Ok(values), false)?;
            if !retstep || new.is_null() {
                return Some(new);
            }
            let step = if step.is_nan() {
                ffi::PyFloat_FromDouble(step)
            } else {
                core_result(py, DynArray::from_vec(vec![step], &[]), true)?
            };
            if step.is_null() {
                ffi::Py_DECREF(new);
                return Some(null_mut());
            }
            return Some(tuple(vec![new, step]));
        }
        let (kind, type_num) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        let mut buf = vec![0.0f64; n];
        let step = linspace_f64(start, stop, n, endpoint, &mut buf);
        let new = new_array(py, t, type_num, &[n], 0);
        if new.is_null() {
            return Some(new);
        }
        if n > 0 {
            let data = crate::array::of(new).data.cast();
            write_f64_cast(data, &buf, kind, true);
        }
        if !retstep {
            return Some(new);
        }
        let mut s_f64 = step;
        let step_scalar = if step.is_nan() {
            ffi::PyFloat_FromDouble(step)
        } else {
            new_scalar(py, Kind::F64.type_num(), (&raw mut s_f64).cast())
        };
        if step_scalar.is_null() {
            ffi::Py_DECREF(new);
            return Some(null_mut());
        }
        Some(tuple(vec![new, step_scalar]))
    }
}

pub unsafe fn logspace(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [
            c"start",
            c"stop",
            c"num",
            c"endpoint",
            c"base",
            c"dtype",
            c"axis",
        ];
        let [start_o, stop_o, num_o, ep_o, base_o, dtype_o, axis_o] =
            arguments(names, 7, args, named)?;
        if start_o.is_null() || stop_o.is_null() {
            return None;
        }
        if !axis_o.is_null() && integer(axis_o)? != 0 {
            return None;
        }
        let start = float_arg(start_o)?;
        let stop = float_arg(stop_o)?;
        let base = if base_o.is_null() {
            10.0
        } else {
            float_arg(base_o)?
        };
        if !start.is_finite() || !stop.is_finite() || !base.is_finite() {
            return None;
        }
        let n = if num_o.is_null() {
            50usize
        } else {
            usize::try_from(integer(num_o)?).ok()?
        };
        let endpoint = if ep_o.is_null() { true } else { flag(ep_o)? };
        if t.native {
            let dtype = core_dtype(py, dtype_o, DType::F64)?;
            let result = create_dyn::logspace(start, stop, n, endpoint, base, dtype);
            return core_result(py, result, false);
        }
        let (kind, type_num) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        let mut buf = vec![0.0f64; n];
        logspace_f64(start, stop, n, endpoint, base, &mut buf);
        let new = new_array(py, t, type_num, &[n], 0);
        if new.is_null() {
            return Some(new);
        }
        if n > 0 {
            let data = crate::array::of(new).data.cast();
            write_f64_cast(data, &buf, kind, false);
        }
        Some(new)
    }
}

pub unsafe fn geomspace(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"start", c"stop", c"num", c"endpoint", c"dtype", c"axis"];
        let [start_o, stop_o, num_o, ep_o, dtype_o, axis_o] = arguments(names, 6, args, named)?;
        if start_o.is_null() || stop_o.is_null() {
            return None;
        }
        if !axis_o.is_null() && integer(axis_o)? != 0 {
            return None;
        }
        let start = float_arg(start_o)?;
        let stop = float_arg(stop_o)?;
        let n = if num_o.is_null() {
            50usize
        } else {
            usize::try_from(integer(num_o)?).ok()?
        };
        let endpoint = if ep_o.is_null() { true } else { flag(ep_o)? };
        if t.native {
            let dtype = core_dtype(py, dtype_o, DType::F64)?;
            let result = create_dyn::geomspace(start, stop, n, endpoint, dtype);
            return core_result(py, result, false);
        }
        let (kind, type_num) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        let mut buf = vec![0.0f64; n];
        if geomspace_f64(start, stop, n, endpoint, &mut buf).is_err() {
            return None;
        }
        let new = new_array(py, t, type_num, &[n], 0);
        if new.is_null() {
            return Some(new);
        }
        if n > 0 {
            let data = crate::array::of(new).data.cast();
            write_f64_cast(data, &buf, kind, false);
        }
        Some(new)
    }
}

pub unsafe fn eye(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"N", c"M", c"k", c"dtype", c"order", c"device", c"like"];
        let [n_o, m_o, k_o, dtype_o, order_o, dev_o, like] = arguments(names, 5, args, named)?;
        if n_o.is_null() {
            return None;
        }
        check_device_like(dev_o, like)?;
        let n = usize::try_from(integer(n_o)?).ok()?;
        let m = if none_is_null(m_o).is_null() {
            n
        } else {
            usize::try_from(integer(m_o)?).ok()?
        };
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        if t.native {
            let dtype = core_dtype(py, dtype_o, DType::F64)?;
            let order = core_order(order_o, false)?.unwrap_or(Order::C);
            return core_result(py, create_dyn::eye(n, m, k, dtype, order), false);
        }
        let (kind, type_num) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        let order = parse_order(order_o, false)?;
        let new = new_array(py, t, type_num, &[n, m], order);
        if new.is_null() {
            return Some(new);
        }
        let data = crate::array::of(new).data.cast::<u8>();
        if n * m > 0 {
            write_bytes(data, 0, n * m * kind.size());
            let (_, so) = target::<u8>(new);
            let elem_strides = [so[0] / kind.size() as isize, so[1] / kind.size() as isize];
            with_type!(kind, T => {
                let one: T = RawBool(1).cast();
                eye_raw(n, m, k, (data.cast::<T>(), &elem_strides), one);
            });
        }
        Some(new)
    }
}

pub unsafe fn identity(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"n", c"dtype", c"like"];
        let [n_o, dtype_o, like] = arguments(names, 2, args, named)?;
        if n_o.is_null() || !none_is_null(like).is_null() {
            return None;
        }
        let n = usize::try_from(integer(n_o)?).ok()?;
        if t.native {
            let dtype = core_dtype(py, dtype_o, DType::F64)?;
            return core_result(py, create_dyn::eye(n, n, 0, dtype, Order::C), false);
        }
        let (kind, type_num) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        let new = new_array(py, t, type_num, &[n, n], 0);
        if new.is_null() {
            return Some(new);
        }
        let data = crate::array::of(new).data.cast::<u8>();
        if n > 0 {
            write_bytes(data, 0, n * n * kind.size());
            let strides = [n as isize, 1];
            with_type!(kind, T => {
                let one: T = RawBool(1).cast();
                eye_raw(n, n, 0, (data.cast::<T>(), &strides), one);
            });
        }
        Some(new)
    }
}

pub unsafe fn tri(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"N", c"M", c"k", c"dtype", c"like"];
        let [n_o, m_o, k_o, dtype_o, like] = arguments(names, 4, args, named)?;
        if n_o.is_null() || !none_is_null(like).is_null() {
            return None;
        }
        let n = usize::try_from(integer(n_o)?).ok()?;
        let m = if none_is_null(m_o).is_null() {
            n
        } else {
            usize::try_from(integer(m_o)?).ok()?
        };
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        if t.native {
            let dtype = core_dtype(py, dtype_o, DType::F64)?;
            return core_result(py, create_dyn::tri(n, m, k, dtype), false);
        }
        let (kind, type_num) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        let new = new_array(py, t, type_num, &[n, m], 0);
        if new.is_null() {
            return Some(new);
        }
        if n * m > 0 {
            with_type!(kind, T => {
                let (out, so) = target::<T>(new);
                let one: T = RawBool(1).cast();
                tri_raw(n, m, k, (out, &so[..2]), T::default(), one);
            });
        }
        Some(new)
    }
}

unsafe fn tril_triu(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    upper: bool,
) -> Output {
    unsafe {
        let [m_o, k_o] = arguments([c"m", c"k"], 2, args, named)?;
        if m_o.is_null() {
            return None;
        }
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        if t.native {
            let (a, num) = core_array_num(py, m_o)?;
            let result = create_dyn::tril(&a, k, upper);
            return core_result_like(py, result, Some((a.dtype(), num)), false);
        }
        let a = array(t, m_o)?;
        let shape = a.shape();
        let ndim = shape.len();
        let out_shape = if ndim == 1 {
            vec![shape[0], shape[0]]
        } else {
            shape.to_vec()
        };
        let sa = a.elements(shape);
        let new = new_array(py, t, a.type_num, &out_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        with_type!(a.kind, T => {
            let (out, so) = target::<T>(new);
            tril_raw(
                shape,
                (a.data().cast::<T>(), &sa[..ndim]),
                (out, &so[..out_shape.len()]),
                k,
                upper,
                T::default(),
            );
        });
        Some(new)
    }
}

pub unsafe fn tril(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { tril_triu(py, t, args, named, false) }
}
pub unsafe fn triu(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { tril_triu(py, t, args, named, true) }
}

pub unsafe fn diag(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [v_o, k_o] = arguments([c"v", c"k"], 2, args, named)?;
        if v_o.is_null() {
            return None;
        }
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        if t.native {
            let (a, num) = core_array_num(py, v_o)?;
            let result = create_dyn::diag(&a, k);
            return core_result_like(py, result, Some((a.dtype(), num)), false);
        }
        let a = array(t, v_o)?;
        let shape = a.shape();
        let sa = a.elements(shape);
        match *shape {
            [len] => {
                let n = len.checked_add(k.unsigned_abs())?;
                let new = new_array(py, t, a.type_num, &[n, n], 0);
                if new.is_null() {
                    return Some(new);
                }
                if n > 0 {
                    let data = crate::array::of(new).data.cast::<u8>();
                    write_bytes(data, 0, n * n * a.kind.size());
                    with_type!(a.kind, T => {
                        let (out, so) = target::<T>(new);
                        diag_1d_raw(len, (a.data().cast::<T>(), sa[0]), k, (out, &so[..2]));
                    });
                }
                Some(new)
            }
            // NumPy returns `diagonal(v, k)`: a read-only view.
            [_, _] => {
                crate::manip_fn::diagonal_impl(py, t, v_o, k_o, null_mut(), null_mut(), [0, 1])
            }

            _ => None,
        }
    }
}

pub unsafe fn diagflat(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [v_o, k_o] = arguments([c"v", c"k"], 2, args, named)?;
        if v_o.is_null() {
            return None;
        }
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        if t.native {
            let (a, num) = core_array_num(py, v_o)?;
            let result = create_dyn::diagflat(&a, k);
            return core_result_like(py, result, Some((a.dtype(), num)), false);
        }
        let a = array(t, v_o)?;
        let shape = a.shape();
        let len: usize = shape.iter().product();
        let n = len.checked_add(k.unsigned_abs())?;
        let new = new_array(py, t, a.type_num, &[n, n], 0);
        if new.is_null() {
            return Some(new);
        }
        if n > 0 {
            let data = crate::array::of(new).data.cast::<u8>();
            write_bytes(data, 0, n * n * a.kind.size());
            let sa = a.elements(shape);
            with_type!(a.kind, T => {
                let (out, so) = target::<T>(new);
                diag_flat_raw(shape, (a.data().cast::<T>(), &sa[..shape.len()]), k, (out, &so[..2]));
            });
        }
        Some(new)
    }
}

pub unsafe fn vander(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [x_o, n_o, inc_o] = arguments([c"x", c"N", c"increasing"], 3, args, named)?;
        if x_o.is_null() {
            return None;
        }
        if t.native {
            let a = core_array(py, x_o)?;
            let cols = if none_is_null(n_o).is_null() {
                None
            } else {
                Some(usize::try_from(integer(n_o)?).ok()?)
            };
            let inc = if inc_o.is_null() { false } else { flag(inc_o)? };
            return core_result(py, create_dyn::vander(&a, cols, inc), false);
        }
        let mut a = array(t, x_o)?;
        if a.ndim != 1 {
            return None;
        }
        let len = a.shape()[0];
        let cols = if none_is_null(n_o).is_null() {
            len
        } else {
            usize::try_from(integer(n_o)?).ok()?
        };
        let inc = if inc_o.is_null() { false } else { flag(inc_o)? };
        // NumPy promotes ints/bool to `int64` (`intp`) and floats to `float64`.
        let out_kind = if a.kind.is_float() {
            Kind::F64
        } else {
            Kind::POSITION
        };
        a.convert(out_kind);
        let new = new_array(py, t, out_kind.type_num(), &[len, cols], 0);
        if new.is_null() {
            return Some(new);
        }
        let sa = a.elements(&[len]);
        match out_kind {
            Kind::I32 => {
                let (out, so) = target::<i32>(new);
                vander_raw(
                    len,
                    cols,
                    (a.data().cast::<i32>(), sa[0]),
                    (out, &so[..2]),
                    1,
                    inc,
                );
            }
            Kind::I64 => {
                let (out, so) = target::<i64>(new);
                vander_raw(
                    len,
                    cols,
                    (a.data().cast::<i64>(), sa[0]),
                    (out, &so[..2]),
                    1,
                    inc,
                );
            }
            Kind::F64 => {
                let (out, so) = target::<f64>(new);
                vander_raw(
                    len,
                    cols,
                    (a.data().cast::<f64>(), sa[0]),
                    (out, &so[..2]),
                    1.0,
                    inc,
                );
            }
            _ => unreachable!(),
        }
        Some(new)
    }
}

pub unsafe fn meshgrid(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let mut copy = true;
        let mut sparse = false;
        let mut xy = true;
        for &(k, v) in named {
            let is = |s: &std::ffi::CStr| ffi::PyUnicode_CompareWithASCIIString(k, s.as_ptr()) == 0;
            if is(c"copy") {
                copy = flag(v)?;
            } else if is(c"sparse") {
                sparse = flag(v)?;
            } else if is(c"indexing") {
                if ffi::PyUnicode_CheckExact(v) == 0 {
                    return None;
                }
                if ffi::PyUnicode_CompareWithASCIIString(v, c"xy".as_ptr()) == 0 {
                    xy = true;
                } else if ffi::PyUnicode_CompareWithASCIIString(v, c"ij".as_ptr()) == 0 {
                    xy = false;
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        if !copy || sparse {
            return None; // sparse / copy=False create views
        }
        let ndim = args.len();
        if ndim == 0 {
            return Some(tuple(Vec::new()));
        }
        if ndim > MAX_NDIM {
            return None;
        }
        if t.native {
            let mut xs = Vec::with_capacity(ndim);
            let mut nums = Vec::with_capacity(ndim);
            for &obj in args {
                let (x, num) = core_array_num(py, obj)?;
                xs.push(x);
                nums.push(num);
            }
            if nums.iter().any(|&n| n != nums[0]) {
                return None;
            }
            let refs: Vec<&DynArray> = xs.iter().collect();
            return core_tuple(py, create_dyn::meshgrid(&refs, xy), Some(nums[0]));
        }
        let mut ops = Vec::with_capacity(ndim);
        for &obj in args {
            let mut op = Operand::new(py, t, obj)?;
            if op.ndim > 1 {
                op.flatten();
            } else if op.ndim == 0 {
                // `ravel` turns 0-d into 1-d of length 1
                let mut s = [1usize; MAX_NDIM];
                s[0] = 1;
                op.ndim = 1;
                op.shape = s;
                op.strides = [0; MAX_NDIM];
            }
            ops.push(op);
        }
        if ndim == 1 {
            let op = &ops[0];
            let len = op.shape()[0];
            let new = new_array(py, t, op.type_num, &[len], 0);
            if new.is_null() {
                return Some(null_mut());
            }
            let sa = op.elements(&[len]);
            with_type!(op.kind, T => {
                let (out, so) = target::<T>(new);
                raw::unary::<T, T>(&[len], (op.data().cast(), &sa[..1]), (out, &so[..1]), |v| v);
            });
            return Some(tuple(vec![new]));
        }
        // Check that all inputs share the same type (or handle mixed via NumPy fallback).
        let first_kind = ops[0].kind;
        let first_num = ops[0].type_num;
        if ops
            .iter()
            .any(|o| o.kind != first_kind || o.type_num != first_num)
        {
            return None;
        }
        let _ = common(Op::Add, &ops[..2])?;
        let mut out_shape: Vec<usize> = ops.iter().map(|o| o.shape()[0]).collect();
        if xy {
            out_shape.swap(0, 1);
        }
        let mut out_objs = Vec::with_capacity(ndim);
        for (i, op) in ops.iter().enumerate() {
            let new = new_array(py, t, first_num, &out_shape, 0);
            if new.is_null() {
                for prev in out_objs {
                    ffi::Py_DECREF(prev);
                }
                return Some(null_mut());
            }
            let axis = if xy && i < 2 { 1 - i } else { i };
            let mut in_strides = [0isize; MAX_NDIM];
            let sa = op.elements(&[op.shape()[0]]);
            in_strides[axis] = sa[0];
            with_type!(first_kind, T => {
                let (out, so) = target::<T>(new);
                raw::unary::<T, T>(
                    &out_shape,
                    (op.data().cast(), &in_strides[..ndim]),
                    (out, &so[..ndim]),
                    |v| v,
                );
            });
            out_objs.push(new);
        }
        Some(tuple(out_objs))
    }
}

pub unsafe fn indices(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"dimensions", c"dtype", c"sparse"];
        let [dims_o, dtype_o, sparse_o] = arguments(names, 3, args, named)?;
        if dims_o.is_null() {
            return None;
        }
        let sparse = if sparse_o.is_null() {
            false
        } else {
            flag(sparse_o)?
        };
        let is_tuple = ffi::PyTuple_CheckExact(dims_o) != 0;
        let is_list = ffi::PyList_CheckExact(dims_o) != 0;
        if !is_tuple && !is_list {
            return None;
        }
        let ndim = if is_tuple {
            ffi::PyTuple_Size(dims_o)
        } else {
            ffi::PyList_Size(dims_o)
        } as usize;
        let mut dims = Vec::with_capacity(ndim);
        for i in 0..ndim {
            let item = if is_tuple {
                ffi::PyTuple_GetItem(dims_o, i as isize)
            } else {
                ffi::PyList_GetItem(dims_o, i as isize)
            };
            dims.push(usize::try_from(integer(item)?).ok()?);
        }
        if t.native {
            let dtype = core_dtype(py, dtype_o, numers::index_dyn::POSITION)?;
            if sparse {
                return core_tuple(py, create_dyn::indices_sparse(&dims, dtype), None);
            }
            return core_result(py, create_dyn::indices(&dims, dtype), false);
        }
        let (kind, type_num) =
            parse_dtype(py, dtype_o, (Kind::POSITION, Kind::POSITION.type_num()))?;
        if sparse {
            if ndim > MAX_NDIM {
                return None;
            }
            let mut out_objs = Vec::with_capacity(ndim);
            for (axis, &len) in dims.iter().enumerate() {
                let mut shape = vec![1usize; ndim];
                shape[axis] = len;
                let new = new_array(py, t, type_num, &shape, 0);
                if new.is_null() {
                    for prev in out_objs {
                        ffi::Py_DECREF(prev);
                    }
                    return Some(null_mut());
                }
                if len > 0 {
                    with_type!(kind, T => {
                        let (out, so) = target::<T>(new);
                        let mut st = [0isize; MAX_NDIM];
                        st[axis] = so[axis];
                        indices_raw(&shape, axis, (out, &st[..ndim]), |idx| (idx as i64).cast());
                    });
                }
                out_objs.push(new);
            }
            return Some(tuple(out_objs));
        }
        if ndim + 1 > MAX_NDIM {
            return None;
        }
        let mut out_shape = Vec::with_capacity(ndim + 1);
        out_shape.push(ndim);
        out_shape.extend_from_slice(&dims);
        let new = new_array(py, t, type_num, &out_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        if ndim > 0 && !dims.contains(&0) {
            let plane_elems: usize = dims.iter().product();
            with_type!(kind, T => {
                let (out, so) = target::<T>(new);
                for axis in 0..ndim {
                    let plane_ptr = out.add(axis * plane_elems);
                    indices_raw(&dims, axis, (plane_ptr, &so[1..ndim + 1]), |idx| (idx as i64).cast());
                }
            });
        }
        Some(new)
    }
}

unsafe fn tri_indices_py(
    py: Python<'_>,
    t: &Types,
    n: usize,
    m: usize,
    k: isize,
    upper: bool,
) -> Output {
    unsafe {
        if t.native {
            let pair = create_dyn::tri_indices(n, m, k, upper).map(|(r, c)| vec![r, c]);
            return core_tuple(py, pair, None);
        }
        let count = tri_indices_count(n, m, k, upper);
        let pos_type = Kind::POSITION.type_num();
        let rows = new_array(py, t, pos_type, &[count], 0);
        if rows.is_null() {
            return Some(null_mut());
        }
        let cols = new_array(py, t, pos_type, &[count], 0);
        if cols.is_null() {
            ffi::Py_DECREF(rows);
            return Some(null_mut());
        }
        if count > 0 {
            let (r_ptr, _) = target::<isize>(rows);
            let (c_ptr, _) = target::<isize>(cols);
            tri_indices_fill(n, m, k, upper, r_ptr, c_ptr, |i| i as isize);
        }
        Some(tuple(vec![rows, cols]))
    }
}

unsafe fn tri_indices_entry(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    upper: bool,
) -> Output {
    unsafe {
        let [n_o, k_o, m_o] = arguments([c"n", c"k", c"m"], 3, args, named)?;
        if n_o.is_null() {
            return None;
        }
        let n = usize::try_from(integer(n_o)?).ok()?;
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        let m = if none_is_null(m_o).is_null() {
            n
        } else {
            usize::try_from(integer(m_o)?).ok()?
        };
        tri_indices_py(py, t, n, m, k, upper)
    }
}

unsafe fn tri_indices_from_entry(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    upper: bool,
) -> Output {
    unsafe {
        let [arr_o, k_o] = arguments([c"arr", c"k"], 2, args, named)?;
        if arr_o.is_null() {
            return None;
        }
        let (n, m) = if t.native {
            match *core_array(py, arr_o)?.shape() {
                [n, m] => (n, m),
                _ => return None,
            }
        } else {
            match *array(t, arr_o)?.shape() {
                [n, m] => (n, m),
                _ => return None,
            }
        };
        let k = if k_o.is_null() {
            0isize
        } else {
            isize::try_from(integer(k_o)?).ok()?
        };
        tri_indices_py(py, t, n, m, k, upper)
    }
}

pub unsafe fn tril_indices(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { tri_indices_entry(py, t, args, named, false) }
}
pub unsafe fn triu_indices(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { tri_indices_entry(py, t, args, named, true) }
}
pub unsafe fn tril_indices_from(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { tri_indices_from_entry(py, t, args, named, false) }
}
pub unsafe fn triu_indices_from(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { tri_indices_from_entry(py, t, args, named, true) }
}

unsafe fn diag_indices_py(py: Python<'_>, t: &Types, n: usize, ndim: usize) -> Output {
    unsafe {
        if t.native {
            return core_tuple(py, create_dyn::diag_indices(n, ndim), None);
        }
        if ndim == 0 {
            return None;
        }
        let pos_type = Kind::POSITION.type_num();
        let mut out = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let arr = new_array(py, t, pos_type, &[n], 0);
            if arr.is_null() {
                for prev in out {
                    ffi::Py_DECREF(prev);
                }
                return Some(null_mut());
            }
            if n > 0 {
                let (ptr, _) = target::<isize>(arr);
                for i in 0..n {
                    ptr.add(i).write(i as isize);
                }
            }
            out.push(arr);
        }
        Some(tuple(out))
    }
}

pub unsafe fn diag_indices(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [n_o, ndim_o] = arguments([c"n", c"ndim"], 2, args, named)?;
        if n_o.is_null() {
            return None;
        }
        let n = usize::try_from(integer(n_o)?).ok()?;
        let ndim = if ndim_o.is_null() {
            2usize
        } else {
            usize::try_from(integer(ndim_o)?).ok()?
        };
        diag_indices_py(py, t, n, ndim)
    }
}

pub unsafe fn diag_indices_from(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [arr_o] = arguments([c"arr"], 1, args, named)?;
        if arr_o.is_null() {
            return None;
        }
        let shape = if t.native {
            core_array(py, arr_o)?.shape().to_vec()
        } else {
            array(t, arr_o)?.shape().to_vec()
        };
        if shape.len() < 2 || shape.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
        diag_indices_py(py, t, shape[0], shape.len())
    }
}

pub unsafe fn mask_indices(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [n_o, func_o, k_o] = arguments([c"n", c"mask_func", c"k"], 3, args, named)?;
        if n_o.is_null() || func_o.is_null() {
            return None;
        }
        let n = usize::try_from(integer(n_o)?).ok()?;
        let ones = if t.native {
            core_result(py, create_dyn::ones(&[n, n], DType::F64, Order::C), false)?
        } else {
            new_array(py, t, Kind::F64.type_num(), &[n, n], 0)
        };
        if ones.is_null() {
            return Some(null_mut());
        }
        if n > 0 && !t.native {
            let data = crate::array::of(ones).data.cast::<f64>();
            std::slice::from_raw_parts_mut(data, n * n).fill(1.0);
        }
        let k_obj = if k_o.is_null() {
            ffi::PyLong_FromLong(0)
        } else {
            ffi::Py_NewRef(k_o)
        };
        let mask = ffi::PyObject_CallFunctionObjArgs(func_o, ones, k_obj, null_mut::<PyObject>());
        ffi::Py_DECREF(ones);
        ffi::Py_DECREF(k_obj);
        if mask.is_null() {
            return Some(null_mut());
        }
        let res = nonzero(py, t, &[mask], &[]);
        ffi::Py_DECREF(mask);
        res
    }
}

unsafe fn window_fn(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    fill: fn(usize, &mut [f64]),
    window: Window,
) -> Output {
    unsafe {
        let [m_o] = arguments([c"M"], 1, args, named)?;
        if m_o.is_null() {
            return None;
        }
        let m = integer(m_o)?.max(0) as usize;
        if t.native {
            return core_result(py, create_dyn::window(window, m), false);
        }
        let new = new_array(py, t, Kind::F64.type_num(), &[m], 0);
        if new.is_null() {
            return Some(new);
        }
        if m > 0 {
            let (out, _) = target::<f64>(new);
            fill(m, std::slice::from_raw_parts_mut(out, m));
        }
        Some(new)
    }
}

pub unsafe fn bartlett(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { window_fn(py, t, args, named, window_bartlett, Window::Bartlett) }
}
pub unsafe fn blackman(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { window_fn(py, t, args, named, window_blackman, Window::Blackman) }
}
pub unsafe fn hamming(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { window_fn(py, t, args, named, window_hamming, Window::Hamming) }
}
pub unsafe fn hanning(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { window_fn(py, t, args, named, window_hanning, Window::Hanning) }
}
pub unsafe fn kaiser(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [m_o, beta_o] = arguments([c"M", c"beta"], 2, args, named)?;
        if m_o.is_null() || beta_o.is_null() {
            return None;
        }
        let m = integer(m_o)?.max(0) as usize;
        let beta = float_arg(beta_o)?;
        if t.native {
            return core_result(py, create_dyn::window(Window::Kaiser(beta), m), false);
        }
        let new = new_array(py, t, Kind::F64.type_num(), &[m], 0);
        if new.is_null() {
            return Some(new);
        }
        if m > 0 {
            let (out, _) = target::<f64>(new);
            window_kaiser(m, beta, std::slice::from_raw_parts_mut(out, m));
        }
        Some(new)
    }
}
