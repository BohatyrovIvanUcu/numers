//! Reductions: `a.sum()`, `a.mean(axis=0)` and `numpy.add.reduce(a)`.

use std::ffi::{CStr, CString, c_int};
use std::ptr::null_mut;

use numers::raw::{self, Extreme, RawBool};
use numers::{Cast, Element, Float, MAX_NDIM, Number, Reduce};
use numpy::npyffi::{PY_ARRAY_API, PY_UFUNC_API, PyArray_Descr};
use pyo3::exceptions::PyTypeError;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields, types};
use crate::function::{Named, arguments};
use crate::linalg::via_method;
use crate::operand::{Kind, Operand, with_type};
use crate::ufunc::{DETACH_FROM, Op, memory_order, new_array, new_scalar};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Prod,
    Max,
    Min,
    Mean,
    Var,
    Std,
    Any,
    All,
    Argmax,
    Argmin,
    /// `numpy.linalg.norm`, not a method.
    Norm,
}
use Reduction::*;

#[derive(Clone, Copy, PartialEq)]
enum Param {
    Axis,
    Dtype,
    Out,
    Keepdims,
    Initial,
    Where,
    Ddof,
    Mean,
}
use Param as P;

struct Method {
    name: &'static CStr,
    reduction: Reduction,
    /// How many of `params` may be given without their name.
    positional: usize,
    params: &'static [Param],
}

const fn method(
    name: &'static CStr,
    reduction: Reduction,
    positional: usize,
    params: &'static [Param],
) -> Method {
    Method {
        name,
        reduction,
        positional,
        params,
    }
}

const SUM: &[Param] = &[P::Axis, P::Dtype, P::Out, P::Keepdims, P::Initial, P::Where];
const MAX: &[Param] = &[P::Axis, P::Out, P::Keepdims, P::Initial, P::Where];
const MEAN: &[Param] = &[P::Axis, P::Dtype, P::Out, P::Keepdims, P::Where];
const VAR: &[Param] = &[
    P::Axis,
    P::Dtype,
    P::Out,
    P::Ddof,
    P::Keepdims,
    P::Where,
    P::Mean,
];
const ANY: &[Param] = &[P::Axis, P::Out, P::Keepdims, P::Where];
const ARG: &[Param] = &[P::Axis, P::Out, P::Keepdims];

const METHODS: [Method; 11] = [
    method(c"sum", Sum, 6, SUM),
    method(c"prod", Prod, 6, SUM),
    method(c"max", Max, 5, MAX),
    method(c"min", Min, 5, MAX),
    method(c"mean", Mean, 4, MEAN),
    method(c"var", Var, 5, VAR),
    method(c"std", Std, 5, VAR),
    method(c"any", Any, 3, ANY),
    method(c"all", All, 3, ANY),
    method(c"argmax", Argmax, 2, ARG),
    method(c"argmin", Argmin, 2, ARG),
];

/// The parameters of a call that can run in Rust.
#[derive(Clone, Copy)]
pub struct Params {
    /// Null means all axes.
    pub axis: *mut PyObject,
    /// Null means the usual one.
    pub dtype: *mut PyObject,
    pub keepdims: bool,
    pub ddof: i64,
}

#[derive(Clone, Copy)]
struct ExtraParams {
    base: Params,
    out: *mut PyObject,
    initial: *mut PyObject,
}

impl Params {
    /// `names` are the keywords of the last arguments. `None` if NumPy has to look at them.
    unsafe fn parse_extra(
        params: &[Param],
        positional: usize,
        args: &[*mut PyObject],
        names: *mut PyObject,
    ) -> Option<ExtraParams> {
        unsafe {
            let count = if names.is_null() {
                0
            } else {
                ffi::PyTuple_Size(names) as usize
            };
            let plain = args.len() - count;
            if plain > positional {
                return None;
            }
            let none = ffi::Py_None();
            let mut p = ExtraParams {
                base: Params {
                    axis: null_mut(),
                    dtype: null_mut(),
                    keepdims: false,
                    ddof: 0,
                },
                out: null_mut(),
                initial: null_mut(),
            };
            for (i, &x) in args.iter().enumerate() {
                let param = if i < plain {
                    params[i]
                } else {
                    let name = ffi::PyTuple_GetItem(names, (i - plain) as isize);
                    *params.iter().find(|p| p.is(name))?
                };
                match param {
                    P::Axis => p.base.axis = if x == none { null_mut() } else { x },
                    P::Dtype => p.base.dtype = if x == none { null_mut() } else { x },
                    P::Out => p.out = if x == none { null_mut() } else { x },
                    P::Initial => p.initial = if x == none { null_mut() } else { x },
                    P::Keepdims if x == ffi::Py_True() => p.base.keepdims = true,
                    P::Keepdims if x == ffi::Py_False() => p.base.keepdims = false,
                    P::Where if x == ffi::Py_True() => {}
                    P::Ddof => p.base.ddof = integer(x)?,
                    _ => return None,
                }
            }
            Some(p)
        }
    }
}

impl Param {
    unsafe fn is(self, name: *mut PyObject) -> bool {
        let text = match self {
            P::Axis => c"axis",
            P::Dtype => c"dtype",
            P::Out => c"out",
            P::Keepdims => c"keepdims",
            P::Initial => c"initial",
            P::Where => c"where",
            P::Ddof => c"ddof",
            P::Mean => c"mean",
        };
        unsafe { ffi::PyUnicode_CompareWithASCIIString(name, text.as_ptr()) == 0 }
    }
}

/// The value of exactly a `bool`, or false if it is not given.
pub unsafe fn flag(x: *mut PyObject) -> Option<bool> {
    unsafe {
        match x {
            _ if x.is_null() || x == ffi::Py_False() => Some(false),
            _ => (x == ffi::Py_True()).then_some(true),
        }
    }
}

/// The value of exactly an `int`.
pub unsafe fn integer(x: *mut PyObject) -> Option<i64> {
    unsafe {
        if ffi::PyLong_CheckExact(x) == 0 {
            return None;
        }
        let mut overflow = 0;
        let v = ffi::PyLong_AsLongLongAndOverflow(x, &mut overflow);
        (overflow == 0).then_some(v)
    }
}

/// Which axes disappear. `None` also for mistakes, NumPy explains them best.
pub(crate) unsafe fn lost_axes(axis: *mut PyObject, ndim: usize) -> Option<[bool; MAX_NDIM]> {
    unsafe {
        if axis.is_null() {
            return Some([true; MAX_NDIM]);
        }
        let mut lost = [false; MAX_NDIM];
        let mut lose = |x: *mut PyObject| {
            let i = integer(x)?;
            let i = if i < 0 { i + ndim as i64 } else { i };
            let i = usize::try_from(i).ok().filter(|&i| i < ndim && !lost[i])?;
            lost[i] = true;
            Some(())
        };
        if ffi::PyTuple_CheckExact(axis) != 0 {
            for i in 0..ffi::PyTuple_Size(axis) {
                lose(ffi::PyTuple_GetItem(axis, i))?;
            }
        } else {
            lose(axis)?;
        }
        Some(lost)
    }
}

/// Parses a Python `dtype=` argument into a core `DType`, returning `None` for non-usual
/// (`long long`) or unsupported dtypes so NumPy handles them.
unsafe fn core_dtype(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<numers::DType> {
    use numers::DType;
    use pyo3::types::PyString;

    use crate::bridge::type_num;
    use crate::native::PyDType;

    let binding = unsafe { Borrowed::from_ptr(py, obj) };
    let bound = binding.as_any();
    if let Ok(d) = bound.cast::<PyDType>() {
        let d = d.get();
        return (d.1 == -1 || type_num(d.0) == Some(d.1)).then_some(d.0);
    }
    if let Ok(s) = bound.cast::<PyString>() {
        let s = s.to_str().ok()?;
        let d = DType::parse(s).ok()?;
        let long_64 = size_of::<std::ffi::c_long>() == 8;
        if long_64
            && matches!(
                s,
                "longlong" | "ulonglong" | "q" | "Q" | "<q" | "<Q" | ">q" | ">Q"
            )
        {
            return None;
        }
        return Some(d);
    }
    if obj == (&raw const ffi::PyFloat_Type).cast_mut().cast() {
        return Some(DType::F64);
    }
    if obj == (&raw const ffi::PyLong_Type).cast_mut().cast() {
        return DType::parse("int").ok();
    }
    if obj == (&raw const ffi::PyBool_Type).cast_mut().cast() {
        return Some(DType::Bool);
    }
    if let Some(idx) = t.scalars.iter().position(|&s| s == obj.cast()) {
        let d = match idx {
            0 => DType::Bool,
            1 => DType::I8,
            2 => DType::U8,
            3 => DType::I16,
            4 => DType::U16,
            5 => DType::I32,
            6 => DType::U32,
            7 | 9 => DType::I64,
            8 | 10 => DType::U64,
            11 => DType::F32,
            12 => DType::F64,
            _ => return None,
        };
        return (type_num(d) == Some(idx as c_int)).then_some(d);
    }
    if let Ok(native) = bound.getattr("isnative")
        && native.is_truthy().ok()?
        && let Ok(num) = bound.getattr("num").and_then(|n| n.extract::<c_int>())
    {
        let d = match num {
            0 => DType::Bool,
            1 => DType::I8,
            2 => DType::U8,
            3 => DType::I16,
            4 => DType::U16,
            5 => DType::I32,
            6 => DType::U32,
            7 | 9 => DType::I64,
            8 | 10 => DType::U64,
            11 => DType::F32,
            12 => DType::F64,
            _ => return None,
        };
        return (type_num(d) == Some(num)).then_some(d);
    }
    None
}

unsafe fn core_reduce(
    py: Python<'_>,
    t: &Types,
    what: numers::reductions::Reduction,
    obj: *mut PyObject,
    ep: ExtraParams,
) -> Option<*mut PyObject> {
    use numers::DType;
    use numers::reductions::{Options, Reduction as Core, Scalar, normalize_axes, reduce_with};

    use crate::bridge::{operand, to_python, type_num};

    unsafe {
        let (a, num) = operand(Borrowed::from_ptr(py, obj).as_any())?;
        if type_num(a.dtype()) != Some(num) {
            return None;
        }
        let is_arg = matches!(what, Core::Argmax | Core::Argmin);
        let p = ep.base;
        let axes = if p.axis.is_null() {
            None
        } else if ffi::PyTuple_CheckExact(p.axis) != 0 {
            if is_arg {
                return None; // NumPy raises TypeError for tuple axis on argmax/argmin
            }
            let n = ffi::PyTuple_Size(p.axis);
            let mut raw = Vec::with_capacity(n as usize);
            for i in 0..n {
                raw.push(integer(ffi::PyTuple_GetItem(p.axis, i))? as isize);
            }
            Some(normalize_axes(&raw, a.ndim()).ok()?)
        } else {
            let ax = integer(p.axis)? as isize;
            Some(normalize_axes(&[ax], a.ndim()).ok()?)
        };
        let dtype_override = if p.dtype.is_null() {
            None
        } else {
            Some(core_dtype(py, t, p.dtype)?)
        };
        let initial = if ep.initial.is_null() {
            None
        } else if ffi::PyBool_Check(ep.initial) != 0 {
            Some(Scalar::Bool(ep.initial == ffi::Py_True()))
        } else if ffi::PyLong_CheckExact(ep.initial) != 0 {
            Some(Scalar::Int(integer(ep.initial)?))
        } else if ffi::PyFloat_CheckExact(ep.initial) != 0 {
            Some(Scalar::Float(ffi::PyFloat_AsDouble(ep.initial)))
        } else {
            return None;
        };
        let out_arr = if ep.out.is_null() {
            None
        } else {
            let (out, out_num) = operand(Borrowed::from_ptr(py, ep.out).as_any())?;
            if type_num(out.dtype()) != Some(out_num) {
                return None;
            }
            Some(out)
        };
        let float_in = matches!(a.dtype(), DType::F32 | DType::F64)
            || matches!(dtype_override, Some(DType::F32 | DType::F64));
        let reports = float_in
            && matches!(
                what,
                Core::Sum | Core::Prod | Core::Mean | Core::Var | Core::Std | Core::Norm
            );
        if reports {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let repeat_on_err = matches!(what, Core::Var | Core::Std | Core::Norm);
        let opts = Options {
            keepdims: p.keepdims,
            ddof: p.ddof,
            dtype: dtype_override,
            out: if repeat_on_err {
                None
            } else {
                out_arr.as_ref()
            },
            initial,
        };
        let large = a.len() >= DETACH_FROM;
        let run_call = || reduce_with(&a, what, axes.as_deref(), opts);
        let res = if large {
            py.detach(run_call)
        } else {
            run_call()
        }
        .ok()?;
        if reports {
            let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
            if errors != 0 && repeat_on_err {
                return None;
            }
            if errors != 0 && (t.report)(c"reduce".as_ptr(), errors) < 0 {
                return Some(null_mut());
            }
        }
        if let Some(out) = out_arr.as_ref().filter(|_| repeat_on_err) {
            // Write to `out` only after error checking passed.
            numers::ufunc::assign(out, &res).ok()?;
            return Some(ffi::Py_NewRef(ep.out));
        }
        if !ep.out.is_null() {
            return Some(ffi::Py_NewRef(ep.out));
        }
        Some(to_python(py, res, None, true).map_or_else(
            |e| {
                e.restore(py);
                null_mut()
            },
            Bound::into_ptr,
        ))
    }
}

fn to_core(what: Reduction) -> numers::reductions::Reduction {
    use numers::reductions::Reduction as Core;
    match what {
        Sum => Core::Sum,
        Prod => Core::Prod,
        Max => Core::Max,
        Min => Core::Min,
        Mean => Core::Mean,
        Var => Core::Var,
        Std => Core::Std,
        Any => Core::Any,
        All => Core::All,
        Argmax => Core::Argmax,
        Argmin => Core::Argmin,
        Norm => Core::Norm,
    }
}

/// Computes it in Rust. `None` means that NumPy has to do it; no Python error is set then.
pub unsafe fn reduce(
    py: Python<'_>,
    t: &Types,
    what: Reduction,
    obj: *mut PyObject,
    p: Params,
) -> Option<*mut PyObject> {
    unsafe {
        reduce_extra(
            py,
            t,
            what,
            obj,
            ExtraParams {
                base: p,
                out: null_mut(),
                initial: null_mut(),
            },
        )
    }
}

unsafe fn reduce_extra(
    py: Python<'_>,
    t: &Types,
    what: Reduction,
    obj: *mut PyObject,
    ep: ExtraParams,
) -> Option<*mut PyObject> {
    unsafe {
        if t.native
            && let Some(done) = core_reduce(py, t, to_core(what), obj, ep)
        {
            return Some(done);
        }
        if !ep.out.is_null() || !ep.initial.is_null() {
            return None;
        }
        let p = ep.base;
        let a = Operand::from_array(fields(t, obj)?)?;
        let (shape, ndim) = (a.shape(), a.ndim);
        if ndim == 0 {
            return None;
        }
        let lost = lost_axes(p.axis, ndim)?;
        let size = a.kind.size() as isize;
        let mut strides: [isize; MAX_NDIM] = a.strides.map(|s| s / size);
        for i in (0..ndim).filter(|&i| shape[i] == 1) {
            strides[i] = 0; // means nothing and must not influence the layout of the result
        }

        // The shape of the result, and how it lies in memory: like the input.
        let (mut left, mut left_strides, mut kept) = ([1; MAX_NDIM], [0; MAX_NDIM], 0);
        let (mut count, mut total) = (1, 1);
        for i in 0..ndim {
            total *= shape[i];
            if lost[i] {
                count *= shape[i];
                if !p.keepdims {
                    continue;
                }
            } else {
                (left[kept], left_strides[kept]) = (shape[i], strides[i]);
            }
            kept += 1;
        }
        let (left, left_strides) = (&left[..kept], &left_strides[..kept]);

        let n = count as i64 - if matches!(what, Var | Std) { p.ddof } else { 0 };
        if (n <= 0 || count == 0) && !matches!(what, Sum | Prod | Any | All | Norm) {
            return None; // NumPy warns or fails
        }
        let is_arg = matches!(what, Argmax | Argmin);
        let axis = lost[..ndim].iter().position(|&x| x).unwrap_or(0);
        if is_arg && (lost[..ndim].iter().filter(|&&x| x).count() != 1) && ndim > 1 {
            return None; // positions in the flattened array, or a mistake
        }

        let small = a.kind.size() < 8;
        let type_num = match what {
            Sum | Prod if !a.kind.is_float() && small => a.kind.sum().type_num(),
            Sum | Prod | Max | Min => a.type_num,
            Mean | Var | Std | Norm if a.kind.is_float() => a.type_num,
            Mean | Var | Std | Norm => Kind::F64.type_num(),
            Any | All => Kind::Bool.type_num(),
            Argmax | Argmin => Kind::POSITION.type_num(),
        };
        if !p.dtype.is_null() && !is_dtype(py, p.dtype, type_num) {
            return None;
        }

        // The result: a new array, or one element that becomes a scalar.
        let mut element = 0u64;
        let (array, data) = if kept == 0 {
            (null_mut(), (&raw mut element).cast())
        } else {
            // Positions come in C order, whatever the input is.
            let order = if is_arg {
                Some(0)
            } else {
                memory_order(left, &[left_strides])
            };
            let array = new_array(py, t, type_num, left, order?);
            if array.is_null() {
                return Some(array); // out of memory
            }
            (array, crate::array::of(array).data.cast())
        };
        let mut out = [0; MAX_NDIM];
        if kept > 0 {
            let f = crate::array::of(array);
            let size = Kind::from_type_num(type_num)?.size() as isize;
            let mut from = 0;
            for i in 0..ndim {
                if !lost[i] {
                    out[i] = *f.strides.add(from) / size;
                }
                from += (!lost[i] || p.keepdims) as usize;
            }
        }
        let c = Call {
            shape,
            a: a.data(),
            strides: &strides[..ndim],
            out: data,
            out_strides: &out[..ndim],
            results: left.iter().product(),
            n: n as f64,
            count: count as f64,
            axis,
            all: lost[..ndim].iter().all(|&x| x),
        };

        let reports = a.kind.is_float() && matches!(what, Sum | Prod | Mean | Var | Std | Norm);
        if reports {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let thread = (total >= DETACH_FROM).then(|| ffi::PyEval_SaveThread());
        with_type!(a.kind, T => run::<T>(what, &c));
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        let errors = if reports {
            PY_UFUNC_API.PyUFunc_getfperr(py)
        } else {
            0
        };
        // Where each step has its own name, NumPy repeats the work, so that it can warn.
        let repeat = errors != 0 && matches!(what, Var | Std | Norm);
        let failed = errors != 0 && !repeat && (t.report)(c"reduce".as_ptr(), errors) < 0;
        if kept > 0 {
            if repeat || failed {
                ffi::Py_DECREF(array);
                return failed.then(null_mut);
            }
            return Some(array);
        }
        match (repeat, failed) {
            (true, _) => None,
            (_, true) => Some(null_mut()),
            _ => Some(new_scalar(py, type_num, data)),
        }
    }
}

pub unsafe fn is_dtype(py: Python<'_>, x: *mut PyObject, type_num: c_int) -> bool {
    unsafe {
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, type_num);
        // The ones that NumPy uses for native types are singletons.
        let same = x == descr.cast::<PyArray_Descr>().cast();
        ffi::Py_DECREF(descr.cast());
        same
    }
}

struct Call<'a> {
    shape: &'a [usize],
    a: *const u8,
    /// In elements, like `out_strides`.
    strides: &'a [isize],
    out: *mut u8,
    /// 0 along the axes that disappear.
    out_strides: &'a [isize],
    results: usize,
    count: f64,
    /// `count` minus `ddof`
    n: f64,
    /// The only one that disappears, for `argmax`.
    axis: usize,
    /// Everything becomes one number.
    all: bool,
}

impl Call<'_> {
    unsafe fn fold<const L: usize, T: Copy, R: Copy>(
        &self,
        out: *mut R,
        start: R,
        load: impl Fn(T) -> R,
        op: impl Fn(R, R) -> R,
        chunk: usize,
    ) {
        unsafe {
            self.each(out, |_| start);
            let buffer = raw::NUMPY_BUFFER;
            let zeros = [0; MAX_NDIM];
            raw::fold::<L, T, (), R>(
                self.shape,
                (self.a.cast(), self.strides),
                (&(), &zeros[..self.shape.len()]),
                (out, self.out_strides),
                |x, _| load(x),
                op,
                chunk,
                buffer,
            )
        }
    }

    /// The result is always contiguous.
    unsafe fn each<R: Copy>(&self, out: *mut R, f: impl Fn(*mut R) -> R) {
        for i in 0..self.results {
            unsafe { out.add(i).write(f(out.add(i))) };
        }
    }
}

unsafe fn run<T: Reduce>(what: Reduction, c: &Call) {
    const ALL: usize = usize::MAX;
    let a = (c.a.cast::<T>(), c.strides);
    unsafe {
        match what {
            Sum => {
                let (out, zero) = (c.out.cast(), T::Sum::default());
                if T::FLOAT {
                    c.fold::<8, T, T::Sum>(out, zero, T::cast, T::Sum::add, ALL)
                } else {
                    c.fold::<1, T, T::Sum>(out, zero, T::cast, T::Sum::add, ALL)
                }
            }
            Prod => c.fold::<1, T, T::Sum>(c.out.cast(), T::ONE, T::cast, T::Sum::multiply, ALL),
            Max | Min => {
                let what = if what == Max {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                c.each::<T>(c.out.cast(), |_| what.start());
                raw::extreme(c.shape, a, (c.out.cast(), c.out_strides), what);
            }
            Mean => mean::<T>(c, c.out.cast()),
            Var | Std => {
                let out = c.out.cast::<T::Mean>();
                let mut means = vec![T::Mean::default(); c.results];
                mean::<T>(c, means.as_mut_ptr());
                c.each(out, |_| T::Mean::default());
                raw::fold::<8, T, T::Mean, T::Mean>(
                    c.shape,
                    a,
                    (means.as_ptr(), c.out_strides),
                    (out, c.out_strides),
                    |x, mean| {
                        let d = Cast::<T::Mean>::cast(x).subtract(mean);
                        d.multiply(d)
                    },
                    T::Mean::add,
                    ALL,
                    ALL, // NumPy sums the squares as a temporary array
                );
                c.each(out, |x| {
                    let var = T::average(*x, c.n);
                    if what == Std { var.sqrt() } else { var }
                });
            }
            Norm => {
                let out = c.out.cast::<T::Mean>();
                let square = |x: T| {
                    let x: T::Mean = x.cast();
                    x.multiply(x)
                };
                c.fold::<16, T, T::Mean>(out, T::Mean::default(), square, T::Mean::add, ALL);
                c.each(out, |x| (*x).sqrt());
            }
            Any if c.all => {
                let any = raw::any(c.shape, a, T::truthy);
                c.out.cast::<RawBool>().write(any.into());
            }
            All if c.all => {
                let any = raw::any(c.shape, a, |x: T| !x.truthy());
                c.out.cast::<RawBool>().write((!any).into());
            }
            Any => c.fold::<1, T, u8>(c.out, 0, |x| x.truthy() as u8, |x, y| x | y, ALL),
            All => c.fold::<1, T, u8>(c.out, 1, |x| x.truthy() as u8, |x, y| x & y, ALL),
            Argmax | Argmin => {
                let what = if what == Argmax {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                raw::arg(c.shape, c.axis, a, (c.out.cast(), c.out_strides), what)
            }
        }
    }
}

unsafe fn mean<T: Reduce>(c: &Call, out: *mut T::Mean) {
    // NumPy converts integers in a buffer of this size and sums each piece on its own.
    let chunk = if T::FLOAT { usize::MAX } else { 8192 };
    unsafe {
        c.fold::<8, T, T::Mean>(out, T::Mean::default(), T::cast, T::Mean::add, chunk);
        c.each(out, |x| T::average(*x, c.count));
    }
}

/// `numpy.add.reduce(a, axis=0, ...)` and the like. `args` are the array and the keyword values.
pub unsafe fn ufunc_reduce(
    py: Python<'_>,
    t: &Types,
    op: Op,
    args: &[*mut PyObject],
    names: *mut PyObject,
) -> Option<*mut PyObject> {
    use numers::reductions::Reduction as Core;
    let core_op = match op {
        Op::Add => Core::Sum,
        Op::Multiply => Core::Prod,
        Op::Maximum => Core::Max,
        Op::Minimum => Core::Min,
        Op::LogicalOr => Core::Any,
        Op::LogicalAnd => Core::All,
        Op::LogicalXor => Core::LogicalXor,
        Op::BitwiseAnd => Core::BitwiseAnd,
        Op::BitwiseOr => Core::BitwiseOr,
        Op::BitwiseXor => Core::BitwiseXor,
        Op::Fmax => Core::Fmax,
        Op::Fmin => Core::Fmin,
        _ => return None,
    };
    let what = match op {
        Op::Add => Some(Sum),
        Op::Multiply => Some(Prod),
        Op::Maximum => Some(Max),
        Op::Minimum => Some(Min),
        Op::LogicalOr => Some(Any),
        Op::LogicalAnd => Some(All),
        _ => None,
    };
    unsafe {
        let mut ep = Params::parse_extra(SUM, 0, &args[1..], names)?;
        // `__array_ufunc__` wraps `out=arr` in a 1-tuple `(arr,)`.
        if !ep.out.is_null() && ffi::PyTuple_Check(ep.out) != 0 {
            if ffi::PyTuple_Size(ep.out) != 1 {
                return None;
            }
            ep.out = ffi::PyTuple_GetItem(ep.out, 0);
        }
        let given = |p: Param| {
            !names.is_null()
                && (0..ffi::PyTuple_Size(names)).any(|i| p.is(ffi::PyTuple_GetItem(names, i)))
        };
        let run_with_axis = |ep: ExtraParams| -> Option<*mut PyObject> {
            if t.native
                && let Some(done) = core_reduce(py, t, core_op, args[0], ep)
            {
                return Some(done);
            }
            reduce_extra(py, t, what?, args[0], ep)
        };
        if given(P::Axis) {
            return run_with_axis(ep);
        }
        // Unlike the methods, these start with one axis.
        let zero = ffi::PyLong_FromLong(0);
        ep.base.axis = zero;
        let result = run_with_axis(ep);
        ffi::Py_DECREF(zero);
        result
    }
}

/// The C function behind `Array.sum` (`M = 0`) and the other `METHODS`.
unsafe extern "C" fn call<const M: usize>(
    this: *mut PyObject,
    args: *const *mut PyObject,
    nargs: ffi::Py_ssize_t,
    names: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: Python calls methods while attached, `args` holds `nargs` positional arguments and
    // then one for each of the `names`.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        let m = &METHODS[M];
        let count = if names.is_null() {
            0
        } else {
            ffi::PyTuple_Size(names)
        };
        let len = (nargs + count) as usize;
        let args = if len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(args, len)
        };
        if let Some(ep) = Params::parse_extra(m.params, m.positional, args, names)
            && let Some(result) = reduce_extra(py, t, m.reduction, this, ep)
        {
            return result;
        }
        via_method(py, t, t.methods[M], this, args.as_ptr(), nargs, names)
    }
}

/// The unbound methods of `numpy.ndarray`, and ours to put in their place.
pub fn methods(
    ndarray: &Bound<'_, PyAny>,
) -> PyResult<([*mut PyObject; METHODS.len()], Vec<ffi::PyMethodDef>)> {
    let functions: [ffi::PyCFunctionFastWithKeywords; METHODS.len()] = [
        call::<0>, call::<1>, call::<2>, call::<3>, call::<4>, call::<5>, call::<6>, call::<7>,
        call::<8>, call::<9>, call::<10>,
    ];
    let mut base = [null_mut(); METHODS.len()];
    let mut ours = Vec::new();
    for (i, m) in METHODS.iter().enumerate() {
        let (method, def) = replace(ndarray, m.name, functions[i])?;
        base[i] = method;
        ours.push(def);
    }
    Ok((base, ours))
}

/// A method of `numpy.ndarray`, and the definition of ours with the same signature and docstring.
pub fn replace(
    ndarray: &Bound<'_, PyAny>,
    name: &'static CStr,
    function: ffi::PyCFunctionFastWithKeywords,
) -> PyResult<(*mut PyObject, ffi::PyMethodDef)> {
    let text = name.to_str().expect("names are ASCII");
    let method = ndarray.getattr(text)?;
    // CPython reads the signature from the first line.
    let signature = method.getattr("__text_signature__")?;
    let signature = signature.extract::<Option<String>>()?.unwrap_or_default();
    let doc = method.getattr("__doc__")?.extract::<Option<String>>()?;
    let doc = format!("{text}{signature}\n--\n\n{}", doc.unwrap_or_default());
    let def = ffi::PyMethodDef {
        ml_name: name.as_ptr(),
        ml_meth: ffi::PyMethodDefPointer {
            PyCFunctionFastWithKeywords: function,
        },
        ml_flags: ffi::METH_FASTCALL | ffi::METH_KEYWORDS,
        ml_doc: CString::new(doc)?.into_raw(), // lives as long as the type: forever
    };
    Ok((method.into_ptr(), def))
}

/// `numpy.linalg.norm(x, ord=None, axis=None, keepdims=False)`. `None` means that NumPy has to do it.
pub unsafe fn norm(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Option<*mut PyObject> {
    unsafe {
        let names = [c"x", c"ord", c"axis", c"keepdims"];
        let given = arguments(names, 4, args, named)?;
        let none = ffi::Py_None();
        let [x, ord, axis, keepdims] = given.map(|v| if v == none { null_mut() } else { v });
        if x.is_null() || !ord.is_null() {
            return None;
        }
        let p = Params {
            axis,
            dtype: null_mut(),
            keepdims: flag(keepdims)?,
            ddof: 0,
        };
        // A pair of axes is a matrix, more are a mistake.
        let one_axis = !p.axis.is_null() && ffi::PyLong_CheckExact(p.axis) != 0;
        let pair = !p.axis.is_null() && !one_axis && ffi::PyTuple_CheckExact(p.axis) != 0;
        if !(p.axis.is_null() || one_axis || pair && ffi::PyTuple_Size(p.axis) == 2)
            || p.keepdims && !one_axis
        {
            return None;
        }
        reduce(py, t, Norm, x, p)
    }
}

/// For the tests: whether `a.name(**kwargs)` is computed here rather than by NumPy.
#[pyfunction]
#[pyo3(signature = (name, a, axis = None, keepdims = false, ddof = 0))]
pub fn _reduces_in_rust(
    name: &str,
    a: &Bound<'_, PyAny>,
    axis: Option<Bound<'_, PyAny>>,
    keepdims: bool,
    ddof: i64,
) -> PyResult<bool> {
    let m = METHODS
        .iter()
        .find(|m| m.name.to_bytes() == name.as_bytes());
    let m = m.ok_or_else(|| PyTypeError::new_err("not ported"))?;
    let p = Params {
        axis: axis.as_ref().map_or(null_mut(), |x| x.as_ptr()),
        dtype: null_mut(),
        keepdims,
        ddof,
    };
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        match reduce(a.py(), types(a.py()), m.reduction, a.as_ptr(), p) {
            Some(result) if result.is_null() => Err(PyErr::fetch(a.py())),
            Some(result) => {
                ffi::Py_DECREF(result);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

/// For the tests: whether numers' core computes this reduction on its own arrays.
#[pyfunction]
#[pyo3(signature = (name, a, axis = None, keepdims = false, ddof = 0, dtype = None, out = None, initial = None))]
#[allow(clippy::too_many_arguments)]
pub fn _reduce_by_core(
    name: &str,
    a: &Bound<'_, PyAny>,
    axis: Option<Bound<'_, PyAny>>,
    keepdims: bool,
    ddof: i64,
    dtype: Option<Bound<'_, PyAny>>,
    out: Option<Bound<'_, PyAny>>,
    initial: Option<Bound<'_, PyAny>>,
) -> PyResult<bool> {
    use numers::reductions::Reduction as Core;
    let what = match name {
        "sum" | "add.reduce" => Core::Sum,
        "prod" | "multiply.reduce" => Core::Prod,
        "max" | "maximum.reduce" => Core::Max,
        "min" | "minimum.reduce" => Core::Min,
        "mean" => Core::Mean,
        "var" => Core::Var,
        "std" => Core::Std,
        "any" | "logical_or.reduce" => Core::Any,
        "all" | "logical_and.reduce" => Core::All,
        "argmax" => Core::Argmax,
        "argmin" => Core::Argmin,
        "norm" => Core::Norm,
        "bitwise_and.reduce" => Core::BitwiseAnd,
        "bitwise_or.reduce" => Core::BitwiseOr,
        "bitwise_xor.reduce" => Core::BitwiseXor,
        "logical_xor.reduce" => Core::LogicalXor,
        "fmax.reduce" => Core::Fmax,
        "fmin.reduce" => Core::Fmin,
        _ => return Err(PyTypeError::new_err("not a core reduction")),
    };
    let ep = ExtraParams {
        base: Params {
            axis: axis.as_ref().map_or(null_mut(), |x| x.as_ptr()),
            dtype: dtype.as_ref().map_or(null_mut(), |x| x.as_ptr()),
            keepdims,
            ddof,
        },
        out: out.as_ref().map_or(null_mut(), |x| x.as_ptr()),
        initial: initial.as_ref().map_or(null_mut(), |x| x.as_ptr()),
    };
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        match core_reduce(a.py(), types(a.py()), what, a.as_ptr(), ep) {
            Some(result) if result.is_null() => Err(PyErr::fetch(a.py())),
            Some(result) => {
                ffi::Py_DECREF(result);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}
