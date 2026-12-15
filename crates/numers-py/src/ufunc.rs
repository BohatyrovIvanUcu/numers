//! Elementwise operations: which loop runs, where the result goes, and what NumPy has to do.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{size_of, transmute};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};

use numers::raw::{self, RawBool, axis_order, broadcast_shape, broadcast_strides};
use numers::{Bits, Element, Float, Integer, MAX_NDIM, Number};
use numpy::npyffi::{
    NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_WRITEABLE, PY_ARRAY_API, PY_UFUNC_API, PyArrayObject,
    npy_intp,
};
use pyo3::exceptions::PyTypeError;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::array::{Types, adopt_all, fields, plain, types};
use crate::linalg::{Product, product, product_into};
use crate::operand::{Kind, Operand, Weight};
use crate::reduce::ufunc_reduce;
use crate::select;

/// Elements from which other Python threads may run during the computation.
pub const DETACH_FROM: usize = 1 << 15;

/// What a loop gets. Strides count elements.
struct Call<'a> {
    shape: &'a [usize],
    a: (*const u8, [isize; MAX_NDIM]),
    b: (*const u8, [isize; MAX_NDIM]),
    out: (*mut u8, [isize; MAX_NDIM]),
}

/// Returns false if NumPy has to repeat the work, because it warns or fails.
type Loop = unsafe fn(&Call) -> bool;

#[derive(Clone, Copy)]
enum Out {
    Same,
    Bool,
}

unsafe fn unary<A: Copy, O>(c: &Call, f: impl Fn(A) -> O + Sync) -> bool {
    let n = c.shape.len();
    unsafe {
        raw::unary(
            c.shape,
            (c.a.0.cast(), &c.a.1[..n]),
            (c.out.0.cast::<O>(), &c.out.1[..n]),
            f,
        )
    };
    true
}

unsafe fn binary<A: Copy, O>(c: &Call, f: impl Fn(A, A) -> O + Sync) -> bool {
    let n = c.shape.len();
    unsafe {
        raw::binary(
            c.shape,
            (c.a.0.cast(), &c.a.1[..n]),
            (c.b.0.cast(), &c.b.1[..n]),
            (c.out.0.cast::<O>(), &c.out.1[..n]),
            f,
        )
    };
    true
}

/// A binary loop that stops counting on its result once `fails` is true for some element.
unsafe fn checked<A: Copy>(
    c: &Call,
    fails: impl Fn(A, A) -> bool + Sync,
    f: impl Fn(A, A) -> A + Sync,
) -> bool {
    let failed = AtomicBool::new(false);
    unsafe {
        binary(c, |a, b| {
            if fails(a, b) {
                failed.store(true, Ordering::Relaxed);
            }
            f(a, b)
        })
    };
    !failed.into_inner()
}

macro_rules! ops {
    ($(
        $trait:ident $of:ident {
            $($op:ident = $name:literal $arity:ident $out:ident $(, $flag:ident)*: $f:expr;)*
        }
    )*) => {
        /// The elementwise operations that are ported.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Op { $($($op,)*)* }

        impl Op {
            const ALL: &[Op] = &[$($(Op::$op,)*)*];

            /// The name of the ufunc.
            fn name(self) -> &'static CStr {
                match self { $($(Op::$op => $name,)*)* }
            }

            fn inputs(self) -> usize {
                match self { $($(Op::$op => ops!(@inputs $arity),)*)* }
            }

            /// Integers are converted to floats first.
            fn wants_float(self) -> bool {
                match self { $($(Op::$op => ops!(@has float $($flag)*),)*)* }
            }

            /// NumPy reports floating point errors of this operation.
            fn reports(self) -> bool {
                match self { $($(Op::$op => ops!(@has reports $($flag)*),)*)* }
            }
        }

        $(fn $of<T: $trait>(op: Op) -> Option<(Loop, Out)> {
            Some(match op {
                $(Op::$op => (ops!(@loop $arity $f), Out::$out),)*
                _ => return None,
            })
        })*
    };
    (@inputs one) => { 1 };
    (@inputs $two:ident) => { 2 };
    (@loop one $f:expr) => { |c| unsafe { unary::<T, _>(c, $f) } };
    (@loop two $f:expr) => { |c| unsafe { binary::<T, _>(c, $f) } };
    (@loop division $f:expr) => { |c| unsafe { checked::<T>(c, T::division_fails, $f) } };
    (@loop power $f:expr) => { |c| unsafe { checked::<T>(c, |_, b| T::power_fails(b), $f) } };
    (@has $flag:ident) => { false };
    (@has float float $($rest:ident)*) => { true };
    (@has reports reports $($rest:ident)*) => { true };
    (@has $flag:ident $other:ident $($rest:ident)*) => { ops!(@has $flag $($rest)*) };
}

ops! {
    Element element {
        Add = c"add" two Same, reports: T::add;
        Multiply = c"multiply" two Same, reports: T::multiply;
        Maximum = c"maximum" two Same: T::maximum;
        Minimum = c"minimum" two Same: T::minimum;
        Fmax = c"fmax" two Same: T::fmax;
        Fmin = c"fmin" two Same: T::fmin;
        Equal = c"equal" two Bool: |a, b| RawBool::from(a == b);
        NotEqual = c"not_equal" two Bool: |a, b| RawBool::from(a != b);
        Less = c"less" two Bool: |a, b| RawBool::from(a < b);
        LessEqual = c"less_equal" two Bool: |a, b| RawBool::from(a <= b);
        Greater = c"greater" two Bool: |a, b| RawBool::from(a > b);
        GreaterEqual = c"greater_equal" two Bool: |a, b| RawBool::from(a >= b);
        LogicalAnd = c"logical_and" two Bool: |a, b| RawBool::from(a.truthy() & b.truthy());
        LogicalOr = c"logical_or" two Bool: |a, b| RawBool::from(a.truthy() | b.truthy());
        LogicalXor = c"logical_xor" two Bool: |a, b| RawBool::from(a.truthy() ^ b.truthy());
        LogicalNot = c"logical_not" one Bool: |x| RawBool::from(!x.truthy());
    }
    Number number {
        Subtract = c"subtract" two Same, reports: T::subtract;
        FloorDivide = c"floor_divide" division Same, reports: T::floor_divide;
        Remainder = c"remainder" division Same, reports: T::remainder;
        Power = c"power" power Same, reports: T::power;
        Negative = c"negative" one Same: T::negative;
        Positive = c"positive" one Same: |x| x;
        Absolute = c"absolute" one Same: T::absolute;
        Sign = c"sign" one Same: T::sign;
        Square = c"square" one Same, reports: |x| x.multiply(x);
    }
    Bits bits {
        BitwiseAnd = c"bitwise_and" two Same: T::bitwise_and;
        BitwiseOr = c"bitwise_or" two Same: T::bitwise_or;
        BitwiseXor = c"bitwise_xor" two Same: T::bitwise_xor;
        Invert = c"invert" one Same: T::invert;
    }
    Integer integer {
        LeftShift = c"left_shift" two Same: T::left_shift;
        RightShift = c"right_shift" two Same: T::right_shift;
    }
    Float float {
        Divide = c"divide" two Same, float, reports: T::divide;
        Arctan2 = c"arctan2" two Same, float, reports: T::arctan2;
        Hypot = c"hypot" two Same, float, reports: T::hypot;
        Copysign = c"copysign" two Same, float: T::copysign;
        Sqrt = c"sqrt" one Same, float, reports: T::sqrt;
        Cbrt = c"cbrt" one Same, float, reports: T::cbrt;
        Exp = c"exp" one Same, float, reports: T::exp;
        Exp2 = c"exp2" one Same, float, reports: T::exp2;
        Expm1 = c"expm1" one Same, float, reports: T::expm1;
        Log = c"log" one Same, float, reports: T::log;
        Log2 = c"log2" one Same, float, reports: T::log2;
        Log10 = c"log10" one Same, float, reports: T::log10;
        Log1p = c"log1p" one Same, float, reports: T::log1p;
        Sin = c"sin" one Same, float, reports: T::sin;
        Cos = c"cos" one Same, float, reports: T::cos;
        Tan = c"tan" one Same, float, reports: T::tan;
        Arcsin = c"arcsin" one Same, float, reports: T::arcsin;
        Arccos = c"arccos" one Same, float, reports: T::arccos;
        Arctan = c"arctan" one Same, float, reports: T::arctan;
        Sinh = c"sinh" one Same, float, reports: T::sinh;
        Cosh = c"cosh" one Same, float, reports: T::cosh;
        Tanh = c"tanh" one Same, float, reports: T::tanh;
        Arcsinh = c"arcsinh" one Same, float, reports: T::arcsinh;
        Arccosh = c"arccosh" one Same, float, reports: T::arccosh;
        Arctanh = c"arctanh" one Same, float, reports: T::arctanh;
        Deg2rad = c"deg2rad" one Same, float, reports: T::radians;
        Radians = c"radians" one Same, float, reports: T::radians;
        Rad2deg = c"rad2deg" one Same, float, reports: T::degrees;
        Degrees = c"degrees" one Same, float, reports: T::degrees;
        Fabs = c"fabs" one Same, float: T::absolute;
        Signbit = c"signbit" one Bool, float: |x| RawBool::from(x.signbit());
        Reciprocal = c"reciprocal" one Same, reports: T::reciprocal;
        Floor = c"floor" one Same: T::floor;
        Ceil = c"ceil" one Same: T::ceil;
        Trunc = c"trunc" one Same: T::trunc;
        Rint = c"rint" one Same: T::rint;
        Isnan = c"isnan" one Bool: |x| RawBool::from(x.isnan());
        Isinf = c"isinf" one Bool: |x| RawBool::from(x.isinf());
        Isfinite = c"isfinite" one Bool: |x| RawBool::from(x.isfinite());
    }
}

impl Op {
    fn compares(self) -> bool {
        use Op::*;
        matches!(
            self,
            Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual
        )
    }

    /// Whether NumPy may have to repeat the work: integers fail here, and floats can raise flags
    /// that NumPy does not, because comparisons with NaN do.
    fn may_repeat(self) -> bool {
        matches!(self, Op::FloorDivide | Op::Remainder | Op::Power)
    }

    fn find(self, kind: Kind) -> Option<(Loop, Out)> {
        macro_rules! any {
            ($t:ty: $($f:ident)*) => { None$(.or_else(|| $f::<$t>(self)))* };
        }
        macro_rules! by_kind {
            ($($int:ident $t:ty,)*) => {
                match kind {
                    Kind::Bool => any!(RawBool: element bits),
                    $(Kind::$int => any!($t: element number bits integer),)*
                    Kind::F32 => any!(f32: element number float),
                    Kind::F64 => any!(f64: element number float),
                }
            };
        }
        by_kind!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64,)
    }
}

/// The type number of the common type, or `None` where NumPy has rules of its own.
pub fn common(op: Op, args: &[Operand]) -> Option<(Kind, c_int)> {
    let typed = || args.iter().filter(|x| x.weight == Weight::Typed);
    let first = typed().next()?;
    let (mut kind, mut type_num) = (first.kind, first.type_num);
    // Next to a float, each integer becomes a float on its own: uint16, int8 and float32 give
    // float32, although uint16 and int8 alone give int32.
    let floats = typed().any(|x| x.kind.is_float());
    for x in typed() {
        if x.type_num == type_num {
            continue;
        }
        let both = match floats {
            true => kind.as_float().max(x.kind.as_float()),
            false => kind.promote(x.kind),
        };
        // `long long` next to another type may stay `long long`, although `long` is the same.
        if x.type_num != x.kind.type_num() || type_num != kind.type_num() {
            return None;
        }
        // NumPy compares int64 and uint64 without rounding them to floats.
        if op.compares() && both.is_float() && !kind.is_float() && !x.kind.is_float() {
            return None;
        }
        (kind, type_num) = (both, both.type_num());
    }
    for x in args {
        if x.weight != Weight::Typed && type_num != kind.type_num() {
            return None; // some ufuncs give `long long`, some `long`
        }
        let needed = match x.weight {
            Weight::Float(_) if !kind.is_float() => Kind::F64,
            Weight::Int(_) if kind == Kind::Bool => Kind::I64,
            _ => continue,
        };
        (kind, type_num) = (needed, needed.type_num());
    }
    Some((kind, type_num))
}

/// Computes `op` in Rust. `None` means that NumPy has to do it; no Python error is set then.
pub unsafe fn call(
    py: Python<'_>,
    t: &Types,
    op: Op,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    unsafe {
        // Up to two operands, the second slot of a unary operation is never looked at.
        let mut operands = [
            Operand::new(py, t, args[0])?,
            Operand::new(py, t, args[args.len() - 1])?,
        ];
        let operands = &mut operands[..args.len()];
        if operands.iter().all(|x| x.ndim == 0) {
            return None; // NumPy returns a scalar
        }
        let (kind, type_num) = common(op, operands)?;
        let loop_kind = if !op.wants_float() || kind.is_float() {
            kind
        } else if op == Op::Divide {
            Kind::F64
        } else {
            // Not the float for the common type: uint16 and int16 go to float32 one by one.
            let typed = operands.iter().filter(|x| x.weight == Weight::Typed);
            typed.map(|x| x.kind.to_float()).max()??
        };
        let (run, result) = op.find(loop_kind)?;
        let (out_kind, out_num) = match result {
            Out::Bool => (Kind::Bool, Kind::Bool.type_num()),
            Out::Same if loop_kind == kind => (kind, type_num),
            Out::Same => (loop_kind, loop_kind.type_num()),
        };

        let last = operands.len() - 1;
        let (shape, ndim) = broadcast_shape(operands[0].shape(), operands[last].shape()).ok()?;
        let shape = &shape[..ndim];
        let (target, overlaps) = match out {
            Some(out) => existing(t, out, out_num, shape, operands, loop_kind)?,
            None => (null_mut(), false),
        };
        let order = if target.is_null() {
            let mut strides = [[0; MAX_NDIM]; 2];
            for (s, x) in strides.iter_mut().zip(operands.iter()) {
                *s = broadcast_strides(x.shape(), &x.strides[..x.ndim], shape).ok()?;
            }
            let strides = strides.each_ref().map(|s| &s[..ndim]);
            memory_order(shape, &strides[..operands.len()])?
        } else {
            0
        };
        for x in operands.iter_mut() {
            x.settle(kind)?;
            x.convert(loop_kind);
        }
        if op == Op::Power && loop_kind.is_float() && !plain_power(&operands[1], shape) {
            return None;
        }

        if !target.is_null() && (op.may_repeat() || overlaps) {
            // `out` may be an input too, which NumPy needs unchanged if it has to take over, and
            // one that overlaps an input in another way is written after reading all of it.
            let new = call(py, t, op, args, None)?;
            let done =
                !new.is_null() && PY_ARRAY_API.PyArray_CopyInto(py, target.cast(), new.cast()) == 0;
            ffi::Py_XDECREF(new);
            return Some(if done {
                ffi::Py_NewRef(target)
            } else {
                null_mut()
            });
        }
        let target = if target.is_null() {
            let new = new_array(py, t, out_num, shape, order);
            if new.is_null() {
                return Some(new); // out of memory
            }
            new
        } else {
            ffi::Py_INCREF(target);
            target
        };

        let f = &(*target.cast::<PyArrayObject>()).fields;
        let mut strides = [0; MAX_NDIM];
        for (i, s) in strides[..ndim].iter_mut().enumerate() {
            *s = *f.strides.add(i) / out_kind.size() as isize;
        }
        let c = Call {
            shape,
            a: (operands[0].data(), operands[0].elements(shape)),
            b: (operands[last].data(), operands[last].elements(shape)),
            out: (f.data.cast(), strides),
        };

        let reports = op.reports() && loop_kind.is_float();
        if reports {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        let done = run(&c);
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        if !done {
            ffi::Py_DECREF(target);
            return None;
        }
        if reports {
            let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
            if errors != 0 && op.may_repeat() {
                ffi::Py_DECREF(target);
                return None;
            }
            // Warns, raises or stays silent, as `errstate` says.
            if errors != 0 && (t.report)(op.name().as_ptr(), errors) < 0 {
                ffi::Py_DECREF(target);
                return Some(null_mut());
            }
        }
        Some(target)
    }
}

/// A new `Array` with undefined contents, or null and a Python error. `order` is 0 for C.
pub unsafe fn new_array(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    shape: &[usize],
    order: c_int,
) -> *mut PyObject {
    unsafe {
        PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            t.array,
            PY_ARRAY_API.PyArray_DescrFromType(py, type_num), // stolen
            shape.len() as c_int,
            shape.as_ptr() as *mut npy_intp,
            null_mut(),
            null_mut(),
            order,
            null_mut(),
        )
    }
}

/// A NumPy scalar such as `numpy.float64`, with the value at `data`.
pub unsafe fn new_scalar(py: Python<'_>, type_num: c_int, data: *mut u8) -> *mut PyObject {
    unsafe {
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, type_num);
        let scalar = PY_ARRAY_API.PyArray_Scalar(py, data.cast(), descr, null_mut());
        ffi::Py_DECREF(descr.cast());
        scalar
    }
}

/// Whether NumPy uses `pow` for these exponents. Where one exponent serves a whole row, it has
/// special loops for some values, and `sqrt` is not the same as `pow` for -0.0 and -inf.
unsafe fn plain_power(b: &Operand, shape: &[usize]) -> bool {
    if b.shape().iter().product::<usize>() == 1 {
        let value = unsafe {
            match b.kind {
                Kind::F32 => *b.data().cast::<f32>() as f64,
                _ => *b.data().cast::<f64>(),
            }
        };
        return ![-1.0, 0.0, 0.5, 1.0, 2.0].contains(&value);
    }
    let strides = b.elements(shape);
    !shape.iter().zip(strides).any(|(&n, s)| n > 1 && s == 0)
}

/// Checks that the result can go into `out`, and whether `out` overlaps an input other than as
/// the same elements; then it has to be written after the inputs are read, as NumPy copies them.
unsafe fn existing(
    t: &Types,
    out: *mut PyObject,
    type_num: c_int,
    shape: &[usize],
    operands: &[Operand],
    loop_kind: Kind,
) -> Option<(*mut PyObject, bool)> {
    unsafe {
        let f = fields(t, out)?;
        let x = Operand::from_array(f)?;
        let repeats = |(&n, &s): (&usize, &isize)| n > 1 && s == 0;
        if x.type_num != type_num
            || x.shape() != shape
            || f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE
            || shape.iter().zip(&x.strides).any(repeats)
        {
            return None;
        }
        let (lo, hi) = x.extent();
        let overlaps = operands.iter().filter(|a| a.kind == loop_kind).any(|a| {
            let (from, to) = a.extent();
            let same = a.data() == x.data()
                && a.kind.size() == x.kind.size()
                && a.shape() == shape
                && a.strides == x.strides;
            !same && from < hi && lo < to
        });
        Some((out, overlaps))
    }
}
/// Set for arrays such as those of `numpy.broadcast_to`.
pub const WARN_ON_WRITE: c_int = 1 << 31;

/// The memory order NumPy would pick for the result: 0 for C. `None` if it is neither C nor Fortran.
pub fn memory_order(shape: &[usize], strides: &[&[isize]]) -> Option<c_int> {
    let ndim = shape.len();
    if ndim == 1 {
        return Some(0);
    }
    let order = axis_order(ndim, strides);
    let mut long = order[..ndim].iter().filter(|&&i| shape[i] != 1);
    if long.clone().is_sorted() {
        Some(0)
    } else if long.by_ref().rev().is_sorted() {
        Some(NPY_ARRAY_F_CONTIGUOUS)
    } else {
        None
    }
}

/// `PyUFunc_GiveFloatingpointErrors`
pub type Report = unsafe extern "C" fn(*const c_char, c_int) -> c_int;

/// The functions of NumPy that this module needs: the reporter, the ported ufuncs, `clip` and
/// `matmul`.
#[allow(clippy::type_complexity)] // used once
pub fn load(py: Python<'_>) -> PyResult<(Report, Vec<(usize, Op)>, [*mut PyObject; 2])> {
    const GIVE_FLOATINGPOINT_ERRORS: usize = 46; // since NumPy 2.0, missing in rust-numpy
    let module = py.import("numpy._core._multiarray_umath")?;
    // SAFETY: the capsule holds the function table that numpy/__ufunc_api.h describes.
    let report = unsafe {
        let capsule = module.getattr("_UFUNC_API")?;
        let name = ffi::PyCapsule_GetName(capsule.as_ptr());
        let api = ffi::PyCapsule_GetPointer(capsule.as_ptr(), name);
        if api.is_null() {
            return Err(PyErr::fetch(py));
        }
        let f = *api.cast::<*const c_void>().add(GIVE_FLOATINGPOINT_ERRORS);
        transmute::<*const c_void, Report>(f)
    };
    let mut ufuncs = Vec::new();
    for &op in Op::ALL {
        let name = op.name().to_str().expect("names are ASCII");
        // Never freed: the module keeps them alive.
        ufuncs.push((module.getattr(name)?.as_ptr() as usize, op));
    }
    ufuncs.sort_by_key(|x| x.0);
    ufuncs.dedup_by_key(|x| x.0);
    let others = [module.getattr("clip")?, module.getattr("matmul")?];
    Ok((report, ufuncs, others.map(|f| f.into_ptr())))
}

/// `__array_ufunc__(self, ufunc, method, *inputs, **kwargs)`: NumPy calls this for every ufunc
/// that gets an `Array`. So `np.sqrt` remains NumPy's own object, and code that has never heard of
/// this library runs in Rust too.
pub unsafe extern "C" fn array_ufunc(
    _self: *mut PyObject,
    args: *const *mut PyObject,
    nargs: ffi::Py_ssize_t,
    names: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: Python calls methods while attached, `args` holds `nargs` positional arguments and
    // then one for each of the `names`.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        if nargs < 2 {
            PyTypeError::new_err("__array_ufunc__ needs a ufunc and a method").restore(py);
            return null_mut();
        }
        let nargs = nargs as usize;
        let count = if names.is_null() {
            0
        } else {
            ffi::PyTuple_Size(names) as usize
        };
        let args = std::slice::from_raw_parts(args, nargs + count);
        let (ufunc, method, inputs) = (args[0], args[1], &args[2..nargs]);
        let is = |s: *mut PyObject, text: &CStr| {
            ffi::PyUnicode_CompareWithASCIIString(s, text.as_ptr()) == 0
        };
        // The array in `out=(array,)`, if that is the only keyword.
        let out = (count == 1
            && is(ffi::PyTuple_GetItem(names, 0), c"out")
            && ffi::PyTuple_Check(args[nargs]) != 0
            && ffi::PyTuple_Size(args[nargs]) == 1)
            .then(|| ffi::PyTuple_GetItem(args[nargs], 0));

        if let Ok(i) = t.ufuncs.binary_search_by_key(&(ufunc as usize), |x| x.0)
            && is(method, c"__call__")
            && inputs.len() == t.ufuncs[i].1.inputs()
        {
            let op = t.ufuncs[i].1;
            let result = match out {
                _ if count == 0 => call(py, t, op, inputs, None),
                Some(out) => call(py, t, op, inputs, Some(out)),
                None => None,
            };
            if let Some(result) = result {
                return result;
            }
        }
        if let Ok(i) = t.ufuncs.binary_search_by_key(&(ufunc as usize), |x| x.0)
            && inputs.len() == 1
            && is(method, c"reduce")
            && let Some(result) = ufunc_reduce(py, t, t.ufuncs[i].1, &args[2..], names)
        {
            return result;
        }
        if (ufunc == t.clip || ufunc == t.matmul) && is(method, c"__call__") {
            let result = match out {
                _ if count == 0 && ufunc == t.clip => select::clip(py, t, inputs),
                _ if count == 0 => product(py, t, Product::Matmul, inputs),
                Some(out) if ufunc == t.matmul => product_into(py, t, Product::Matmul, inputs, out),
                _ => None,
            };
            if let Some(result) = result {
                return result;
            }
        }
        match via_numpy(py, t, args, nargs, names) {
            Ok(result) => {
                adopt_all(t, result);
                result
            }
            Err(e) => {
                e.restore(py);
                null_mut()
            }
        }
    }
}

/// Repeats the call with plain arrays, so that NumPy and other overrides see what they would see
/// without us.
unsafe fn via_numpy(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    nargs: usize,
    names: *mut PyObject,
) -> PyResult<*mut PyObject> {
    unsafe {
        let to_plain = |x: *mut PyObject| Bound::from_owned_ptr_or_err(py, plain(py, t, x));
        // Pairs of an `out` and the plain array that stands for it.
        let mut outs = Vec::new();
        // The ufunc, its inputs and the values of the keywords.
        let mut new = Vec::with_capacity(args.len() - 1);
        new.push(Bound::from_borrowed_ptr(py, args[0]));
        for &x in &args[2..nargs] {
            new.push(to_plain(x)?);
        }
        for &value in &args[nargs..] {
            let value = Bound::from_borrowed_ptr(py, value);
            let Ok(items) = value.cast::<PyTuple>() else {
                new.push(to_plain(value.as_ptr())?); // `where`
                continue;
            };
            let mut changed = Vec::with_capacity(items.len());
            for item in items.iter() {
                let p = to_plain(item.as_ptr())?;
                if !p.is(&item) {
                    outs.push((item, p.clone()));
                }
                changed.push(p);
            }
            new.push(PyTuple::new(py, changed)?.into_any());
        }
        let pointers: Vec<_> = new.iter().map(|x| x.as_ptr()).collect();
        let result = ffi::PyObject_VectorcallMethod(args[1], pointers.as_ptr(), nargs - 1, names);
        let result = Bound::from_owned_ptr_or_err(py, result)?;
        let original = |x: Bound<'_, PyAny>| match outs.iter().find(|o| o.1.is(&x)) {
            Some(o) => o.0.clone().into_ptr(),
            None => x.into_ptr(),
        };
        if !outs.is_empty()
            && let Ok(items) = result.cast::<PyTuple>()
        {
            let items = items.iter().map(|x| Bound::from_owned_ptr(py, original(x)));
            return Ok(PyTuple::new(py, items.collect::<Vec<_>>())?.into_ptr());
        }
        drop((pointers, new));
        Ok(original(result))
    }
}

/// For the tests: whether this call is computed here rather than by NumPy.
#[pyfunction]
#[pyo3(signature = (name, *args, out = None))]
pub fn _ran_in_rust(
    py: Python<'_>,
    name: &str,
    args: &Bound<'_, PyTuple>,
    out: Option<Bound<'_, PyAny>>,
) -> PyResult<bool> {
    let op = Op::ALL
        .iter()
        .find(|op| op.name().to_bytes() == name.as_bytes());
    let op = *op.ok_or_else(|| PyTypeError::new_err("not ported"))?;
    let args: Vec<_> = args.iter().map(|x| x.as_ptr()).collect();
    if args.len() != op.inputs() {
        return Err(PyTypeError::new_err("wrong number of arguments"));
    }
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        match call(py, types(py), op, &args, out.map(|o| o.as_ptr())) {
            Some(result) if result.is_null() => Err(PyErr::fetch(py)),
            Some(result) => {
                ffi::Py_DECREF(result);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

const _: () = assert!(size_of::<npy_intp>() == size_of::<usize>());
