//! Elementwise operations: which loop runs, where the result goes, and what NumPy has to do.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{size_of, transmute};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};

use numers::raw::{self, RawBool, axis_order, broadcast_shape, broadcast_strides};
use numers::{Bits, Element, Float, Integer, MAX_NDIM, Number};
use numpy::npyffi::{
    NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_WRITEABLE, PY_ARRAY_API, PY_UFUNC_API, npy_intp,
};
use pyo3::exceptions::PyTypeError;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::array::{Types, adopt_all, fields, plain, types};
use crate::linalg::{Product, product, product_into};
use crate::linalg_fn::{matvec_impl, vecdot_impl, vecmat_impl};
use crate::operand::{Kind, Operand, Weight, common_number};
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
    U8,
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
    (@loop fmod $f:expr) => { |c| unsafe { checked::<T>(c, T::fmod_fails, $f) } };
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
        Fmod = c"fmod" fmod Same, reports: T::fmod;
        Power = c"power" power Same, reports: T::power;
        Negative = c"negative" one Same: T::negative;
        Positive = c"positive" one Same: |x| x;
        Conjugate = c"conjugate" one Same: |x| x;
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
        Gcd = c"gcd" two Same: T::gcd;
        Lcm = c"lcm" two Same: T::lcm;
        BitwiseCount = c"bitwise_count" one U8: T::bitwise_count;
    }
    Float float {
        Divide = c"divide" two Same, float, reports: T::divide;
        FloatPower = c"float_power" two Same, float, reports: T::power;
        Arctan2 = c"arctan2" two Same, float, reports: T::arctan2;
        Hypot = c"hypot" two Same, float, reports: T::hypot;
        Copysign = c"copysign" two Same, float: T::copysign;
        Heaviside = c"heaviside" two Same, float: T::heaviside;
        Logaddexp = c"logaddexp" two Same, float, reports: T::logaddexp;
        Logaddexp2 = c"logaddexp2" two Same, float, reports: T::logaddexp2;
        Nextafter = c"nextafter" two Same, float, reports: T::nextafter;
        Spacing = c"spacing" one Same, float, reports: T::spacing;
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
        matches!(self, Op::FloorDivide | Op::Remainder | Op::Fmod | Op::Power)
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
        let number = common_number((kind, type_num), (x.kind, x.type_num), both)?;
        // `long long` next to a narrower type stays `long long` in some ufuncs and becomes `long` in others.
        if number != both.type_num() {
            return None;
        }
        // NumPy compares int64 and uint64 without rounding them to floats.
        if op.compares() && both.is_float() && !kind.is_float() && !x.kind.is_float() {
            return None;
        }
        (kind, type_num) = (both, number);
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

/// Maps a binding [`Op`] to its core [`numers::ufunc::Ufunc`] in O(1).
#[inline]
fn op_to_ufunc(op: Op) -> numers::ufunc::Ufunc {
    use numers::ufunc::Ufunc;
    match op {
        Op::Add => Ufunc::Add,
        Op::Multiply => Ufunc::Multiply,
        Op::Maximum => Ufunc::Maximum,
        Op::Minimum => Ufunc::Minimum,
        Op::Fmax => Ufunc::Fmax,
        Op::Fmin => Ufunc::Fmin,
        Op::Equal => Ufunc::Equal,
        Op::NotEqual => Ufunc::NotEqual,
        Op::Less => Ufunc::Less,
        Op::LessEqual => Ufunc::LessEqual,
        Op::Greater => Ufunc::Greater,
        Op::GreaterEqual => Ufunc::GreaterEqual,
        Op::LogicalAnd => Ufunc::LogicalAnd,
        Op::LogicalOr => Ufunc::LogicalOr,
        Op::LogicalXor => Ufunc::LogicalXor,
        Op::LogicalNot => Ufunc::LogicalNot,
        Op::Subtract => Ufunc::Subtract,
        Op::FloorDivide => Ufunc::FloorDivide,
        Op::Remainder => Ufunc::Remainder,
        Op::Fmod => Ufunc::Fmod,
        Op::Power => Ufunc::Power,
        Op::Negative => Ufunc::Negative,
        Op::Positive => Ufunc::Positive,
        Op::Conjugate => Ufunc::Conjugate,
        Op::Absolute => Ufunc::Absolute,
        Op::Sign => Ufunc::Sign,
        Op::Square => Ufunc::Square,
        Op::BitwiseAnd => Ufunc::BitwiseAnd,
        Op::BitwiseOr => Ufunc::BitwiseOr,
        Op::BitwiseXor => Ufunc::BitwiseXor,
        Op::Invert => Ufunc::Invert,
        Op::LeftShift => Ufunc::LeftShift,
        Op::RightShift => Ufunc::RightShift,
        Op::Gcd => Ufunc::Gcd,
        Op::Lcm => Ufunc::Lcm,
        Op::BitwiseCount => Ufunc::BitwiseCount,
        Op::Divide => Ufunc::Divide,
        Op::FloatPower => Ufunc::FloatPower,
        Op::Arctan2 => Ufunc::Arctan2,
        Op::Hypot => Ufunc::Hypot,
        Op::Copysign => Ufunc::Copysign,
        Op::Heaviside => Ufunc::Heaviside,
        Op::Logaddexp => Ufunc::Logaddexp,
        Op::Logaddexp2 => Ufunc::Logaddexp2,
        Op::Nextafter => Ufunc::Nextafter,
        Op::Spacing => Ufunc::Spacing,
        Op::Sqrt => Ufunc::Sqrt,
        Op::Cbrt => Ufunc::Cbrt,
        Op::Exp => Ufunc::Exp,
        Op::Exp2 => Ufunc::Exp2,
        Op::Expm1 => Ufunc::Expm1,
        Op::Log => Ufunc::Log,
        Op::Log2 => Ufunc::Log2,
        Op::Log10 => Ufunc::Log10,
        Op::Log1p => Ufunc::Log1p,
        Op::Sin => Ufunc::Sin,
        Op::Cos => Ufunc::Cos,
        Op::Tan => Ufunc::Tan,
        Op::Arcsin => Ufunc::Arcsin,
        Op::Arccos => Ufunc::Arccos,
        Op::Arctan => Ufunc::Arctan,
        Op::Sinh => Ufunc::Sinh,
        Op::Cosh => Ufunc::Cosh,
        Op::Tanh => Ufunc::Tanh,
        Op::Arcsinh => Ufunc::Arcsinh,
        Op::Arccosh => Ufunc::Arccosh,
        Op::Arctanh => Ufunc::Arctanh,
        Op::Deg2rad => Ufunc::Deg2rad,
        Op::Radians => Ufunc::Radians,
        Op::Rad2deg => Ufunc::Rad2deg,
        Op::Degrees => Ufunc::Degrees,
        Op::Fabs => Ufunc::Fabs,
        Op::Signbit => Ufunc::Signbit,
        Op::Reciprocal => Ufunc::Reciprocal,
        Op::Floor => Ufunc::Floor,
        Op::Ceil => Ufunc::Ceil,
        Op::Trunc => Ufunc::Trunc,
        Op::Rint => Ufunc::Rint,
        Op::Isnan => Ufunc::Isnan,
        Op::Isinf => Ufunc::Isinf,
        Op::Isfinite => Ufunc::Isfinite,
    }
}

/// `op` by numers' core on its own arrays: the arguments go in as [`numers::DynArray`]s and the
/// result comes back as a numers array, with no NumPy array on the way. `None` where the core has
/// no loop, NumPy has rules of its own or warns about a failed element; [`call`] goes on then.
unsafe fn by_core(
    py: Python<'_>,
    t: &Types,
    op: Op,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    use numers::DType;
    use numers::ufunc::Arg;

    use crate::bridge::{operand, to_python, type_num};

    #[derive(Clone, Copy)]
    enum Given {
        Array(usize),
        Int(i64),
        Float(f64),
    }
    unsafe {
        if args.len() > 2 {
            return None;
        }
        let f = op_to_ufunc(op);
        // Each array with the usual type number: NumPy has rules of its own for `long long`.
        let usual = |x: *mut PyObject| {
            let (a, num) = operand(Borrowed::from_ptr(py, x).as_any())?;
            (type_num(a.dtype()) == Some(num)).then_some(a)
        };
        let mut arrays: [Option<numers::DynArray>; 2] = [None, None];
        let mut n_arrays = 0usize;
        let mut given = [Given::Int(0); 2];
        for (idx, &x) in args.iter().enumerate() {
            given[idx] = if ffi::PyLong_CheckExact(x) != 0 {
                let mut overflow = 0;
                let v = ffi::PyLong_AsLongLongAndOverflow(x, &mut overflow);
                if overflow != 0 {
                    return None;
                }
                Given::Int(v)
            } else if ffi::PyFloat_CheckExact(x) != 0 {
                Given::Float(ffi::PyFloat_AsDouble(x))
            } else {
                arrays[n_arrays] = Some(usual(x)?);
                let slot = n_arrays;
                n_arrays += 1;
                Given::Array(slot)
            };
        }
        if arrays[..n_arrays]
            .iter()
            .all(|a| a.as_ref().unwrap().ndim() == 0)
        {
            return None; // NumPy returns a scalar
        }
        let mut argv_storage = [Arg::Int(0), Arg::Int(0)];
        for (i, g) in given[..args.len()].iter().enumerate() {
            argv_storage[i] = match *g {
                Given::Array(slot) => Arg::Array(arrays[slot].as_ref().unwrap()),
                Given::Int(v) => Arg::Int(v),
                Given::Float(v) => Arg::Float(v),
            };
        }
        let argv = &argv_storage[..args.len()];
        let (run, _) = f.types(argv)?;
        let float = matches!(run, DType::F32 | DType::F64);
        // ponytail: a Python float out of float32's range: NumPy warns "overflow encountered in
        // cast" for it, and its logical loops see 1e-46 as true; the core has neither yet, so
        // NumPy's path takes those.
        let lost =
            |v: f64| (v.is_finite() && (v as f32).is_infinite()) || (v != 0.0 && v as f32 == 0.0);
        if run == DType::F32
            && given[..args.len()]
                .iter()
                .any(|g| matches!(*g, Given::Float(v) if lost(v)))
        {
            return None;
        }
        if op == Op::Power && float {
            // NumPy uses special loops for scalar/broadcast exponents -1, 0, 0.5, 1, 2.
            let plain = match given[1] {
                Given::Int(v) => ![-1, 0, 1, 2].contains(&v),
                Given::Float(v) => ![-1.0, 0.0, 0.5, 1.0, 2.0].contains(&v),
                Given::Array(slot) => {
                    let b = arrays[slot].as_ref().unwrap();
                    if b.len() == 1 {
                        false
                    } else if let Some(Given::Array(0)) = given.first().copied() {
                        let a = arrays[0].as_ref().unwrap();
                        if let Ok((shape, ndim)) = broadcast_shape(a.shape(), b.shape())
                            && let Ok(sb) = broadcast_strides(
                                b.shape(),
                                &b.element_strides()[..b.ndim()],
                                &shape[..ndim],
                            )
                        {
                            !shape[..ndim]
                                .iter()
                                .zip(&sb[..ndim])
                                .any(|(&n, &s)| n > 1 && s == 0)
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                }
            };
            if !plain {
                return None;
            }
        }
        let (_, res_dtype) = f.types(argv)?;
        let out_arr = match out {
            None => None,
            Some(o) => Some(usual(o)?),
        };
        if let Some(target) = &out_arr
            && (!target.is_writeable()
                || !numers::can_cast(res_dtype, target.dtype(), numers::Casting::SameKind))
        {
            return None;
        }
        let direct_target = if op.may_repeat() {
            None
        } else {
            out_arr.as_ref()
        };
        let reports = f.reports() && float;
        if reports {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let large = arrays[..n_arrays]
            .iter()
            .any(|a| a.as_ref().unwrap().len() >= DETACH_FROM);
        let run_call = || numers::ufunc::call(f, argv, direct_target);
        let done = if large {
            py.detach(run_call)
        } else {
            run_call()
        }
        .ok()?;
        if done.failed {
            return None;
        }
        if reports {
            let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
            if errors != 0 && op.may_repeat() {
                return None;
            }
            // Warns, raises or stays silent, as `errstate` says.
            if errors != 0 && (t.report)(op.name().as_ptr(), errors) < 0 {
                return Some(null_mut());
            }
        }
        if let Some(target) = &out_arr
            && direct_target.is_none()
        {
            numers::ufunc::assign(target, &done.array).ok()?;
        }
        if let Some(o) = out {
            return Some(ffi::Py_NewRef(o));
        }
        Some(to_python(py, done.array, None, false).map_or_else(
            |e| {
                e.restore(py);
                null_mut()
            },
            Bound::into_ptr,
        ))
    }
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
        if t.native
            && let Some(done) = by_core(py, t, op, args, out)
        {
            return Some(done);
        }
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
        let (kind, type_num) = if op == Op::FloatPower {
            (Kind::F64, Kind::F64.type_num())
        } else {
            (kind, type_num)
        };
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
            Out::U8 => (Kind::U8, Kind::U8.type_num()),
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
            let done = !new.is_null() && crate::native::copy_into(py, target, new) == 0;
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

        let f = crate::array::of(target);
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
        if t.native
            && let Some(new) = crate::native::new_memory_array(py, type_num, shape, order != 0)
        {
            return new;
        }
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
        let x = valid_out(t, out, type_num, shape)?;
        let overlaps = operands
            .iter()
            .filter(|a| a.kind == loop_kind)
            .any(|a| overlaps_operand(a, &x, shape));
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

/// The functions of NumPy that this module needs: the reporter, the ported ufuncs, `clip`,
/// `matmul`, `ldexp`, `divmod`, `frexp` and `modf`.
#[allow(clippy::type_complexity)] // used once
pub fn load(py: Python<'_>) -> PyResult<(Report, Vec<(usize, Op)>, [*mut PyObject; 9])> {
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
    let others = [
        module.getattr("clip")?,
        module.getattr("matmul")?,
        module.getattr("ldexp")?,
        module.getattr("divmod")?,
        module.getattr("frexp")?,
        module.getattr("modf")?,
        module.getattr("vecdot")?,
        module.getattr("matvec")?,
        module.getattr("vecmat")?,
    ];
    Ok((report, ufuncs, others.map(|f| f.into_ptr())))
}

/// Checks `out` for a single target without overlap check details.
unsafe fn valid_out(
    t: &Types,
    out: *mut PyObject,
    type_num: c_int,
    shape: &[usize],
) -> Option<Operand> {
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
        Some(x)
    }
}

fn overlaps_operand(a: &Operand, x: &Operand, shape: &[usize]) -> bool {
    let (lo, hi) = x.extent();
    let (from, to) = a.extent();
    let same = a.data() == x.data()
        && a.kind.size() == x.kind.size()
        && a.shape() == shape
        && a.strides == x.strides;
    !same && from < hi && lo < to
}

unsafe fn usual_dyn(py: Python<'_>, x: *mut PyObject) -> Option<numers::DynArray> {
    use crate::bridge::{operand, type_num};
    let (a, num) = operand(unsafe { Borrowed::from_ptr(py, x) }.as_any())?;
    (type_num(a.dtype()) == Some(num)).then_some(a)
}

unsafe fn ldexp_by_core(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    use crate::bridge::to_python;
    use numers::ufunc::Arg;

    if args.len() != 2 {
        return None;
    }
    unsafe {
        let mut owned: [Option<numers::DynArray>; 2] = [None, None];
        let mut sc: [Option<Arg<'static>>; 2] = [None, None];
        for (i, &obj) in args.iter().enumerate() {
            if ffi::PyLong_CheckExact(obj) != 0 {
                let mut overflow = 0;
                let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
                if overflow != 0 {
                    return None;
                }
                sc[i] = Some(Arg::Int(v));
            } else if ffi::PyFloat_CheckExact(obj) != 0 {
                sc[i] = Some(Arg::Float(ffi::PyFloat_AsDouble(obj)));
            } else {
                owned[i] = Some(usual_dyn(py, obj)?);
            }
        }
        if owned.iter().flatten().all(|a| a.ndim() == 0) {
            return None;
        }
        let target = match out {
            Some(o) => Some(usual_dyn(py, o)?),
            None => None,
        };
        let a0 = sc[0].unwrap_or_else(|| Arg::Array(owned[0].as_ref().unwrap()));
        let a1 = sc[1].unwrap_or_else(|| Arg::Array(owned[1].as_ref().unwrap()));
        PY_UFUNC_API.PyUFunc_clearfperr(py);
        let large = owned.iter().flatten().any(|a| a.len() >= DETACH_FROM);
        let run = || numers::ufunc::ldexp(&[a0, a1], target.as_ref());
        let res = if large { py.detach(run) } else { run() }.ok()?;
        let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
        if errors != 0 && (t.report)(c"ldexp".as_ptr(), errors) < 0 {
            return Some(null_mut());
        }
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

/// `numpy.ldexp(x1, x2, out=None)`. `None` means NumPy has to do it.
unsafe fn ldexp_call(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    unsafe {
        if t.native
            && let Some(done) = ldexp_by_core(py, t, args, out)
        {
            return Some(done);
        }
        if args.len() != 2 {
            return None;
        }
        let mut a = Operand::new(py, t, args[0])?;
        let mut b = Operand::new(py, t, args[1])?;
        if a.ndim == 0 && b.ndim == 0 {
            return None;
        }
        let float_kind = match a.weight {
            Weight::Typed if a.kind.is_float() => a.kind,
            Weight::Typed => a.kind.to_float()?,
            _ => Kind::F64,
        };
        if b.kind.is_float() || matches!(b.weight, Weight::Float(_)) {
            return None;
        }
        let (shape, ndim) = broadcast_shape(a.shape(), b.shape()).ok()?;
        let shape = &shape[..ndim];
        let (target, overlaps) = match out {
            Some(out) => {
                let x = valid_out(t, out, float_kind.type_num(), shape)?;
                let ov = (a.kind == float_kind && overlaps_operand(&a, &x, shape))
                    || overlaps_operand(&b, &x, shape);
                (out, ov)
            }
            None => (null_mut(), false),
        };
        let order = if target.is_null() {
            let sa = broadcast_strides(a.shape(), &a.strides[..a.ndim], shape).ok()?;
            let sb = broadcast_strides(b.shape(), &b.strides[..b.ndim], shape).ok()?;
            memory_order(shape, &[&sa[..ndim], &sb[..ndim]])?
        } else {
            0
        };
        a.settle(float_kind)?;
        a.convert(float_kind);
        let b_kind = if b.weight == Weight::Typed {
            b.kind
        } else {
            Kind::I64
        };
        b.settle(b_kind)?;

        if !target.is_null() && overlaps {
            let new = ldexp_call(py, t, args, None)?;
            let done = !new.is_null() && crate::native::copy_into(py, target, new) == 0;
            ffi::Py_XDECREF(new);
            return Some(if done {
                ffi::Py_NewRef(target)
            } else {
                null_mut()
            });
        }
        let target = if target.is_null() {
            let new = new_array(py, t, float_kind.type_num(), shape, order);
            if new.is_null() {
                return Some(new);
            }
            new
        } else {
            ffi::Py_INCREF(target);
            target
        };
        let f = crate::array::of(target);
        let mut out_strides = [0; MAX_NDIM];
        for (i, s) in out_strides[..ndim].iter_mut().enumerate() {
            *s = *f.strides.add(i) / float_kind.size() as isize;
        }
        let sa = a.elements(shape);
        let sb = b.elements(shape);
        PY_UFUNC_API.PyUFunc_clearfperr(py);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        macro_rules! run_ldexp {
            ($flt:ty, $exp:ty, $conv:expr) => {
                raw::binary::<$flt, $exp, $flt>(
                    shape,
                    (a.data().cast(), &sa[..ndim]),
                    (b.data().cast(), &sb[..ndim]),
                    (f.data.cast(), &out_strides[..ndim]),
                    |x, e| <$flt as Float>::ldexp(x, $conv(e)),
                )
            };
        }
        macro_rules! dispatch_exp {
            ($flt:ty) => {
                match b.kind {
                    Kind::Bool => run_ldexp!($flt, RawBool, |e: RawBool| bool::from(e) as i32),
                    Kind::I8 => run_ldexp!($flt, i8, |e: i8| e as i32),
                    Kind::U8 => run_ldexp!($flt, u8, |e: u8| e as i32),
                    Kind::I16 => run_ldexp!($flt, i16, |e: i16| e as i32),
                    Kind::U16 => run_ldexp!($flt, u16, |e: u16| e as i32),
                    Kind::I32 => run_ldexp!($flt, i32, |e: i32| e),
                    Kind::U32 => run_ldexp!($flt, u32, |e: u32| e.min(i32::MAX as u32) as i32),
                    Kind::I64 => run_ldexp!($flt, i64, |e: i64| e
                        .clamp(i32::MIN as i64, i32::MAX as i64)
                        as i32),
                    Kind::U64 => run_ldexp!($flt, u64, |e: u64| e.min(i32::MAX as u64) as i32),
                    Kind::F32 | Kind::F64 => unreachable!(),
                }
            };
        }
        match float_kind {
            Kind::F32 => dispatch_exp!(f32),
            Kind::F64 => dispatch_exp!(f64),
            _ => unreachable!(),
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        let errors = PY_UFUNC_API.PyUFunc_getfperr(py);
        if errors != 0 && (t.report)(c"ldexp".as_ptr(), errors) < 0 {
            ffi::Py_DECREF(target);
            return Some(null_mut());
        }
        Some(target)
    }
}

unsafe fn two_out_by_core(
    py: Python<'_>,
    t: &Types,
    ufunc: *mut PyObject,
    args: &[*mut PyObject],
    outs: Option<[*mut PyObject; 2]>,
) -> Option<*mut PyObject> {
    use crate::bridge::to_python;
    use numers::DType;
    use numers::ufunc::Arg;

    let is_divmod = ufunc == t.divmod;
    let is_frexp = ufunc == t.frexp;
    let is_modf = ufunc == t.modf;
    if !(is_divmod || is_frexp || is_modf) {
        return None;
    }
    let expected = if is_divmod { 2 } else { 1 };
    if args.len() != expected {
        return None;
    }
    unsafe {
        let mut owned: [Option<numers::DynArray>; 2] = [None, None];
        let mut sc: [Option<Arg<'static>>; 2] = [None, None];
        for (i, &obj) in args.iter().enumerate() {
            if ffi::PyLong_CheckExact(obj) != 0 {
                let mut overflow = 0;
                let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
                if overflow != 0 {
                    return None;
                }
                sc[i] = Some(Arg::Int(v));
            } else if ffi::PyFloat_CheckExact(obj) != 0 {
                sc[i] = Some(Arg::Float(ffi::PyFloat_AsDouble(obj)));
            } else {
                owned[i] = Some(usual_dyn(py, obj)?);
            }
        }
        if owned.iter().flatten().all(|a| a.ndim() == 0) {
            return None;
        }
        let out_arrs = match outs {
            Some([o1, o2]) => Some([usual_dyn(py, o1)?, usual_dyn(py, o2)?]),
            None => None,
        };
        let large = owned.iter().flatten().any(|a| a.len() >= DETACH_FROM);
        let (r1, r2) = if is_divmod {
            let a0 = sc[0].unwrap_or_else(|| Arg::Array(owned[0].as_ref().unwrap()));
            let a1 = sc[1].unwrap_or_else(|| Arg::Array(owned[1].as_ref().unwrap()));
            let (run_dt, _) = numers::ufunc::Ufunc::FloorDivide.types(&[a0, a1])?;
            let is_flt = matches!(run_dt, DType::F32 | DType::F64);
            if let Some([o1, o2]) = &out_arrs
                && (!o1.is_writeable()
                    || !o2.is_writeable()
                    || !numers::can_cast(run_dt, o1.dtype(), numers::Casting::SameKind)
                    || !numers::can_cast(run_dt, o2.dtype(), numers::Casting::SameKind))
            {
                return None;
            }
            if is_flt {
                PY_UFUNC_API.PyUFunc_clearfperr(py);
            }
            let run = || numers::ufunc::divmod(&[a0, a1], None);
            let (q, r, failed) = if large { py.detach(run) } else { run() }.ok()?;
            if failed || (is_flt && PY_UFUNC_API.PyUFunc_getfperr(py) != 0) {
                return None;
            }
            if let Some([o1, o2]) = &out_arrs {
                numers::ufunc::assign(o1, &q).ok()?;
                numers::ufunc::assign(o2, &r).ok()?;
            }
            (q, r)
        } else {
            let a0 = owned[0].as_ref()?;
            let pair = out_arrs.as_ref().map(|[o1, o2]| (o1, o2));
            let run = || {
                if is_frexp {
                    numers::ufunc::frexp(a0, pair)
                } else {
                    numers::ufunc::modf(a0, pair)
                }
            };
            if large { py.detach(run) } else { run() }.ok()?
        };
        if let Some([o1, o2]) = outs {
            return Some(
                PyTuple::new(
                    py,
                    [
                        Bound::from_borrowed_ptr(py, o1),
                        Bound::from_borrowed_ptr(py, o2),
                    ],
                )
                .ok()?
                .into_ptr(),
            );
        }
        let p1 = to_python(py, r1, None, false).ok()?;
        let p2 = to_python(py, r2, None, false).ok()?;
        Some(PyTuple::new(py, [p1, p2]).ok()?.into_ptr())
    }
}

/// `divmod(a, b)` in numers' core.
pub(crate) unsafe fn divmod_by_core(
    py: Python<'_>,
    t: &Types,
    a: *mut PyObject,
    b: *mut PyObject,
) -> Option<*mut PyObject> {
    unsafe { two_out_by_core(py, t, t.divmod, &[a, b], None) }
}

/// `matmul(a, b, out=None)` in numers' core.
pub(crate) unsafe fn matmul_by_core(
    py: Python<'_>,
    t: &Types,
    a: *mut PyObject,
    b: *mut PyObject,
    out: Option<*mut PyObject>,
) -> Option<*mut PyObject> {
    use crate::bridge::to_python;
    use numers::DType;
    use numers::ufunc::{Arg, Ufunc};
    const UNDERFLOW: c_int = 4;

    unsafe {
        let a_arr = usual_dyn(py, a)?;
        let b_arr = usual_dyn(py, b)?;
        let out_arr = match out {
            Some(o) => Some(usual_dyn(py, o)?),
            None => None,
        };
        let (dt, _) = Ufunc::Multiply.types(&[Arg::Array(&a_arr), Arg::Array(&b_arr)])?;
        let is_flt = matches!(dt, DType::F32 | DType::F64);
        if let Some(target) = &out_arr
            && (!target.is_writeable()
                || !numers::can_cast(dt, target.dtype(), numers::Casting::SameKind))
        {
            return None;
        }
        if is_flt {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let large = a_arr.len().max(b_arr.len()) >= DETACH_FROM;
        // For float matmul with `out`, compute into temp first so errors leave `out` untouched.
        let run = || {
            numers::ops_dyn::matmul_dyn(
                &a_arr,
                &b_arr,
                if is_flt { None } else { out_arr.as_ref() },
            )
        };
        let res = if large { py.detach(run) } else { run() }.ok()?;
        let errors = if is_flt {
            PY_UFUNC_API.PyUFunc_getfperr(py)
        } else {
            0
        };
        match errors {
            0 => {}
            UNDERFLOW if (t.report)(c"matmul".as_ptr(), errors) == 0 => {}
            UNDERFLOW => return Some(null_mut()),
            _ => return None,
        }
        if is_flt && let Some(target) = &out_arr {
            numers::ufunc::assign(target, &res).ok()?;
        }
        if let Some(o) = out {
            return Some(ffi::Py_NewRef(o));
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

/// 2-output ufuncs: `divmod`, `frexp`, `modf`.
unsafe fn two_out_call(
    py: Python<'_>,
    t: &Types,
    ufunc: *mut PyObject,
    args: &[*mut PyObject],
    outs: Option<[*mut PyObject; 2]>,
) -> Option<*mut PyObject> {
    use numpy::npyffi::NPY_TYPES;
    unsafe {
        if t.native
            && let Some(done) = two_out_by_core(py, t, ufunc, args, outs)
        {
            return Some(done);
        }
        let is_divmod = ufunc == t.divmod;
        let is_frexp = ufunc == t.frexp;
        let is_modf = ufunc == t.modf;
        if !(is_divmod || is_frexp || is_modf) {
            return None;
        }
        let expected_inputs = if is_divmod { 2 } else { 1 };
        if args.len() != expected_inputs {
            return None;
        }
        let mut operands = [
            Operand::new(py, t, args[0])?,
            Operand::new(py, t, args[args.len() - 1])?,
        ];
        let operands = &mut operands[..expected_inputs];
        if operands.iter().all(|x| x.ndim == 0) {
            return None;
        }
        let (kind, type1, type2, out1_kind, out2_kind) = if is_divmod {
            let (k, tn) = common(Op::FloorDivide, operands)?;
            if k == Kind::Bool {
                return None;
            }
            (k, tn, tn, k, k)
        } else {
            let x = &operands[0];
            let k = if x.kind.is_float() {
                x.kind
            } else {
                x.kind.to_float()?
            };
            let tn = k.type_num();
            if is_frexp {
                (k, tn, NPY_TYPES::NPY_INT as c_int, k, Kind::I32)
            } else {
                (k, tn, tn, k, k)
            }
        };
        let (shape, ndim) = if is_divmod {
            broadcast_shape(operands[0].shape(), operands[1].shape()).ok()?
        } else {
            let mut s = [1; MAX_NDIM];
            s[..operands[0].ndim].copy_from_slice(operands[0].shape());
            (s, operands[0].ndim)
        };
        let shape = &shape[..ndim];

        if let Some([o1, o2]) = outs {
            let x1 = valid_out(t, o1, type1, shape)?;
            let x2 = valid_out(t, o2, type2, shape)?;
            let (l1, h1) = x1.extent();
            let (l2, h2) = x2.extent();
            let outs_overlap = l1 < h2 && l2 < h1;
            let ov = is_divmod
                || outs_overlap
                || operands.iter().any(|a| {
                    (a.kind == out1_kind && overlaps_operand(a, &x1, shape))
                        || (a.kind == out2_kind && overlaps_operand(a, &x2, shape))
                });
            if ov {
                let pair = two_out_call(py, t, ufunc, args, None)?;
                if pair.is_null() {
                    return Some(null_mut());
                }
                let ok = crate::native::copy_into(py, o1, ffi::PyTuple_GetItem(pair, 0)) == 0
                    && crate::native::copy_into(py, o2, ffi::PyTuple_GetItem(pair, 1)) == 0;
                ffi::Py_DECREF(pair);
                if !ok {
                    return Some(null_mut());
                }
                return Some(
                    PyTuple::new(
                        py,
                        [
                            Bound::from_borrowed_ptr(py, o1),
                            Bound::from_borrowed_ptr(py, o2),
                        ],
                    )
                    .ok()?
                    .into_ptr(),
                );
            }
        }

        let order = if outs.is_none() {
            let mut strides = [[0; MAX_NDIM]; 2];
            for (s, x) in strides.iter_mut().zip(operands.iter()) {
                *s = broadcast_strides(x.shape(), &x.strides[..x.ndim], shape).ok()?;
            }
            let s_ref = strides.each_ref().map(|s| &s[..ndim]);
            memory_order(shape, &s_ref[..operands.len()])?
        } else {
            0
        };
        for x in operands.iter_mut() {
            x.settle(kind)?;
            x.convert(kind);
        }
        let [t1, t2] = match outs {
            Some([o1, o2]) => {
                ffi::Py_INCREF(o1);
                ffi::Py_INCREF(o2);
                [o1, o2]
            }
            None => {
                let n1 = new_array(py, t, type1, shape, order);
                if n1.is_null() {
                    return Some(null_mut());
                }
                let n2 = new_array(py, t, type2, shape, order);
                if n2.is_null() {
                    ffi::Py_DECREF(n1);
                    return Some(null_mut());
                }
                [n1, n2]
            }
        };
        let f1 = crate::array::of(t1);
        let f2 = crate::array::of(t2);
        let mut so1 = [0; MAX_NDIM];
        let mut so2 = [0; MAX_NDIM];
        for i in 0..ndim {
            so1[i] = *f1.strides.add(i) / out1_kind.size() as isize;
            so2[i] = *f2.strides.add(i) / out2_kind.size() as isize;
        }
        let sa = operands[0].elements(shape);
        let sb = operands[operands.len() - 1].elements(shape);
        if is_divmod && kind.is_float() {
            PY_UFUNC_API.PyUFunc_clearfperr(py);
        }
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        let ok = if is_divmod {
            let failed = AtomicBool::new(false);
            macro_rules! run_divmod {
                ($t:ty) => {
                    raw::binary2::<$t, $t, $t, $t>(
                        shape,
                        (operands[0].data().cast(), &sa[..ndim]),
                        (operands[1].data().cast(), &sb[..ndim]),
                        (f1.data.cast(), &so1[..ndim]),
                        (f2.data.cast(), &so2[..ndim]),
                        |x, y| {
                            if <$t as numers::Number>::division_fails(x, y) {
                                failed.store(true, Ordering::Relaxed);
                            }
                            (
                                <$t as numers::Number>::floor_divide(x, y),
                                <$t as numers::Number>::remainder(x, y),
                            )
                        },
                    )
                };
            }
            match kind {
                Kind::I8 => run_divmod!(i8),
                Kind::U8 => run_divmod!(u8),
                Kind::I16 => run_divmod!(i16),
                Kind::U16 => run_divmod!(u16),
                Kind::I32 => run_divmod!(i32),
                Kind::U32 => run_divmod!(u32),
                Kind::I64 => run_divmod!(i64),
                Kind::U64 => run_divmod!(u64),
                Kind::F32 => run_divmod!(f32),
                Kind::F64 => run_divmod!(f64),
                Kind::Bool => unreachable!(),
            }
            !failed.into_inner()
        } else if is_frexp {
            match kind {
                Kind::F32 => raw::unary2::<f32, f32, i32>(
                    shape,
                    (operands[0].data().cast(), &sa[..ndim]),
                    (f1.data.cast(), &so1[..ndim]),
                    (f2.data.cast(), &so2[..ndim]),
                    Float::frexp,
                ),
                Kind::F64 => raw::unary2::<f64, f64, i32>(
                    shape,
                    (operands[0].data().cast(), &sa[..ndim]),
                    (f1.data.cast(), &so1[..ndim]),
                    (f2.data.cast(), &so2[..ndim]),
                    Float::frexp,
                ),
                _ => unreachable!(),
            }
            true
        } else {
            match kind {
                Kind::F32 => raw::unary2::<f32, f32, f32>(
                    shape,
                    (operands[0].data().cast(), &sa[..ndim]),
                    (f1.data.cast(), &so1[..ndim]),
                    (f2.data.cast(), &so2[..ndim]),
                    Float::modf,
                ),
                Kind::F64 => raw::unary2::<f64, f64, f64>(
                    shape,
                    (operands[0].data().cast(), &sa[..ndim]),
                    (f1.data.cast(), &so1[..ndim]),
                    (f2.data.cast(), &so2[..ndim]),
                    Float::modf,
                ),
                _ => unreachable!(),
            }
            true
        };
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        if !ok || (is_divmod && kind.is_float() && PY_UFUNC_API.PyUFunc_getfperr(py) != 0) {
            ffi::Py_DECREF(t1);
            ffi::Py_DECREF(t2);
            return None;
        }
        Some(
            match PyTuple::new(
                py,
                [Bound::from_owned_ptr(py, t1), Bound::from_owned_ptr(py, t2)],
            ) {
                Ok(tup) => tup.into_ptr(),
                Err(e) => {
                    e.restore(py);
                    null_mut()
                }
            },
        )
    }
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
        // The array in `out=(array,)` or `out=(a, b)`, if that is the only keyword.
        let out_tuple = (count == 1
            && is(ffi::PyTuple_GetItem(names, 0), c"out")
            && ffi::PyTuple_Check(args[nargs]) != 0)
            .then(|| args[nargs]);
        let out = out_tuple
            .filter(|&tup| ffi::PyTuple_Size(tup) == 1)
            .map(|tup| ffi::PyTuple_GetItem(tup, 0));
        let out2 = out_tuple
            .filter(|&tup| ffi::PyTuple_Size(tup) == 2)
            .map(|tup| [ffi::PyTuple_GetItem(tup, 0), ffi::PyTuple_GetItem(tup, 1)]);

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
            let result = result.or_else(|| {
                if op == Op::Conjugate && (count == 0 || out.is_some()) {
                    crate::complex_fn::conj_ufunc(py, t, inputs, out)
                } else {
                    None
                }
            });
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
        if (ufunc == t.clip || ufunc == t.matmul || ufunc == t.ldexp) && is(method, c"__call__") {
            let result = match out {
                _ if count == 0 && ufunc == t.clip => select::clip(py, t, inputs),
                Some(out) if ufunc == t.clip && t.native => {
                    select::clip_into(py, t, inputs, Some(out))
                }
                _ if count == 0 && ufunc == t.ldexp => ldexp_call(py, t, inputs, None),
                Some(out) if ufunc == t.ldexp => ldexp_call(py, t, inputs, Some(out)),
                _ if count == 0 && ufunc == t.matmul && t.native && inputs.len() == 2 => {
                    matmul_by_core(py, t, inputs[0], inputs[1], None)
                }
                Some(out) if ufunc == t.matmul && t.native && inputs.len() == 2 => {
                    matmul_by_core(py, t, inputs[0], inputs[1], Some(out))
                }
                _ if count == 0 => product(py, t, Product::Matmul, inputs),
                Some(out) if ufunc == t.matmul => product_into(py, t, Product::Matmul, inputs, out),
                _ => None,
            };
            if let Some(result) = result {
                return result;
            }
        }
        if (ufunc == t.divmod || ufunc == t.frexp || ufunc == t.modf) && is(method, c"__call__") {
            let result = match out2 {
                _ if count == 0 => two_out_call(py, t, ufunc, inputs, None),
                Some(pair) => two_out_call(py, t, ufunc, inputs, Some(pair)),
                None => None,
            };
            if let Some(result) = result {
                return result;
            }
        }
        if (ufunc == t.vecdot || ufunc == t.matvec || ufunc == t.vecmat)
            && is(method, c"__call__")
            && inputs.len() == 2
        {
            let axis =
                if ufunc == t.vecdot && count == 1 && is(ffi::PyTuple_GetItem(names, 0), c"axis") {
                    Some(args[nargs])
                } else {
                    None
                };
            let result = match (ufunc == t.vecdot, ufunc == t.matvec, out, axis) {
                (true, _, None, Some(ax)) => {
                    vecdot_impl(py, t, inputs[0], inputs[1], ax, null_mut())
                }
                (true, _, _, None) if count == 0 || out.is_some() => vecdot_impl(
                    py,
                    t,
                    inputs[0],
                    inputs[1],
                    null_mut(),
                    out.unwrap_or(null_mut()),
                ),
                (false, true, _, None) if count == 0 || out.is_some() => {
                    matvec_impl(py, t, inputs[0], inputs[1], out.unwrap_or(null_mut()))
                }
                (false, false, _, None) if count == 0 || out.is_some() => {
                    vecmat_impl(py, t, inputs[0], inputs[1], out.unwrap_or(null_mut()))
                }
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
    let t = types(py);
    let ptrs: Vec<_> = args.iter().map(|x| x.as_ptr()).collect();
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        let special = match name {
            "conj" | "conjugate" => {
                if ptrs.len() == 1
                    && let Some(res) = crate::complex_fn::conj_ufunc(
                        py,
                        t,
                        &ptrs,
                        out.as_ref().map(|o| o.as_ptr()),
                    )
                {
                    Some(Some(res))
                } else {
                    None
                }
            }
            "ldexp" => Some(ldexp_call(py, t, &ptrs, out.as_ref().map(|o| o.as_ptr()))),
            "vecdot" if ptrs.len() == 2 => Some(vecdot_impl(
                py,
                t,
                ptrs[0],
                ptrs[1],
                null_mut(),
                out.as_ref().map_or(null_mut(), |o| o.as_ptr()),
            )),
            "matvec" if ptrs.len() == 2 => Some(matvec_impl(
                py,
                t,
                ptrs[0],
                ptrs[1],
                out.as_ref().map_or(null_mut(), |o| o.as_ptr()),
            )),
            "vecmat" if ptrs.len() == 2 => Some(vecmat_impl(
                py,
                t,
                ptrs[0],
                ptrs[1],
                out.as_ref().map_or(null_mut(), |o| o.as_ptr()),
            )),
            "divmod" | "frexp" | "modf" => {
                let ufunc = match name {
                    "divmod" => t.divmod,
                    "frexp" => t.frexp,
                    _ => t.modf,
                };
                let outs = out
                    .as_ref()
                    .and_then(|o| o.cast::<PyTuple>().ok())
                    .filter(|tup| tup.len() == 2)
                    .map(|tup| {
                        [
                            tup.get_item(0).unwrap().as_ptr(),
                            tup.get_item(1).unwrap().as_ptr(),
                        ]
                    });
                if out.is_some() && outs.is_none() {
                    Some(None)
                } else {
                    Some(two_out_call(py, t, ufunc, &ptrs, outs))
                }
            }
            _ => None,
        };
        if let Some(res) = special {
            return match res {
                Some(result) if result.is_null() => Err(PyErr::fetch(py)),
                Some(result) => {
                    ffi::Py_DECREF(result);
                    Ok(true)
                }
                None => Ok(false),
            };
        }
    }
    let op_name = if name == "conj" { "conjugate" } else { name };
    let op = Op::ALL
        .iter()
        .find(|op| op.name().to_bytes() == op_name.as_bytes());
    let op = *op.ok_or_else(|| PyTypeError::new_err("not ported"))?;
    if ptrs.len() != op.inputs() {
        return Err(PyTypeError::new_err("wrong number of arguments"));
    }
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        match call(py, t, op, &ptrs, out.map(|o| o.as_ptr())) {
            Some(result) if result.is_null() => Err(PyErr::fetch(py)),
            Some(result) => {
                ffi::Py_DECREF(result);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

/// For the tests: whether numers' core computes this call on its own arrays ([`by_core`]).
#[pyfunction]
#[pyo3(signature = (name, *args, out = None))]
pub fn _by_core(
    py: Python<'_>,
    name: &str,
    args: &Bound<'_, PyTuple>,
    out: Option<Bound<'_, PyAny>>,
) -> PyResult<bool> {
    let t = types(py);
    let ptrs: Vec<_> = args.iter().map(|x| x.as_ptr()).collect();
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        let special = match name {
            "where" => Some(select::where_by_core(py, &ptrs)),
            "clip" => Some(select::clip_by_core(
                py,
                &ptrs,
                out.as_ref().map(|o| o.as_ptr()),
            )),
            "ldexp" => Some(ldexp_by_core(
                py,
                t,
                &ptrs,
                out.as_ref().map(|o| o.as_ptr()),
            )),
            "matmul" if ptrs.len() == 2 => Some(matmul_by_core(
                py,
                t,
                ptrs[0],
                ptrs[1],
                out.as_ref().map(|o| o.as_ptr()),
            )),
            "divmod" | "frexp" | "modf" => {
                let ufunc = match name {
                    "divmod" => t.divmod,
                    "frexp" => t.frexp,
                    _ => t.modf,
                };
                let outs = out
                    .as_ref()
                    .and_then(|o| o.cast::<PyTuple>().ok())
                    .filter(|tup| tup.len() == 2)
                    .map(|tup| {
                        [
                            tup.get_item(0).unwrap().as_ptr(),
                            tup.get_item(1).unwrap().as_ptr(),
                        ]
                    });
                if out.is_some() && outs.is_none() {
                    Some(None)
                } else {
                    Some(two_out_by_core(py, t, ufunc, &ptrs, outs))
                }
            }
            _ => None,
        };
        if let Some(res) = special {
            return match res {
                Some(result) if result.is_null() => Err(PyErr::fetch(py)),
                Some(result) => {
                    ffi::Py_DECREF(result);
                    Ok(true)
                }
                None => Ok(false),
            };
        }
    }
    let op = Op::ALL
        .iter()
        .find(|op| op.name().to_bytes() == name.as_bytes());
    let op = *op.ok_or_else(|| PyTypeError::new_err("not a ufunc of the core"))?;
    // SAFETY: all are valid objects; a non-null result is a reference we own.
    unsafe {
        match by_core(py, t, op, &ptrs, out.map(|o| o.as_ptr())) {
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
const _: () = assert!(size_of::<c_int>() == size_of::<i32>());
