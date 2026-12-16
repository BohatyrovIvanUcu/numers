//! NumPy's ufuncs on [`DynArray`]s of any numeric type: which loop runs, the type of the result,
//! broadcasting and `out`, all checked.
//!
//! ```
//! use numers::ufunc::{Arg, Ufunc, call};
//! use numers::{DType, DynArray};
//!
//! let a = DynArray::from_vec(vec![1i32, 2, 3], &[3])?;
//! let done = call(Ufunc::Add, &[Arg::Array(&a), Arg::Float(0.5)], None)?;
//! assert_eq!(done.array.dtype(), DType::F64); // a Python float next to integers
//! assert_eq!(done.array.to_vec::<f64>(), Some(vec![1.5, 2.5, 3.5]));
//! # Ok::<(), numers::Error>(())
//! ```

use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::DynArray;
use crate::dtype::DType;
use crate::dtype::{Casting, can_cast, promote_types};
use crate::error::{Error, Result};
use crate::kernels::element::{Bits, Cast, Element, Float, Integer, Number, RawBool};
use crate::kernels::walk::{
    axis_order, binary, binary2, broadcast_shape, broadcast_strides, simd, unary, unary2, walk_par,
};
use crate::layout::MAX_NDIM;
use crate::layout::Order;

/// An input: an array, or a Python number, which takes the type of the arrays next to it (NEP 50).
#[derive(Clone, Copy, Debug)]
pub enum Arg<'a> {
    Array(&'a DynArray),
    Int(i64),
    Float(f64),
}

/// A result, and whether a check failed on the way: integer division by zero or overflow, or a
/// negative integer power. NumPy warns or raises for those, and the values are NumPy's anyway.
#[derive(Debug)]
pub struct Done {
    pub array: DynArray,
    pub failed: bool,
}

/// What a loop gets. Strides count elements.
struct Call<'a> {
    shape: &'a [usize],
    a: (*const u8, &'a [isize]),
    b: (*const u8, &'a [isize]),
    out: (*mut u8, &'a [isize]),
}

/// Returns false if a check failed for some element.
type Loop = unsafe fn(&Call) -> bool;

#[derive(Clone, Copy)]
enum Out {
    Same,
    Bool,
    U8,
}

unsafe fn one<A: Copy, O>(c: &Call, f: impl Fn(A) -> O + Sync) -> bool {
    // SAFETY: [`call`] checked the arrays and made the strides for this shape.
    unsafe {
        unary(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
        )
    };
    true
}

unsafe fn two<A: Copy, O>(c: &Call, f: impl Fn(A, A) -> O + Sync) -> bool {
    // SAFETY: as above.
    unsafe {
        binary(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.b.0.cast(), c.b.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
        )
    };
    true
}

/// A binary loop that notes whether `fails` is true for some element.
unsafe fn checked<A: Copy>(
    c: &Call,
    fails: impl Fn(A, A) -> bool + Sync,
    f: impl Fn(A, A) -> A + Sync,
) -> bool {
    let failed = AtomicBool::new(false);
    // SAFETY: as above.
    unsafe {
        two(c, |a, b| {
            if fails(a, b) {
                failed.store(true, Ordering::Relaxed);
            }
            f(a, b)
        })
    };
    !failed.into_inner()
}

macro_rules! ufuncs {
    ($(
        $trait:ident $of:ident {
            $($op:ident = $name:literal $arity:ident $out:ident $(, $flag:ident)*: $f:expr;)*
        }
    )*) => {
        /// The ufuncs that numers computes, by their NumPy names.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Ufunc { $($($op,)*)* }

        impl Ufunc {
            /// All of them.
            pub const ALL: &[Ufunc] = &[$($(Ufunc::$op,)*)*];

            /// NumPy's name for it.
            pub fn name(self) -> &'static CStr {
                match self { $($(Ufunc::$op => $name,)*)* }
            }

            /// How many inputs it takes.
            pub fn inputs(self) -> usize {
                match self { $($(Ufunc::$op => ufuncs!(@inputs $arity),)*)* }
            }

            /// Integers are converted to floats first.
            pub fn wants_float(self) -> bool {
                match self { $($(Ufunc::$op => ufuncs!(@has float $($flag)*),)*)* }
            }

            /// NumPy reports the floating point errors of this one, as `numpy.errstate` says.
            pub fn reports(self) -> bool {
                match self { $($(Ufunc::$op => ufuncs!(@has reports $($flag)*),)*)* }
            }
        }

        $(fn $of<T: $trait>(op: Ufunc) -> Option<(Loop, Out)> {
            Some(match op {
                $(Ufunc::$op => (ufuncs!(@loop $arity $f), Out::$out),)*
                _ => return None,
            })
        })*
    };
    (@inputs one) => { 1 };
    (@inputs $two:ident) => { 2 };
    (@loop one $f:expr) => { |c| unsafe { one::<T, _>(c, $f) } };
    (@loop two $f:expr) => { |c| unsafe { two::<T, _>(c, $f) } };
    (@loop division $f:expr) => { |c| unsafe { checked::<T>(c, T::division_fails, $f) } };
    (@loop fmod $f:expr) => { |c| unsafe { checked::<T>(c, T::fmod_fails, $f) } };
    (@loop power $f:expr) => { |c| unsafe { checked::<T>(c, |_, b| T::power_fails(b), $f) } };
    (@has $flag:ident) => { false };
    (@has float float $($rest:ident)*) => { true };
    (@has reports reports $($rest:ident)*) => { true };
    (@has $flag:ident $other:ident $($rest:ident)*) => { ufuncs!(@has $flag $($rest)*) };
}

ufuncs! {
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

/// Evaluates `$body` with `$t` as the Rust type of `$dtype`, one of the real types.
macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr, $else:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => $else,
        }
    };
}

impl Ufunc {
    /// Whether it compares its inputs.
    pub fn compares(self) -> bool {
        use Ufunc::*;
        matches!(
            self,
            Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual
        )
    }

    fn find(self, dtype: DType) -> Option<(Loop, Out)> {
        macro_rules! any {
            ($t:ty: $($f:ident)*) => { None$(.or_else(|| $f::<$t>(self)))* };
        }
        match dtype {
            DType::Bool => any!(RawBool: element bits),
            DType::I8 => any!(i8: element number bits integer),
            DType::U8 => any!(u8: element number bits integer),
            DType::I16 => any!(i16: element number bits integer),
            DType::U16 => any!(u16: element number bits integer),
            DType::I32 => any!(i32: element number bits integer),
            DType::U32 => any!(u32: element number bits integer),
            DType::I64 => any!(i64: element number bits integer),
            DType::U64 => any!(u64: element number bits integer),
            DType::F32 => any!(f32: element number float),
            DType::F64 => any!(f64: element number float),
            _ => None,
        }
    }

    /// The type the loop runs in and the type of the result, for inputs of these types, or
    /// `None` where numers has no loop or NumPy has rules of its own.
    pub fn types(self, args: &[Arg]) -> Option<(DType, DType)> {
        let common = common(self, args)?;
        let typed = || {
            args.iter().filter_map(|a| match a {
                Arg::Array(a) => Some(a.dtype()),
                _ => None,
            })
        };
        let run = if self == Ufunc::FloatPower {
            DType::F64 // float_power always works in float64
        } else if !self.wants_float() || is_float(common) {
            common
        } else if self == Ufunc::Divide {
            DType::F64
        } else {
            // Each integer type has its own float: uint16 and int16 give float32.
            typed().filter_map(to_float).max_by_key(|d| rank(*d))?
        };
        let (_, out) = self.find(run)?;
        Some((
            run,
            match out {
                Out::Same => run,
                Out::Bool => DType::Bool,
                Out::U8 => DType::U8,
            },
        ))
    }
}

/// The order of the real types in NumPy's promotion: narrower and unsigned first.
fn rank(d: DType) -> u8 {
    match d {
        DType::Bool => 0,
        DType::U8 => 1,
        DType::I8 => 2,
        DType::U16 => 3,
        DType::I16 => 4,
        DType::U32 => 5,
        DType::I32 => 6,
        DType::U64 => 7,
        DType::I64 => 8,
        DType::F32 => 9,
        DType::F64 => 10,
        _ => u8::MAX,
    }
}

pub(crate) fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

/// The float in which NumPy computes `sqrt` and the like. `None` stands for `float16`.
pub(crate) fn to_float(d: DType) -> Option<DType> {
    match d {
        DType::Bool | DType::I8 | DType::U8 => None,
        DType::I16 | DType::U16 | DType::F32 => Some(DType::F32),
        _ => Some(DType::F64),
    }
}

/// The common type of the inputs. `None` without an array, for types numers has no loops for,
/// and where NumPy has rules of its own.
pub(crate) fn common(op: Ufunc, args: &[Arg]) -> Option<DType> {
    let mut typed = [DType::Bool; 3];
    let mut n_typed = 0usize;
    for a in args {
        if let Arg::Array(a) = a {
            let d = a.dtype();
            if rank(d) == u8::MAX || n_typed == 3 {
                return None;
            }
            typed[n_typed] = d;
            n_typed += 1;
        }
    }
    if n_typed == 0 {
        return None;
    }
    let typed = &typed[..n_typed];
    let mut dtype = typed[0];
    // Next to a float, each integer becomes a float on its own: uint16, int8 and float32 give
    // float32, although uint16 and int8 alone give int32.
    let floats = typed.iter().any(|&d| is_float(d));
    for &x in &typed[1..] {
        if x == dtype {
            continue;
        }
        let both = if floats {
            let f = |d| to_float(d).unwrap_or(DType::F32);
            if rank(f(dtype)) >= rank(f(x)) {
                f(dtype)
            } else {
                f(x)
            }
        } else {
            promote_types(dtype, x).ok()?
        };
        // NumPy compares int64 and uint64 without rounding them to floats.
        if op.compares() && is_float(both) && !is_float(dtype) && !is_float(x) {
            return None;
        }
        dtype = both;
    }
    for a in args {
        dtype = match a {
            Arg::Float(_) if !is_float(dtype) => DType::F64,
            Arg::Int(_) if dtype == DType::Bool => DType::I64,
            _ => continue,
        };
    }
    Some(dtype)
}

/// Writes a Python number into `slot` as `dtype`. An error if an `int` does not fit, as NumPy's
/// `OverflowError`.
pub(crate) fn write_scalar(arg: Arg, dtype: DType, slot: &mut u64) -> Result<()> {
    let ptr = (slot as *mut u64).cast::<u8>();
    match arg {
        Arg::Array(_) => Err(Error::InvalidValue),
        Arg::Float(x) => with_real!(dtype, T => {
            // SAFETY: `slot` is 8-byte aligned and at least as wide as every real `T`.
            unsafe { ptr.cast::<T>().write(Cast::<T>::cast(x)) };
            Ok(())
        }, Err(Error::InvalidValue)),
        Arg::Int(x) => with_real!(dtype, T => {
            let v: T = Cast::<T>::cast(x);
            // NumPy refuses Python ints that its type cannot hold; floats hold them roughly.
            let unsigned = matches!(dtype, DType::U8 | DType::U16 | DType::U32 | DType::U64);
            if !is_float(dtype) && (Cast::<i64>::cast(v) != x || (unsigned && x < 0)) {
                return Err(Error::InvalidValue);
            }
            // SAFETY: `slot` is 8-byte aligned and at least as wide as every real `T`.
            unsafe { ptr.cast::<T>().write(v) };
            Ok(())
        }, Err(Error::InvalidValue)),
    }
}

/// Casts `len` elements of `src` (with element stride `step`) from `from` to `to` into `dst`.
///
/// # Safety
/// `src` must be valid for `len` elements separated by `step`; `dst` must be writable for `len`
/// contiguous elements of `to`.
unsafe fn cast_1d(from: DType, to: DType, src: *const u8, step: isize, dst: *mut u8, len: usize) {
    with_real!(to, O => with_real!(from, I => {
        let src = src.cast::<I>();
        let dst = dst.cast::<O>();
        simd(#[inline(always)] || unsafe {
            if step == 1 {
                for i in 0..len {
                    dst.add(i).write(Cast::<O>::cast(*src.add(i)));
                }
            } else if step == 0 {
                let v: O = Cast::<O>::cast(*src);
                for i in 0..len {
                    dst.add(i).write(v);
                }
            } else {
                for i in 0..len as isize {
                    dst.offset(i).write(Cast::<O>::cast(*src.offset(i * step)));
                }
            }
        });
    }, ()), ());
}

impl DynArray {
    /// The elements as `dtype`, copied with the rules of `as` (`numpy.astype` with
    /// `casting="unsafe"`). The same array if it has that type already.
    pub fn astype(&self, dtype: DType) -> Result<DynArray> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let out = DynArray::zeros(dtype, self.shape(), Order::C)?;
        assign(&out, self)?;
        Ok(out)
    }
}

/// Copies `src` into `dst`, of the same shape, casting each element with the rules of `as`.
pub fn assign(dst: &DynArray, src: &DynArray) -> Result<()> {
    if dst.shape() != src.shape() {
        return Err(Error::ShapeMismatch);
    }
    if !dst.is_writeable() {
        return Err(Error::InvalidValue);
    }
    let n = dst.ndim();
    let (sd, ss) = (dst.element_strides(), src.element_strides());
    with_real!(dst.dtype(), O => with_real!(src.dtype(), I => {
        // SAFETY: both arrays were checked when made; `dst` is writeable and does not overlap
        // `src` in another order (callers copy overlapping ones first).
        unsafe {
            unary(
                dst.shape(),
                (src.as_ptr().cast_const().cast::<I>(), &ss[..n]),
                (dst.as_ptr().cast::<O>(), &sd[..n]),
                |x: I| -> O { Cast::<O>::cast(x) },
            )
        };
        Ok(())
    }, Err(Error::InvalidValue)), Err(Error::InvalidValue))
}

/// Whether `a` and `b` are the same elements in the same order: in-place is safe then.
pub(crate) fn same(a: &DynArray, b: &DynArray) -> bool {
    a.as_ptr() == b.as_ptr() && a.shape() == b.shape() && a.strides() == b.strides()
}

/// Whether `a` and `b` are on the same storage, so they may overlap.
pub(crate) fn shares(a: &DynArray, b: &DynArray) -> bool {
    std::sync::Arc::ptr_eq(a.storage(), b.storage())
}

/// Allocates a new array of `dtype` and `shape`, laid out in NumPy's "K" order from `strides`.
pub(crate) fn alloc_k_order(
    dtype: DType,
    shape: &[usize],
    strides: &[&[isize]],
) -> Result<DynArray> {
    let ndim = shape.len();
    let order = axis_order(ndim, strides);
    let order = &order[..ndim];
    let mut laid = [0usize; MAX_NDIM];
    let mut back = [0; MAX_NDIM];
    for (i, &a) in order.iter().enumerate() {
        laid[i] = shape[a];
        back[a] = i;
    }
    DynArray::zeros(dtype, &laid[..ndim], Order::C)?.permute(&back[..ndim])
}

/// `op(*args)`, into `out` if it is given, as NumPy's ufunc call.
///
/// Errors: shapes that do not broadcast, an `out` of another shape, a read-only `out`, or one
/// that the result cannot be cast to with `casting="same_kind"`, Python ints out of range, and
/// [`Error::InvalidValue`] for types numers has no loop for (see [`Ufunc::types`]).
pub fn call(op: Ufunc, args: &[Arg], out: Option<&DynArray>) -> Result<Done> {
    if args.len() != op.inputs() {
        return Err(Error::InvalidValue);
    }
    let (run, result) = op.types(args).ok_or(Error::InvalidValue)?;
    let (f, _) = op.find(run).ok_or(Error::InvalidValue)?;

    let mut scalars = [0u64; 2];
    let mut ptrs = [std::ptr::null::<u8>(); 2];
    let mut src_dtypes = [run; 2];
    let mut arg_shapes: [&[usize]; 2] = [&[], &[]];
    let mut raw_strides = [[0isize; MAX_NDIM]; 2];
    let mut needs_cast = [false; 2];

    for i in 0..args.len() {
        match args[i] {
            Arg::Array(a) => {
                ptrs[i] = a.as_ptr().cast_const();
                src_dtypes[i] = a.dtype();
                arg_shapes[i] = a.shape();
                raw_strides[i] = a.element_strides_buf();
                needs_cast[i] = a.dtype() != run;
            }
            other => {
                write_scalar(other, run, &mut scalars[i])?;
                ptrs[i] = (&raw const scalars[i]).cast();
            }
        }
    }

    let last = args.len() - 1;
    let (shape, ndim) = broadcast_shape(arg_shapes[0], arg_shapes[last])?;
    let shape = &shape[..ndim];
    let mut strides = [[0isize; MAX_NDIM]; 2];
    for i in 0..args.len() {
        strides[i] =
            broadcast_strides(arg_shapes[i], &raw_strides[i][..arg_shapes[i].len()], shape)?;
    }

    let target = if let Some(out) = out {
        if out.shape() != shape {
            return Err(Error::ShapeMismatch);
        }
        if !out.is_writeable() || !can_cast(result, out.dtype(), Casting::SameKind) {
            return Err(Error::InvalidValue);
        }
        // Straight into `out` if it has the type and overlaps no input (or is identical to it
        // with the same dtype).
        let direct = out.dtype() == result
            && args.iter().all(|a| match a {
                Arg::Array(x) => !shares(x, out) || (x.dtype() == run && same(x, out)),
                _ => true,
            });
        if !direct {
            let done = call(op, args, None)?;
            assign(out, &done.array)?;
            return Ok(Done {
                array: out.clone(),
                failed: done.failed,
            });
        }
        out.clone()
    } else {
        // A new array, laid out as the arrays given are (NumPy's "K" order).
        alloc_k_order(
            result,
            shape,
            &strides.each_ref().map(|s| &s[..ndim])[..args.len()],
        )?
    };

    let so = target.element_strides();
    let ok = if !needs_cast[0] && !needs_cast[last] {
        let c = Call {
            shape,
            a: (ptrs[0], &strides[0][..ndim]),
            b: (ptrs[last], &strides[last][..ndim]),
            out: (target.as_ptr(), &so[..ndim]),
        };
        // SAFETY: the inputs have `run`'s type and `target` the result's; the strides fit `shape`.
        unsafe { f(&c) }
    } else {
        // Convert inputs in L1-sized chunks instead of allocating full converted arrays.
        const CHUNK: usize = 1024;
        let out_size = result.size() as isize;
        let in_size = run.size() as isize;
        let ok = AtomicBool::new(true);
        if args.len() == 1 {
            // SAFETY: `target` is non-overlapping (or identical with same dtype, excluded above).
            unsafe {
                walk_par(
                    shape,
                    [&so[..ndim], &strides[0][..ndim]],
                    |at, len, step| {
                        let mut buf = [0u64; CHUNK];
                        let buf_ptr = buf.as_mut_ptr().cast::<u8>();
                        let mut done = 0usize;
                        while done < len {
                            let n = (len - done).min(CHUNK);
                            let a_ptr = ptrs[0].offset(
                                (at[1] + done as isize * step[1]) * src_dtypes[0].size() as isize,
                            );
                            let o_ptr = target
                                .as_ptr()
                                .offset((at[0] + done as isize * step[0]) * out_size);
                            cast_1d(src_dtypes[0], run, a_ptr, step[1], buf_ptr, n);
                            let c = Call {
                                shape: &[n],
                                a: (buf_ptr, &[1]),
                                b: (buf_ptr, &[1]),
                                out: (o_ptr, &[step[0]]),
                            };
                            if !f(&c) {
                                ok.store(false, Ordering::Relaxed);
                            }
                            done += n;
                        }
                    },
                );
            }
        } else {
            // SAFETY: `target` does not alias any input needing cast (`direct` checked above).
            unsafe {
                walk_par(
                    shape,
                    [&so[..ndim], &strides[0][..ndim], &strides[1][..ndim]],
                    |at, len, step| {
                        let mut buf_a = [0u64; CHUNK];
                        let mut buf_b = [0u64; CHUNK];
                        let pa_buf = buf_a.as_mut_ptr().cast::<u8>();
                        let pb_buf = buf_b.as_mut_ptr().cast::<u8>();
                        if needs_cast[0] && step[1] == 0 {
                            let a_ptr = ptrs[0].offset(at[1] * src_dtypes[0].size() as isize);
                            cast_1d(src_dtypes[0], run, a_ptr, 0, pa_buf, 1);
                        }
                        if needs_cast[1] && step[2] == 0 {
                            let b_ptr = ptrs[1].offset(at[2] * src_dtypes[1].size() as isize);
                            cast_1d(src_dtypes[1], run, b_ptr, 0, pb_buf, 1);
                        }
                        let mut done = 0usize;
                        while done < len {
                            let n = (len - done).min(CHUNK);
                            let (a_ptr, sa) = if !needs_cast[0] {
                                (
                                    ptrs[0].offset((at[1] + done as isize * step[1]) * in_size),
                                    step[1],
                                )
                            } else if step[1] == 0 {
                                (pa_buf.cast_const(), 0)
                            } else {
                                let src = ptrs[0].offset(
                                    (at[1] + done as isize * step[1])
                                        * src_dtypes[0].size() as isize,
                                );
                                cast_1d(src_dtypes[0], run, src, step[1], pa_buf, n);
                                (pa_buf.cast_const(), 1)
                            };
                            let (b_ptr, sb) = if !needs_cast[1] {
                                (
                                    ptrs[1].offset((at[2] + done as isize * step[2]) * in_size),
                                    step[2],
                                )
                            } else if step[2] == 0 {
                                (pb_buf.cast_const(), 0)
                            } else {
                                let src = ptrs[1].offset(
                                    (at[2] + done as isize * step[2])
                                        * src_dtypes[1].size() as isize,
                                );
                                cast_1d(src_dtypes[1], run, src, step[2], pb_buf, n);
                                (pb_buf.cast_const(), 1)
                            };
                            let o_ptr = target
                                .as_ptr()
                                .offset((at[0] + done as isize * step[0]) * out_size);
                            let c = Call {
                                shape: &[n],
                                a: (a_ptr, &[sa]),
                                b: (b_ptr, &[sb]),
                                out: (o_ptr, &[step[0]]),
                            };
                            if !f(&c) {
                                ok.store(false, Ordering::Relaxed);
                            }
                            done += n;
                        }
                    },
                );
            }
        }
        ok.into_inner()
    };

    Ok(Done {
        array: target,
        failed: !ok,
    })
}

fn arg_shape_strides(
    arg: Arg<'_>,
    scalar_slot: &mut u64,
    dtype: DType,
) -> Result<(*const u8, [usize; MAX_NDIM], usize, [isize; MAX_NDIM])> {
    match arg {
        Arg::Array(a) => {
            let mut s = [1; MAX_NDIM];
            s[..a.ndim()].copy_from_slice(a.shape());
            Ok((
                a.as_ptr().cast_const(),
                s,
                a.ndim(),
                a.element_strides_buf(),
            ))
        }
        other => {
            write_scalar(other, dtype, scalar_slot)?;
            Ok((
                (scalar_slot as *const u64).cast(),
                [1; MAX_NDIM],
                0,
                [0; MAX_NDIM],
            ))
        }
    }
}

fn check_single_out(out: &DynArray, shape: &[usize], result_dtype: DType) -> Result<()> {
    if out.shape() != shape {
        return Err(Error::ShapeMismatch);
    }
    if !out.is_writeable() || !can_cast(result_dtype, out.dtype(), Casting::SameKind) {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

/// `numpy.ldexp(x1, x2)`: `x1 * 2**x2`, into `out` if given.
pub fn ldexp(args: &[Arg], out: Option<&DynArray>) -> Result<DynArray> {
    if args.len() != 2 {
        return Err(Error::InvalidValue);
    }
    let float_dtype = match args[0] {
        Arg::Array(a) => {
            let d = a.dtype();
            if rank(d) == u8::MAX {
                return Err(Error::InvalidValue);
            }
            if is_float(d) {
                d
            } else {
                to_float(d).ok_or(Error::InvalidValue)?
            }
        }
        Arg::Int(_) | Arg::Float(_) => match args[1] {
            Arg::Array(_) => DType::F64,
            _ => return Err(Error::InvalidValue),
        },
    };
    let exp_dtype = match args[1] {
        Arg::Array(b) => {
            let d = b.dtype();
            if rank(d) == u8::MAX || is_float(d) {
                return Err(Error::InvalidValue);
            }
            d
        }
        Arg::Int(v) => {
            if i32::try_from(v).is_err() {
                return Err(Error::InvalidValue);
            }
            DType::I32
        }
        Arg::Float(_) => return Err(Error::InvalidValue),
    };

    let mut sa_raw = [0isize; MAX_NDIM];
    let mut sb_raw = [0isize; MAX_NDIM];
    let (a_shape, a_ndim) = match args[0] {
        Arg::Array(a) => {
            sa_raw = a.element_strides_buf();
            (a.shape(), a.ndim())
        }
        _ => (&[][..], 0),
    };
    let (b_shape, b_ndim) = match args[1] {
        Arg::Array(b) => {
            sb_raw = b.element_strides_buf();
            (b.shape(), b.ndim())
        }
        _ => (&[][..], 0),
    };
    let (shape_buf, ndim) = broadcast_shape(a_shape, b_shape)?;
    let shape = &shape_buf[..ndim];
    let sa = broadcast_strides(a_shape, &sa_raw[..a_ndim], shape)?;
    let sb = broadcast_strides(b_shape, &sb_raw[..b_ndim], shape)?;

    if let Some(out) = out {
        check_single_out(out, shape, float_dtype)?;
        let direct = out.dtype() == float_dtype
            && match args[0] {
                Arg::Array(a) => !shares(a, out) || (a.dtype() == float_dtype && same(a, out)),
                _ => true,
            }
            && match args[1] {
                Arg::Array(b) => !shares(b, out),
                _ => true,
            };
        if !direct {
            let tmp = ldexp(args, None)?;
            assign(out, &tmp)?;
            return Ok(out.clone());
        }
    }

    let target = match out {
        Some(out) => out.clone(),
        None => alloc_k_order(float_dtype, shape, &[&sa[..ndim], &sb[..ndim]])?,
    };

    let mut slot_a = 0u64;
    let mut slot_b = 0u64;
    let owned_a;
    let (ptr_a, sa) = match args[0] {
        Arg::Array(a) => {
            owned_a = a.astype(float_dtype)?;
            (
                owned_a.as_ptr().cast_const(),
                broadcast_strides(
                    owned_a.shape(),
                    &owned_a.element_strides()[..owned_a.ndim()],
                    shape,
                )?,
            )
        }
        other => {
            write_scalar(other, float_dtype, &mut slot_a)?;
            ((&raw const slot_a).cast(), [0; MAX_NDIM])
        }
    };
    let ptr_b = match args[1] {
        Arg::Array(b) => b.as_ptr().cast_const(),
        Arg::Int(v) => {
            unsafe { (&raw mut slot_b).cast::<i32>().write(v as i32) };
            (&raw const slot_b).cast()
        }
        Arg::Float(_) => unreachable!(),
    };
    let so = target.element_strides();
    macro_rules! run_ldexp {
        ($flt:ty, $exp:ty, $conv:expr) => {
            // SAFETY: `ptr_a` holds `$flt` and `ptr_b` holds `$exp`; `target` holds `$flt`;
            // strides fit `shape` and do not alias incompatibly.
            unsafe {
                binary::<$flt, $exp, $flt>(
                    shape,
                    (ptr_a.cast(), &sa[..ndim]),
                    (ptr_b.cast(), &sb[..ndim]),
                    (target.as_ptr().cast(), &so[..ndim]),
                    |x, e| <$flt as Float>::ldexp(x, $conv(e)),
                )
            }
        };
    }
    macro_rules! dispatch_exp {
        ($flt:ty) => {
            match exp_dtype {
                DType::Bool => run_ldexp!($flt, RawBool, |e: RawBool| bool::from(e) as i32),
                DType::I8 => run_ldexp!($flt, i8, |e: i8| e as i32),
                DType::U8 => run_ldexp!($flt, u8, |e: u8| e as i32),
                DType::I16 => run_ldexp!($flt, i16, |e: i16| e as i32),
                DType::U16 => run_ldexp!($flt, u16, |e: u16| e as i32),
                DType::I32 => run_ldexp!($flt, i32, |e: i32| e),
                DType::U32 => run_ldexp!($flt, u32, |e: u32| e.min(i32::MAX as u32) as i32),
                DType::I64 => {
                    run_ldexp!(
                        $flt,
                        i64,
                        |e: i64| e.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    )
                }
                DType::U64 => run_ldexp!($flt, u64, |e: u64| e.min(i32::MAX as u64) as i32),
                _ => unreachable!(),
            }
        };
    }
    match float_dtype {
        DType::F32 => dispatch_exp!(f32),
        DType::F64 => dispatch_exp!(f64),
        _ => unreachable!(),
    }
    Ok(target)
}

/// `numpy.divmod(a, b)`: `(floor_divide(a, b), remainder(a, b))`, and whether division failed.
pub fn divmod(
    args: &[Arg],
    out: Option<(&DynArray, &DynArray)>,
) -> Result<(DynArray, DynArray, bool)> {
    if args.len() != 2 {
        return Err(Error::InvalidValue);
    }
    let (run, _) = Ufunc::FloorDivide.types(args).ok_or(Error::InvalidValue)?;
    if run == DType::Bool {
        return Err(Error::InvalidValue);
    }
    let mut slot_a = 0u64;
    let mut slot_b = 0u64;
    let owned_a;
    let owned_b;
    let a = match args[0] {
        Arg::Array(a) => {
            owned_a = a.astype(run)?;
            Arg::Array(&owned_a)
        }
        other => other,
    };
    let b = match args[1] {
        Arg::Array(b) => {
            owned_b = b.astype(run)?;
            Arg::Array(&owned_b)
        }
        other => other,
    };
    let (pa, sa_buf, na, sa_raw) = arg_shape_strides(a, &mut slot_a, run)?;
    let (pb, sb_buf, nb, sb_raw) = arg_shape_strides(b, &mut slot_b, run)?;
    // Use original input strides for output "K" order.
    let orig_sa = match args[0] {
        Arg::Array(x) => x.element_strides_buf(),
        _ => [0; MAX_NDIM],
    };
    let orig_sb = match args[1] {
        Arg::Array(x) => x.element_strides_buf(),
        _ => [0; MAX_NDIM],
    };
    let (shape_buf, ndim) = broadcast_shape(&sa_buf[..na], &sb_buf[..nb])?;
    let shape = &shape_buf[..ndim];
    let sa = broadcast_strides(&sa_buf[..na], &sa_raw[..na], shape)?;
    let sb = broadcast_strides(&sb_buf[..nb], &sb_raw[..nb], shape)?;
    let k_sa = broadcast_strides(&sa_buf[..na], &orig_sa[..na], shape)?;
    let k_sb = broadcast_strides(&sb_buf[..nb], &orig_sb[..nb], shape)?;

    if let Some((o1, o2)) = out {
        check_single_out(o1, shape, run)?;
        check_single_out(o2, shape, run)?;
    }
    let q = alloc_k_order(run, shape, &[&k_sa[..ndim], &k_sb[..ndim]])?;
    let r = alloc_k_order(run, shape, &[&k_sa[..ndim], &k_sb[..ndim]])?;
    let sq = q.element_strides();
    let sr = r.element_strides();
    let failed = AtomicBool::new(false);
    macro_rules! run_divmod {
        ($t:ty) => {
            // SAFETY: `pa`/`pb` hold `$t`; `q`/`r` are fresh arrays of `$t`; strides fit `shape`.
            unsafe {
                binary2::<$t, $t, $t, $t>(
                    shape,
                    (pa.cast(), &sa[..ndim]),
                    (pb.cast(), &sb[..ndim]),
                    (q.as_ptr().cast(), &sq[..ndim]),
                    (r.as_ptr().cast(), &sr[..ndim]),
                    |x, y| {
                        if <$t as Number>::division_fails(x, y) {
                            failed.store(true, Ordering::Relaxed);
                        }
                        (
                            <$t as Number>::floor_divide(x, y),
                            <$t as Number>::remainder(x, y),
                        )
                    },
                )
            }
        };
    }
    match run {
        DType::I8 => run_divmod!(i8),
        DType::U8 => run_divmod!(u8),
        DType::I16 => run_divmod!(i16),
        DType::U16 => run_divmod!(u16),
        DType::I32 => run_divmod!(i32),
        DType::U32 => run_divmod!(u32),
        DType::I64 => run_divmod!(i64),
        DType::U64 => run_divmod!(u64),
        DType::F32 => run_divmod!(f32),
        DType::F64 => run_divmod!(f64),
        _ => unreachable!(),
    }
    let failed = failed.into_inner();
    if let Some((o1, o2)) = out
        && !failed
    {
        assign(o1, &q)?;
        assign(o2, &r)?;
        return Ok((o1.clone(), o2.clone(), false));
    }
    Ok((q, r, failed))
}

/// `numpy.frexp(a)`: `(mantissa, exponent)` where `a = mantissa * 2**exponent`.
pub fn frexp(a: &DynArray, out: Option<(&DynArray, &DynArray)>) -> Result<(DynArray, DynArray)> {
    two_out_unary(a, out, true)
}

/// `numpy.modf(a)`: `(fractional, integral)` parts of `a`.
pub fn modf(a: &DynArray, out: Option<(&DynArray, &DynArray)>) -> Result<(DynArray, DynArray)> {
    two_out_unary(a, out, false)
}

fn two_out_unary(
    a: &DynArray,
    out: Option<(&DynArray, &DynArray)>,
    is_frexp: bool,
) -> Result<(DynArray, DynArray)> {
    let d = a.dtype();
    if rank(d) == u8::MAX {
        return Err(Error::InvalidValue);
    }
    let float_dtype = if is_float(d) {
        d
    } else {
        to_float(d).ok_or(Error::InvalidValue)?
    };
    let dtype2 = if is_frexp { DType::I32 } else { float_dtype };
    let shape = a.shape();
    let ndim = a.ndim();

    if let Some((o1, o2)) = out {
        check_single_out(o1, shape, float_dtype)?;
        check_single_out(o2, shape, dtype2)?;
        let direct = o1.dtype() == float_dtype
            && o2.dtype() == dtype2
            && !shares(o1, o2)
            && (!shares(a, o1) || (a.dtype() == float_dtype && same(a, o1)))
            && !shares(a, o2);
        if !direct {
            let (r1, r2) = two_out_unary(a, None, is_frexp)?;
            assign(o1, &r1)?;
            assign(o2, &r2)?;
            return Ok((o1.clone(), o2.clone()));
        }
    }

    let orig_sa = a.element_strides();
    let (r1, r2) = match out {
        Some((o1, o2)) => (o1.clone(), o2.clone()),
        None => (
            alloc_k_order(float_dtype, shape, &[&orig_sa[..ndim]])?,
            alloc_k_order(dtype2, shape, &[&orig_sa[..ndim]])?,
        ),
    };
    let src = a.astype(float_dtype)?;
    let sa = src.element_strides();
    let s1 = r1.element_strides();
    let s2 = r2.element_strides();
    // SAFETY: `src` holds `float_dtype`; `r1` holds `float_dtype`, `r2` holds `I32`/`float_dtype`;
    // all strides fit `shape` and do not alias incompatibly.
    unsafe {
        match (is_frexp, float_dtype) {
            (true, DType::F32) => unary2::<f32, f32, i32>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::frexp,
            ),
            (true, DType::F64) => unary2::<f64, f64, i32>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::frexp,
            ),
            (false, DType::F32) => unary2::<f32, f32, f32>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::modf,
            ),
            (false, DType::F64) => unary2::<f64, f64, f64>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::modf,
            ),
            _ => unreachable!(),
        }
    }
    Ok((r1, r2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn types_follow_numpy() {
        let i16a = arr(vec![1i16, 4], &[2]);
        let u8a = arr(vec![1u8, 4], &[2]);
        let f32a = arr(vec![1f32, 4.0], &[2]);
        let b = arr(vec![RawBool(1), RawBool(0)], &[2]);
        let t = |op: Ufunc, args: &[Arg]| op.types(args);
        assert_eq!(
            t(Ufunc::Sqrt, &[Arg::Array(&i16a)]),
            Some((DType::F32, DType::F32))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&i16a), Arg::Array(&u8a)]),
            Some((DType::I16, DType::I16))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&u8a), Arg::Int(300)]),
            Some((DType::U8, DType::U8))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&i16a), Arg::Float(0.5)]),
            Some((DType::F64, DType::F64))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&f32a), Arg::Float(0.5)]),
            Some((DType::F32, DType::F32))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&b), Arg::Int(1)]),
            Some((DType::I64, DType::I64))
        );
        assert_eq!(
            t(Ufunc::Less, &[Arg::Array(&i16a), Arg::Array(&f32a)]),
            Some((DType::F32, DType::Bool))
        );
        assert_eq!(
            t(Ufunc::Divide, &[Arg::Array(&i16a), Arg::Array(&i16a)]),
            Some((DType::F64, DType::F64))
        );
        assert_eq!(t(Ufunc::Sqrt, &[Arg::Array(&u8a)]), None); // float16
        assert_eq!(
            t(Ufunc::FloatPower, &[Arg::Array(&f32a), Arg::Array(&f32a)]),
            Some((DType::F64, DType::F64))
        );
    }

    #[test]
    fn computes_broadcasts_and_writes_out() {
        let a = arr(vec![1i32, 2, 3, 4, 5, 6], &[2, 3]);
        let b = arr(vec![10i64, 20, 30], &[3]);
        let done = call(Ufunc::Add, &[Arg::Array(&a), Arg::Array(&b)], None).unwrap();
        assert!(!done.failed);
        assert_eq!(done.array.dtype(), DType::I64);
        assert_eq!(
            done.array.to_vec::<i64>(),
            Some(vec![11, 22, 33, 14, 25, 36])
        );

        // In place: a += 1.
        call(Ufunc::Add, &[Arg::Array(&a), Arg::Int(1)], Some(&a)).unwrap();
        assert_eq!(a.to_vec::<i32>(), Some(vec![2, 3, 4, 5, 6, 7]));

        // Into a wider type, and refusing a narrower kind.
        let f = DynArray::zeros(DType::F64, &[2, 3], Order::C).unwrap();
        call(Ufunc::Multiply, &[Arg::Array(&a), Arg::Int(2)], Some(&f)).unwrap();
        assert_eq!(
            f.to_vec::<f64>(),
            Some(vec![4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
        );
        assert!(call(Ufunc::Sqrt, &[Arg::Array(&a)], Some(&a)).is_err());

        // Overlapping out: a reversed view of the input.
        let v = arr(vec![1.0f64, 2.0, 3.0], &[3]);
        let r = v.slice(0, 2, -1, 3).unwrap();
        call(Ufunc::Add, &[Arg::Array(&v), Arg::Float(0.0)], Some(&r)).unwrap();
        assert_eq!(v.to_vec::<f64>(), Some(vec![3.0, 2.0, 1.0]));
    }

    #[test]
    fn keeps_layout_and_reports_failures() {
        let f = arr(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).t();
        let done = call(Ufunc::Negative, &[Arg::Array(&f)], None).unwrap();
        assert!(done.array.is_f_contiguous());
        let i = arr(vec![1i16, 2, 3, 4], &[2, 2]).t(); // converted to float32 first
        let done = call(Ufunc::Sqrt, &[Arg::Array(&i)], None).unwrap();
        assert!(done.array.is_f_contiguous() && !done.array.is_c_contiguous());

        let z = arr(vec![1i32, 0], &[2]);
        let done = call(Ufunc::FloorDivide, &[Arg::Array(&z), Arg::Array(&z)], None).unwrap();
        assert!(done.failed);
        assert!(
            call(
                Ufunc::Add,
                &[Arg::Array(&arr(vec![1u8], &[1])), Arg::Int(-1)],
                None
            )
            .is_err()
        );
        assert!(
            call(
                Ufunc::Add,
                &[Arg::Array(&z), Arg::Array(&arr(vec![1i32; 3], &[3]))],
                None
            )
            .is_err()
        );
    }

    #[test]
    fn ldexp_divmod_frexp_modf() {
        let a = arr(vec![1.5f64, -2.25], &[2]);
        let exp = arr(vec![2i32, 3], &[2]);
        let l = ldexp(&[Arg::Array(&a), Arg::Array(&exp)], None).unwrap();
        assert_eq!(l.to_vec::<f64>(), Some(vec![6.0, -18.0]));
        assert!(ldexp(&[Arg::Array(&a), Arg::Int(i64::from(i32::MAX) + 1)], None).is_err());

        let x = arr(vec![7i32, -7, 7], &[3]);
        let y = arr(vec![3i32, 3, 0], &[3]);
        let (_, _, failed) = divmod(&[Arg::Array(&x), Arg::Array(&y)], None).unwrap();
        assert!(failed);
        let (q, r, failed) = divmod(&[Arg::Array(&x), Arg::Int(3)], None).unwrap();
        assert!(!failed);
        assert_eq!(q.to_vec::<i32>(), Some(vec![2, -3, 2]));
        assert_eq!(r.to_vec::<i32>(), Some(vec![1, 2, 1]));

        let f = arr(vec![1.5f32, -2.25], &[2]);
        let (m, e) = frexp(&f, None).unwrap();
        assert_eq!((m.dtype(), e.dtype()), (DType::F32, DType::I32));
        assert_eq!(m.to_vec::<f32>(), Some(vec![0.75, -0.5625]));
        assert_eq!(e.to_vec::<i32>(), Some(vec![1, 2]));

        let (frac, intg) = modf(&a, None).unwrap();
        assert_eq!(frac.to_vec::<f64>(), Some(vec![0.5, -0.25]));
        assert_eq!(intg.to_vec::<f64>(), Some(vec![1.0, -2.0]));
    }
}
