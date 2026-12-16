//! NumPy's reductions on [`DynArray`]s of any real type: `sum`, `mean`, `var`, `argmax` and
//! the rest, over all axes or some, with NumPy's types and summation order.
//!
//! ```
//! use numers::reductions::{Reduction, reduce};
//! use numers::{DType, DynArray};
//!
//! let a = DynArray::from_vec(vec![1i8, 2, 3, 4, 5, 6], &[2, 3])?;
//! let s = reduce(&a, Reduction::Sum, Some(&[0]), false, 0)?;
//! assert_eq!(s.dtype(), DType::I64); // small integers are summed as int64
//! assert_eq!(s.to_vec::<i64>(), Some(vec![5, 7, 9]));
//! let m = reduce(&a, Reduction::Mean, None, false, 0)?;
//! assert_eq!(m.to_vec::<f64>(), Some(vec![3.5])); // 0-d
//! # Ok::<(), numers::Error>(())
//! ```

use crate::DynArray;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernels::element::{Bits, Cast, Element, Float, Number, RawBool, Reduce};
use crate::kernels::reduce::{Extreme, NUMPY_BUFFER, any, arg, extreme, fold, nan_extreme};
use crate::kernels::walk::axis_order;
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::ufunc::{Arg, assign, shares, write_scalar};

/// What [`reduce`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    /// The Euclidean norm, `numpy.linalg.norm`.
    Norm,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    LogicalXor,
    Fmax,
    Fmin,
}
use Reduction::*;

/// A scalar `initial=` value for [`reduce_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
}

/// Optional parameters for [`reduce_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    pub keepdims: bool,
    pub ddof: i64,
    pub dtype: Option<DType>,
    pub out: Option<&'a DynArray>,
    pub initial: Option<Scalar>,
}

/// The type of positions, `numpy.intp`.
const POSITION: DType = if size_of::<usize>() == 8 {
    DType::I64
} else {
    DType::I32
};

/// The type of the result of `what` for elements of `dtype`, as NumPy has it. `None` for types
/// numers does not reduce.
pub fn result_dtype(what: Reduction, dtype: DType) -> Option<DType> {
    let float = matches!(dtype, DType::F32 | DType::F64);
    let real = !matches!(dtype, DType::C64 | DType::C128 | DType::Opaque { .. });
    if !real {
        return None;
    }
    Some(match what {
        Sum | Prod if float || dtype.size() == 8 => dtype,
        Sum | Prod if matches!(dtype, DType::U8 | DType::U16 | DType::U32) => DType::U64,
        Sum | Prod => DType::I64,
        Max | Min | Fmax | Fmin => dtype,
        Mean | Var | Std | Norm if float => dtype,
        Mean | Var | Std | Norm => DType::F64,
        Any | All | LogicalXor => DType::Bool,
        Argmax | Argmin => POSITION,
        BitwiseAnd | BitwiseOr | BitwiseXor if float => return None,
        BitwiseAnd | BitwiseOr | BitwiseXor => dtype,
    })
}

/// Normalizes possibly negative `axes` against `ndim`, rejecting out-of-range or duplicate axes.
pub fn normalize_axes(axes: &[isize], ndim: usize) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(axes.len());
    for &ax in axes {
        let i = if ax < 0 { ax + ndim as isize } else { ax };
        let i = usize::try_from(i)
            .ok()
            .filter(|&i| i < ndim)
            .ok_or(Error::AxisOutOfRange {
                axis: ax.unsigned_abs(),
                ndim,
            })?;
        if out.contains(&i) {
            return Err(Error::InvalidValue);
        }
        out.push(i);
    }
    Ok(out)
}

/// `what` over `axes` (all of them for `None`), as NumPy's methods: `a.sum(axis, keepdims=...)`,
/// `a.var(axis, ddof=...)`. A 0-d array if every axis goes.
///
/// Errors where NumPy fails or warns: an axis out of range or named twice, nothing to average or
/// take the extremes of, `argmax` over several axes.
pub fn reduce(
    a: &DynArray,
    what: Reduction,
    axes: Option<&[usize]>,
    keepdims: bool,
    ddof: i64,
) -> Result<DynArray> {
    reduce_with(
        a,
        what,
        axes,
        Options {
            keepdims,
            ddof,
            ..Default::default()
        },
    )
}

fn scalar_slot(s: Scalar, dtype: DType) -> Result<u64> {
    if dtype == DType::Bool {
        let b = match s {
            Scalar::Bool(b) => b,
            Scalar::Int(i) => i != 0,
            Scalar::Float(f) => f != 0.0,
        };
        return Ok(b as u64);
    }
    let mut slot = 0u64;
    match s {
        Scalar::Bool(b) => write_scalar(Arg::Int(b as i64), dtype, &mut slot)?,
        Scalar::Int(i) => write_scalar(Arg::Int(i), dtype, &mut slot)?,
        Scalar::Float(f) => {
            if matches!(dtype, DType::F32 | DType::F64) {
                write_scalar(Arg::Float(f), dtype, &mut slot)?;
            } else {
                if !f.is_finite() {
                    return Err(Error::InvalidValue);
                }
                let t = f.trunc();
                if dtype == DType::U64 && (0.0..18446744073709551616.0).contains(&t) {
                    slot = t as u64;
                } else if t >= i64::MIN as f64 && t <= i64::MAX as f64 {
                    write_scalar(Arg::Int(t as i64), dtype, &mut slot)?;
                } else {
                    return Err(Error::InvalidValue);
                }
            }
        }
    }
    Ok(slot)
}

/// [`reduce`], with optional `dtype` override, `out` target, and `initial` value.
pub fn reduce_with(
    a: &DynArray,
    what: Reduction,
    axes: Option<&[usize]>,
    opts: Options<'_>,
) -> Result<DynArray> {
    let default_dtype = result_dtype(what, a.dtype()).ok_or(Error::InvalidValue)?;
    if let Some(dtype) = opts.dtype
        && dtype != default_dtype
    {
        return reduce_cast_dtype(a, what, axes, opts, dtype);
    }
    reduce_inner(a, what, axes, opts, default_dtype)
}

fn reduce_cast_dtype(
    a: &DynArray,
    what: Reduction,
    axes: Option<&[usize]>,
    opts: Options<'_>,
    dtype: DType,
) -> Result<DynArray> {
    let real = !matches!(dtype, DType::C64 | DType::C128 | DType::Opaque { .. });
    if !real {
        return Err(Error::InvalidValue);
    }
    match what {
        Sum | Prod => {
            if dtype == DType::Bool {
                let converted = a.astype(DType::Bool)?;
                let bool_op = if what == Sum { Any } else { All };
                return reduce_inner(
                    &converted,
                    bool_op,
                    axes,
                    Options {
                        dtype: None,
                        ..opts
                    },
                    DType::Bool,
                );
            }
            let converted = a.astype(dtype)?;
            if matches!(dtype, DType::F32 | DType::F64 | DType::I64 | DType::U64) {
                return reduce_inner(
                    &converted,
                    what,
                    axes,
                    Options {
                        dtype: None,
                        ..opts
                    },
                    dtype,
                );
            }
            // Narrow signed/unsigned integers: validate initial against `dtype`, sum/prod in
            // 64-bit modular arithmetic, then narrow back to `dtype`.
            if let Some(s) = opts.initial {
                scalar_slot(s, dtype)?;
            }
            let wide = if matches!(dtype, DType::U8 | DType::U16 | DType::U32) {
                DType::U64
            } else {
                DType::I64
            };
            let wide_init = opts.initial.map(|s| match s {
                Scalar::Float(f) if f.is_finite() => Scalar::Int(f.trunc() as i64),
                other => other,
            });
            let tmp = reduce_inner(
                &converted,
                what,
                axes,
                Options {
                    dtype: None,
                    out: None,
                    initial: wide_init,
                    ..opts
                },
                wide,
            )?;
            let narrowed = tmp.astype(dtype)?;
            if let Some(out) = opts.out {
                check_out(out, narrowed.shape(), what)?;
                assign(out, &narrowed)?;
                return Ok(out.clone());
            }
            Ok(narrowed)
        }
        Mean | Var | Std if matches!(dtype, DType::F32 | DType::F64) => {
            let converted = a.astype(dtype)?;
            reduce_inner(
                &converted,
                what,
                axes,
                Options {
                    dtype: None,
                    ..opts
                },
                dtype,
            )
        }
        BitwiseAnd | BitwiseOr | BitwiseXor if !matches!(dtype, DType::F32 | DType::F64) => {
            let converted = a.astype(dtype)?;
            reduce_inner(
                &converted,
                what,
                axes,
                Options {
                    dtype: None,
                    ..opts
                },
                dtype,
            )
        }
        _ => Err(Error::InvalidValue),
    }
}

fn check_out(out: &DynArray, shape: &[usize], what: Reduction) -> Result<()> {
    if out.shape() != shape {
        return Err(Error::ShapeMismatch);
    }
    if !out.is_writeable() || matches!(out.dtype(), DType::C64 | DType::C128 | DType::Opaque { .. })
    {
        return Err(Error::InvalidValue);
    }
    if matches!(what, Argmax | Argmin) && out.dtype() != POSITION {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

fn reduce_inner(
    a: &DynArray,
    what: Reduction,
    axes: Option<&[usize]>,
    opts: Options<'_>,
    dtype: DType,
) -> Result<DynArray> {
    let (shape, ndim) = (a.shape(), a.ndim());
    let mut lost = [false; MAX_NDIM];
    match axes {
        None => lost[..ndim].fill(true),
        Some(axes) => {
            for &axis in axes {
                if axis >= ndim {
                    return Err(Error::AxisOutOfRange { axis, ndim });
                }
                if std::mem::replace(&mut lost[axis], true) {
                    return Err(Error::InvalidValue);
                }
            }
        }
    }
    let is_arg = matches!(what, Argmax | Argmin);
    let gone = lost[..ndim].iter().filter(|&&x| x).count();
    if is_arg && ((ndim > 1 && gone != 1) || (ndim == 1 && gone == 0)) {
        return Err(Error::InvalidValue);
    }
    if opts.initial.is_some() && matches!(what, Mean | Var | Std | Norm | Argmax | Argmin) {
        return Err(Error::InvalidValue);
    }
    let init_slot = opts
        .initial
        .map(|s| {
            let target = match what {
                Sum | Prod => dtype,
                Any | All | LogicalXor => DType::Bool,
                _ => a.dtype(),
            };
            scalar_slot(s, target)
        })
        .transpose()?;

    let mut strides = a.element_strides();
    for i in (0..ndim).filter(|&i| shape[i] == 1) {
        strides[i] = 0; // means nothing and must not influence the layout of the result
    }

    // The shape of the result, and how it lies in memory: like the input.
    let (mut left, mut left_strides, mut count) = (Vec::new(), Vec::new(), 1);
    for i in 0..ndim {
        if lost[i] {
            count *= shape[i];
            if opts.keepdims {
                left.push(1);
                left_strides.push(0);
            }
        } else {
            left.push(shape[i]);
            left_strides.push(strides[i]);
        }
    }
    let n = count as i64
        - if matches!(what, Var | Std) {
            opts.ddof
        } else {
            0
        };
    let empty_ok = matches!(
        what,
        Sum | Prod | Any | All | Norm | BitwiseAnd | BitwiseOr | BitwiseXor | LogicalXor
    ) || (opts.initial.is_some() && matches!(what, Max | Min | Fmax | Fmin));
    if (n <= 0 || count == 0) && !empty_ok {
        return Err(Error::Empty);
    }

    if let Some(out) = opts.out {
        check_out(out, &left, what)?;
    }

    let direct_out = opts.out.filter(|out| {
        out.dtype() == dtype && !shares(a, out) && (out.is_c_contiguous() || out.len() <= 1)
    });
    let result = if let Some(out) = direct_out {
        out.clone()
    } else {
        // Positions come in C order, whatever the input is.
        let kept = left.len();
        if is_arg {
            DynArray::zeros(dtype, &left, Order::C)?
        } else {
            let order = axis_order(kept, &[&left_strides]);
            let order = &order[..kept];
            let mut long = order.iter().filter(|&&i| left[i] != 1);
            if long.clone().is_sorted() {
                DynArray::zeros(dtype, &left, Order::C)?
            } else if long.by_ref().rev().is_sorted() {
                DynArray::zeros(dtype, &left, Order::F)?
            } else {
                let laid: Vec<usize> = order.iter().map(|&i| left[i]).collect();
                let mut back = [0; MAX_NDIM];
                for (i, &axis) in order.iter().enumerate() {
                    back[axis] = i;
                }
                DynArray::zeros(dtype, &laid, Order::C)?.permute(&back[..kept])?
            }
        }
    };

    if is_arg && ndim == 0 {
        // 0-d argmax/argmin is always 0, and `result` is already zeroed.
        if let Some(out) = opts.out
            && direct_out.is_none()
        {
            assign(out, &result)?;
            return Ok(out.clone());
        }
        return Ok(result);
    }

    // The strides of the result along every axis of the input, 0 where it has none.
    let rs = result.element_strides();
    let mut out_strides = [0; MAX_NDIM];
    let mut from = 0;
    for i in 0..ndim {
        if !lost[i] {
            out_strides[i] = rs[from];
        }
        from += (!lost[i] || opts.keepdims) as usize;
    }
    let c = Call {
        shape,
        a: a.as_ptr(),
        strides: &strides[..ndim],
        out: result.as_ptr(),
        out_strides: &out_strides[..ndim],
        results: result.len(),
        n: n as f64,
        count: count as f64,
        axis: lost[..ndim].iter().position(|&x| x).unwrap_or(0),
        all: gone == ndim,
        initial: init_slot,
    };
    if matches!(what, BitwiseAnd | BitwiseOr | BitwiseXor) {
        macro_rules! go_bits {
            ($($d:ident $t:ty),*) => {
                match a.dtype() {
                    // SAFETY: `a` holds `$t`s; `result` is contiguous of the same type; strides fit `shape`.
                    $(DType::$d => unsafe { run_bits::<$t>(what, &c) },)*
                    _ => unreachable!("result_dtype rejected float/complex/opaque"),
                }
            };
        }
        go_bits!(Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64);
    } else {
        macro_rules! go {
            ($($d:ident $t:ty),*) => {
                match a.dtype() {
                    // SAFETY: `a` holds `$t`s; `result` is contiguous of `dtype`; the strides fit `shape`.
                    $(DType::$d => unsafe { run::<$t>(what, &c) },)*
                    _ => unreachable!("result_dtype took only real types"),
                }
            };
        }
        go!(Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64,
            F32 f32, F64 f64);
    }
    if let Some(out) = opts.out
        && direct_out.is_none()
    {
        assign(out, &result)?;
        return Ok(out.clone());
    }
    Ok(result)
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
    /// Optional raw bit representation of the initial value (already in the run/result type).
    initial: Option<u64>,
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
            let zeros = [0; MAX_NDIM];
            fold::<L, T, (), R>(
                self.shape,
                (self.a.cast(), self.strides),
                (&(), &zeros[..self.shape.len()]),
                (out, self.out_strides),
                |x, _| load(x),
                op,
                chunk,
                NUMPY_BUFFER,
            )
        }
    }

    /// The result is always one contiguous block.
    unsafe fn each<R: Copy>(&self, out: *mut R, f: impl Fn(*mut R) -> R) {
        for i in 0..self.results {
            unsafe { out.add(i).write(f(out.add(i))) };
        }
    }

    /// Reads `self.initial` as `R` (valid because `scalar_slot` wrote `R` into the low bytes of `u64`).
    unsafe fn init<R: Copy>(&self) -> Option<R> {
        self.initial
            .map(|slot| unsafe { (&raw const slot).cast::<R>().read_unaligned() })
    }
}

unsafe fn run_bits<T: Bits + Copy>(what: Reduction, c: &Call) {
    const ALL: usize = usize::MAX;
    let zero = T::default();
    let ones = zero.invert();
    unsafe {
        match what {
            BitwiseAnd => {
                let start = c.init::<T>().unwrap_or(ones);
                c.fold::<1, T, T>(c.out.cast(), start, |x| x, T::bitwise_and, ALL);
            }
            BitwiseOr => {
                let start = c.init::<T>().unwrap_or(zero);
                c.fold::<1, T, T>(c.out.cast(), start, |x| x, T::bitwise_or, ALL);
            }
            BitwiseXor => {
                let start = c.init::<T>().unwrap_or(zero);
                c.fold::<1, T, T>(c.out.cast(), start, |x| x, T::bitwise_xor, ALL);
            }
            _ => unreachable!(),
        }
    }
}

unsafe fn run<T: Reduce>(what: Reduction, c: &Call) {
    const ALL: usize = usize::MAX;
    let a = (c.a.cast::<T>(), c.strides);
    unsafe {
        match what {
            Sum => {
                let out = c.out.cast();
                let start = c.init::<T::Sum>().unwrap_or_default();
                if T::FLOAT {
                    c.fold::<8, T, T::Sum>(out, start, T::cast, T::Sum::add, ALL)
                } else {
                    c.fold::<1, T, T::Sum>(out, start, T::cast, T::Sum::add, ALL)
                }
            }
            Prod => {
                let start = c.init::<T::Sum>().unwrap_or(T::ONE);
                c.fold::<1, T, T::Sum>(c.out.cast(), start, T::cast, T::Sum::multiply, ALL)
            }
            Max | Min => {
                let what = if what == Max {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                let start = c.init::<T>().unwrap_or_else(|| what.start());
                c.each::<T>(c.out.cast(), |_| start);
                extreme(c.shape, a, (c.out.cast(), c.out_strides), what);
            }
            Fmax | Fmin => {
                let what = if what == Fmax {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                let start = c.init::<T>().unwrap_or_else(|| what.nan_start());
                c.each::<T>(c.out.cast(), |_| start);
                nan_extreme(c.shape, a, (c.out.cast(), c.out_strides), what);
            }
            Mean => mean::<T>(c, c.out.cast()),
            Var | Std => {
                let out = c.out.cast::<T::Mean>();
                let mut means = vec![T::Mean::default(); c.results];
                mean::<T>(c, means.as_mut_ptr());
                c.each(out, |_| T::Mean::default());
                fold::<8, T, T::Mean, T::Mean>(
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
                    let x: T::Mean = Cast::<T::Mean>::cast(x);
                    x.multiply(x)
                };
                c.fold::<16, T, T::Mean>(out, T::Mean::default(), square, T::Mean::add, ALL);
                c.each(out, |x| (*x).sqrt());
            }
            Any if c.all && c.initial.is_none() => {
                let found = any(c.shape, a, T::truthy);
                c.out.cast::<RawBool>().write(found.into());
            }
            All if c.all && c.initial.is_none() => {
                let found = any(c.shape, a, |x: T| !x.truthy());
                c.out.cast::<RawBool>().write((!found).into());
            }
            Any => {
                let start = c.init::<u8>().unwrap_or(0);
                if start != 0 {
                    c.each(c.out, |_| 1u8);
                } else {
                    c.fold::<1, T, u8>(c.out, 0, |x| x.truthy() as u8, |x, y| x | y, ALL);
                }
            }
            All => {
                let start = c.init::<u8>().unwrap_or(1);
                if start == 0 {
                    c.each(c.out, |_| 0u8);
                } else {
                    c.fold::<1, T, u8>(c.out, 1, |x| x.truthy() as u8, |x, y| x & y, ALL);
                }
            }
            LogicalXor => {
                let start = c.init::<u8>().unwrap_or(0);
                c.fold::<1, T, u8>(c.out, start, |x| x.truthy() as u8, |x, y| x ^ y, ALL);
            }
            Argmax | Argmin => {
                let what = if what == Argmax {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                arg(c.shape, c.axis, a, (c.out.cast(), c.out_strides), what)
            }
            BitwiseAnd | BitwiseOr | BitwiseXor => unreachable!(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn axes_types_and_layout() {
        let a = arr(vec![1u8, 2, 3, 4, 5, 6], &[2, 3]);
        let s = reduce(&a, Sum, Some(&[1]), false, 0).unwrap();
        assert_eq!(
            (s.dtype(), s.to_vec::<u64>()),
            (DType::U64, Some(vec![6, 15]))
        );
        let k = reduce(&a, Max, Some(&[0]), true, 0).unwrap();
        assert_eq!(
            (k.shape(), k.to_vec::<u8>()),
            (&[1, 3][..], Some(vec![4, 5, 6]))
        );
        let v = reduce(&a, Var, None, false, 1).unwrap();
        assert_eq!((v.ndim(), v.to_vec::<f64>()), (0, Some(vec![3.5])));
        let p = reduce(&a, Argmax, Some(&[1]), false, 0).unwrap();
        assert_eq!(p.dtype(), POSITION);
        let f = arr(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).t();
        let m = reduce(&f, Mean, Some(&[1]), false, 0).unwrap();
        assert_eq!(
            (m.dtype(), m.to_vec::<f32>()),
            (DType::F32, Some(vec![2.5, 3.5, 4.5]))
        );
        let b = arr(vec![RawBool(0), RawBool(1)], &[2]);
        assert!(
            reduce(&b, Any, None, false, 0).unwrap().to_vec::<RawBool>() == Some(vec![RawBool(1)])
        );
    }

    #[test]
    fn refuses_what_numpy_refuses() {
        let a = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let empty = arr(Vec::<f64>::new(), &[0]);
        assert!(reduce(&a, Sum, Some(&[2]), false, 0).is_err());
        assert!(reduce(&a, Sum, Some(&[0, 0]), false, 0).is_err());
        assert!(reduce(&a, Argmax, None, false, 0).is_err());
        assert!(reduce(&empty, Mean, None, false, 0).is_err());
        assert_eq!(
            reduce(&empty, Sum, None, false, 0).unwrap().to_vec::<f64>(),
            Some(vec![0.0])
        );
    }

    #[test]
    fn dtype_out_initial_0d_and_ufunc_ops() {
        // Negative/tuple axes normalization.
        assert_eq!(normalize_axes(&[-1, -3], 3).unwrap(), vec![2, 0]);
        assert!(normalize_axes(&[-4], 3).is_err());
        assert!(normalize_axes(&[1, -2], 3).is_err());

        // dtype= override.
        let f = arr(vec![1.7f64, 2.7], &[2]);
        let si = reduce_with(
            &f,
            Sum,
            None,
            Options {
                dtype: Some(DType::I32),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (si.dtype(), si.to_vec::<i32>()),
            (DType::I32, Some(vec![3]))
        );
        let i = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let mf = reduce_with(
            &i,
            Mean,
            Some(&[0]),
            Options {
                dtype: Some(DType::F32),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (mf.dtype(), mf.to_vec::<f32>()),
            (DType::F32, Some(vec![2.0, 3.0]))
        );

        // out= (including aliasing and non-contiguous).
        let out = DynArray::zeros(DType::F64, &[2], Order::C).unwrap();
        let out_slice = out.slice(0, 1, -1, 2).unwrap();
        reduce_with(
            &i,
            Mean,
            Some(&[1]),
            Options {
                out: Some(&out_slice),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out.to_vec::<f64>(), Some(vec![3.5, 1.5]));

        // initial= on empty and non-empty.
        let empty = arr(Vec::<f64>::new(), &[0, 3]);
        let mx = reduce_with(
            &empty,
            Max,
            Some(&[0]),
            Options {
                initial: Some(Scalar::Float(5.0)),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(mx.to_vec::<f64>(), Some(vec![5.0, 5.0, 5.0]));
        let s_init = reduce_with(
            &i,
            Sum,
            None,
            Options {
                initial: Some(Scalar::Int(10)),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s_init.to_vec::<i64>(), Some(vec![20]));

        // 0-d arrays.
        let z = arr(vec![3.5f64], &[]);
        assert_eq!(
            reduce(&z, Sum, None, false, 0).unwrap().to_vec::<f64>(),
            Some(vec![3.5])
        );
        assert_eq!(
            reduce(&z, Argmax, None, false, 0).unwrap().to_vec::<i64>(),
            Some(vec![0])
        );
        assert!(reduce(&z, Sum, Some(&[0]), false, 0).is_err());

        // Bitwise, LogicalXor, Fmax, Fmin reductions.
        let b = arr(vec![3u8, 7, 5], &[3]);
        assert_eq!(
            reduce(&b, BitwiseAnd, None, false, 0)
                .unwrap()
                .to_vec::<u8>(),
            Some(vec![1])
        );
        assert_eq!(
            reduce(&b, BitwiseOr, None, false, 0)
                .unwrap()
                .to_vec::<u8>(),
            Some(vec![7])
        );
        assert_eq!(
            reduce(&b, BitwiseXor, None, false, 0)
                .unwrap()
                .to_vec::<u8>(),
            Some(vec![1])
        );
        let bools = arr(vec![RawBool(1), RawBool(1), RawBool(1)], &[3]);
        assert!(
            reduce(&bools, LogicalXor, None, false, 0)
                .unwrap()
                .to_vec::<RawBool>()
                == Some(vec![RawBool(1)])
        );
        let nan_arr = arr(vec![f64::NAN, 2.0, f64::NAN], &[3]);
        assert_eq!(
            reduce(&nan_arr, Fmax, None, false, 0)
                .unwrap()
                .to_vec::<f64>(),
            Some(vec![2.0])
        );

        // F-order keepdims preserves F-order strides on unit axes.
        let f_arr = DynArray::zeros(DType::Bool, &[1, 2, 2], Order::F).unwrap();
        let n_res = reduce(&f_arr, Norm, Some(&[0]), true, 0).unwrap();
        assert_eq!(n_res.strides(), &[8, 8, 16]);
    }
}
