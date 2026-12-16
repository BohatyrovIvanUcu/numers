//! NumPy's elementwise helpers outside the ufuncs, on [`DynArray`]s: `round`, `isposinf`, `isneginf`,
//! `nan_to_num`, `isclose`, `allclose`, `array_equal`, `array_equiv`, `sinc`, `i0` and `unwrap`.
//!
//! ```
//! use numers::DynArray;
//! use numers::math_dyn::{allclose, round};
//! use numers::ufunc::Arg;
//!
//! let a = DynArray::from_vec(vec![1.25f64, 2.75], &[2])?;
//! assert_eq!(round(&a, 1)?.to_vec::<f64>(), Some(vec![1.2, 2.8]));
//! assert!(allclose(Arg::Array(&a), Arg::Float(2.0), 1.0, 0.0, false)?);
//! # Ok::<(), numers::Error>(())
//! ```

use crate::DynArray;
use crate::create_dyn::scalar;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernels::element::{Float, Number, RawBool};
use crate::kernels::ops::unwrap_rows;
use crate::kernels::walk::{binary, broadcast_shape, broadcast_strides, unary};
use crate::ufunc::{Arg, Ufunc, alloc_k_order, assign};

macro_rules! with_number {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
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
            _ => return Err(Error::InvalidValue),
        }
    };
}

macro_rules! with_float {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => return Err(Error::InvalidValue),
        }
    };
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

/// A new array of `dtype` with `a`'s shape, its axes in memory in the order of `a`'s, as a ufunc lays
/// out its result.
fn like(a: &DynArray, dtype: DType) -> Result<DynArray> {
    let s = a.element_strides();
    alloc_k_order(dtype, a.shape(), &[&s[..a.ndim()]])
}

/// `f` of each element of `a`, as `T`, into `out` of the same shape.
///
/// # Safety
/// `a` holds `T`s and `out`, which may be `a` itself, is writeable and holds `O`s.
unsafe fn map<T: Copy, O>(a: &DynArray, out: &DynArray, f: impl Fn(T) -> O + Sync) {
    let (sa, so, n) = (a.element_strides(), out.element_strides(), a.ndim());
    // SAFETY: both arrays were checked when made, see the caller for the types.
    unsafe {
        unary(
            a.shape(),
            (a.as_ptr().cast_const().cast::<T>(), &sa[..n]),
            (out.as_ptr().cast::<O>(), &so[..n]),
            f,
        )
    }
}

/// `numpy.round(a, decimals)`. Errors where NumPy has rules of its own: bools to negative decimals,
/// 64-bit integers to negative ones, and more decimals than a type has.
pub fn round(a: &DynArray, decimals: i32) -> Result<DynArray> {
    let dtype = a.dtype();
    let refused = match dtype {
        DType::Bool => decimals < 0,
        DType::F32 => decimals.abs() > 35,
        DType::F64 => decimals.abs() > 300,
        DType::I64 | DType::U64 => decimals < 0,
        _ => decimals < -15,
    };
    if refused || matches!(dtype, DType::C64 | DType::C128 | DType::Opaque { .. }) {
        return Err(Error::InvalidValue);
    }
    let out = like(a, dtype)?;
    if dtype == DType::Bool || (decimals >= 0 && !is_float(dtype)) {
        assign(&out, a)?;
        return Ok(out);
    }
    let factor = 10f64.powi(decimals.abs());
    with_number!(dtype, T => {
        // SAFETY: `a` and the new `out` hold `T`s.
        unsafe { map::<T, T>(a, &out, |x| x.round_decimals(decimals, factor)) }
    });
    Ok(out)
}

/// `numpy.isposinf(a)`, or `numpy.isneginf` if not `positive`: false for every integer and bool.
pub fn isinf_signed(a: &DynArray, positive: bool) -> Result<DynArray> {
    let out = like(a, DType::Bool)?;
    if !is_float(a.dtype()) {
        return Ok(out); // zeros: no infinities
    }
    with_float!(a.dtype(), T => {
        // SAFETY: `a` holds `T`s, the new `out` bools.
        unsafe {
            map::<T, RawBool>(a, &out, |v| RawBool::from(if positive { v.isposinf() } else { v.isneginf() }))
        }
    });
    Ok(out)
}

/// `numpy.nan_to_num(a, copy=True, nan, posinf, neginf)`: a new array; integers and bools are copied.
/// `None` for the infinities is the largest finite value of the type, and its negative.
pub fn nan_to_num(
    a: &DynArray,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<DynArray> {
    let out = like(a, a.dtype())?;
    assign(&out, a)?;
    nan_to_num_in_place(&out, nan, posinf, neginf)?;
    Ok(out)
}

/// `numpy.nan_to_num(a, copy=False, ...)`: writes into `a`, which must be writeable. Integers and bools
/// stay as they are.
pub fn nan_to_num_in_place(
    a: &DynArray,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<()> {
    if !a.is_writeable() {
        return Err(Error::InvalidValue);
    }
    if !is_float(a.dtype()) {
        return Ok(());
    }
    with_float!(a.dtype(), T => {
        let nan_v = T::from_f64(nan);
        let pinf_v = posinf.map_or(T::MAX_FINITE, T::from_f64);
        let ninf_v = neginf.map_or(T::MIN_FINITE, T::from_f64);
        // SAFETY: `a` is writeable and holds `T`s; each element is read before it is written.
        unsafe {
            map::<T, T>(a, a, |v| {
                if v.isnan() {
                    nan_v
                } else if v.isposinf() {
                    pinf_v
                } else if v.isneginf() {
                    ninf_v
                } else {
                    v
                }
            })
        }
    });
    Ok(())
}

#[inline]
fn close<T: Float>(x: T, y: T, rtol: T, atol: T, equal_nan: bool) -> bool {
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

/// The type `isclose` compares in, as NumPy's `result_type(b, 1.)` next to `a`: float32 for small
/// types and float32 arrays, else float64. Python numbers adapt.
fn close_dtype(a: Arg, b: Arg) -> DType {
    let x = match a {
        Arg::Array(a) => match a.dtype() {
            DType::Bool | DType::I8 | DType::U8 | DType::I16 | DType::U16 | DType::F32 => {
                DType::F32
            }
            _ => DType::F64,
        },
        _ => DType::F32,
    };
    let y = match b {
        Arg::Array(b) if is_float(b.dtype()) => b.dtype(),
        _ => DType::F64,
    };
    if x == DType::F64 || y == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// `arg` as an array of `dtype`: an array cast, a Python number given the type as NumPy does.
fn settled(arg: Arg, dtype: DType) -> Result<DynArray> {
    match arg {
        Arg::Array(a) => a.astype(dtype),
        number => scalar(number, dtype),
    }
}

/// Both inputs in `dtype`, broadcast to one shape.
fn pair(a: Arg, b: Arg, dtype: DType) -> Result<(DynArray, DynArray)> {
    let (a, b) = (settled(a, dtype)?, settled(b, dtype)?);
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let shape = &shape[..ndim];
    let wide = |x: &DynArray| -> Result<DynArray> {
        let s = broadcast_strides(x.shape(), x.strides(), shape)?;
        x.view(0, shape, &s[..ndim])
    };
    Ok((wide(&a)?, wide(&b)?))
}

/// Whether `f` holds for every pair of elements of `a` and `b`, of one shape and type `T`.
///
/// # Safety
/// Both hold `T`s.
unsafe fn all<T: Copy>(
    a: &DynArray,
    b: &DynArray,
    f: impl Fn(T, T) -> bool + Sync,
) -> Result<bool> {
    let out = DynArray::zeros(DType::Bool, a.shape(), crate::Order::C)?;
    let (sa, sb, so, n) = (
        a.element_strides(),
        b.element_strides(),
        out.element_strides(),
        a.ndim(),
    );
    // SAFETY: checked when made; `out` is new and of the shape.
    unsafe {
        binary(
            a.shape(),
            (a.as_ptr().cast_const().cast::<T>(), &sa[..n]),
            (b.as_ptr().cast_const().cast::<T>(), &sb[..n]),
            (out.as_ptr().cast::<RawBool>(), &so[..n]),
            |x, y| RawBool::from(f(x, y)),
        )
    };
    Ok(out
        .to_vec::<RawBool>()
        .ok_or(Error::InvalidValue)?
        .iter()
        .all(|b| b.0 != 0))
}

/// `numpy.isclose(a, b, rtol, atol, equal_nan)`.
pub fn isclose(a: Arg, b: Arg, rtol: f64, atol: f64, equal_nan: bool) -> Result<DynArray> {
    if !rtol.is_finite() || !atol.is_finite() {
        return Err(Error::InvalidValue);
    }
    let dtype = close_dtype(a, b);
    let (x, y) = pair(a, b, dtype)?;
    let (sx, sy, n) = (x.element_strides(), y.element_strides(), x.ndim());
    let out = alloc_k_order(DType::Bool, x.shape(), &[&sx[..n], &sy[..n]])?;
    let so = out.element_strides();
    with_float!(dtype, T => {
        let (rtol, atol) = (T::from_f64(rtol), T::from_f64(atol));
        // SAFETY: `x` and `y` hold `T`s of one shape; `out` is new and of it.
        unsafe {
            binary(
                x.shape(),
                (x.as_ptr().cast_const().cast::<T>(), &sx[..n]),
                (y.as_ptr().cast_const().cast::<T>(), &sy[..n]),
                (out.as_ptr().cast::<RawBool>(), &so[..n]),
                |p, q| RawBool::from(close(p, q, rtol, atol, equal_nan)),
            )
        }
    });
    Ok(out)
}

/// `numpy.allclose(a, b, rtol, atol, equal_nan)`.
pub fn allclose(a: Arg, b: Arg, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
    if !rtol.is_finite() || !atol.is_finite() {
        return Err(Error::InvalidValue);
    }
    let dtype = close_dtype(a, b);
    let (x, y) = pair(a, b, dtype)?;
    with_float!(dtype, T => {
        let (rtol, atol) = (T::from_f64(rtol), T::from_f64(atol));
        // SAFETY: both hold `T`s.
        unsafe { all::<T>(&x, &y, |p, q| close(p, q, rtol, atol, equal_nan)) }
    })
}

/// The inputs in the type `numpy.equal` compares them in.
fn equal_pair(a: Arg, b: Arg) -> Result<(DynArray, DynArray, DType)> {
    let (dtype, _) = Ufunc::Equal.types(&[a, b]).ok_or(Error::InvalidValue)?;
    let (x, y) = pair(a, b, dtype)?;
    Ok((x, y, dtype))
}

fn shape_of<'a>(a: &'a Arg) -> &'a [usize] {
    match a {
        Arg::Array(a) => a.shape(),
        _ => &[],
    }
}

/// `numpy.array_equal(a, b, equal_nan)`: the same shape and the same elements.
pub fn array_equal(a: Arg, b: Arg, equal_nan: bool) -> Result<bool> {
    if shape_of(&a) != shape_of(&b) {
        return Ok(false);
    }
    let (x, y, dtype) = equal_pair(a, b)?;
    #[allow(clippy::eq_op)] // NaN is not itself
    let result = if dtype == DType::Bool {
        // SAFETY: both hold bools.
        unsafe { all::<RawBool>(&x, &y, |p, q| p == q) }
    } else {
        with_number!(dtype, T => {
            // SAFETY: both hold `T`s.
            unsafe { all::<T>(&x, &y, |p, q| p == q || (equal_nan && p != p && q != q)) }
        })
    };
    result
}

/// `numpy.array_equiv(a, b)`: shapes that broadcast, and equal elements.
pub fn array_equiv(a: Arg, b: Arg) -> Result<bool> {
    if broadcast_shape(shape_of(&a), shape_of(&b)).is_err() {
        return Ok(false);
    }
    let (x, y, dtype) = equal_pair(a, b)?;
    if dtype == DType::Bool {
        // SAFETY: both hold bools.
        return unsafe { all::<RawBool>(&x, &y, |p, q| p == q) };
    }
    with_number!(dtype, T => {
        // SAFETY: both hold `T`s.
        unsafe { all::<T>(&x, &y, |p, q| p == q) }
    })
}

/// The float type a function of floats works in for `a`: its own, or float64.
fn float_of(a: &DynArray) -> Result<DynArray> {
    let dtype = if is_float(a.dtype()) {
        a.dtype()
    } else {
        DType::F64
    };
    a.astype(dtype)
}

/// `numpy.sinc(a)`, or `numpy.i0` if `bessel`.
pub fn sinc_i0(a: &DynArray, bessel: bool) -> Result<DynArray> {
    let a = float_of(a)?;
    let out = like(&a, a.dtype())?;
    with_float!(a.dtype(), T => {
        // SAFETY: `a` and the new `out` hold `T`s.
        unsafe { map::<T, T>(&a, &out, |x| if bessel { x.i0() } else { x.sinc() }) }
    });
    Ok(out)
}

/// `numpy.unwrap(p, discont, axis, period)` along `axis`, in `p`'s float type or float64.
pub fn unwrap(p: &DynArray, discont: f64, axis: usize, period: f64) -> Result<DynArray> {
    if axis >= p.ndim() || !period.is_finite() || period == 0.0 || discont.is_nan() {
        return Err(Error::InvalidValue);
    }
    let a = float_of(p)?;
    let out = like(&a, a.dtype())?;
    let (sa, so, n) = (a.element_strides(), out.element_strides(), a.ndim());
    with_float!(a.dtype(), T => {
        // SAFETY: `a` and the new `out` hold `T`s of one shape.
        unsafe {
            unwrap_rows::<T>(
                a.shape(),
                axis,
                (a.as_ptr().cast_const().cast(), &sa[..n]),
                (out.as_ptr().cast(), &so[..n]),
                discont,
                period,
            )
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f64s(v: &[f64]) -> DynArray {
        DynArray::from_vec(v.to_vec(), &[v.len()]).unwrap()
    }

    #[test]
    fn rounding() {
        let i = DynArray::from_vec(vec![15i32, 25, -35], &[3]).unwrap();
        assert_eq!(
            round(&i, -1).unwrap().to_vec::<i32>(),
            Some(vec![20, 20, -40])
        );
        assert!(round(&i.astype(DType::I64).unwrap(), -1).is_err());
        let f = f64s(&[0.5, 1.5, 2.5]);
        assert_eq!(
            round(&f, 0).unwrap().to_vec::<f64>(),
            Some(vec![0.0, 2.0, 2.0])
        );
    }

    #[test]
    fn infinities() {
        let f = f64s(&[f64::INFINITY, -f64::INFINITY, f64::NAN, 1.0]);
        let p = isinf_signed(&f, true).unwrap().to_vec::<RawBool>().unwrap();
        assert_eq!(p.iter().map(|b| b.0).collect::<Vec<_>>(), [1, 0, 0, 0]);
        let n = nan_to_num(&f, 0.0, None, Some(-1.0)).unwrap();
        assert_eq!(n.to_vec::<f64>(), Some(vec![f64::MAX, -1.0, 0.0, 1.0]));
        let ro = {
            let mut g = f.clone();
            g.set_read_only();
            g
        };
        assert!(nan_to_num_in_place(&ro, 0.0, None, None).is_err());
    }

    #[test]
    fn closeness_and_equality() {
        let a = f64s(&[1.0, f64::NAN]);
        let b = f64s(&[1.0 + 1e-9, f64::NAN]);
        let c = isclose(Arg::Array(&a), Arg::Array(&b), 1e-5, 1e-8, true).unwrap();
        assert_eq!(
            c.to_vec::<RawBool>()
                .unwrap()
                .iter()
                .map(|b| b.0)
                .collect::<Vec<_>>(),
            [1, 1]
        );
        assert!(!allclose(Arg::Array(&a), Arg::Array(&b), 1e-5, 1e-8, false).unwrap());
        assert!(allclose(Arg::Array(&a), Arg::Array(&b), 1e-5, 1e-8, true).unwrap());
        assert!(array_equal(Arg::Array(&a), Arg::Array(&a), true).unwrap());
        assert!(!array_equal(Arg::Array(&a), Arg::Array(&a), false).unwrap());
        let i = DynArray::from_vec(vec![1i64, 1], &[2]).unwrap();
        assert!(array_equiv(Arg::Array(&i), Arg::Int(1)).unwrap());
        assert!(!array_equal(Arg::Array(&i), Arg::Int(1), false).unwrap());
    }

    #[test]
    fn float_functions() {
        let s = sinc_i0(&DynArray::from_vec(vec![0i32], &[1]).unwrap(), false).unwrap();
        assert_eq!(s.to_vec::<f64>(), Some(vec![1.0]));
        let p = f64s(&[0.0, 6.0]);
        let u = unwrap(&p, std::f64::consts::PI, 0, 2.0 * std::f64::consts::PI).unwrap();
        assert!((u.to_vec::<f64>().unwrap()[1] - (6.0 - 2.0 * std::f64::consts::PI)).abs() < 1e-12);
    }
}
